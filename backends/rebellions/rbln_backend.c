/*
 * rbln_backend.c -- the device backend interface and the operator table
 * (docs/spec/op-table.md) on Rebellions NPUs (ATOM+, ATOM-Max, REBEL),
 * through the RBLN runtime C API. Design: backends/rebellions/README.md.
 *
 * The NPU runs no SIMT kernels: module_load / kernel_launch are
 * NOT_SUPPORTED, as on npusim. Work is the operator table plus copies.
 *
 *   plan     the descriptor is written as JSON and compiled once by the RBLN
 *            compiler (tools/rbln/ocu_rbln_compile.py: a small PyTorch module
 *            per operator, rebel.compile_from_torch) into a .rbln file kept
 *            in a cache keyed by the descriptor; one runtime per bucket of
 *            rows (OCU_OP_FLAG_VAR_ROWS).
 *   execute  the input tensors are packed into the runtime's input buffers
 *            (rows padded with zeros up to the bucket), rbln_run, and the
 *            real rows of the output are copied back.
 *
 * Device memory is host memory owned by this backend (the RBLN C API has
 * no device allocation: a runtime owns its input and output buffers), so
 * every operator call moves its tensors through the runtime's buffers. That
 * is correct but not fast; fusing operators into one compiled graph is the
 * next step (README section 6).
 *
 * Every call runs synchronously under one lock, so queue order holds
 * trivially (the npusim model).
 */
#if !defined(_WIN32) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif

#include "ocu_backend_rebellions.h"
#include "ocu_ops.h"
#include "ocu_ops_ref.h"
#include "rbln_api.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef OCU_RBLN_TOOLS_DIR /* set by CMake: the source tree's tools/rbln */
#define OCU_RBLN_TOOLS_DIR "tools/rbln"
#endif

#define RB_MAX_DEVICES  16
#define RB_MAX_BUCKETS  24
#define RB_ALIGN        256u /* allocation alignment */
#define RB_TENSOR_ALIGN 64u  /* required alignment of op tensors */
#define RB_MAGIC_QUEUE  0x72627171u
#define RB_MAGIC_MARKER 0x72626d6bu
#define RB_MAGIC_PLAN   0x7262706cu

/* ---- objects ------------------------------------------------------------ */

struct ocu_device { int index; int open; };
struct ocu_queue  { uint32_t magic; };
struct ocu_marker { uint32_t magic; int recorded; double time_ms; };

struct ocu_op_plan {
    uint32_t     magic;
    ocu_op_plan *next;
    ocu_device  *dev;
    ocu_op_desc  desc;
    ocu_op_caps  caps;
    int          zero_only;                 /* GEMM with alpha == 0 and beta == 0 */
    RBLNModel   *model;
    int          nbuckets;
    int64_t      bucket_rows[RB_MAX_BUCKETS];
    RBLNRuntime *rt[RB_MAX_BUCKETS];
    int          ninputs;
    int          inputs[OCU_OPS_MAX_TENSORS];  /* model input i reads this slot */
};

typedef struct rb_alloc {
    uintptr_t        base;
    size_t           bytes;
    void            *raw;
    struct rb_alloc *next;
} rb_alloc;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static ocu_device      g_dev[RB_MAX_DEVICES];

static struct {
    rb_alloc    *allocs;
    size_t       in_use;
    ocu_op_plan *plans;
    ocu_op_stats stats;
} G;

static int verbose(void) { return getenv("OCU_RBLN_VERBOSE") != NULL; }

static double now_ms(void)
{
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e3 / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
#endif
}

static int dev_ok(const ocu_device *d)
{
    return d != NULL && d >= g_dev && d < g_dev + RB_MAX_DEVICES && d->open;
}

/* ---- devices ---------------------------------------------------------------
 * The C API has no device count. OCU_RBLN_DEVICES gives it; otherwise the
 * device nodes are counted (/dev/rbln0, /dev/rbln1, ...: the node name is an
 * assumption to confirm on an installed driver, README section 5). */
static uint32_t count_devices(void)
{
    if (rbln_load() == NULL) return 0;
    const char *e = getenv("OCU_RBLN_DEVICES");
    if (e != NULL && *e != '\0') {
        long n = strtol(e, NULL, 10);
        return n < 0 ? 0u : n > RB_MAX_DEVICES ? RB_MAX_DEVICES : (uint32_t)n;
    }
#if defined(_WIN32)
    return 0;
#else
    uint32_t n = 0;
    char path[64];
    while (n < RB_MAX_DEVICES) {
        snprintf(path, sizeof(path), "/dev/rbln%u", n);
        if (access(path, F_OK) != 0) break;
        ++n;
    }
    return n;
#endif
}

static ocu_status rb_dev_count(uint32_t *count)
{
    if (count == NULL) return OCU_ERR_INVALID_VALUE;
    *count = count_devices();
    return OCU_OK;
}

static ocu_status rb_dev_info(uint32_t index, ocu_dev_info *info)
{
    if (info == NULL) return OCU_ERR_INVALID_VALUE;
    if (index >= count_devices()) return OCU_ERR_INVALID_DEVICE;
    memset(info, 0, sizeof(*info));
    snprintf(info->name, sizeof(info->name), "Rebellions NPU %u (RBLN runtime)", index);
    info->total_memory_bytes = 0; /* not reported by the C API */
    info->warp_size = 1;           /* no SIMT */
    info->max_threads_per_block = 1;
    for (int i = 0; i < 3; ++i) {
        info->max_block_dim[i] = 1;
        info->max_grid_dim[i] = 1;
    }
    info->max_shared_memory_per_block = 0;
    info->supports_unified_memory = 0;
    return OCU_OK;
}

static ocu_status rb_dev_open(uint32_t index, ocu_device **dev)
{
    if (dev == NULL) return OCU_ERR_INVALID_VALUE;
    if (index >= count_devices()) return OCU_ERR_INVALID_DEVICE;
    pthread_mutex_lock(&g_lock);
    g_dev[index].index = (int)index;
    g_dev[index].open = 1;
    pthread_mutex_unlock(&g_lock);
    *dev = &g_dev[index];
    return OCU_OK;
}

static ocu_status rb_dev_close(ocu_device *dev)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (getenv("OCU_RBLN_REPORT") != NULL) {
        pthread_mutex_lock(&g_lock);
        ocu_op_stats s = G.stats;
        pthread_mutex_unlock(&g_lock);
        fprintf(stderr, "rbln: plans created=%llu refused=%llu; to_device=%llu to_host=%llu bytes\n",
                (unsigned long long)s.plans_created, (unsigned long long)s.plans_refused,
                (unsigned long long)s.bytes_to_device, (unsigned long long)s.bytes_to_host);
    }
    return OCU_OK;
}

/* ---- memory (host-backed, owned by the backend) ---------------------------- */

static const rb_alloc *find_range(uintptr_t p, uint64_t bytes)
{
    for (const rb_alloc *a = G.allocs; a != NULL; a = a->next) {
        if (p >= a->base && p - a->base <= a->bytes && bytes <= a->bytes - (p - a->base)) return a;
    }
    return NULL;
}

static ocu_status rb_mem_alloc(ocu_device *dev, size_t bytes, void **ptr)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (ptr == NULL) return OCU_ERR_INVALID_VALUE;
    *ptr = NULL;
    size_t n = bytes == 0 ? 1 : bytes;
    rb_alloc *a = malloc(sizeof(*a));
    void *raw = malloc(n + RB_ALIGN);
    if (a == NULL || raw == NULL) {
        free(a);
        free(raw);
        return OCU_ERR_OUT_OF_MEMORY;
    }
    a->raw = raw;
    a->base = ((uintptr_t)raw + RB_ALIGN - 1) / RB_ALIGN * RB_ALIGN;
    a->bytes = n;
    pthread_mutex_lock(&g_lock);
    a->next = G.allocs;
    G.allocs = a;
    G.in_use += n;
    pthread_mutex_unlock(&g_lock);
    *ptr = (void *)a->base;
    return OCU_OK;
}

static ocu_status rb_mem_free(ocu_device *dev, void *ptr)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (ptr == NULL) return OCU_OK;
    pthread_mutex_lock(&g_lock);
    rb_alloc **link = &G.allocs;
    while (*link != NULL && (*link)->base != (uintptr_t)ptr) link = &(*link)->next;
    if (*link == NULL) {
        pthread_mutex_unlock(&g_lock);
        return OCU_ERR_INVALID_VALUE;
    }
    rb_alloc *a = *link;
    *link = a->next;
    G.in_use -= a->bytes;
    pthread_mutex_unlock(&g_lock);
    free(a->raw);
    free(a);
    return OCU_OK;
}

static int queue_ok(const ocu_queue *q) { return q == NULL || q->magic == RB_MAGIC_QUEUE; }

static ocu_status rb_mem_copy(ocu_device *dev, ocu_queue *queue, void *dst, const void *src, size_t bytes,
                              ocu_copy_dir dir)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (!queue_ok(queue)) return OCU_ERR_INVALID_HANDLE;
    if (bytes == 0) return OCU_OK;
    if (dst == NULL || src == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_status st = OCU_OK;
    pthread_mutex_lock(&g_lock);
    int dst_dev = find_range((uintptr_t)dst, bytes) != NULL, src_dev = find_range((uintptr_t)src, bytes) != NULL;
    switch (dir) {
    case OCU_COPY_HOST_TO_DEVICE:
        if (!dst_dev) st = OCU_ERR_INVALID_VALUE;
        else G.stats.bytes_to_device += bytes;
        break;
    case OCU_COPY_DEVICE_TO_HOST:
        if (!src_dev) st = OCU_ERR_INVALID_VALUE;
        else G.stats.bytes_to_host += bytes;
        break;
    case OCU_COPY_DEVICE_TO_DEVICE:
        if (!dst_dev || !src_dev) st = OCU_ERR_INVALID_VALUE;
        else G.stats.bytes_on_device += bytes;
        break;
    default:
        st = OCU_ERR_INVALID_VALUE;
    }
    if (st == OCU_OK) memmove(dst, src, bytes);
    pthread_mutex_unlock(&g_lock);
    return st;
}

static ocu_status rb_mem_set(ocu_device *dev, ocu_queue *queue, void *dst, int value, size_t bytes)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (!queue_ok(queue)) return OCU_ERR_INVALID_HANDLE;
    if (bytes == 0) return OCU_OK;
    ocu_status st = OCU_OK;
    pthread_mutex_lock(&g_lock);
    if (find_range((uintptr_t)dst, bytes) == NULL) st = OCU_ERR_INVALID_VALUE;
    else memset(dst, value, bytes);
    pthread_mutex_unlock(&g_lock);
    return st;
}

static ocu_status rb_mem_info(ocu_device *dev, uint64_t *free_bytes, uint64_t *total_bytes)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (free_bytes == NULL || total_bytes == NULL) return OCU_ERR_INVALID_VALUE;
    pthread_mutex_lock(&g_lock);
    *total_bytes = 0; /* unknown: the C API reports no capacity */
    *free_bytes = 0;
    pthread_mutex_unlock(&g_lock);
    return OCU_OK;
}

static ocu_status rb_host_alloc_pinned(ocu_device *dev, size_t bytes, void **ptr)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (ptr == NULL) return OCU_ERR_INVALID_VALUE;
    *ptr = malloc(bytes == 0 ? 1 : bytes);
    return *ptr ? OCU_OK : OCU_ERR_OUT_OF_MEMORY;
}

static ocu_status rb_host_free_pinned(ocu_device *dev, void *ptr)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    free(ptr);
    return OCU_OK;
}

/* ---- queues, markers (synchronous engine) ----------------------------------- */

static ocu_status rb_queue_create(ocu_device *dev, ocu_queue **queue)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (queue == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_queue *q = calloc(1, sizeof(*q));
    if (q == NULL) return OCU_ERR_OUT_OF_MEMORY;
    q->magic = RB_MAGIC_QUEUE;
    *queue = q;
    return OCU_OK;
}

static ocu_status rb_queue_destroy(ocu_queue *queue)
{
    if (queue == NULL || queue->magic != RB_MAGIC_QUEUE) return OCU_ERR_INVALID_HANDLE;
    queue->magic = 0;
    free(queue);
    return OCU_OK;
}

static ocu_status rb_queue_sync(ocu_queue *queue) { return queue_ok(queue) ? OCU_OK : OCU_ERR_INVALID_HANDLE; }
static ocu_status rb_queue_query(ocu_queue *queue) { return queue_ok(queue) ? OCU_OK : OCU_ERR_INVALID_HANDLE; }

static int marker_ok(const ocu_marker *m) { return m != NULL && m->magic == RB_MAGIC_MARKER; }

static ocu_status rb_marker_create(ocu_device *dev, ocu_marker **marker)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (marker == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_marker *m = calloc(1, sizeof(*m));
    if (m == NULL) return OCU_ERR_OUT_OF_MEMORY;
    m->magic = RB_MAGIC_MARKER;
    *marker = m;
    return OCU_OK;
}

static ocu_status rb_marker_destroy(ocu_marker *m)
{
    if (!marker_ok(m)) return OCU_ERR_INVALID_HANDLE;
    m->magic = 0;
    free(m);
    return OCU_OK;
}

static ocu_status rb_marker_record(ocu_marker *m, ocu_queue *queue)
{
    if (!marker_ok(m) || !queue_ok(queue)) return OCU_ERR_INVALID_HANDLE;
    pthread_mutex_lock(&g_lock);
    m->time_ms = now_ms();
    m->recorded = 1;
    pthread_mutex_unlock(&g_lock);
    return OCU_OK;
}

static ocu_status rb_marker_wait(ocu_marker *m) { return marker_ok(m) ? OCU_OK : OCU_ERR_INVALID_HANDLE; }
static ocu_status rb_marker_query(ocu_marker *m) { return marker_ok(m) ? OCU_OK : OCU_ERR_INVALID_HANDLE; }

static ocu_status rb_marker_elapsed_ms(ocu_marker *a, ocu_marker *b, float *ms)
{
    if (!marker_ok(a) || !marker_ok(b)) return OCU_ERR_INVALID_HANDLE;
    if (ms == NULL) return OCU_ERR_INVALID_VALUE;
    if (!a->recorded || !b->recorded) return OCU_ERR_INVALID_HANDLE;
    *ms = (float)(b->time_ms - a->time_ms);
    return OCU_OK;
}

/* ---- kernels: none ------------------------------------------------------------ */

static ocu_status rb_module_load(ocu_device *dev, const void *image, size_t bytes, ocu_module **module)
{
    (void)image;
    (void)bytes;
    if (module != NULL) *module = NULL;
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    return OCU_ERR_NOT_SUPPORTED;
}

static ocu_status rb_module_unload(ocu_module *module)
{
    (void)module;
    return OCU_ERR_NOT_SUPPORTED;
}

static ocu_status rb_module_get_kernel(ocu_module *module, const char *name, ocu_kernel **kernel)
{
    (void)module;
    (void)name;
    if (kernel != NULL) *kernel = NULL;
    return OCU_ERR_NOT_SUPPORTED;
}

static ocu_status rb_kernel_launch(ocu_queue *queue, ocu_kernel *kernel, const ocu_launch_params *params)
{
    (void)queue;
    (void)kernel;
    (void)params;
    pthread_mutex_lock(&g_lock);
    G.stats.kernel_launches_refused++;
    pthread_mutex_unlock(&g_lock);
    return OCU_ERR_NOT_SUPPORTED;
}

/* ---- operator table ------------------------------------------------------------ */

/* Input dtypes compiled for the NPU. Default f16 only: the SDK computes in
   FP16/BF16 and casts FP32 models to FP16, so f32 inputs could not keep the
   binary32 accumulation the spec requires for them; bf16 has no entry in
   the C API's dtype list. OCU_RBLN_DTYPES=f16,f32,bf16 enables the others
   for measurement on hardware (README section 4). */
static uint32_t dtype_mask(void)
{
    const char *s = getenv("OCU_RBLN_DTYPES");
    if (s == NULL || *s == '\0') return 1u << OCU_DT_F16;
    uint32_t mask = 0;
    while (*s != '\0') {
        const char *e = strchr(s, ',');
        size_t n = e ? (size_t)(e - s) : strlen(s);
        if (n == 3 && strncmp(s, "f32", 3) == 0) mask |= 1u << OCU_DT_F32;
        if (n == 3 && strncmp(s, "f16", 3) == 0) mask |= 1u << OCU_DT_F16;
        if (n == 4 && strncmp(s, "bf16", 4) == 0) mask |= 1u << OCU_DT_BF16;
        if (e == NULL) break;
        s = e + 1;
    }
    return mask;
}

static int dtype_allowed(ocu_dtype dt) { return (dt == OCU_DT_F32 || dt == OCU_DT_F16 || dt == OCU_DT_BF16) && (dtype_mask() & (1u << dt)); }

static ocu_tol_class tol_of(ocu_op op)
{
    switch (op) {
    case OCU_OP_GEMM:                          return OCU_TOL_DOT;
    case OCU_OP_RMS_NORM: case OCU_OP_SOFTMAX: return OCU_TOL_ROW;
    default:                                   return OCU_TOL_EXACT;
    }
}

static int is_dense(const ocu_tensor_desc *t)
{
    int64_t want = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) {
        if (t->stride[i] != want) return 0;
        want *= t->shape[i];
    }
    return 1;
}

static ocu_status rb_op_support(ocu_device *dev, ocu_op op, ocu_dtype dtype, ocu_op_support *out)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (out == NULL) return OCU_ERR_INVALID_VALUE;
    memset(out, 0, sizeof(*out));
    switch (op) {
    case OCU_OP_GEMM: case OCU_OP_ADD: case OCU_OP_MUL: case OCU_OP_RMS_NORM: case OCU_OP_SOFTMAX:
        break;
    case OCU_OP_ROPE:    return OCU_ERR_NOT_IMPLEMENTED;
    case OCU_OP_QMATMUL: case OCU_OP_ATTENTION: return OCU_ERR_NOT_SUPPORTED;
    default:             return OCU_ERR_INVALID_VALUE;
    }
    if (!dtype_allowed(dtype)) return OCU_ERR_NOT_SUPPORTED;
    out->layouts = OCU_LAYOUT_DENSE;
    out->max_rank = op == OCU_OP_GEMM ? 3u : OCU_OPS_MAX_RANK;
    out->align_bytes = RB_TENSOR_ALIGN;
    out->accum_dtype = OCU_DT_F32; /* declared; measured by the conformance run on hardware */
    out->out_dtypes = 1u << dtype;
    if (op == OCU_OP_GEMM) out->out_dtypes |= 1u << OCU_DT_F32;
    out->needs_plan_ms = 5000;     /* one compiler run per new shape (seconds) */
    out->var_rows = 1;
    return OCU_OK;
}

static ocu_status query_desc(const ocu_op_desc *desc, ocu_op_caps *caps)
{
    memset(caps, 0, sizeof(*caps));
    ocu_status st = ocu_ref_check_desc(desc);
    if (st != OCU_OK) return st;
    if (desc->op != OCU_OP_GEMM && desc->op != OCU_OP_ADD && desc->op != OCU_OP_MUL &&
        desc->op != OCU_OP_RMS_NORM && desc->op != OCU_OP_SOFTMAX) {
        return OCU_ERR_NOT_IMPLEMENTED;
    }
    for (uint32_t i = 0; i < desc->num_tensors; ++i) {
        if (i + 1 < desc->num_tensors && !dtype_allowed(desc->tensors[i].dtype)) return OCU_ERR_NOT_SUPPORTED;
        if (!is_dense(&desc->tensors[i])) return OCU_ERR_NOT_SUPPORTED; /* v1: packed tensors only */
    }
    caps->tol = tol_of(desc->op);
    caps->accum_dtype = OCU_DT_F32;
    caps->scratch_bytes = 0;
    caps->tiles = 1;
    return OCU_OK;
}

static ocu_status rb_op_query(ocu_device *dev, const ocu_op_desc *desc, ocu_op_caps *caps)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (desc == NULL || caps == NULL) return OCU_ERR_INVALID_VALUE;
    return query_desc(desc, caps);
}

/* The dimension of `slot` that varies under VAR_ROWS (spec 4.7), or -1.
   Same rule as var_dim() in tools/rbln/ocu_rbln_ops.py. */
static int var_dim(const ocu_op_desc *d, uint32_t slot)
{
    if (!(d->flags & OCU_OP_FLAG_VAR_ROWS)) return -1;
    const ocu_tensor_desc *t = &d->tensors[slot], *y = &d->tensors[d->num_tensors - 1];
    int r = (int)t->rank;
    if (d->op == OCU_OP_GEMM) {
        if (slot == 1) return -1;
        if (slot == 0) return d->p.gemm.trans_a ? r - 1 : r - 2;
        return r - 2;
    }
    if (slot == d->num_tensors - 1) return 0;
    if (t->rank == y->rank && t->shape[0] == y->shape[0]) return 0;
    return -1;
}

static int64_t rows_of(const ocu_op_desc *d)
{
    const ocu_tensor_desc *y = &d->tensors[d->num_tensors - 1];
    return d->op == OCU_OP_GEMM ? y->shape[y->rank - 2] : y->shape[0];
}

static const char *dt_json(ocu_dtype dt)
{
    return dt == OCU_DT_F32 ? "f32" : dt == OCU_DT_F16 ? "f16" : "bf16";
}

/* The descriptor as the JSON tools/rbln/ocu_rbln_ops.py reads. */
static int desc_json(const ocu_op_desc *d, char *buf, size_t cap)
{
    static const char *names[] = {"", "gemm", "add", "mul", "rms_norm", "softmax"};
    size_t n = 0;
#define PUT(...) do { int put_n_ = snprintf(buf + n, n < cap ? cap - n : 0, __VA_ARGS__); if (put_n_ < 0) return -1; n += (size_t)put_n_; } while (0)
    PUT("{\"op\": \"%s\", \"flags\": %u, \"tensors\": [", names[d->op], d->flags & OCU_OP_FLAG_VAR_ROWS);
    for (uint32_t i = 0; i < d->num_tensors; ++i) {
        PUT("%s{\"dtype\": \"%s\", \"shape\": [", i ? ", " : "", dt_json(d->tensors[i].dtype));
        for (uint32_t k = 0; k < d->tensors[i].rank; ++k) PUT("%s%lld", k ? ", " : "", (long long)d->tensors[i].shape[k]);
        PUT("]}");
    }
    PUT("], \"params\": {");
    if (d->op == OCU_OP_GEMM) {
        PUT("\"trans_a\": %u, \"trans_b\": %u, \"alpha\": %.9g, \"beta\": %.9g", d->p.gemm.trans_a,
            d->p.gemm.trans_b, (double)d->p.gemm.alpha, (double)d->p.gemm.beta);
    } else if (d->op == OCU_OP_RMS_NORM) {
        PUT("\"eps\": %.9g", (double)d->p.rms_norm.eps);
    } else if (d->op == OCU_OP_SOFTMAX) {
        PUT("\"scale\": %.9g", (double)d->p.softmax.scale);
    }
    PUT("}}\n");
#undef PUT
    return n < cap ? (int)n : -1;
}

static uint64_t fnv1a(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; ++s) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}

static const char *cache_dir(void)
{
    const char *c = getenv("OCU_RBLN_CACHE");
    return c != NULL && *c != '\0' ? c : "/tmp/ocu-rbln-cache";
}

/* Reads `key`: [ints] from the small JSON file the compiler writes. */
static int json_ints(const char *text, const char *key, int64_t *out, int max)
{
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(text, pat);
    if (p == NULL || (p = strchr(p + strlen(pat), '[')) == NULL) return -1;
    int n = 0;
    ++p;
    while (*p != '\0' && *p != ']' && n < max) {
        char *end = NULL;
        long long v = strtoll(p, &end, 10);
        if (end == p) {
            ++p;
            continue;
        }
        out[n++] = v;
        p = end;
    }
    return *p == ']' ? n : -1;
}

static char *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = len >= 0 ? malloc((size_t)len + 1) : NULL;
    if (buf != NULL && fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf != NULL) buf[len] = '\0';
    return buf;
}

/* Runs the compiler for one descriptor. Its exit code says why it failed. */
static ocu_status compile_plan(const char *json, const char *desc_path, const char *rbln_path)
{
#if defined(_WIN32)
    (void)json; (void)desc_path; (void)rbln_path;
    return OCU_ERR_NOT_IMPLEMENTED; /* no RBLN SDK on Windows */
#else
    FILE *f = fopen(desc_path, "wb");
    if (f == NULL) return OCU_ERR_UNKNOWN;
    fputs(json, f);
    fclose(f);
    const char *cc = getenv("OCU_RBLN_COMPILE");
    char cmd[4096];
    if (cc != NULL && *cc != '\0') {
        snprintf(cmd, sizeof(cmd), "%s --desc '%s' -o '%s'%s", cc, desc_path, rbln_path, verbose() ? "" : " >/dev/null 2>&1");
    } else {
        snprintf(cmd, sizeof(cmd), "python3 '%s/ocu_rbln_compile.py' --desc '%s' -o '%s'%s", OCU_RBLN_TOOLS_DIR,
                 desc_path, rbln_path, verbose() ? "" : " >/dev/null 2>&1");
    }
    int rc = system(cmd);
    if (rc == -1 || !WIFEXITED(rc)) return OCU_ERR_UNKNOWN;
    switch (WEXITSTATUS(rc)) {
    case 0:  return OCU_OK;
    case 2:  return OCU_ERR_NOT_SUPPORTED;   /* not a descriptor the NPU path compiles */
    case 3:  return OCU_ERR_NOT_IMPLEMENTED; /* rebel-compiler not installed here */
    default: return OCU_ERR_UNKNOWN;
    }
#endif
}

static void free_plan(ocu_op_plan *p)
{
    const rbln_api *a = rbln_load();
    for (int i = 0; i < p->nbuckets; ++i) {
        if (p->rt[i] != NULL && a != NULL) a->destroy_runtime(p->rt[i]);
    }
    if (p->model != NULL && a != NULL) a->destroy_model(p->model);
    free(p);
}

/* Bytes of slot `s` at `rows` rows (its var dim set to rows). */
static uint64_t slot_bytes(const ocu_op_desc *d, uint32_t s, int64_t rows)
{
    const ocu_tensor_desc *t = &d->tensors[s];
    int v = var_dim(d, s);
    uint64_t n = ocu_dtype_size(t->dtype);
    for (uint32_t k = 0; k < t->rank; ++k) n *= (uint64_t)((int)k == v ? rows : t->shape[k]);
    return n;
}

static ocu_status load_plan(ocu_op_plan *p, const char *rbln_path)
{
    const rbln_api *a = rbln_load();
    char meta_path[1024];
    snprintf(meta_path, sizeof(meta_path), "%s.json", rbln_path);
    char *meta = read_file(meta_path);
    if (meta == NULL) return OCU_ERR_UNKNOWN;
    int64_t slots[OCU_OPS_MAX_TENSORS];
    int ni = json_ints(meta, "inputs", slots, OCU_OPS_MAX_TENSORS);
    int nb = json_ints(meta, "buckets", p->bucket_rows, RB_MAX_BUCKETS);
    free(meta);
    if (ni < 0 || nb <= 0) return OCU_ERR_UNKNOWN;
    p->ninputs = ni;
    for (int i = 0; i < ni; ++i) p->inputs[i] = (int)slots[i];
    p->model = a->create_model(rbln_path);
    if (p->model == NULL) return OCU_ERR_UNKNOWN;
    for (int b = 0; b < nb; ++b) {
        p->rt[b] = a->create_runtime(p->model, "", p->dev->index, b);
        p->nbuckets = b + 1;
        if (p->rt[b] == NULL) return OCU_ERR_UNKNOWN;
        /* The runtime's buffers must be the packed tensors this file writes. */
        if (a->get_num_inputs(p->rt[b]) != (uint32_t)ni || a->get_num_outputs(p->rt[b]) != 1u) return OCU_ERR_UNKNOWN;
        for (int i = 0; i < ni; ++i) {
            if (a->get_layout_nbytes(a->get_input_layout(p->rt[b], (uint64_t)i)) !=
                slot_bytes(&p->desc, (uint32_t)p->inputs[i], p->bucket_rows[b])) {
                return OCU_ERR_UNKNOWN;
            }
        }
        if (a->get_layout_nbytes(a->get_output_layout(p->rt[b], 0)) !=
            slot_bytes(&p->desc, p->desc.num_tensors - 1, p->bucket_rows[b])) {
            return OCU_ERR_UNKNOWN;
        }
    }
    return OCU_OK;
}

static ocu_status rb_op_plan(ocu_device *dev, const ocu_op_desc *desc, ocu_op_plan **plan)
{
    if (plan != NULL) *plan = NULL;
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (desc == NULL || plan == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_op_caps caps;
    ocu_status st = query_desc(desc, &caps);
    ocu_op_plan *p = st == OCU_OK ? calloc(1, sizeof(*p)) : NULL;
    if (st == OCU_OK && p == NULL) st = OCU_ERR_OUT_OF_MEMORY;
    if (st == OCU_OK) {
        p->magic = RB_MAGIC_PLAN;
        p->dev = dev;
        p->desc = *desc;
        p->desc.struct_size = sizeof(ocu_op_desc);
        p->caps = caps;
        if (desc->op == OCU_OP_GEMM && desc->p.gemm.alpha == 0.0f && desc->p.gemm.beta == 0.0f) {
            p->zero_only = 1; /* C = 0: no NPU work */
        } else {
            char json[2048], base[1024], dpath[1100], rpath[1100], mpath[1200];
            if (desc_json(&p->desc, json, sizeof(json)) < 0) {
                st = OCU_ERR_INVALID_VALUE;
            } else {
#if !defined(_WIN32)
                mkdir(cache_dir(), 0775);
#endif
                snprintf(base, sizeof(base), "%s/op-%016llx", cache_dir(), (unsigned long long)fnv1a(json));
                snprintf(dpath, sizeof(dpath), "%s.desc.json", base);
                snprintf(rpath, sizeof(rpath), "%s.rbln", base);
                snprintf(mpath, sizeof(mpath), "%s.rbln.json", base);
                FILE *cached = fopen(mpath, "rb");
                if (cached != NULL) {
                    fclose(cached); /* compiled before: reuse */
                } else {
                    st = compile_plan(json, dpath, rpath);
                }
                if (st == OCU_OK) st = load_plan(p, rpath);
                if (st != OCU_OK && verbose()) {
                    const rbln_api *a = rbln_load();
                    fprintf(stderr, "ocu rbln: plan %s failed (%s)%s%s\n", rpath, ocu_status_name(st),
                            a ? ": " : "", a ? a->get_last_error_msg() : "");
                }
            }
        }
    }
    if (st != OCU_OK) {
        if (p != NULL) free_plan(p);
        pthread_mutex_lock(&g_lock);
        G.stats.plans_refused++;
        pthread_mutex_unlock(&g_lock);
        return st;
    }
    pthread_mutex_lock(&g_lock);
    p->next = G.plans;
    G.plans = p;
    G.stats.plans_created++;
    pthread_mutex_unlock(&g_lock);
    *plan = p;
    return OCU_OK;
}

static int plan_live(const ocu_op_plan *p)
{
    for (const ocu_op_plan *q = G.plans; q != NULL; q = q->next) {
        if (q == p) return 1;
    }
    return 0;
}

static ocu_status rb_op_destroy(ocu_op_plan *plan)
{
    if (plan == NULL) return OCU_ERR_INVALID_HANDLE;
    pthread_mutex_lock(&g_lock);
    ocu_op_plan **link = &G.plans;
    while (*link != NULL && *link != plan) link = &(*link)->next;
    if (*link == NULL) {
        pthread_mutex_unlock(&g_lock);
        return OCU_ERR_INVALID_HANDLE;
    }
    *link = plan->next;
    pthread_mutex_unlock(&g_lock);
    plan->magic = 0;
    free_plan(plan);
    return OCU_OK;
}

/* Copies the box `box` (per-dim extents) between two packed tensors of
   shapes sshape and dshape (both at least `box` in every dimension). */
static void copy_box(unsigned char *dst, const int64_t *dshape, const unsigned char *src, const int64_t *sshape,
                     const int64_t *box, uint32_t rank, size_t elem)
{
    int64_t idx[OCU_OPS_MAX_RANK] = {0};
    size_t row = (size_t)box[rank - 1] * elem;
    for (;;) {
        int64_t so = 0, d0 = 0;
        for (uint32_t k = 0; k + 1 < rank; ++k) {
            so = so * sshape[k] + idx[k];
            d0 = d0 * dshape[k] + idx[k];
        }
        memcpy(dst + (size_t)(d0 * dshape[rank - 1]) * elem, src + (size_t)(so * sshape[rank - 1]) * elem, row);
        int k = (int)rank - 2;
        while (k >= 0 && ++idx[k] == box[k]) idx[k--] = 0;
        if (k < 0) break;
    }
}

static ocu_status rb_op_execute(ocu_op_plan *plan, ocu_queue *queue, const ocu_tensor *tensors, uint32_t num_tensors)
{
    if (!queue_ok(queue)) return OCU_ERR_INVALID_HANDLE;
    ocu_op_desc actual;
    ocu_status st = OCU_OK;
    pthread_mutex_lock(&g_lock);
    if (plan == NULL || !plan_live(plan)) {
        st = OCU_ERR_INVALID_HANDLE;
        goto out;
    }
    st = ocu_ref_check_tensors(&plan->desc, tensors, num_tensors, &actual);
    if (st != OCU_OK) goto out;
    for (uint32_t i = 0; i < num_tensors; ++i) {
        uintptr_t p = (uintptr_t)tensors[i].data;
        if (p % RB_TENSOR_ALIGN != 0 || find_range(p, ocu_ref_span_bytes(&tensors[i].desc)) == NULL) {
            st = OCU_ERR_INVALID_VALUE;
            goto out;
        }
    }
    const ocu_tensor *y = &tensors[num_tensors - 1];
    if (plan->zero_only) {
        memset(y->data, 0, (size_t)ocu_ref_span_bytes(&y->desc));
    } else {
        const rbln_api *a = rbln_load();
        int64_t rows = rows_of(&actual);
        int b = 0;
        while (b + 1 < plan->nbuckets && plan->bucket_rows[b] < rows) ++b;
        RBLNRuntime *rt = plan->rt[b];
        int64_t brows = plan->bucket_rows[b];
        for (int i = 0; i < plan->ninputs; ++i) {
            uint32_t s = (uint32_t)plan->inputs[i];
            const ocu_tensor_desc *t = &actual.tensors[s];
            int64_t bshape[OCU_OPS_MAX_RANK];
            for (uint32_t k = 0; k < t->rank; ++k) bshape[k] = (int)k == var_dim(&actual, s) ? brows : t->shape[k];
            unsigned char *buf = a->get_input(rt, (uint64_t)i);
            if (buf == NULL) { st = OCU_ERR_UNKNOWN; goto out; }
            memset(buf, 0, (size_t)slot_bytes(&plan->desc, s, brows)); /* padding rows */
            copy_box(buf, bshape, tensors[s].data, t->shape, t->shape, t->rank, ocu_dtype_size(t->dtype));
            G.stats.bytes_to_device += slot_bytes(&actual, s, rows);
        }
        if (a->run(rt) != RBLN_SUCCESS) {
            if (verbose()) fprintf(stderr, "ocu rbln: rbln_run failed: %s\n", a->get_last_error_msg());
            st = OCU_ERR_LAUNCH_FAILED;
            goto out;
        }
        const unsigned char *res = a->get_output(rt, 0);
        if (res == NULL) { st = OCU_ERR_UNKNOWN; goto out; }
        uint32_t ys = num_tensors - 1;
        int64_t bshape[OCU_OPS_MAX_RANK];
        for (uint32_t k = 0; k < y->desc.rank; ++k) bshape[k] = (int)k == var_dim(&actual, ys) ? brows : y->desc.shape[k];
        copy_box(y->data, y->desc.shape, res, bshape, y->desc.shape, y->desc.rank, ocu_dtype_size(y->desc.dtype));
        G.stats.bytes_to_host += slot_bytes(&actual, ys, rows);
    }
    G.stats.op_calls[actual.op]++;
out:
    pthread_mutex_unlock(&g_lock);
    return st;
}

static ocu_status rb_op_stats(ocu_device *dev, ocu_op_stats *out)
{
    if (!dev_ok(dev)) return OCU_ERR_INVALID_DEVICE;
    if (out == NULL) return OCU_ERR_INVALID_VALUE;
    pthread_mutex_lock(&g_lock);
    *out = G.stats;
    pthread_mutex_unlock(&g_lock);
    return OCU_OK;
}

static const ocu_op_table rb_ops = {
    .version = OCU_OPS_VERSION,
    .struct_size = sizeof(ocu_op_table),
    .support = rb_op_support,
    .query = rb_op_query,
    .plan = rb_op_plan,
    .execute = rb_op_execute,
    .destroy = rb_op_destroy,
    .stats = rb_op_stats,
};

static const void *rb_get_provider(const char *library)
{
    if (library != NULL && strcmp(library, OCU_OPS_PROVIDER) == 0) return &rb_ops;
    return NULL;
}

static const ocu_backend rb_backend = {
    .abi = OCU_BACKEND_ABI,
    .name = "rebellions",
    .dev_count = rb_dev_count,
    .dev_info = rb_dev_info,
    .dev_open = rb_dev_open,
    .dev_close = rb_dev_close,
    .mem_alloc = rb_mem_alloc,
    .mem_free = rb_mem_free,
    .mem_copy = rb_mem_copy,
    .mem_set = rb_mem_set,
    .mem_info = rb_mem_info,
    .host_alloc_pinned = rb_host_alloc_pinned,
    .host_free_pinned = rb_host_free_pinned,
    .queue_create = rb_queue_create,
    .queue_destroy = rb_queue_destroy,
    .queue_sync = rb_queue_sync,
    .queue_query = rb_queue_query,
    .module_load = rb_module_load,
    .module_unload = rb_module_unload,
    .module_get_kernel = rb_module_get_kernel,
    .kernel_launch = rb_kernel_launch,
    .marker_create = rb_marker_create,
    .marker_destroy = rb_marker_destroy,
    .marker_record = rb_marker_record,
    .marker_wait = rb_marker_wait,
    .marker_query = rb_marker_query,
    .marker_elapsed_ms = rb_marker_elapsed_ms,
    .get_provider = rb_get_provider,
    .module_get_global = NULL,
    .kernel_arg_sizes = NULL,
    .mem_alloc_shared = NULL,
    .host_register = NULL,
    .host_unregister = NULL,
};

const ocu_backend *ocu_backend_rebellions(void) { return &rb_backend; }
