/*
 * ocl_backend.c -- the device backend interface on OpenCL devices (see
 * README.md). Memory is coarse-grained shared virtual memory (SVM), so a
 * device pointer is a plain address that kernels may offset and store;
 * device code comes as SPIR-V or C++ for OpenCL source made by
 * compiler/opencl/cu2ocl.py.
 */
#define _GNU_SOURCE
#include "ocu_backend.h"
#include "ocu_backend_opencl.h"
#include "ocu_ops.h"
#include "ocu_copy_provider.h"
#include "ocl_api.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#if defined(_WIN32)
#include <direct.h>
#include <process.h>
#define mkdir(p, m) _mkdir(p)
#else
#include <unistd.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#endif

/* ---- objects ---------------------------------------------------------------- */

/* OCU_OPENCL_HOSTPROF=1: host time spent in each backend entry, printed at exit. */
#include <time.h>
enum { HP_LAUNCH, HP_ARGS, HP_SVM, HP_ENQ, HP_FIN, HP_COPY, HP_SET, HP_SYNC, HP_MARK, HP_ALLOC, HP_FREE, HP_N };
static const char *hp_names[HP_N] = {"launch(total)", " .args", " .svm_ptrs", " .enqueue", " .finish", "mem_copy", "mem_set", "queue_sync", "marker", "alloc", "free"};
static double hp_t[HP_N]; static unsigned long hp_c[HP_N]; static double hp_first, hp_last;
static int hp_on_v = -1;
static inline double hp_now(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e6+ts.tv_nsec*1e-3; }
static void hp_report(void){ fprintf(stderr,"ocu opencl hostprof: span %.1f ms\n",(hp_last-hp_first)/1e3);
  for(int i=0;i<HP_N;i++) if(hp_c[i]) fprintf(stderr,"  %-14s %8lu x %8.2f us = %9.1f ms\n",hp_names[i],hp_c[i],hp_t[i]/hp_c[i],hp_t[i]/1e3); }
static inline int hp_on(void){ if(hp_on_v<0){ const char*e=getenv("OCU_OPENCL_HOSTPROF"); hp_on_v=e&&*e=='1'; if(hp_on_v) atexit(hp_report);} return hp_on_v; }
#define HP_B(id) double hp_s_##id = hp_on() ? hp_now() : 0
#define HP_E(id) do{ if(hp_on_v>0){ double e_=hp_now(); hp_t[id]+=e_-hp_s_##id; hp_c[id]++; if(!hp_first) hp_first=hp_s_##id; hp_last=e_; } }while(0)

typedef struct ocl_alloc {
    char  *ptr;   /* SVM address: the same for host-side calls and kernels */
    size_t size;
    char  *base;  /* what clSVMAlloc returned (ptr is aligned up from it) */
    bool   usm;   /* a USM allocation (cl_intel_unified_shared_memory) */
    bool   pinned_host; /* a USM host allocation from host_alloc_pinned */
    bool   device;      /* device memory from mem_alloc (may go to the free-block cache) */
    size_t cap;         /* bytes usable from ptr (>= size: a reused cached block) */
} ocl_alloc;

/* Freed device memory kept for reuse (OCU_OPENCL_ALLOC_CACHE=0: none).
   mem_free has waited for every queue of the device, so nothing in flight
   uses a cached block; programs that allocate and free in a loop then pay
   for the driver's allocation once. */
#define CACHE_MAX_BLOCKS 256
typedef struct ocl_cached {
    char  *ptr, *base;
    size_t cap;
    bool   usm;
} ocl_cached;

typedef struct ocl_dev_entry {
    cl_platform_id platform;
    cl_device_id   device;
    ocu_dev_info   info;
    bool           il;          /* takes SPIR-V (clCreateProgramWithIL) */
    bool           cxx;         /* compiles C++ for OpenCL source */
    bool           fine_buffer; /* fine-grained SVM buffers (mem_alloc_shared) */
    /* else USM shared allocations (mem_alloc_shared): host and device at one
       address, migrated by the driver */
    ocl_shared_mem_alloc_intel  usm_alloc;
    ocl_mem_blocking_free_intel usm_free;
    /* USM host allocations for host_alloc_pinned: page-locked host memory
       kernels reach directly (CUDA's mapped pinned memory); NULL = malloc */
    ocl_host_mem_alloc_intel    usm_host_alloc;
    ocl_mem_blocking_free_intel usm_host_free;
    /* device memory as USM device allocations instead of SVM buffers (the
       default where the driver has them; OCU_OPENCL_DEVICE_USM=0); NULL = SVM */
    ocl_device_mem_alloc_intel  usm_dev_alloc;
    ocl_mem_blocking_free_intel usm_dev_free;
    pthread_once_t warp_once;
} ocl_dev_entry;

struct ocu_device {
    ocl_dev_entry    *entry;
    cl_context        ctx;
    struct ocu_queue *sync_q;   /* for queue == NULL */
    pthread_mutex_t   lock;     /* guards allocs and queues */
    ocl_alloc        *allocs;
    size_t            count, cap;
    uint64_t          allocated;
    uint64_t          gen;      /* bumped when the allocation table changes */
    struct ocu_queue *queues;   /* every queue of the device (mem_free waits for them) */
    ocl_cached        cache[CACHE_MAX_BLOCKS]; /* freed device blocks, oldest first (under lock) */
    size_t            ncache;
    uint64_t          cache_bytes, cache_limit; /* cache_limit 0: no cache */
    int               faulted;  /* a device-side failure was seen: no more work goes to the GPU (atomic) */
};

struct ocu_queue {
    ocu_device       *dev;
    cl_command_queue  q;
    pthread_mutex_t   lock;
    cl_event          last;    /* newest enqueued command (retained) or NULL */
    ocu_status        sticky;  /* a failure seen by launch, reported by sync/query */
    struct ocu_queue *next;
};

struct ocu_kernel {
    struct ocu_module *module;
    cl_kernel          k;
    char              *name;
    uint32_t           nparams;
    size_t            *param_sizes;
    size_t             max_threads;  /* CL_KERNEL_WORK_GROUP_SIZE */
    uint64_t           static_local; /* CL_KERNEL_LOCAL_MEM_SIZE */
    bool               takes_glob;   /* the variables block is a parameter */
    size_t             byval;        /* >0: packed arguments passed by value, this many bytes */
    uint64_t           svm_gen;      /* allocation table generation last given to the kernel */
    int                indirect;     /* 1: Intel indirect-access flags set (no SVM list), -1: not available */
    bool               direct;       /* compiled SPIR-V: one OpenCL argument per CUDA parameter */
    bool               dyn;          /* direct: one more argument, the launch's dynamic shared memory */
    char              *ptr_param;    /* direct: per parameter, 1 = global pointer (set as SVM pointer),
                                        2 = a value passed in a buffer ("b<size>": larger than the
                                        driver's kernel argument limit) */
    pthread_mutex_t    lock;         /* argument setting + enqueue is one step */
    struct ocu_kernel *next;
    /* Register file chosen by measurement (module grf_split, a kernel that
       spills with the default register file): `alt` is the other build; the
       first launches alternate between the two and the faster per work-item
       is kept. k->k is always the build in use (swapped with alt). */
    cl_kernel          alt;
    int                tune;         /* 0 nothing to choose, 1 measuring, 2 decided */
    int                cur;          /* build in k->k: 0 default register file, 1 large */
    unsigned           tune_i;
    int                tn[2];
    cl_event           tev[2][6];
    double             titems[2][6];
};

typedef struct ocl_global {
    char  *name;
    size_t offset, size;
} ocl_global;

struct ocu_module {
    ocu_device        *dev;
    cl_program         program;
    char              *meta;
    char              *glob;      /* SVM block of the module's variables, or NULL */
    size_t             glob_size;
    ocl_global        *globals;
    size_t             nglobals;
    pthread_mutex_t    lock;
    struct ocu_kernel *kernels;
    bool               direct;    /* "OCUSPV1": compiled SPIR-V (compiler/spirv), CUDA parameters as they are */
    /* Register file per kernel (Intel GPUs, no OCU_OPENCL_BUILD_OPTIONS): the
       program is built with the driver's default register file; a kernel that
       spills there comes from a second build with the large one (built on
       first need from the kept input). */
    bool               grf_split;
    int                big_state;  /* 0 not built, 1 built, -1 failed */
    cl_program         big;
    char              *in;         /* the program input (SPIR-V or source), kept for the second build */
    size_t             in_len;
    bool               in_il;
    const char        *in_opts;    /* the base build options */
};

struct ocu_marker {
    ocu_device     *dev;
    pthread_mutex_t lock;
    cl_event        ev;  /* retained; NULL when never recorded */
};

static bool verbose(void)
{
    const char *v = getenv("OCU_OPENCL_VERBOSE");
    return v != NULL && v[0] != '\0' && v[0] != '0';
}

/* ---- device list ---------------------------------------------------------------- */

#define OCL_MAX_DEVICES 16
static ocl_dev_entry g_devs[OCL_MAX_DEVICES];
static uint32_t g_ndevs;
static pthread_once_t g_devs_once = PTHREAD_ONCE_INIT;

static bool has_word(const char *list, const char *word)
{
    size_t n = strlen(word);
    for (const char *p = list; (p = strstr(p, word)) != NULL; p += n) {
        if ((p == list || p[-1] == ' ') && (p[n] == ' ' || p[n] == '\0')) return true;
    }
    return false;
}

/* "OpenCL <major>.<minor> ..." */
static int cl_version(const char *s)
{
    int major = 0, minor = 0;
    if (sscanf(s, "OpenCL %d.%d", &major, &minor) != 2) return 0;
    return major * 100 + minor * 10;
}

static int fault_guard_refuses(void);

static void enumerate_once(void)
{
    /* The fault guard comes before anything that talks to the driver: listing
     * devices initialises it, and dev_info runs a probe kernel (warp size). */
    if (fault_guard_refuses()) return;  /* no devices */
    const ocl_api *a = ocl_load();
    if (a == NULL) return;
    cl_platform_id plats[16];
    cl_uint np = 0;
    if (a->GetPlatformIDs(16, plats, &np) != CL_SUCCESS) return;
    if (np > 16) np = 16;
    for (cl_uint p = 0; p < np && g_ndevs < OCL_MAX_DEVICES; ++p) {
        cl_device_id devs[OCL_MAX_DEVICES];
        cl_uint nd = 0;
        if (a->GetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, OCL_MAX_DEVICES, devs, &nd) != CL_SUCCESS) {
            continue;
        }
        if (nd > OCL_MAX_DEVICES) nd = OCL_MAX_DEVICES;
        for (cl_uint i = 0; i < nd && g_ndevs < OCL_MAX_DEVICES; ++i) {
            cl_device_id d = devs[i];
            char name[256] = "", ver[256] = "", il[256] = "";
            static char ext[16384];
            a->GetDeviceInfo(d, CL_DEVICE_NAME, sizeof(name) - 1, name, NULL);
            a->GetDeviceInfo(d, CL_DEVICE_VERSION, sizeof(ver) - 1, ver, NULL);
            ext[0] = '\0';
            a->GetDeviceInfo(d, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, NULL);
            ext[sizeof(ext) - 1] = '\0';
            cl_device_svm_capabilities svm = 0;
            int v = cl_version(ver);
            if (v >= 200) a->GetDeviceInfo(d, CL_DEVICE_SVM_CAPABILITIES, sizeof(svm), &svm, NULL);
            if (v >= 210) a->GetDeviceInfo(d, CL_DEVICE_IL_VERSION, sizeof(il) - 1, il, NULL);
            bool can_il = (strstr(il, "SPIR-V") != NULL || has_word(ext, "cl_khr_il_program")) &&
                          a->CreateProgramWithIL != NULL;
            bool can_cxx = has_word(ext, "cl_ext_cxx_for_opencl");
            const char *why = NULL;
            if (v < 200) why = "OpenCL 2.0 or later is needed (shared virtual memory)";
            else if (!(svm & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)) why = "no shared virtual memory";
            else if (!can_il && !can_cxx) why = "takes neither SPIR-V nor C++ for OpenCL";
            if (why != NULL) {
                if (verbose()) fprintf(stderr, "ocu opencl: skipping %s (%s): %s\n", name, ver, why);
                continue;
            }
            ocl_dev_entry *e = &g_devs[g_ndevs++];
            memset(e, 0, sizeof(*e));
            e->platform = plats[p];
            e->device = d;
            e->il = can_il;
            e->cxx = can_cxx;
            e->fine_buffer = (svm & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) != 0;
            if (!e->fine_buffer && has_word(ext, "cl_intel_unified_shared_memory") &&
                a->GetExtensionFunctionAddressForPlatform != NULL) {
                cl_ulong caps = 0;
                if (a->GetDeviceInfo(d, CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL, sizeof(caps), &caps, NULL) == CL_SUCCESS &&
                    (caps & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL)) {
                    *(void **)&e->usm_alloc = a->GetExtensionFunctionAddressForPlatform(plats[p], "clSharedMemAllocINTEL");
                    *(void **)&e->usm_free = a->GetExtensionFunctionAddressForPlatform(plats[p], "clMemBlockingFreeINTEL");
                    if (e->usm_alloc == NULL || e->usm_free == NULL) e->usm_alloc = NULL, e->usm_free = NULL;
                }
            }
            if (has_word(ext, "cl_intel_unified_shared_memory") && a->GetExtensionFunctionAddressForPlatform != NULL &&
                !(getenv("OCU_OPENCL_PINNED_USM") != NULL && getenv("OCU_OPENCL_PINNED_USM")[0] == '0')) {
                cl_ulong caps = 0;
                if (a->GetDeviceInfo(d, CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL, sizeof(caps), &caps, NULL) == CL_SUCCESS &&
                    (caps & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL)) {
                    *(void **)&e->usm_host_alloc = a->GetExtensionFunctionAddressForPlatform(plats[p], "clHostMemAllocINTEL");
                    *(void **)&e->usm_host_free = a->GetExtensionFunctionAddressForPlatform(plats[p], "clMemBlockingFreeINTEL");
                    if (e->usm_host_alloc == NULL || e->usm_host_free == NULL) e->usm_host_alloc = NULL, e->usm_host_free = NULL;
                }
            }
            /* Device memory as USM device allocations where the driver has them
               (OCU_OPENCL_DEVICE_USM=0: SVM buffers as before). On an Arc Pro B70
               they reach twice the bandwidth of coarse-grained SVM buffers
               (BabelStream triad 535 -> 1101 GB/s, as chipStar on Level Zero). */
            if (has_word(ext, "cl_intel_unified_shared_memory") && a->GetExtensionFunctionAddressForPlatform != NULL &&
                !(getenv("OCU_OPENCL_DEVICE_USM") != NULL && getenv("OCU_OPENCL_DEVICE_USM")[0] == '0')) {
                void *(*gx)(cl_platform_id, const char *) = a->GetExtensionFunctionAddressForPlatform;
                void *set_arg = gx(plats[p], "clSetKernelArgMemPointerINTEL");
                void *cpy = gx(plats[p], "clEnqueueMemcpyINTEL"), *fill = gx(plats[p], "clEnqueueMemFillINTEL");
                *(void **)&e->usm_dev_alloc = gx(plats[p], "clDeviceMemAllocINTEL");
                *(void **)&e->usm_dev_free = gx(plats[p], "clMemBlockingFreeINTEL");
                if (e->usm_dev_alloc == NULL || e->usm_dev_free == NULL || set_arg == NULL || cpy == NULL || fill == NULL) {
                    e->usm_dev_alloc = NULL;
                    e->usm_dev_free = NULL;
                } else {
                    ocl_api_use_usm(set_arg, cpy, fill);
                    if (verbose()) fprintf(stderr, "ocu opencl: device memory as USM device allocations (OCU_OPENCL_DEVICE_USM=0: SVM)\n");
                }
            }
            pthread_once_t once = PTHREAD_ONCE_INIT;
            e->warp_once = once;
            ocu_dev_info *info = &e->info;
            snprintf(info->name, sizeof(info->name), "%s", name); /* truncates, always terminated */
            cl_ulong gm = 0, lm = 0;
            a->GetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gm), &gm, NULL);
            a->GetDeviceInfo(d, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lm), &lm, NULL);
            size_t wg = 0, wi[3] = {0, 0, 0};
            a->GetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg), &wg, NULL);
            a->GetDeviceInfo(d, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(wi), wi, NULL);
            info->total_memory_bytes = gm;
            info->max_threads_per_block = (uint32_t)(wg < 1024 ? wg : 1024);
            for (int k = 0; k < 3; ++k) {
                size_t w = wi[k] < wg ? wi[k] : wg;
                info->max_block_dim[k] = (uint32_t)(w < 1024 ? w : (k < 2 ? 1024 : 64));
            }
            info->max_grid_dim[0] = 0x7fffffffu;
            info->max_grid_dim[1] = 65535u;
            info->max_grid_dim[2] = 65535u;
            info->max_shared_memory_per_block = lm;
            /* The host may not touch coarse-grained SVM directly. */
            info->supports_unified_memory = 0;
            info->warp_size = 0; /* measured on first dev_info (probe_warp) */
            /* Multiprocessors: on Intel GPUs a sub-slice (Xe core) is the unit a
               work-group runs on, as an SM is for a CUDA block
               (cl_intel_device_attribute_query: slices x sub-slices per slice).
               Elsewhere CL_DEVICE_MAX_COMPUTE_UNITS, the OpenCL compute unit. */
            cl_uint cu = 0, slices = 0, subs = 0;
            a->GetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
            if (has_word(ext, "cl_intel_device_attribute_query") &&
                a->GetDeviceInfo(d, CL_DEVICE_NUM_SLICES_INTEL, sizeof(slices), &slices, NULL) == CL_SUCCESS &&
                a->GetDeviceInfo(d, CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL, sizeof(subs), &subs, NULL) == CL_SUCCESS &&
                slices > 0 && subs > 0) {
                info->multiprocessor_count = slices * subs;
            } else {
                info->multiprocessor_count = cu;
            }
            info->pinned_is_mapped = e->usm_host_alloc != NULL;
        }
    }
}

static const ocl_api *api(void)
{
    pthread_once(&g_devs_once, enumerate_once);
    return ocl_load();
}

/*
 * The warp size: OpenCL has no fixed one. With sub-groups, a kernel
 * reports the largest sub-group size it runs with; that is the device's
 * SIMD width the way CUDA code means warpSize. Without sub-groups the
 * device has no lanes that work together, and the size is 1.
 */
static const char k_warp_probe[] =
    "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
    "__kernel void ocu_warp(__global uint *o)\n"
    "{\n"
    "#if defined(cl_khr_subgroups) || defined(__opencl_c_subgroups)\n"
    "    if (get_global_id(0) == 0) o[0] = get_max_sub_group_size();\n"
    "#else\n"
    "    if (get_global_id(0) == 0) o[0] = 1;\n"
    "#endif\n"
    "}\n";

static ocl_dev_entry *g_probe_entry;
static pthread_mutex_t g_probe_lock = PTHREAD_MUTEX_INITIALIZER;

static void probe_warp_once(void)
{
    ocl_dev_entry *e = g_probe_entry;
    const ocl_api *a = ocl_load();
    uint32_t warp = 1;
    cl_int err = CL_SUCCESS;
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)e->platform, 0};
    cl_context ctx = a->CreateContext(props, 1, &e->device, NULL, NULL, &err);
    if (ctx == NULL) goto done;
    cl_command_queue q = a->CreateCommandQueueWithProperties(ctx, e->device, NULL, &err);
    const char *src = k_warp_probe;
    cl_program prog = q ? a->CreateProgramWithSource(ctx, 1, &src, NULL, &err) : NULL;
    if (prog != NULL && a->BuildProgram(prog, 1, &e->device, "", NULL, NULL) == CL_SUCCESS) {
        cl_kernel k = a->CreateKernel(prog, "ocu_warp", &err);
        uint32_t *out = a->SVMAlloc(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), 0);
        if (k != NULL && out != NULL && a->SetKernelArgSVMPointer(k, 0, out) == CL_SUCCESS) {
            size_t local = e->info.max_threads_per_block >= 256 ? 256 : e->info.max_threads_per_block;
            size_t global = local;
            uint32_t got = 0;
            if (a->EnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL) == CL_SUCCESS &&
                a->EnqueueSVMMemcpy(q, CL_TRUE, &got, out, sizeof(got), 0, NULL, NULL) == CL_SUCCESS &&
                got >= 1 && got <= 1024) {
                warp = got;
            }
        }
        if (out != NULL) {
            a->Finish(q);
            a->SVMFree(ctx, out);
        }
        if (k != NULL) a->ReleaseKernel(k);
    }
    if (prog != NULL) a->ReleaseProgram(prog);
    if (q != NULL) a->ReleaseCommandQueue(q);
    a->ReleaseContext(ctx);
done:
    e->info.warp_size = warp;
}

static void probe_warp(ocl_dev_entry *e)
{
    pthread_mutex_lock(&g_probe_lock);
    g_probe_entry = e;
    pthread_once(&e->warp_once, probe_warp_once);
    pthread_mutex_unlock(&g_probe_lock);
}

static ocu_status ocl_dev_count(uint32_t *count)
{
    if (count == NULL) return OCU_ERR_INVALID_VALUE;
    api();
    *count = g_ndevs;
    return OCU_OK;
}

static ocu_status ocl_dev_info(uint32_t index, ocu_dev_info *info)
{
    if (info == NULL) return OCU_ERR_INVALID_VALUE;
    api();
    if (index >= g_ndevs) return OCU_ERR_INVALID_DEVICE;
    probe_warp(&g_devs[index]);
    *info = g_devs[index].info;
    return OCU_OK;
}

static ocu_status ocl_queue_create(ocu_device *d, ocu_queue **out);
static ocu_status ocl_queue_destroy(ocu_queue *q);
static ocu_status ocl_kernel_launch(ocu_queue *q, ocu_kernel *k, const ocu_launch_params *p);
static ocu_status ocl_mem_copy(ocu_device *d, ocu_queue *q, void *dst, const void *src, size_t bytes, ocu_copy_dir dir);
static ocu_status ocl_mem_set(ocu_device *d, ocu_queue *q, void *dst, int value, size_t bytes);
static ocu_status ocl_queue_sync(ocu_queue *q);
static ocu_status ocl_marker_record(ocu_marker *m, ocu_queue *q);
static ocu_status ocl_mem_alloc(ocu_device *d, size_t bytes, void **ptr);
static ocu_status ocl_mem_free(ocu_device *d, void *ptr);
static int trace_on(void);
static void trace_add_name(const char *name, cl_event ev);
static ocu_status ocl_queue_sync_impl(ocu_queue *q);

static ocu_status map_err(cl_int e)
{
    switch (e) {
    case CL_SUCCESS: return OCU_OK;
    case CL_OUT_OF_HOST_MEMORY:
    case CL_MEM_OBJECT_ALLOCATION_FAILURE: return OCU_ERR_OUT_OF_MEMORY;
    case CL_OUT_OF_RESOURCES: return OCU_ERR_LAUNCH_FAILED;
    case CL_INVALID_WORK_GROUP_SIZE:
    case CL_INVALID_VALUE: return OCU_ERR_INVALID_VALUE;
    default: return OCU_ERR_UNKNOWN;
    }
}

static int fault_guard_refuses(void);
static int device_faulted(const ocu_device *d);

static ocu_status ocl_dev_open(uint32_t index, ocu_device **out)
{
    if (out == NULL) return OCU_ERR_INVALID_VALUE;
    const ocl_api *a = api();
    if (index >= g_ndevs) return OCU_ERR_INVALID_DEVICE;
    if (fault_guard_refuses()) return OCU_ERR_INVALID_DEVICE;  /* a GPU fault was recorded */
    ocu_device *d = calloc(1, sizeof(*d));
    if (d == NULL) return OCU_ERR_OUT_OF_MEMORY;
    d->entry = &g_devs[index];
    cl_int err = CL_SUCCESS;
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)d->entry->platform, 0};
    d->ctx = a->CreateContext(props, 1, &d->entry->device, NULL, NULL, &err);
    if (d->ctx == NULL) {
        free(d);
        return err == CL_OUT_OF_HOST_MEMORY ? OCU_ERR_OUT_OF_MEMORY : OCU_ERR_INVALID_DEVICE;
    }
    pthread_mutex_init(&d->lock, NULL);
    {   /* free-block cache: up to 1/8 of the device memory, at most 4 GiB */
        const char *e = getenv("OCU_OPENCL_ALLOC_CACHE");
        uint64_t lim = d->entry->info.total_memory_bytes / 8;
        d->cache_limit = e != NULL && e[0] == '0' ? 0 : lim < (4ull << 30) ? lim : (4ull << 30);
    }
    ocu_status st = ocl_queue_create(d, &d->sync_q);
    if (st != OCU_OK) {
        a->ReleaseContext(d->ctx);
        pthread_mutex_destroy(&d->lock);
        free(d);
        return st;
    }
    *out = d;
    return OCU_OK;
}

/* ---- free-block cache (device memory) -------------------------------------------- */

static void release_block(ocu_device *d, char *base, bool usm)
{
    if (usm) (d->entry->usm_free ? d->entry->usm_free : d->entry->usm_dev_free)(d->ctx, base);
    else ocl_load()->SVMFree(d->ctx, base);
}

/* Give every cached block back to the driver. */
static void cache_drain(ocu_device *d)
{
    pthread_mutex_lock(&d->lock);
    for (size_t i = 0; i < d->ncache; ++i) release_block(d, d->cache[i].base, d->cache[i].usm);
    d->ncache = 0;
    d->cache_bytes = 0;
    pthread_mutex_unlock(&d->lock);
}

/* A cached block for `bytes` (at most a quarter plus 4 KiB larger), newest
   first; false if none. */
static bool cache_take(ocu_device *d, size_t bytes, ocl_cached *out)
{
    bool found = false;
    pthread_mutex_lock(&d->lock);
    for (size_t i = d->ncache; i-- > 0;) {
        size_t cap = d->cache[i].cap;
        if (cap >= bytes && cap - bytes <= bytes / 4 + 4096) {
            *out = d->cache[i];
            memmove(&d->cache[i], &d->cache[i + 1], (d->ncache - i - 1) * sizeof(d->cache[0]));
            d->ncache--;
            d->cache_bytes -= cap;
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&d->lock);
    return found;
}

/* Keep a freed block (the oldest ones go back to the driver to stay in the
   limits), or give it back when it is too large to keep. */
static void cache_put(ocu_device *d, char *ptr, char *base, size_t cap, bool usm)
{
    if (d->cache_limit == 0 || cap > d->cache_limit / 4) {
        release_block(d, base, usm);
        return;
    }
    pthread_mutex_lock(&d->lock);
    size_t drop = 0;
    uint64_t bytes = d->cache_bytes;
    while (drop < d->ncache && (d->ncache - drop == CACHE_MAX_BLOCKS || bytes + cap > d->cache_limit)) {
        bytes -= d->cache[drop].cap;
        release_block(d, d->cache[drop].base, d->cache[drop].usm);
        drop++;
    }
    memmove(&d->cache[0], &d->cache[drop], (d->ncache - drop) * sizeof(d->cache[0]));
    d->ncache -= drop;
    d->cache[d->ncache++] = (ocl_cached){ptr, base, cap, usm};
    d->cache_bytes = bytes + cap;
    pthread_mutex_unlock(&d->lock);
}

/* Wait for the work of every queue of the device. */
static void finish_all(ocu_device *d)
{
    const ocl_api *a = ocl_load();
    pthread_mutex_lock(&d->lock);
    for (ocu_queue *q = d->queues; q != NULL; q = q->next) a->Finish(q->q);
    pthread_mutex_unlock(&d->lock);
}

static ocu_status ocl_dev_close(ocu_device *d)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    finish_all(d);
    ocu_status st = ocl_queue_destroy(d->sync_q);
    cache_drain(d);
    for (size_t i = 0; i < d->count; ++i) {
        if (d->allocs[i].pinned_host) d->entry->usm_host_free(d->ctx, d->allocs[i].base);
        else if (d->allocs[i].usm) (d->entry->usm_free ? d->entry->usm_free : d->entry->usm_dev_free)(d->ctx, d->allocs[i].base);
        else a->SVMFree(d->ctx, d->allocs[i].base);
    }
    free(d->allocs);
    a->ReleaseContext(d->ctx);
    pthread_mutex_destroy(&d->lock);
    free(d);
    return st;
}

/* ---- queues -------------------------------------------------------------------- */

static ocu_status ocl_queue_create(ocu_device *d, ocu_queue **out)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (out == NULL) return OCU_ERR_INVALID_VALUE;
    const ocl_api *a = ocl_load();
    ocu_queue *q = calloc(1, sizeof(*q));
    if (q == NULL) return OCU_ERR_OUT_OF_MEMORY;
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_int err = CL_SUCCESS;
    q->q = a->CreateCommandQueueWithProperties(d->ctx, d->entry->device, props, &err);
    if (q->q == NULL) {
        free(q);
        return err == CL_OUT_OF_HOST_MEMORY ? OCU_ERR_OUT_OF_MEMORY : OCU_ERR_UNKNOWN;
    }
    q->dev = d;
    pthread_mutex_init(&q->lock, NULL);
    pthread_mutex_lock(&d->lock);
    q->next = d->queues;
    d->queues = q;
    pthread_mutex_unlock(&d->lock);
    *out = q;
    return OCU_OK;
}

/* Keep `ev` (already retained by the enqueue) as the queue's newest command. */
static void set_last(ocu_queue *q, cl_event ev)
{
    const ocl_api *a = ocl_load();
    pthread_mutex_lock(&q->lock);
    cl_event old = q->last;
    q->last = ev;
    pthread_mutex_unlock(&q->lock);
    if (old != NULL) a->ReleaseEvent(old);
}

static cl_event last_of(ocu_queue *q)
{
    const ocl_api *a = ocl_load();
    pthread_mutex_lock(&q->lock);
    cl_event ev = q->last;
    if (ev != NULL) a->RetainEvent(ev);
    pthread_mutex_unlock(&q->lock);
    return ev;
}

/* ---- GPU fault guard ---------------------------------------------------------------
 *
 * On an Arc Pro B70 one page fault in a translated kernel left the GPU unable
 * to run anything (every later program, OpenGPU or not, failed to fill or
 * copy device memory) until the driver was reset; programs that went on
 * submitting after a failure, and batches that started the next program,
 * made it worse. So:
 *   - in a process, the first device-side failure (a command that ended with
 *     an error status, a failed wait, CL_OUT_OF_RESOURCES) marks the device
 *     faulted, and from then on launches, copies, fills and module loads
 *     return OCU_ERR_LAUNCH_FAILED without reaching the driver: CUDA's sticky
 *     error after a launch failure, enforced;
 *   - the fault is written to a marker file (OCU_OPENCL_FAULT_MARKER, else
 *     $XDG_CACHE_HOME/opencuda/gpu-fault or ~/.cache/opencuda/gpu-fault), and a
 *     later process lists no devices (and so never initialises the driver or
 *     runs the warp-size probe) while that file exists, or while the kernel
 *     lists a GPU fault dump of an Intel device (/sys/class/devcoredump),
 *     saying so on stderr; dev_open checks again, for a fault recorded since.
 *     Remove the file once the GPU is known to be healthy again.
 * OCU_OPENCL_FAULT_GUARD=0 turns both off. */
static int fault_guard_on(void)
{
    const char *e = getenv("OCU_OPENCL_FAULT_GUARD");
    return !(e != NULL && e[0] == '0');
}

static const char *fault_marker_path(void)
{
    static char path[1024];
    const char *e = getenv("OCU_OPENCL_FAULT_MARKER");
    if (e != NULL && *e) return e;
    const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
    if (xdg != NULL && *xdg) snprintf(path, sizeof(path), "%s/opencuda/gpu-fault", xdg);
    else if (home != NULL && *home) snprintf(path, sizeof(path), "%s/.cache/opencuda/gpu-fault", home);
    else return NULL;
    return path;
}

static void write_fault_marker(ocu_device *d, const char *where)
{
    const char *path = fault_marker_path();
    if (path == NULL) return;
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", path);
    for (char *s = dir + 1; *s; ++s) {  /* mkdir -p of the parent folder */
        if (*s != '/') continue;
        *s = '\0';
        mkdir(dir, 0700);
        *s = '/';
    }
    FILE *f = fopen(path, "a");
    if (f == NULL) return;
    time_t now = time(NULL);
    char ts[32];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S UTC", gmtime(&now));
    fprintf(f, "%s pid %ld device \"%s\": %s\n", ts, (long)getpid(), d->entry->info.name, where);
    fclose(f);
}

/* The first device-side failure of the process: note it, stop further work. */
static void device_fault(ocu_device *d, const char *where)
{
    if (d == NULL || !fault_guard_on()) return;
    if (__atomic_exchange_n(&d->faulted, 1, __ATOMIC_SEQ_CST)) return;
    const char *path = fault_marker_path();
    fprintf(stderr,
            "ocu opencl: device-side failure (%s) on \"%s\"; no more work is sent to this GPU in this process.\n"
            "ocu opencl: recorded in %s: later programs will not use the GPU until that file is removed\n"
            "ocu opencl: (check that the GPU works again first; OCU_OPENCL_FAULT_GUARD=0 turns this off).\n",
            where, d->entry->info.name, path ? path : "(no marker: HOME not set)");
    write_fault_marker(d, where);
}

static int device_faulted(const ocu_device *d)
{
    return d != NULL && __atomic_load_n(&d->faulted, __ATOMIC_SEQ_CST);
}

/* Is there a reason not to open a device? Prints it once. */
static int fault_guard_refuses(void)
{
    if (!fault_guard_on()) return 0;
    const char *path = fault_marker_path();
    FILE *f = path ? fopen(path, "r") : NULL;
    if (f != NULL) {
        char line[512] = "";
        while (fgets(line, sizeof(line), f) != NULL) {}  /* the latest entry */
        fclose(f);
        line[strcspn(line, "\n")] = '\0';
        fprintf(stderr,
                "ocu opencl: a GPU fault was recorded (%s: %s); not using the GPU.\n"
                "ocu opencl: once the GPU works again (after a driver reset if needed), remove that file.\n",
                path, line);
        return 1;
    }
#if defined(__linux__)
    /* the kernel's GPU fault dumps (kept a few minutes after a hang or fault) */
    const char *root = getenv("OCU_OPENCL_FAULT_DUMPS");  /* tests point this elsewhere */
    if (root == NULL || !*root) root = "/sys/class/devcoredump";
    DIR *dir = opendir(root);
    int found = 0;
    if (dir != NULL) {
        struct dirent *e;
        while (!found && (e = readdir(dir)) != NULL) {
            if (strncmp(e->d_name, "devcd", 5) != 0) continue;
            char p[1024], v[16] = "";
            snprintf(p, sizeof(p), "%s/%s/failing_device/vendor", root, e->d_name);
            FILE *vf = fopen(p, "r");
            if (vf == NULL) continue;
            if (fgets(v, sizeof(v), vf) == NULL) v[0] = '\0';
            fclose(vf);
            if (strncmp(v, "0x8086", 6) == 0) {
                fprintf(stderr,
                        "ocu opencl: the kernel lists a GPU fault dump of an Intel device (%s/%s); "
                        "not using the GPU (OCU_OPENCL_FAULT_GUARD=0 to override).\n", root, e->d_name);
                found = 1;
            }
        }
        closedir(dir);
    }
    if (found) return 1;
#endif
    return 0;
}

static cl_int event_status(cl_event ev)
{
    cl_int s = CL_COMPLETE;
    if (ocl_load()->GetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(s), &s, NULL) != CL_SUCCESS) {
        return -1;
    }
    return s;
}

static ocu_status ocl_queue_sync_impl(ocu_queue *q)
{
    if (q == NULL) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    cl_int err = a->Finish(q->q);
    cl_event ev = last_of(q);
    ocu_status st = err == CL_SUCCESS ? OCU_OK : OCU_ERR_LAUNCH_FAILED;
    if (ev != NULL) {
        if (event_status(ev) < 0) st = OCU_ERR_LAUNCH_FAILED;
        a->ReleaseEvent(ev);
    }
    if (st != OCU_OK) device_fault(q->dev, err != CL_SUCCESS ? "waiting for a queue failed" : "a queued command ended with an error");
    /* Report a failure once, then clear it (interface rule). */
    pthread_mutex_lock(&q->lock);
    if (st == OCU_OK) st = q->sticky;
    q->sticky = OCU_OK;
    pthread_mutex_unlock(&q->lock);
    return st;
}

static ocu_status ocl_queue_query(ocu_queue *q)
{
    if (q == NULL) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    a->Flush(q->q);
    cl_event ev = last_of(q);
    ocu_status st = OCU_OK;
    if (ev != NULL) {
        cl_int s = event_status(ev);
        if (s < 0) {
            st = OCU_ERR_LAUNCH_FAILED;
            device_fault(q->dev, "a queued command ended with an error");
        }
        else if (s != CL_COMPLETE) st = OCU_ERR_NOT_READY;
        a->ReleaseEvent(ev);
    }
    if (st == OCU_OK) {
        pthread_mutex_lock(&q->lock);
        st = q->sticky;
        q->sticky = OCU_OK;
        pthread_mutex_unlock(&q->lock);
    }
    return st;
}

static ocu_status ocl_queue_destroy(ocu_queue *q)
{
    if (q == NULL) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    ocu_status st = ocl_queue_sync(q);
    ocu_device *d = q->dev;
    pthread_mutex_lock(&d->lock);
    for (ocu_queue **pp = &d->queues; *pp != NULL; pp = &(*pp)->next) {
        if (*pp == q) {
            *pp = q->next;
            break;
        }
    }
    pthread_mutex_unlock(&d->lock);
    if (q->last != NULL) a->ReleaseEvent(q->last);
    a->ReleaseCommandQueue(q->q);
    pthread_mutex_destroy(&q->lock);
    free(q);
    return st;
}

/* ---- allocation table ------------------------------------------------------------ */

static bool table_add_ex(ocu_device *d, char *ptr, size_t size, char *base, bool usm, bool device, size_t cap);
static bool table_add(ocu_device *d, char *ptr, size_t size, char *base, bool usm)
{
    return table_add_ex(d, ptr, size, base, usm, false, size);
}

static bool table_add_ex(ocu_device *d, char *ptr, size_t size, char *base, bool usm, bool device, size_t cap)
{
    pthread_mutex_lock(&d->lock);
    bool ok = true;
    if (d->count == d->cap) {
        size_t cap = d->cap ? d->cap * 2 : 64;
        ocl_alloc *n = realloc(d->allocs, cap * sizeof(*n));
        if (n == NULL) {
            ok = false;
        } else {
            d->allocs = n;
            d->cap = cap;
        }
    }
    if (ok) {
        d->allocs[d->count].ptr = ptr;
        d->allocs[d->count].size = size;
        d->allocs[d->count].base = base;
        d->allocs[d->count].usm = usm;
        d->allocs[d->count].pinned_host = false;
        d->allocs[d->count].device = device;
        d->allocs[d->count].cap = cap;
        d->count++;
        d->gen++;
        d->allocated += size;
    }
    pthread_mutex_unlock(&d->lock);
    return ok;
}

/* Remove the allocation that starts at ptr and is (or is not) pinned host
   memory; its base, or NULL if there is none (*usm: whether it is a USM
   allocation). */
static char *table_remove_kind(ocu_device *d, const char *ptr, bool *usm, bool pinned)
{
    char *found = NULL;
    *usm = false;
    pthread_mutex_lock(&d->lock);
    for (size_t i = 0; i < d->count; ++i) {
        if (d->allocs[i].ptr == ptr && d->allocs[i].pinned_host == pinned) {
            if (!pinned) d->allocated -= d->allocs[i].size;
            found = d->allocs[i].base;
            *usm = d->allocs[i].usm;
            d->allocs[i] = d->allocs[--d->count];
            d->gen++;
            break;
        }
    }
    pthread_mutex_unlock(&d->lock);
    return found;
}

/* Is [p, p + n) inside one allocation? */
static bool table_has(ocu_device *d, const void *p, size_t n)
{
    const char *c = p;
    bool ok = false;
    pthread_mutex_lock(&d->lock);
    for (size_t i = 0; i < d->count; ++i) {
        const ocl_alloc *a = &d->allocs[i];
        if (c >= a->ptr && (size_t)(c - a->ptr) <= a->size && n <= a->size - (size_t)(c - a->ptr)) {
            ok = true;
            break;
        }
    }
    pthread_mutex_unlock(&d->lock);
    return ok;
}

/* ---- memory ------------------------------------------------------------------------ */

/* OCU_OPENCL_ALLOC_PAD=<bytes> (default 0): device allocations get that many
   bytes more than asked, past the end, not counted in their size. A
   diagnostic for GPU page faults: NVIDIA's allocation granularity hides a
   program's small reads past the end of a buffer, an exact-size allocation
   on another GPU may not; if a fault goes away with padding, the program
   reads out of bounds, not the translated code. */
static size_t alloc_pad(void)
{
    static size_t v = (size_t)-1;
    if (v == (size_t)-1) {
        const char *e = getenv("OCU_OPENCL_ALLOC_PAD");
        unsigned long long n = e != NULL ? strtoull(e, NULL, 0) : 0;
        if (n > (1ull << 30)) n = 1ull << 30;
        v = (size_t)((n + 255) & ~255ull);
    }
    return v;
}

static ocu_status alloc_svm(ocu_device *d, size_t bytes, cl_svm_mem_flags flags, void **ptr)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (ptr == NULL) return OCU_ERR_INVALID_VALUE;
    if (bytes == 0) {
        *ptr = NULL;
        return OCU_OK;
    }
    const ocl_api *a = ocl_load();
    /* 256-byte alignment, as CUDA allocations have. Drivers may refuse an
       alignment beyond their largest data type (0 = that one), so the
       block is made larger and the address aligned up inside it. */
    const size_t pad = alloc_pad();
    if (bytes > SIZE_MAX - 256 - pad) return OCU_ERR_OUT_OF_MEMORY;
    bool device = flags == 0;
    /* what the driver allocates; the table records `bytes` as the size */
    const size_t want = bytes + pad;
    if (device) {
        ocl_cached c;
        if (cache_take(d, want, &c)) {
            if (!table_add_ex(d, c.ptr, bytes, c.base, c.usm, true, c.cap)) {
                release_block(d, c.base, c.usm);
                return OCU_ERR_OUT_OF_MEMORY;
            }
            *ptr = c.ptr;
            return OCU_OK;
        }
    }
    for (int attempt = 0;; ++attempt) {
        char *p = NULL, *base = NULL;
        bool usm = device && d->entry->usm_dev_alloc != NULL; /* device memory as USM device allocations */
        if (usm) {
            cl_int err = CL_SUCCESS;
            p = base = d->entry->usm_dev_alloc(d->ctx, d->entry->device, NULL, want, 256, &err);
            if (err != CL_SUCCESS) p = base = NULL;
        } else {
            base = a->SVMAlloc(d->ctx, CL_MEM_READ_WRITE | flags, want + 256, 0);
            if (base != NULL) p = base + ((256 - ((uintptr_t)base & 255)) & 255);
        }
        if (p == NULL) {
            /* the cache may hold what the driver is missing */
            bool had = false;
            pthread_mutex_lock(&d->lock);
            had = d->ncache > 0;
            pthread_mutex_unlock(&d->lock);
            if (attempt == 0 && had) {
                cache_drain(d);
                continue;
            }
            return OCU_ERR_OUT_OF_MEMORY;
        }
        if (!table_add_ex(d, p, bytes, base, usm, device, want)) {
            release_block(d, base, usm);
            return OCU_ERR_OUT_OF_MEMORY;
        }
        *ptr = p;
        return OCU_OK;
    }
}

static ocu_status ocl_mem_alloc_impl(ocu_device *d, size_t bytes, void **ptr)
{
    return alloc_svm(d, bytes, 0, ptr);
}

/* Host and device at the same address: fine-grained SVM buffers, or else
   USM shared allocations (cl_intel_unified_shared_memory: the host reads and
   writes them directly, the driver migrates the pages), 256-byte aligned as
   CUDA allocations are. Kernels reach them like SVM (the backend already
   sets the indirect-access flags of that extension). */
static ocu_status ocl_mem_alloc_shared(ocu_device *d, size_t bytes, void **ptr)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (d->entry->fine_buffer) return alloc_svm(d, bytes, CL_MEM_SVM_FINE_GRAIN_BUFFER, ptr);
    if (d->entry->usm_alloc == NULL) return OCU_ERR_NOT_SUPPORTED;
    if (ptr == NULL) return OCU_ERR_INVALID_VALUE;
    if (bytes == 0) {
        *ptr = NULL;
        return OCU_OK;
    }
    cl_int err = CL_SUCCESS;
    char *p = d->entry->usm_alloc(d->ctx, d->entry->device, NULL, bytes, 256, &err);
    if (p == NULL || err != CL_SUCCESS) return OCU_ERR_OUT_OF_MEMORY;
    if (!table_add(d, p, bytes, p, true)) {
        d->entry->usm_free(d->ctx, p);
        return OCU_ERR_OUT_OF_MEMORY;
    }
    *ptr = p;
    return OCU_OK;
}

static ocu_status ocl_mem_free_impl(ocu_device *d, void *ptr)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (ptr == NULL) return OCU_OK;
    finish_all(d);
    ocl_alloc e;
    bool found = false;
    pthread_mutex_lock(&d->lock);
    for (size_t i = 0; i < d->count; ++i) {
        if (d->allocs[i].ptr == ptr && !d->allocs[i].pinned_host) {
            e = d->allocs[i];
            d->allocated -= e.size;
            d->allocs[i] = d->allocs[--d->count];
            d->gen++;
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&d->lock);
    if (!found) return OCU_ERR_INVALID_VALUE;
    if (e.device) cache_put(d, e.ptr, e.base, e.cap, e.usm);
    else release_block(d, e.base, e.usm);
    return OCU_OK;
}

/* Run `ev`'s command to the end when the caller asked for synchronous work. */
static int ops_enabled(ocu_device *d);
static ocu_status finish_enqueue(ocu_queue *queue, bool sync, cl_int err, cl_event ev)
{
    const ocl_api *a = ocl_load();
    if (err != CL_SUCCESS) return map_err(err);
    ocu_status st = OCU_OK;
    if (sync && ev != NULL) {
        if (a->WaitForEvents(1, &ev) != CL_SUCCESS || event_status(ev) < 0) {
            st = OCU_ERR_LAUNCH_FAILED;
            device_fault(queue->dev, "a command waited for ended with an error");
        }
    }
    set_last(queue, ev);
    return st;
}

static ocu_status ocl_mem_copy_impl(ocu_device *d, ocu_queue *q, void *dst, const void *src, size_t bytes,
                               ocu_copy_dir dir)
{
    if (d == NULL || (q != NULL && q->dev != d)) return OCU_ERR_INVALID_HANDLE;
    if (bytes == 0) return OCU_OK;
    if (dst == NULL || src == NULL) return OCU_ERR_INVALID_VALUE;
    if (dir != OCU_COPY_HOST_TO_DEVICE && dir != OCU_COPY_DEVICE_TO_HOST &&
        dir != OCU_COPY_DEVICE_TO_DEVICE) {
        return OCU_ERR_INVALID_VALUE;
    }
    if ((dir == OCU_COPY_HOST_TO_DEVICE || dir == OCU_COPY_DEVICE_TO_DEVICE) && !table_has(d, dst, bytes)) {
        return OCU_ERR_INVALID_VALUE;
    }
    if ((dir == OCU_COPY_DEVICE_TO_HOST || dir == OCU_COPY_DEVICE_TO_DEVICE) && !table_has(d, src, bytes)) {
        return OCU_ERR_INVALID_VALUE;
    }
    ocu_queue *queue = q != NULL ? q : d->sync_q;
    cl_event ev = NULL;
    cl_int err = ocl_load()->EnqueueSVMMemcpy(queue->q, q == NULL ? CL_TRUE : CL_FALSE, dst, src, bytes,
                                              0, NULL, &ev);
    if (err == CL_SUCCESS && trace_on()) trace_add_name(dir == OCU_COPY_HOST_TO_DEVICE ? (bytes < 4096 ? "[memcpy H2D <4K]" : bytes < 65536 ? "[memcpy H2D <64K]" : bytes < (1 << 20) ? "[memcpy H2D <1M]" : bytes < (16 << 20) ? "[memcpy H2D <16M]" : "[memcpy H2D >=16M]") : dir == OCU_COPY_DEVICE_TO_HOST ? "[memcpy D2H]" : "[memcpy D2D]", ev);
    return finish_enqueue(queue, q == NULL, err, ev);
}

static ocu_status ocl_mem_set_impl(ocu_device *d, ocu_queue *q, void *dst, int value, size_t bytes)
{
    if (d == NULL || (q != NULL && q->dev != d)) return OCU_ERR_INVALID_HANDLE;
    if (bytes == 0) return OCU_OK;
    if (dst == NULL || !table_has(d, dst, bytes)) return OCU_ERR_INVALID_VALUE;
    ocu_queue *queue = q != NULL ? q : d->sync_q;
    unsigned char pattern = (unsigned char)value;
    cl_event ev = NULL;
    cl_int err = ocl_load()->EnqueueSVMMemFill(queue->q, dst, &pattern, 1, bytes, 0, NULL, &ev);
    return finish_enqueue(queue, q == NULL, err, ev);
}

/* OpenCL has no free-memory query: total minus what this device handle holds. */
static ocu_status ocl_mem_info(ocu_device *d, uint64_t *free_bytes, uint64_t *total_bytes)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (free_bytes == NULL || total_bytes == NULL) return OCU_ERR_INVALID_VALUE;
    uint64_t total = d->entry->info.total_memory_bytes;
    pthread_mutex_lock(&d->lock);
    uint64_t used = d->allocated;
    pthread_mutex_unlock(&d->lock);
    *total_bytes = total;
    *free_bytes = used < total ? total - used : 0;
    return OCU_OK;
}

/* With cl_intel_unified_shared_memory host allocations: page-locked host
   memory that kernels read and write directly at the same address (CUDA's
   mapped pinned memory, polled flags, zero-copy buffers). These go in the
   allocation table, so copies and fills accept them as device memory, but
   do not count as device memory in use (pinned_host). Elsewhere copies
   read host memory through the driver; page-aligned memory is what
   drivers copy from fastest. */
static ocu_status ocl_host_alloc_pinned(ocu_device *d, size_t bytes, void **ptr)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (ptr == NULL) return OCU_ERR_INVALID_VALUE;
    if (bytes == 0) {
        *ptr = NULL;
        return OCU_OK;
    }
    if (d->entry->usm_host_alloc != NULL) {
        cl_int err = CL_SUCCESS;
        char *p = d->entry->usm_host_alloc(d->ctx, NULL, bytes, 4096, &err);
        if (p == NULL || err != CL_SUCCESS) return OCU_ERR_OUT_OF_MEMORY;
        if (!table_add(d, p, bytes, p, true)) {
            d->entry->usm_host_free(d->ctx, p);
            return OCU_ERR_OUT_OF_MEMORY;
        }
        pthread_mutex_lock(&d->lock);
        d->allocs[d->count - 1].pinned_host = true;
        d->allocated -= bytes;
        pthread_mutex_unlock(&d->lock);
        *ptr = p;
        return OCU_OK;
    }
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) return OCU_ERR_OUT_OF_MEMORY;
    *ptr = p;
    return OCU_OK;
}

static ocu_status ocl_host_free_pinned(ocu_device *d, void *ptr)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    finish_all(d);
    if (ptr == NULL) return OCU_OK;
    if (d->entry->usm_host_alloc != NULL) {
        bool usm;
        char *base = table_remove_kind(d, ptr, &usm, true);
        if (base == NULL) return OCU_ERR_INVALID_VALUE;
        d->entry->usm_host_free(d->ctx, base);
        return OCU_OK;
    }
    free(ptr);
    return OCU_OK;
}

/* ---- code -------------------------------------------------------------------------- */

/*
 * Image (compiler/opencl/cu2ocl.py): "OCUOCL1\n", lines
 *   param <kernel> <size>...   global <name> <offset> <size>   init <offset> <hex>
 *   source <bytes>             spirv <bytes>             clc <bytes>
 * then "---\n", the C++ for OpenCL source, the SPIR-V module and OpenCL C
 * source, each there when its length line is. The first form the device
 * takes is used: SPIR-V, C++ for OpenCL, then OpenCL C (hand-written
 * kernels; every driver compiles it).
 */
static int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static void free_module(ocu_module *m)
{
    for (size_t i = 0; i < m->nglobals; ++i) free(m->globals[i].name);
    free(m->globals);
    free(m->meta);
    free(m->in);
    free(m);
}

static ocu_status parse_globals(ocu_module *m)
{
    for (const char *l = m->meta; *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) {
        if (strncmp(l, "global ", 7) != 0) continue;
        char name[512];
        unsigned long long off = 0, size = 0;
        if (sscanf(l + 7, "%511s %llu %llu", name, &off, &size) != 3) return OCU_ERR_INVALID_VALUE;
        ocl_global *g = realloc(m->globals, (m->nglobals + 1) * sizeof(*g));
        if (g == NULL) return OCU_ERR_OUT_OF_MEMORY;
        m->globals = g;
        g[m->nglobals].name = strdup(name);
        if (g[m->nglobals].name == NULL) return OCU_ERR_OUT_OF_MEMORY;
        g[m->nglobals].offset = off;
        g[m->nglobals].size = size;
        m->nglobals++;
        if (off + size > m->glob_size) m->glob_size = off + size;
    }
    return OCU_OK;
}

/* The module's variables: one SVM block, zeroed, then the init lines. */
static ocu_status load_globals(ocu_module *m)
{
    if (m->nglobals == 0) return OCU_OK;
    ocu_device *d = m->dev;
    void *p = NULL;
    ocu_status st = ocl_mem_alloc(d, m->glob_size < 4 ? 4 : m->glob_size, &p);
    if (st != OCU_OK) return st;
    m->glob = p;
    st = ocl_mem_set(d, NULL, p, 0, m->glob_size < 4 ? 4 : m->glob_size);
    for (const char *l = m->meta; st == OCU_OK && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) {
        if (strncmp(l, "init ", 5) != 0) continue;
        char *end = NULL;
        unsigned long long off = strtoull(l + 5, &end, 10);
        if (end == NULL || *end != ' ') return OCU_ERR_INVALID_VALUE;
        const char *h = end + 1;
        size_t n = 0;
        while (hexval(h[n]) >= 0) ++n;
        if (n % 2 || off + n / 2 > m->glob_size) return OCU_ERR_INVALID_VALUE;
        unsigned char *bytes = malloc(n / 2 + 1);
        if (bytes == NULL) return OCU_ERR_OUT_OF_MEMORY;
        for (size_t i = 0; i < n / 2; ++i) bytes[i] = (unsigned char)(hexval(h[2 * i]) * 16 + hexval(h[2 * i + 1]));
        st = ocl_mem_copy(d, NULL, m->glob + off, bytes, n / 2, OCU_COPY_HOST_TO_DEVICE);
        free(bytes);
    }
    /* Compiled SPIR-V (cu2spv): "ginit <kernel> <offset> <size>" -- a kernel
       that copies a variable's initial value into the block, one byte per
       work-item. Run once, now. */
    const ocl_api *a = ocl_load();
    for (const char *l = m->meta; st == OCU_OK && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) {
        if (strncmp(l, "ginit ", 6) != 0) continue;
        char name[256];
        unsigned long long off = 0, size = 0;
        if (sscanf(l + 6, "%255s %llu %llu", name, &off, &size) != 3 || off + size > m->glob_size) return OCU_ERR_INVALID_VALUE;
        cl_int err = CL_SUCCESS;
        cl_kernel ik = a->CreateKernel(m->program, name, &err);
        if (ik == NULL) return map_err(err) == OCU_OK ? OCU_ERR_NOT_FOUND : map_err(err);
        size_t local = 256, global = (size_t)(size + 255) / 256 * 256;
        err = a->SetKernelArgSVMPointer(ik, 0, m->glob + off);
        if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(d->sync_q->q, ik, 1, NULL, &global, &local, 0, NULL, NULL);
        if (err == CL_SUCCESS) err = a->Finish(d->sync_q->q);
        a->ReleaseKernel(ik);
        if (err != CL_SUCCESS) st = map_err(err) == OCU_OK ? OCU_ERR_LAUNCH_FAILED : map_err(err);
    }
    return st;
}

#define OCU_LARGE_GRF "-cl-intel-enable-auto-large-GRF-mode"

static int indirect_flags(cl_kernel k);

/* The module's second program, with the large register file (m->lock held). */
static cl_program big_program(ocu_module *m)
{
    if (m->big_state != 0) return m->big_state > 0 ? m->big : NULL;
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *in = m->in;
    size_t len = m->in_len;
    cl_program p = m->in_il ? a->CreateProgramWithIL(m->dev->ctx, in, len, &err)
                            : a->CreateProgramWithSource(m->dev->ctx, 1, &in, &len, &err);
    char opts[256];
    snprintf(opts, sizeof(opts), "%s%s%s", m->in_opts ? m->in_opts : "", m->in_opts && *m->in_opts ? " " : "", OCU_LARGE_GRF);
    if (p != NULL && a->BuildProgram(p, 1, &m->dev->entry->device, opts, NULL, NULL) != CL_SUCCESS) {
        a->ReleaseProgram(p);
        p = NULL;
    }
    m->big = p;
    m->big_state = p != NULL ? 1 : -1;
    return p;
}

static ocu_status ocl_module_load(ocu_device *d, const void *image, size_t bytes, ocu_module **out)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (device_faulted(d)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard: loading runs initializer kernels */
    if (image == NULL || out == NULL || bytes < 8) return OCU_ERR_INVALID_VALUE;
    const char *img = image;
    const bool direct = memcmp(img, "OCUSPV1\n", 8) == 0;
    if (!direct && memcmp(img, "OCUOCL1\n", 8) != 0) return OCU_ERR_INVALID_VALUE;
    const char *sep = NULL;
    for (size_t i = 8; i + 4 <= bytes; ++i) {
        if (img[i - 1] == '\n' && memcmp(img + i, "---\n", 4) == 0) {
            sep = img + i;
            break;
        }
    }
    if (sep == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_module *m = calloc(1, sizeof(*m));
    if (m == NULL) return OCU_ERR_OUT_OF_MEMORY;
    size_t meta_len = (size_t)(sep - (img + 8));
    m->meta = malloc(meta_len + 1);
    if (m->meta == NULL) {
        free(m);
        return OCU_ERR_OUT_OF_MEMORY;
    }
    memcpy(m->meta, img + 8, meta_len);
    m->meta[meta_len] = '\0';
    m->dev = d;
    m->direct = direct;
    unsigned long long src_len = 0, spv_len = 0, clc_len = 0;
    for (const char *l = m->meta; *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : l + strlen(l)) {
        if (strncmp(l, "source ", 7) == 0) src_len = strtoull(l + 7, NULL, 10);
        if (strncmp(l, "spirv ", 6) == 0) spv_len = strtoull(l + 6, NULL, 10);
        if (strncmp(l, "clc ", 4) == 0) clc_len = strtoull(l + 4, NULL, 10);
    }
    const char *body = sep + 4;
    size_t body_len = bytes - (size_t)(body - img);
    if (src_len > body_len || spv_len > body_len - src_len || clc_len > body_len - src_len - spv_len) {
        free_module(m);
        return OCU_ERR_INVALID_VALUE;
    }
    ocu_status st = parse_globals(m);
    if (st != OCU_OK) {
        free_module(m);
        return st;
    }
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *options = "";
    const char *in = NULL;
    size_t in_len = 0;
    if (d->entry->il && spv_len > 0) {
        in = body + src_len;
        in_len = spv_len;
        m->in_il = true;
        m->program = a->CreateProgramWithIL(d->ctx, in, in_len, &err);
    } else if (d->entry->cxx && src_len > 0) {
        in = body;
        in_len = src_len;
        m->program = a->CreateProgramWithSource(d->ctx, 1, &in, &in_len, &err);
        options = "-cl-std=CLC++2021";
    } else if (clc_len > 0) {
        in = body + src_len + spv_len;
        in_len = clc_len;
        m->program = a->CreateProgramWithSource(d->ctx, 1, &in, &in_len, &err);
    } else {
        if (verbose()) {
            fprintf(stderr, "ocu opencl: the image has no form this device takes (%s)\n",
                    spv_len ? "SPIR-V, but the device has no SPIR-V input" : "no SPIR-V in the image");
        }
        free_module(m);
        return OCU_ERR_NOT_SUPPORTED;
    }
    if (m->program == NULL) {
        free_module(m);
        return map_err(err) == OCU_OK ? OCU_ERR_INVALID_VALUE : map_err(err);
    }
    /* OCU_OPENCL_BUILD_OPTIONS: extra options for the driver's compiler (for
       example -cl-intel-enable-auto-large-GRF-mode on Intel GPUs); when it is
       set, every kernel is built with them and nothing is split. Otherwise on
       Intel GPUs the register file is chosen per kernel (grf_split): the
       default one keeps more threads per core in flight, which bandwidth-bound
       kernels need; kernels that would spill take the large one. */
    char opts[1024];
    const char *extra = getenv("OCU_OPENCL_BUILD_OPTIONS");
    if (extra == NULL && ops_enabled(d)) {
        m->in = malloc(in_len ? in_len : 1);
        if (m->in != NULL) {
            memcpy(m->in, in, in_len);
            m->in_len = in_len;
            m->in_opts = options;
            m->grf_split = true;
        } else {
            extra = OCU_LARGE_GRF;
        }
    }
    snprintf(opts, sizeof(opts), "%s%s%s", options ? options : "", extra && *extra ? " " : "", extra ? extra : "");
    err = a->BuildProgram(m->program, 1, &d->entry->device, opts, NULL, NULL);
    if (err == CL_SUCCESS && m->grf_split) {
        /* Program-scope variables would exist once per program: a module with
           variables that can change is built once, with the large register file
           chosen by the compiler as before. cu2spv lists those in the image
           ("mutable_globals"), so its modules with constant tables only still
           split; for other images any program-scope variable counts. */
        size_t gv = 0;
        const bool mutable_vars = strstr(m->meta, "mutable_globals ") != NULL;
        if (mutable_vars ||
            (!m->direct && (a->GetProgramBuildInfo(m->program, d->entry->device, CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE,
                                                   sizeof(gv), &gv, NULL) != CL_SUCCESS || gv > 0))) {
            if (verbose())
                fprintf(stderr, "ocu opencl: module has program-scope variables that can change (%zu bytes); one build, large register file\n", gv);
            m->grf_split = false;
            free(m->in);
            m->in = NULL;
            a->ReleaseProgram(m->program);
            m->program = m->in_il ? a->CreateProgramWithIL(d->ctx, in, in_len, &err)
                                  : a->CreateProgramWithSource(d->ctx, 1, &in, &in_len, &err);
            if (m->program == NULL) {
                free_module(m);
                return map_err(err) == OCU_OK ? OCU_ERR_INVALID_VALUE : map_err(err);
            }
            snprintf(opts, sizeof(opts), "%s%s%s", options ? options : "", *options ? " " : "", OCU_LARGE_GRF);
            err = a->BuildProgram(m->program, 1, &d->entry->device, opts, NULL, NULL);
        }
    }
    if (err != CL_SUCCESS) {
        if (verbose()) {
            size_t n = 0;
            a->GetProgramBuildInfo(m->program, d->entry->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
            char *log = malloc(n + 1);
            if (log != NULL) {
                log[0] = '\0';
                a->GetProgramBuildInfo(m->program, d->entry->device, CL_PROGRAM_BUILD_LOG, n, log, NULL);
                log[n] = '\0';
                fprintf(stderr, "ocu opencl: build failed (%d):\n%s\n", (int)err, log);
                free(log);
            }
        }
        a->ReleaseProgram(m->program);
        free_module(m);
        return OCU_ERR_INVALID_VALUE;
    }
    st = load_globals(m);
    if (st != OCU_OK) {
        if (m->glob != NULL) ocl_mem_free(d, m->glob);
        a->ReleaseProgram(m->program);
        free_module(m);
        return st;
    }
    pthread_mutex_init(&m->lock, NULL);
    *out = m;
    return OCU_OK;
}

static ocu_status ocl_module_unload(ocu_module *m)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    finish_all(m->dev);
    ocu_status st = ocl_queue_sync(m->dev->sync_q);
    for (struct ocu_kernel *k = m->kernels; k != NULL;) {
        struct ocu_kernel *next = k->next;
        a->ReleaseKernel(k->k);
        if (k->alt != NULL) a->ReleaseKernel(k->alt);
        if (k->tune == 1)
            for (int v = 0; v < 2; ++v)
                for (int i = 0; i < k->tn[v]; ++i) a->ReleaseEvent(k->tev[v][i]);
        pthread_mutex_destroy(&k->lock);
        free(k->name);
        free(k->param_sizes);
        free(k);
        k = next;
    }
    if (m->glob != NULL) ocl_mem_free(m->dev, m->glob);
    a->ReleaseProgram(m->program);
    if (m->big != NULL) a->ReleaseProgram(m->big);
    pthread_mutex_destroy(&m->lock);
    free_module(m);
    return st;
}

/* "sparam <name> <p8|vN>... [dyn]" of a compiled SPIR-V module (compiler/spirv/cu2spv.py) */
static void parse_sparams(struct ocu_kernel *k, const char *meta)
{
    size_t len = strlen(k->name);
    for (const char *line = meta; line != NULL && *line;
         line = strchr(line, '\n') ? strchr(line, '\n') + 1 : NULL) {
        if (strncmp(line, "sparam ", 7) != 0 || strncmp(line + 7, k->name, len) != 0 ||
            (line[7 + len] != ' ' && line[7 + len] != '\n' && line[7 + len] != '\0'))
            continue;
        const char *p = line + 7 + len;
        size_t sizes[256];
        char ptr[256];
        uint32_t n = 0;
        while (*p == ' ' && n < 256) {
            ++p;
            if (strncmp(p, "dyn", 3) == 0) { k->dyn = true; p += 3; continue; }
            /* the module's variables block is one more parameter, after "dyn" */
            if (strncmp(p, "glob", 4) == 0) { k->takes_glob = true; p += 4; continue; }
            if (*p != 'p' && *p != 'v' && *p != 'b') break;
            ptr[n] = *p == 'p' ? 1 : (*p == 'b' ? 2 : 0);
            char *end;
            sizes[n] = strtoul(p + 1, &end, 10);
            p = end;
            ++n;
        }
        k->param_sizes = n ? malloc(n * sizeof(size_t)) : NULL;
        k->ptr_param = n ? malloc(n) : NULL;
        if (n && (k->param_sizes == NULL || k->ptr_param == NULL)) return;
        if (n) { memcpy(k->param_sizes, sizes, n * sizeof(size_t)); memcpy(k->ptr_param, ptr, n); }
        k->nparams = n;
        k->direct = true;
        return;
    }
}

static void parse_params(struct ocu_kernel *k, const char *meta)
{
    size_t len = strlen(k->name);
    for (const char *line = meta; line != NULL && *line;
         line = strchr(line, '\n') ? strchr(line, '\n') + 1 : NULL) {
        if (strncmp(line, "byval ", 6) == 0 && strncmp(line + 6, k->name, len) == 0 && line[6 + len] == ' ') {
            k->byval = strtoul(line + 7 + len, NULL, 10);
            continue;
        }
        if (strncmp(line, "param ", 6) != 0) continue;
        const char *p = line + 6;
        if (strncmp(p, k->name, len) != 0 || (p[len] != ' ' && p[len] != '\n' && p[len] != '\0')) continue;
        p += len;
        size_t sizes[256];
        uint32_t n = 0;
        while (*p == ' ' && n < 256) {
            char *end;
            unsigned long v = strtoul(p + 1, &end, 10);
            if (end == p + 1) break;
            sizes[n++] = v;
            p = end;
        }
        k->param_sizes = n ? malloc(n * sizeof(size_t)) : NULL;
        if (n && k->param_sizes == NULL) return;
        if (n) memcpy(k->param_sizes, sizes, n * sizeof(size_t));
        k->nparams = n;
    }
}

static ocu_status ocl_module_get_kernel(ocu_module *m, const char *name, ocu_kernel **out)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    if (name == NULL || out == NULL) return OCU_ERR_INVALID_VALUE;
    const ocl_api *a = ocl_load();
    pthread_mutex_lock(&m->lock);
    for (struct ocu_kernel *k = m->kernels; k != NULL; k = k->next) {
        if (strcmp(k->name, name) == 0) {
            *out = k;
            pthread_mutex_unlock(&m->lock);
            return OCU_OK;
        }
    }
    ocu_status st = OCU_OK;
    cl_int err = CL_SUCCESS;
    cl_kernel ck = a->CreateKernel(m->program, name, &err);
    cl_kernel alt = NULL;
    if (ck != NULL && m->grf_split) {
        cl_ulong spill = 0;
        if (a->GetKernelWorkGroupInfo(ck, m->dev->entry->device, CL_KERNEL_SPILL_MEM_SIZE_INTEL, sizeof(spill), &spill,
                                      NULL) == CL_SUCCESS && spill > 0) {
            cl_program bp = big_program(m);
            cl_int e2 = CL_SUCCESS;
            alt = bp ? a->CreateKernel(bp, name, &e2) : NULL;
            if (verbose())
                fprintf(stderr, "ocu opencl: %s spills %llu bytes per thread with the default register file; %s\n",
                        name, (unsigned long long)spill, alt ? "timing it against the large one" : "the large build failed, keeping it");
        }
    }
    struct ocu_kernel *k = ck ? calloc(1, sizeof(*k)) : NULL;
    char *copy = k ? strdup(name) : NULL;
    if (ck == NULL) {
        st = err == CL_INVALID_KERNEL_NAME ? OCU_ERR_NOT_FOUND : map_err(err);
        if (st == OCU_OK) st = OCU_ERR_NOT_FOUND;
    } else if (k == NULL || copy == NULL) {
        if (alt != NULL) a->ReleaseKernel(alt);
        a->ReleaseKernel(ck);
        free(k);
        st = OCU_ERR_OUT_OF_MEMORY;
    } else {
        k->module = m;
        k->k = ck;
        k->name = copy;
        a->GetKernelWorkGroupInfo(ck, m->dev->entry->device, CL_KERNEL_WORK_GROUP_SIZE,
                                  sizeof(k->max_threads), &k->max_threads, NULL);
        cl_ulong lm = 0;
        a->GetKernelWorkGroupInfo(ck, m->dev->entry->device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(lm), &lm, NULL);
        k->static_local = lm;
        cl_uint nargs = 0;
        a->GetKernelInfo(ck, CL_KERNEL_NUM_ARGS, sizeof(nargs), &nargs, NULL);
        pthread_mutex_init(&k->lock, NULL);
        if (m->direct) parse_sparams(k, m->meta); else parse_params(k, m->meta);
        if (!k->direct) k->takes_glob = k->byval ? nargs == 3 : nargs == 4; /* direct: the "glob" mark */
        if (alt != NULL) {
            k->alt = alt;
            k->tune = 1;
            /* both builds need the same access flags (or the SVM list, resent on a swap) */
            const int f0 = indirect_flags(ck), f1 = indirect_flags(alt);
            k->indirect = f0 && f1 ? 1 : -1;
        }
        k->next = m->kernels;
        m->kernels = k;
        *out = k;
    }
    pthread_mutex_unlock(&m->lock);
    return st;
}

static ocu_status ocl_kernel_arg_sizes(ocu_kernel *k, uint32_t *count, size_t *sizes, uint32_t max)
{
    if (k == NULL) return OCU_ERR_INVALID_HANDLE;
    if (count == NULL || (max > 0 && sizes == NULL)) return OCU_ERR_INVALID_VALUE;
    *count = k->nparams;
    for (uint32_t i = 0; i < k->nparams && i < max; ++i) sizes[i] = k->param_sizes[i];
    return OCU_OK;
}

static ocu_status ocl_module_get_global(ocu_module *m, const char *name, void **ptr, size_t *bytes)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    if (name == NULL || ptr == NULL) return OCU_ERR_INVALID_VALUE;
    for (size_t i = 0; i < m->nglobals; ++i) {
        if (strcmp(m->globals[i].name, name) == 0) {
            *ptr = m->glob + m->globals[i].offset;
            if (bytes != NULL) *bytes = m->globals[i].size;
            return OCU_OK;
        }
    }
    return OCU_ERR_NOT_FOUND;
}

/* ---- execution ------------------------------------------------------------------------ */

/* Alignment of an argument value of `size` bytes: its largest power-of-two
   divisor, at most 16 (README.md, section 4). */
static size_t arg_align(size_t size)
{
    size_t a = 1;
    while (a < 16 && size % (a * 2) == 0) a *= 2;
    return a;
}

/* Every allocation may be reached through a pointer the kernel reads from
   its arguments or from memory: the kernel gets the whole table, again only
   when it changed since this kernel last got it. Called with k->lock held. */
/* Intel (cl_intel_unified_shared_memory): the kernel may reach any allocation
   through pointers in memory. One flag per kernel instead of the list of every
   allocation, which the driver otherwise makes resident on each launch. */
static int indirect_flags(cl_kernel k)
{
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("OCU_OPENCL_INDIRECT"); mode = e == NULL || *e != '0'; }
    if (!mode) return 0;
    const cl_bool yes = CL_TRUE;
    const ocl_api *a = ocl_load();
    return a->SetKernelExecInfo(k, 0x4200 /* INDIRECT_HOST_ACCESS_INTEL */, sizeof yes, &yes) == CL_SUCCESS &&
           a->SetKernelExecInfo(k, 0x4201 /* INDIRECT_DEVICE_ACCESS_INTEL */, sizeof yes, &yes) == CL_SUCCESS &&
           a->SetKernelExecInfo(k, 0x4202 /* INDIRECT_SHARED_ACCESS_INTEL */, sizeof yes, &yes) == CL_SUCCESS;
}

static cl_int set_svm_ptrs(ocu_kernel *k, ocu_device *d)
{
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    if (k->indirect == 0) k->indirect = indirect_flags(k->k) ? 1 : -1;
    if (k->indirect > 0) return CL_SUCCESS;
    pthread_mutex_lock(&d->lock);
    if (k->svm_gen != d->gen || d->gen == 0) {
        size_t n = d->count;
        void **ptrs = malloc((n ? n : 1) * sizeof(void *));
        if (ptrs == NULL) {
            err = CL_OUT_OF_HOST_MEMORY;
        } else {
            for (size_t i = 0; i < n; ++i) ptrs[i] = d->allocs[i].ptr;
            if (n > 0) err = a->SetKernelExecInfo(k->k, ocl_load()->usm_device_memory ? CL_KERNEL_EXEC_INFO_USM_PTRS_INTEL : CL_KERNEL_EXEC_INFO_SVM_PTRS, n * sizeof(void *), ptrs);
            free(ptrs);
            if (err == CL_SUCCESS) k->svm_gen = d->gen;
        }
    }
    pthread_mutex_unlock(&d->lock);
    return err;
}

/* OCU_OPENCL_TRACE=1: GPU time per kernel name, printed at exit (the queues
   keep profiling on for markers already). */
typedef struct { const char *name; cl_event ev; } trace_rec;
static trace_rec *trace_v;
static size_t trace_n, trace_cap;
static pthread_mutex_t trace_lock = PTHREAD_MUTEX_INITIALIZER;
static int trace_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("OCU_OPENCL_TRACE"); on = e != NULL && *e == '1'; }
    return on;
}
static void trace_report(void)
{
    const ocl_api *a = ocl_load();
    typedef struct { const char *name; double us; size_t n; } agg;
    agg *g = calloc(trace_n + 1, sizeof(agg));
    size_t ng = 0;
    double total = 0, gap_small = 0, gap_mid = 0, gap_big = 0;
    size_t n_small = 0, n_mid = 0, n_big = 0;
    cl_ulong prev_end = 0, first_start = 0;
    for (size_t i = 0; i < trace_n; ++i) {
        cl_ulong t0 = 0, t1 = 0;
        a->WaitForEvents(1, &trace_v[i].ev);
        a->GetEventProfilingInfo(trace_v[i].ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL);
        a->GetEventProfilingInfo(trace_v[i].ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL);
        double us = (t1 - t0) / 1e3;
        total += us;
        if (i > 0 && prev_end && t0 >= prev_end) {
            double gap = (t0 - prev_end) / 1e3;
            if (gap < 50) { gap_small += gap; n_small++; } else if (gap < 1000) { gap_mid += gap; n_mid++; } else { gap_big += gap; n_big++; }
        }
        if (t1 > prev_end) prev_end = t1;
        if (i == 0) first_start = t0;
        size_t j = 0;
        while (j < ng && strcmp(g[j].name, trace_v[i].name) != 0) ++j;
        if (j == ng) { g[ng].name = trace_v[i].name; ++ng; }
        g[j].us += us;
        g[j].n++;
    }
    for (size_t i = 0; i < ng; ++i)
        for (size_t j = i + 1; j < ng; ++j)
            if (g[j].us > g[i].us) { agg t = g[i]; g[i] = g[j]; g[j] = t; }
    fprintf(stderr, "ocu opencl trace: %zu launches, %.1f ms of kernel time\n", trace_n, total / 1e3);
    fprintf(stderr, "ocu opencl trace: GPU span %.1f ms; gaps <50us: %zu x %.2f us = %.1f ms, 50us-1ms: %zu = %.1f ms, >1ms: %zu = %.1f ms\n",
            (prev_end - first_start) / 1e6, n_small, n_small ? gap_small / n_small : 0, gap_small / 1e3, n_mid, gap_mid / 1e3, n_big, gap_big / 1e3);
    for (size_t i = 0; i < ng && i < 25; ++i)
        fprintf(stderr, "  %6.2f%%  %9.1f us  %6zu x  %8.1f us/launch  %s\n", 100 * g[i].us / total, g[i].us, g[i].n,
                g[i].us / g[i].n, g[i].name);
    free(g);
}
static void trace_add_name(const char *name, cl_event ev);
static void trace_add(ocu_kernel *k, cl_event ev) { trace_add_name(k->name, ev); }
static void trace_add_name(const char *name, cl_event ev)
{
    if (ev == NULL) return;
    pthread_mutex_lock(&trace_lock);
    if (trace_v == NULL) atexit(trace_report);
    if (trace_n == trace_cap) {
        trace_cap = trace_cap ? trace_cap * 2 : 4096;
        trace_v = realloc(trace_v, trace_cap * sizeof(trace_rec));
    }
    ocl_load()->RetainEvent(ev);
    trace_v[trace_n].name = name;
    trace_v[trace_n].ev = ev;
    trace_n++;
    pthread_mutex_unlock(&trace_lock);
}

/* k->lock held. Put the build this launch uses into k->k. */
static void tune_use(ocu_kernel *k, int v)
{
    if (k->cur == v) return;
    cl_kernel t = k->k;
    k->k = k->alt;
    k->alt = t;
    k->cur = v;
    k->svm_gen = 0;
}

static void tune_before(ocu_kernel *k)
{
    if (k->tune != 1) return;
    const ocl_api *a = ocl_load();
    if (k->tn[0] >= 6 && k->tn[1] >= 6) {
        double t[2] = {0, 0}, n[2] = {0, 0};
        for (int v = 0; v < 2; ++v)
            for (int i = 0; i < 6; ++i) {
                cl_int status = 1;
                a->GetEventInfo(k->tev[v][i], CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof status, &status, NULL);
                if (status > CL_COMPLETE) return; /* not finished yet: decide at a later launch */
                cl_ulong t0 = 0, t1 = 0;
                a->GetEventProfilingInfo(k->tev[v][i], CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL);
                a->GetEventProfilingInfo(k->tev[v][i], CL_PROFILING_COMMAND_END, sizeof t1, &t1, NULL);
                t[v] += t1 > t0 ? (double)(t1 - t0) : 0.0;
                n[v] += k->titems[v][i];
            }
        for (int v = 0; v < 2; ++v)
            for (int i = 0; i < 6; ++i) a->ReleaseEvent(k->tev[v][i]);
        const int pick = t[1] / (n[1] > 0 ? n[1] : 1) < t[0] / (n[0] > 0 ? n[0] : 1) ? 1 : 0;
        if (verbose())
            fprintf(stderr, "ocu opencl: %s: %.3f ns per work-item with the default register file, %.3f with the large one; keeping the %s\n",
                    k->name, t[0] / (n[0] > 0 ? n[0] : 1), t[1] / (n[1] > 0 ? n[1] : 1), pick ? "large one" : "default");
        k->tune = 2;
        tune_use(k, pick);
        return;
    }
    int want = (int)(k->tune_i++ & 1u);
    if (k->tn[want] >= 6) want ^= 1;
    tune_use(k, want);
}

static void tune_after(ocu_kernel *k, cl_int err, cl_event ev, const size_t global[3])
{
    if (k->tune != 1 || err != CL_SUCCESS || ev == NULL || k->tn[k->cur] >= 6) return;
    ocl_load()->RetainEvent(ev);
    k->tev[k->cur][k->tn[k->cur]] = ev;
    k->titems[k->cur][k->tn[k->cur]] = (double)global[0] * (double)global[1] * (double)global[2];
    k->tn[k->cur]++;
}

static ocu_status finish_launch(ocu_queue *queue, ocu_queue *q, ocu_kernel *k, cl_int err, cl_event ev)
{
    if (err == CL_SUCCESS && trace_on()) trace_add(k, ev);
    if (err != CL_SUCCESS) {
        if (verbose()) fprintf(stderr, "ocu opencl: launch of %s failed (%d)\n", k->name, (int)err);
        return err == CL_INVALID_WORK_GROUP_SIZE ? OCU_ERR_INVALID_VALUE
               : (map_err(err) == OCU_ERR_UNKNOWN ? OCU_ERR_LAUNCH_FAILED : map_err(err));
    }
    ocu_status st = finish_enqueue(queue, q == NULL, CL_SUCCESS, ev);
    if (q != NULL && st != OCU_OK) {
        pthread_mutex_lock(&q->lock);
        q->sticky = st;
        pthread_mutex_unlock(&q->lock);
    }
    return st;
}

/* A by-value argument larger than the driver takes (cu2spv's "b<size>": the
   kernel copies it from a global pointer): the bytes go to a new SVM buffer
   by a copy queued before the kernel, from a host copy freed when that copy
   completes, so the launch stays asynchronous and the caller may reuse its
   argument storage at once. The buffer is freed by clEnqueueSVMFree queued
   after the kernel. Without event callbacks or queued frees the copy is
   synchronous and the buffer freed after the kernel finishes. */
static void free_staging_cb(cl_event e, cl_int status, void *host)
{
    (void)e;
    (void)status;
    free(host);
}

static bool stage_sync(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("OCU_OPENCL_STAGE_SYNC"); v = e != NULL && *e == '1'; }
    return v == 1;
}

/* clEnqueueSVMFree's free function: the pointer list is our own heap copy
   (the driver may read it when the command runs) */
typedef struct staged_free { cl_context ctx; uint32_t n; void *ptrs[]; } staged_free;
static void staged_free_cb(cl_command_queue q, cl_uint n, void *ptrs[], void *user)
{
    (void)q;
    staged_free *s = user;
    const ocl_api *a = ocl_load();
    for (cl_uint i = 0; i < n; ++i) a->SVMFree(s->ctx, ptrs[i]);
    free(s);
}

static cl_int stage_value(ocu_queue *queue, ocu_device *d, const void *value, size_t bytes, void **out)
{
    const ocl_api *a = ocl_load();
    void *buf = a->SVMAlloc(d->ctx, CL_MEM_READ_WRITE, bytes < 16 ? 16 : bytes, 0);
    if (buf == NULL) return -4; /* CL_MEM_OBJECT_ALLOCATION_FAILURE */
    bool async = a->SetEventCallback != NULL && a->EnqueueSVMFree != NULL && !stage_sync();
    void *host = async ? malloc(bytes) : NULL;
    if (async && host == NULL) async = false;
    cl_event ev = NULL;
    cl_int err;
    if (async) {
        memcpy(host, value, bytes);
        err = a->EnqueueSVMMemcpy(queue->q, CL_FALSE, buf, host, bytes, 0, NULL, &ev);
        if (err == CL_SUCCESS) {
            if (a->SetEventCallback(ev, CL_COMPLETE, free_staging_cb, host) != CL_SUCCESS) {
                /* the copy is queued but nothing will free its source: wait
                   for it here rather than free buf or host under it */
                a->Finish(queue->q);
                free(host);
            }
        } else {
            free(host);
        }
        if (ev != NULL) a->ReleaseEvent(ev);
    } else {
        err = a->EnqueueSVMMemcpy(queue->q, CL_TRUE, buf, value, bytes, 0, NULL, NULL);
    }
    if (err != CL_SUCCESS) {
        a->SVMFree(d->ctx, buf);
        return err;
    }
    *out = buf;
    return CL_SUCCESS;
}

static void unstage_values(ocu_queue *queue, ocu_device *d, void **bufs, uint32_t n, bool launched)
{
    if (n == 0) return;
    const ocl_api *a = ocl_load();
    if (launched && a->EnqueueSVMFree != NULL && !stage_sync()) {
        staged_free *s = malloc(sizeof(staged_free) + n * sizeof(void *));
        if (s != NULL) {
            s->ctx = d->ctx;
            s->n = n;
            memcpy(s->ptrs, bufs, n * sizeof(void *));
            if (a->EnqueueSVMFree(queue->q, n, s->ptrs, staged_free_cb, s, 0, NULL, NULL) == CL_SUCCESS) {
                a->Flush(queue->q);
                return;
            }
            free(s);
        }
    }
    /* Also when the launch failed: the copies into these buffers (stage_value,
       non-blocking) may still be queued, and clSVMFree does not wait for
       commands that use the memory. */
    a->Finish(queue->q);
    for (uint32_t i = 0; i < n; ++i) a->SVMFree(d->ctx, bufs[i]);
}

/* Compiled SPIR-V: each CUDA parameter is an OpenCL kernel argument; global
   pointers go as SVM pointers, everything else by value (or in a buffer, see
   stage_value); the launch's dynamic shared memory is one more (local)
   argument. */
static ocu_status launch_direct(ocu_queue *queue, ocu_queue *q, ocu_kernel *k, const ocu_launch_params *p)
{
    ocu_device *d = k->module->dev;
    if (p->num_args != k->nparams) return OCU_ERR_INVALID_VALUE;
    const ocl_api *a = ocl_load();
    size_t global[3] = {(size_t)p->grid[0] * p->block[0], (size_t)p->grid[1] * p->block[1],
                        (size_t)p->grid[2] * p->block[2]};
    size_t local[3] = {p->block[0], p->block[1], p->block[2]};
    size_t dyn = (p->shared_memory_bytes + 15) / 16 * 16;
    cl_event ev = NULL;
    cl_int err = CL_SUCCESS;
    void *staged[8];
    uint32_t nstaged = 0;
    pthread_mutex_lock(&k->lock);
    tune_before(k);
    HP_B(HP_ARGS);
    for (uint32_t i = 0; i < p->num_args && err == CL_SUCCESS; ++i) {
        if (k->ptr_param[i] == 2) {
            if (nstaged == sizeof staged / sizeof staged[0]) { err = -51; break; } /* CL_INVALID_ARG_SIZE */
            err = stage_value(queue, d, p->args[i], k->param_sizes[i], &staged[nstaged]);
            if (err == CL_SUCCESS) err = a->SetKernelArgSVMPointer(k->k, i, staged[nstaged++]);
        } else if (k->ptr_param[i]) {
            void *ptr = NULL;
            memcpy(&ptr, p->args[i], sizeof ptr);
            err = a->SetKernelArgSVMPointer(k->k, i, ptr);
        } else {
            err = a->SetKernelArg(k->k, i, k->param_sizes[i], p->args[i]);
        }
    }
    if (err == CL_SUCCESS && k->dyn) err = a->SetKernelArg(k->k, p->num_args, dyn < 16 ? 16 : dyn, NULL);
    if (err == CL_SUCCESS && k->takes_glob)
        err = a->SetKernelArgSVMPointer(k->k, p->num_args + (k->dyn ? 1u : 0u), k->module->glob);
    HP_E(HP_ARGS); HP_B(HP_SVM);
    if (err == CL_SUCCESS) err = set_svm_ptrs(k, d);
    HP_E(HP_SVM); HP_B(HP_ENQ);
    if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, k->k, 3, NULL, global, local, 0, NULL, &ev);
    tune_after(k, err, ev, global);
    HP_E(HP_ENQ);
    pthread_mutex_unlock(&k->lock);
    unstage_values(queue, d, staged, nstaged, err == CL_SUCCESS);
    HP_B(HP_FIN);
    ocu_status fst = finish_launch(queue, q, k, err, ev);
    HP_E(HP_FIN);
    return fst;
}

/* Arguments by value: the packed values are one kernel argument (the
   translator fixed the offsets), no buffer per launch. */
static ocu_status launch_byval(ocu_queue *queue, ocu_queue *q, ocu_kernel *k, const ocu_launch_params *p,
                               size_t total)
{
    ocu_module *m = k->module;
    ocu_device *d = m->dev;
    if (total > k->byval) return OCU_ERR_INVALID_VALUE;
    unsigned char packed[1024 + 16] __attribute__((aligned(16)));
    if (k->byval > sizeof(packed)) return OCU_ERR_INVALID_VALUE;
    memset(packed, 0, k->byval);
    size_t at = 0;
    for (uint32_t i = 0; i < p->num_args; ++i) {
        size_t a = arg_align(p->arg_sizes[i]);
        at = (at + a - 1) / a * a;
        memcpy(packed + at, p->args[i], p->arg_sizes[i]);
        at += p->arg_sizes[i];
    }
    const ocl_api *a = ocl_load();
    size_t local[3] = {p->block[0], p->block[1], p->block[2]};
    size_t global[3] = {(size_t)p->grid[0] * p->block[0], (size_t)p->grid[1] * p->block[1],
                        (size_t)p->grid[2] * p->block[2]};
    size_t dyn = (p->shared_memory_bytes + 15) / 16 * 16;
    cl_event ev = NULL;
    pthread_mutex_lock(&k->lock);
    tune_before(k);
    cl_uint idx = 0;
    cl_int err = a->SetKernelArg(k->k, idx++, k->byval, packed);
    if (err == CL_SUCCESS && k->takes_glob) err = a->SetKernelArgSVMPointer(k->k, idx++, m->glob);
    if (err == CL_SUCCESS) err = a->SetKernelArg(k->k, idx++, dyn < 16 ? 16 : dyn, NULL);
    if (err == CL_SUCCESS) err = set_svm_ptrs(k, d);
    if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, k->k, 3, NULL, global, local, 0, NULL, &ev);
    tune_after(k, err, ev, global);
    pthread_mutex_unlock(&k->lock);
    return finish_launch(queue, q, k, err, ev);
}

static ocu_status ocl_kernel_launch_impl(ocu_queue *q, ocu_kernel *k, const ocu_launch_params *p)
{
    if (k == NULL) return OCU_ERR_INVALID_HANDLE;
    if (p == NULL || (p->num_args > 0 && (p->args == NULL || p->arg_sizes == NULL))) {
        return OCU_ERR_INVALID_VALUE;
    }
    ocu_module *m = k->module;
    ocu_device *d = m->dev;
    if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
    ocu_queue *queue = q != NULL ? q : d->sync_q;
    for (int i = 0; i < 3; ++i) {
        if (p->grid[i] == 0 || p->block[i] == 0) return OCU_ERR_INVALID_VALUE;
        if (p->block[i] > d->entry->info.max_block_dim[i]) return OCU_ERR_INVALID_VALUE;
    }
    uint64_t threads = (uint64_t)p->block[0] * p->block[1] * p->block[2];
    if (threads > k->max_threads || threads > d->entry->info.max_threads_per_block) return OCU_ERR_INVALID_VALUE;
    if (p->shared_memory_bytes + k->static_local > d->entry->info.max_shared_memory_per_block) {
        return OCU_ERR_INVALID_VALUE;
    }
    /* Pack the argument values and their offsets. */
    size_t total = 0;
    for (uint32_t i = 0; i < p->num_args; ++i) {
        size_t a = arg_align(p->arg_sizes[i]);
        total = (total + a - 1) / a * a + p->arg_sizes[i];
        if (total > OCU_MAX_ARG_BYTES) return OCU_ERR_INVALID_VALUE;
    }
    if (k->direct) return launch_direct(queue, q, k, p);
    if (k->byval) return launch_byval(queue, q, k, p, total);
    unsigned char *packed = calloc(1, total + 16);
    uint32_t *offsets = calloc(p->num_args + 1, sizeof(uint32_t));
    if (packed == NULL || offsets == NULL) {
        free(packed);
        free(offsets);
        return OCU_ERR_OUT_OF_MEMORY;
    }
    size_t at = 0;
    for (uint32_t i = 0; i < p->num_args; ++i) {
        size_t a = arg_align(p->arg_sizes[i]);
        at = (at + a - 1) / a * a;
        memcpy(packed + at, p->args[i], p->arg_sizes[i]);
        offsets[i] = (uint32_t)at;
        at += p->arg_sizes[i];
    }
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS, e2 = CL_SUCCESS;
    /* The driver keeps both buffers alive until the kernel is done. */
    cl_mem argbuf = a->CreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, total + 16, packed, &err);
    cl_mem offbuf = a->CreateBuffer(d->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    (p->num_args + 1) * sizeof(uint32_t), offsets, &e2);
    free(packed);
    free(offsets);
    if (argbuf == NULL || offbuf == NULL) {
        if (argbuf != NULL) a->ReleaseMemObject(argbuf);
        if (offbuf != NULL) a->ReleaseMemObject(offbuf);
        return OCU_ERR_OUT_OF_MEMORY;
    }
    size_t local[3] = {p->block[0], p->block[1], p->block[2]};
    size_t global[3] = {(size_t)p->grid[0] * p->block[0], (size_t)p->grid[1] * p->block[1],
                        (size_t)p->grid[2] * p->block[2]};
    size_t dyn = (p->shared_memory_bytes + 15) / 16 * 16;
    cl_event ev = NULL;
    pthread_mutex_lock(&k->lock);
    tune_before(k);
    cl_uint idx = 0;
    err = a->SetKernelArg(k->k, idx++, sizeof(cl_mem), &argbuf);
    if (err == CL_SUCCESS) err = a->SetKernelArg(k->k, idx++, sizeof(cl_mem), &offbuf);
    if (err == CL_SUCCESS && k->takes_glob) err = a->SetKernelArgSVMPointer(k->k, idx++, m->glob);
    if (err == CL_SUCCESS) err = a->SetKernelArg(k->k, idx++, dyn < 16 ? 16 : dyn, NULL);
    /* Every allocation may be reached through a pointer the kernel reads
       from its arguments or from memory. */
    if (err == CL_SUCCESS) {
        err = set_svm_ptrs(k, d);
    }
    if (0) {
        size_t n = 0;
        void **ptrs = NULL;
        if (ptrs == NULL) {
            err = CL_OUT_OF_HOST_MEMORY;
        } else {
            for (size_t i = 0; i < n; ++i) ptrs[i] = d->allocs[i].ptr;
            if (n > 0) err = a->SetKernelExecInfo(k->k, ocl_load()->usm_device_memory ? CL_KERNEL_EXEC_INFO_USM_PTRS_INTEL : CL_KERNEL_EXEC_INFO_SVM_PTRS, n * sizeof(void *), ptrs);
            free(ptrs);
        }
        pthread_mutex_unlock(&d->lock);
    }
    if (err == CL_SUCCESS) {
        err = a->EnqueueNDRangeKernel(queue->q, k->k, 3, NULL, global, local, 0, NULL, &ev);
        tune_after(k, err, ev, global);
    }
    pthread_mutex_unlock(&k->lock);
    a->ReleaseMemObject(argbuf);
    a->ReleaseMemObject(offbuf);
    return finish_launch(queue, q, k, err, ev);
}

/* ---- markers ---------------------------------------------------------------------------- */

static ocu_status ocl_marker_create(ocu_device *d, ocu_marker **out)
{
    if (d == NULL) return OCU_ERR_INVALID_HANDLE;
    if (out == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_marker *m = calloc(1, sizeof(*m));
    if (m == NULL) return OCU_ERR_OUT_OF_MEMORY;
    m->dev = d;
    pthread_mutex_init(&m->lock, NULL);
    *out = m;
    return OCU_OK;
}

static ocu_status ocl_marker_destroy(ocu_marker *m)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    if (m->ev != NULL) ocl_load()->ReleaseEvent(m->ev);
    pthread_mutex_destroy(&m->lock);
    free(m);
    return OCU_OK;
}

/* A marker command completes after the queue's earlier work. */
static ocu_status ocl_marker_record_impl(ocu_marker *m, ocu_queue *q)
{
    if (m == NULL || (q != NULL && q->dev != m->dev)) return OCU_ERR_INVALID_HANDLE;
    const ocl_api *a = ocl_load();
    ocu_queue *queue = q != NULL ? q : m->dev->sync_q;
    cl_event ev = NULL;
    cl_int err = a->EnqueueMarkerWithWaitList(queue->q, 0, NULL, &ev);
    if (err != CL_SUCCESS) return map_err(err);
    a->Flush(queue->q);
    a->RetainEvent(ev);
    set_last(queue, ev);
    pthread_mutex_lock(&m->lock);
    cl_event old = m->ev;
    m->ev = ev;
    pthread_mutex_unlock(&m->lock);
    if (old != NULL) a->ReleaseEvent(old);
    return OCU_OK;
}

static cl_event marker_event(ocu_marker *m)
{
    pthread_mutex_lock(&m->lock);
    cl_event ev = m->ev;
    if (ev != NULL) ocl_load()->RetainEvent(ev);
    pthread_mutex_unlock(&m->lock);
    return ev;
}

static ocu_status ocl_marker_wait(ocu_marker *m)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    cl_event ev = marker_event(m);
    if (ev == NULL) return OCU_OK;
    cl_int err = ocl_load()->WaitForEvents(1, &ev);
    ocl_load()->ReleaseEvent(ev);
    if (err != CL_SUCCESS) device_fault(m->dev, "an event waited for ended with an error");
    return err == CL_SUCCESS ? OCU_OK : OCU_ERR_LAUNCH_FAILED;
}

static ocu_status ocl_marker_query(ocu_marker *m)
{
    if (m == NULL) return OCU_ERR_INVALID_HANDLE;
    cl_event ev = marker_event(m);
    if (ev == NULL) return OCU_OK;
    cl_int s = event_status(ev);
    ocl_load()->ReleaseEvent(ev);
    if (s < 0) {
        device_fault(m->dev, "an event ended with an error");
        return OCU_ERR_LAUNCH_FAILED;
    }
    return s == CL_COMPLETE ? OCU_OK : OCU_ERR_NOT_READY;
}

static ocu_status ocl_marker_elapsed_ms(ocu_marker *a, ocu_marker *b, float *ms)
{
    if (a == NULL || b == NULL) return OCU_ERR_INVALID_HANDLE;
    if (ms == NULL) return OCU_ERR_INVALID_VALUE;
    const ocl_api *api_ = ocl_load();
    cl_event ea = marker_event(a), eb = marker_event(b);
    ocu_status st = OCU_OK;
    if (ea == NULL || eb == NULL) {
        st = OCU_ERR_INVALID_HANDLE;
    } else if (event_status(ea) != CL_COMPLETE || event_status(eb) != CL_COMPLETE) {
        st = OCU_ERR_NOT_READY;
    } else {
        cl_ulong ta = 0, tb = 0;
        cl_int e1 = api_->GetEventProfilingInfo(ea, CL_PROFILING_COMMAND_END, sizeof(ta), &ta, NULL);
        cl_int e2 = api_->GetEventProfilingInfo(eb, CL_PROFILING_COMMAND_END, sizeof(tb), &tb, NULL);
        if (e1 != CL_SUCCESS || e2 != CL_SUCCESS) {
            st = OCU_ERR_NOT_SUPPORTED; /* the driver keeps no times for markers */
        } else {
            *ms = (float)((double)(int64_t)(tb - ta) / 1e6);
        }
    }
    if (ea != NULL) api_->ReleaseEvent(ea);
    if (eb != NULL) api_->ReleaseEvent(eb);
    return st;
}

/* ---- operator table: GEMM on Intel GPUs ----------------------------------------------
 * libs/cublas sends GEMMs here first (gemm_by_op). F32 GEMM runs a kernel
 * written for Intel's sub-group extensions (block reads from local memory,
 * sub-group size 16, 256 registers per thread on Xe2): 128 x 128 tiles of C
 * per work-group of 256, 8 x 8 results per work-item, the next tile read
 * into registers while the current one is used. Devices without those
 * extensions (or OCU_OPENCL_OPS=0) get no table, and the CUDA kernels run.
 * Measured on an Arc Pro B70 (sgemm 4096^3): 10.2 to 11.8 TFLOP/s for the
 * four transpose cases, against 3.4 for the translated CUDA kernel. */
/* The three GEMM kernel sources below are single string literals longer than
   the 4095 characters ISO C requires compilers to accept; GCC and Clang take
   them, but -Wpedantic warns and CI builds treat warnings as errors. */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif
static const char k_sgemm_src[] =
    "// v2: SLM tiles + sub-group block reads from SLM + register prefetch of the next tile. Sub-group 16.\n"
    "#ifndef BM\n"
    "#define BM 128\n"
    "#endif\n"
    "#ifndef BN\n"
    "#define BN 128\n"
    "#endif\n"
    "#ifndef BK\n"
    "#define BK 32\n"
    "#endif\n"
    "#define WX 16\n"
    "#define WY 16\n"
    "#define NT 256\n"
    "#define TM (BM / WY)\n"
    "#define TN (BN / WX)\n"
    "#define LA (BM * BK / NT)\n"
    "#define LB (BN * BK / NT)\n"
    "#define A_AT(m, k) (TA ? A[(long)(k) * lda + (m)] : A[(long)(m) * lda + (k)])\n"
    "#define B_AT(k, n) (TB ? B[(long)(n) * ldb + (k)] : B[(long)(k) * ldb + (n)])\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable\n"
    "\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(WX, WY, 1)))\n"
    "kernel void KNAME(int M, int N, int K, float alpha, float beta,\n"
    "                  global const float *A0, long lda, long sa,\n"
    "                  global const float *B0, long ldb, long sb,\n"
    "                  global float *C0, long ldc, long sc, int S, int kc)\n"
    "{\n"
    "    local float As[BK][BM];\n"
    "    local float Bs[BK][BN];\n"
    "    const int lx = get_local_id(0), ly = get_local_id(1), tid = ly * WX + lx;\n"
    "    const int n0 = get_group_id(0) * BN, m0 = get_group_id(1) * BM;\n"
    "    // z = batch * S + split: split s covers k in [s*kc, min(K, (s+1)*kc)); with S > 1\n"
    "    // the caller passes the partial-sum buffer as C (alpha 1, beta 0).\n"
    "    const long bz = get_group_id(2) / S;\n"
    "    const int ks = (int)(get_group_id(2) % S);\n"
    "    const int kbeg = ks * kc, kend = min(K, kbeg + kc);\n"
    "    const long cz = get_group_id(2);\n"
    "#ifndef PARR\n"
    "#define PARR 0\n"
    "#endif\n"
    "#if PARR\n"
    "    global const float *A = ((global const float *global const *)A0)[bz];\n"
    "    global const float *B = ((global const float *global const *)B0)[bz];\n"
    "    global float *C = ((global float *global const *)C0)[bz];\n"
    "#else\n"
    "    global const float *A = A0 + bz * sa;\n"
    "    global const float *B = B0 + bz * sb;\n"
    "    global float *C = C0 + (S > 1 ? cz : bz) * sc;\n"
    "#endif\n"
    "    float acc[TM][TN];\n"
    "    for (int i = 0; i < TM; ++i)\n"
    "        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;\n"
    "    float ra[LA], rb[LB];\n"
    "#define FETCH(k0)                                                                         \\\n"
    "    for (int r = 0; r < LA; ++r) {                                                        \\\n"
    "        const int idx = tid + r * NT;                                                     \\\n"
    "        int mm, kk;                                                                       \\\n"
    "        if (TA) { mm = idx % BM; kk = idx / BM; } else { kk = idx % BK; mm = idx / BK; } \\\n"
    "        const int gm = m0 + mm, gk = (k0) + kk;                                           \\\n"
    "        ra[r] = (gm < M && gk < kend) ? A_AT(gm, gk) : 0.0f;                                 \\\n"
    "    }                                                                                     \\\n"
    "    for (int r = 0; r < LB; ++r) {                                                        \\\n"
    "        const int idx = tid + r * NT;                                                     \\\n"
    "        int nn, kk;                                                                       \\\n"
    "        if (TB) { kk = idx % BK; nn = idx / BK; } else { nn = idx % BN; kk = idx / BN; } \\\n"
    "        const int gn = n0 + nn, gk = (k0) + kk;                                           \\\n"
    "        rb[r] = (gn < N && gk < kend) ? B_AT(gk, gn) : 0.0f;                                 \\\n"
    "    }\n"
    "    FETCH(kbeg)\n"
    "    for (int k0 = kbeg; k0 < kend; k0 += BK) {\n"
    "        for (int r = 0; r < LA; ++r) {\n"
    "            const int idx = tid + r * NT;\n"
    "            int mm, kk;\n"
    "            if (TA) { mm = idx % BM; kk = idx / BM; } else { kk = idx % BK; mm = idx / BK; }\n"
    "            As[kk][mm] = ra[r];\n"
    "        }\n"
    "        for (int r = 0; r < LB; ++r) {\n"
    "            const int idx = tid + r * NT;\n"
    "            int nn, kk;\n"
    "            if (TB) { kk = idx % BK; nn = idx / BK; } else { nn = idx % BN; kk = idx / BN; }\n"
    "            Bs[kk][nn] = rb[r];\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        if (k0 + BK < kend) { FETCH(k0 + BK) }\n"
    "        #pragma unroll\n"
    "        for (int kk = 0; kk < BK; ++kk) {\n"
    "            // b[j] = Bs[kk][lx + 16 j]: one block read gives lane lx its 8 values\n"
    "#if TN == 8\n"
    "            const float8 b = as_float8(intel_sub_group_block_read8((local const uint *)&Bs[kk][0]));\n"
    "            const float bv[8] = {b.s0, b.s1, b.s2, b.s3, b.s4, b.s5, b.s6, b.s7};\n"
    "#elif TN == 4\n"
    "            const float4 b = as_float4(intel_sub_group_block_read4((local const uint *)&Bs[kk][0]));\n"
    "            const float bv[4] = {b.s0, b.s1, b.s2, b.s3};\n"
    "#elif TN == 2\n"
    "            const float2 b = as_float2(intel_sub_group_block_read2((local const uint *)&Bs[kk][0]));\n"
    "            const float bv[2] = {b.s0, b.s1};\n"
    "#else\n"
    "            const float bv[1] = {as_float(intel_sub_group_block_read((local const uint *)&Bs[kk][0]))};\n"
    "#endif\n"
    "#if TM == 8\n"
    "            const float8 a = vload8(0, &As[kk][ly * TM]);  // same values in the whole sub-group\n"
    "            const float av[8] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7};\n"
    "#elif TM == 4\n"
    "            const float4 a = vload4(0, &As[kk][ly * TM]);\n"
    "            const float av[4] = {a.s0, a.s1, a.s2, a.s3};\n"
    "#elif TM == 2\n"
    "            const float2 a = vload2(0, &As[kk][ly * TM]);\n"
    "            const float av[2] = {a.s0, a.s1};\n"
    "#else\n"
    "            const float av[1] = {As[kk][ly]};\n"
    "#endif\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < TM; ++i)\n"
    "                #pragma unroll\n"
    "                for (int j = 0; j < TN; ++j) acc[i][j] = fma(av[i], bv[j], acc[i][j]);\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    for (int i = 0; i < TM; ++i) {\n"
    "        const int gm = m0 + ly * TM + i;\n"
    "        if (gm >= M) break;\n"
    "        for (int j = 0; j < TN; ++j) {\n"
    "            const int gn = n0 + lx + j * WX;\n"
    "            if (gn < N) {\n"
    "                global float *o = C + (long)gm * ldc + gn;\n"
    "                float v = alpha * acc[i][j];\n"
    "                if (beta != 0.0f) v = fma(beta, *o, v);\n"
    "                *o = v;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Split-K: C = alpha * sum_s P[s] + beta * C, the sum in split order (deterministic).\n"
    "kernel void ocu_sgemm_reduce(int M, int N, int S, float alpha, float beta, global const float *P,\n"
    "                         global float *C, long ldc)\n"
    "{\n"
    "    const int n = get_global_id(0), m = get_global_id(1);\n"
    "    if (m >= M || n >= N) return;\n"
    "    const long mn = (long)M * N, at = (long)m * N + n;\n"
    "    float v = 0.0f;\n"
    "    for (int s = 0; s < S; ++s) v += P[s * mn + at];\n"
    "    global float *o = C + (long)m * ldc + n;\n"
    "    v *= alpha;\n"
    "    if (beta != 0.0f) v = fma(beta, *o, v);\n"
    "    *o = v;\n"
    "}\n";

/* F16 / BF16 inputs: the XMX engines through cl_intel_subgroup_matrix_multiply_accumulate
   (8x16x16 per instruction, sub-group 16), f32 accumulation, output f32 / f16 / bf16.
   Measured on an Arc Pro B70 at 4096^3: 18 to 38 TFLOP/s by transpose case, against
   about 3 for the translated CUDA kernel. */
static const char k_hgemm_src[] =
    "// XMX (DPAS) GEMM: row-major C[MxN] (f32) = alpha * op(A)[MxK] * op(B)[KxN] + beta * C, A/B f16 or bf16.\n"
    "// TA=0: A stored [M x K]; TA=1: [K x M].  TB=0: B stored [K x N]; TB=1: [N x K].  BF16=1: bfloat16 inputs.\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#ifndef OUT\n"
    "#define OUT 0\n"
    "#endif\n"
    "#define BM 128\n"
    "#define BN 128\n"
    "#define BK 32\n"
    "#define SGM 4                 // sub-groups along M (each 32 rows)\n"
    "#define SGN 2                 // sub-groups along N (each 64 cols)\n"
    "#define NT (16 * SGM * SGN)   // 128 work-items\n"
    "#if BF16\n"
    "#define MAD intel_sub_group_bf16_bf16_matrix_mad_k16\n"
    "#else\n"
    "#define MAD intel_sub_group_f16_f16_matrix_mad_k16\n"
    "#endif\n"
    "#define A_AT(m, k) (TA ? A[(long)(k) * lda + (m)] : A[(long)(m) * lda + (k)])\n"
    "#define B_AT(k, n) (TB ? B[(long)(n) * ldb + (k)] : B[(long)(k) * ldb + (n)])\n"
    "\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(NT, 1, 1)))\n"
    "kernel void KNAME(int M, int N, int K, float alpha, float beta,\n"
    "                  global const ushort *A0, long lda, long sa,\n"
    "                  global const ushort *B0, long ldb, long sb,\n"
    "                  global void *C0v, long ldc, long sc)\n"
    "{\n"
    "    // As: [BK/16][BM][16] halves (8 rows of one k-block are one 8x16 block read)\n"
    "    // Bv: [BN/16][BK/2][16] ints, VNNI: (B[2p][n], B[2p+1][n]) in one int\n"
    "    local ushort As[BK / 16][BM][16];\n"
    "    local uint Bv[BN / 16][BK / 2][16];\n"
    "    const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int sgm = sg % SGM, sgn = sg / SGM;\n"
    "    const int n0 = get_group_id(0) * BN, m0 = get_group_id(1) * BM;\n"
    "    const long bz = get_group_id(2);\n"
    "#if PARR\n"
    "    global const ushort *A = ((global const ushort *global const *)A0)[bz];\n"
    "    global const ushort *B = ((global const ushort *global const *)B0)[bz];\n"
    "#else\n"
    "    global const ushort *A = A0 + bz * sa;\n"
    "    global const ushort *B = B0 + bz * sb;\n"
    "#endif\n"
    "    // OUT: 0 f32, 1 f16, 2 bf16 (round to nearest even)\n"
    "#if PARR\n"
    "    global void *Cb = ((global void *global const *)C0v)[bz];\n"
    "#else\n"
    "    global void *Cb = C0v;\n"
    "#endif\n"
    "#if OUT == 0\n"
    "    global float *C = (global float *)Cb + (PARR ? 0 : bz * sc);\n"
    "#else\n"
    "    global ushort *C = (global ushort *)Cb + (PARR ? 0 : bz * sc);\n"
    "#endif\n"
    "    float8 acc[4][4];\n"
    "    for (int i = 0; i < 4; ++i)\n"
    "        for (int j = 0; j < 4; ++j) acc[i][j] = (float8)0.0f;\n"
    "\n"
    "    // Global -> registers (8 values per load, 16 bytes) -> local memory. Each work-item moves\n"
    "    // 4 groups of 8 A values and 2 x (8 B values of two k rows) per k-step of 32.\n"
    "    ushort8 ra[4];\n"
    "    ushort8 rb[4];\n"
    "#define LOAD_A(k0)                                                                              \\\n"
    "    for (int r = 0; r < 4; ++r) {                                                               \\\n"
    "        const int idx = tid + r * NT; /* 512 groups of 8 */                                     \\\n"
    "        int mm, kk; /* first element; the 8 run along k (TA=0) or along m (TA=1) */             \\\n"
    "        if (TA) { mm = (idx % (BM / 8)) * 8; kk = idx / (BM / 8); } else { kk = (idx % (BK / 8)) * 8; mm = idx / (BK / 8); } \\\n"
    "        const int gm = m0 + mm, gk = (k0) + kk;                                                 \\\n"
    "        global const ushort *p = TA ? A + (long)gk * lda + gm : A + (long)gm * lda + gk;        \\\n"
    "        const bool full = TA ? (gk < K && gm + 7 < M) : (gm < M && gk + 7 < K);                 \\\n"
    "        if (full && ((((ulong)p) & 15) == 0)) ra[r] = vload8(0, p);                             \\\n"
    "        else {                                                                                  \\\n"
    "            ushort t[8];                                                                        \\\n"
    "            for (int e = 0; e < 8; ++e) {                                                       \\\n"
    "                const int em = TA ? gm + e : gm, ek = TA ? gk : gk + e;                         \\\n"
    "                t[e] = (em < M && ek < K) ? A_AT(em, ek) : (ushort)0;                           \\\n"
    "            }                                                                                   \\\n"
    "            ra[r] = (ushort8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);                  \\\n"
    "        }                                                                                       \\\n"
    "    }\n"
    "#define LOAD_B(k0)                                                                              \\\n"
    "    for (int r = 0; r < 4; ++r) {                                                               \\\n"
    "        const int idx = tid + r * NT; /* 512 groups of 8 */                                     \\\n"
    "        int nn, kk;                                                                             \\\n"
    "        if (TB) { kk = (idx % (BK / 8)) * 8; nn = idx / (BK / 8); } else { nn = (idx % (BN / 8)) * 8; kk = idx / (BN / 8); } \\\n"
    "        const int gn = n0 + nn, gk = (k0) + kk;                                                 \\\n"
    "        global const ushort *p = TB ? B + (long)gn * ldb + gk : B + (long)gk * ldb + gn;        \\\n"
    "        const bool full = TB ? (gn < N && gk + 7 < K) : (gk < K && gn + 7 < N);                 \\\n"
    "        if (full && ((((ulong)p) & 15) == 0)) rb[r] = vload8(0, p);                             \\\n"
    "        else {                                                                                  \\\n"
    "            ushort t[8];                                                                        \\\n"
    "            for (int e = 0; e < 8; ++e) {                                                       \\\n"
    "                const int en = TB ? gn : gn + e, ek = TB ? gk + e : gk;                         \\\n"
    "                t[e] = (en < N && ek < K) ? B_AT(ek, en) : (ushort)0;                           \\\n"
    "            }                                                                                   \\\n"
    "            rb[r] = (ushort8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);                  \\\n"
    "        }                                                                                       \\\n"
    "    }\n"
    "    LOAD_A(0)\n"
    "    LOAD_B(0)\n"
    "    for (int k0 = 0; k0 < K; k0 += BK) {\n"
    "        for (int r = 0; r < 4; ++r) {\n"
    "            const int idx = tid + r * NT;\n"
    "            const ushort v[8] = {ra[r].s0, ra[r].s1, ra[r].s2, ra[r].s3, ra[r].s4, ra[r].s5, ra[r].s6, ra[r].s7};\n"
    "            if (TA) {\n"
    "                const int mm = (idx % (BM / 8)) * 8, kk = idx / (BM / 8);\n"
    "                for (int e = 0; e < 8; ++e) As[kk / 16][mm + e][kk % 16] = v[e];\n"
    "            } else {\n"
    "                const int kk = (idx % (BK / 8)) * 8, mm = idx / (BK / 8);\n"
    "                vstore8(ra[r], 0, &As[kk / 16][mm][kk % 16]);\n"
    "            }\n"
    "        }\n"
    "        if (TB) {\n"
    "            // 8 consecutive k of one column n: pairs (k, k+1) -> 4 VNNI ints of column n\n"
    "            for (int r = 0; r < 4; ++r) {\n"
    "                const int idx = tid + r * NT;\n"
    "                const int kk = (idx % (BK / 8)) * 8, nn = idx / (BK / 8);\n"
    "                const ushort v[8] = {rb[r].s0, rb[r].s1, rb[r].s2, rb[r].s3, rb[r].s4, rb[r].s5, rb[r].s6, rb[r].s7};\n"
    "                for (int e = 0; e < 4; ++e) Bv[nn / 16][kk / 2 + e][nn % 16] = (uint)v[2 * e] | ((uint)v[2 * e + 1] << 16);\n"
    "            }\n"
    "        } else {\n"
    "            // row k (even) and row k+1 come from two different groups: use local memory staging\n"
    "            // through the half-precision tile, then pack (simple, conflict-free enough)\n"
    "            for (int r = 0; r < 4; ++r) {\n"
    "                const int idx = tid + r * NT;\n"
    "                const int nn = (idx % (BN / 8)) * 8, kk = idx / (BN / 8);\n"
    "                const ushort v[8] = {rb[r].s0, rb[r].s1, rb[r].s2, rb[r].s3, rb[r].s4, rb[r].s5, rb[r].s6, rb[r].s7};\n"
    "                local ushort *bh = (local ushort *)&Bv[0][0][0];\n"
    "                // ushort view: Bv[nb][kp][n16] = halves [nb][kp][n16][2]; this row's half is (kk & 1)\n"
    "                for (int e = 0; e < 8; ++e) bh[((((nn + e) / 16) * (BK / 2) + kk / 2) * 16 + (nn + e) % 16) * 2 + (kk & 1)] = v[e];\n"
    "            }\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        if (k0 + BK < K) { LOAD_A(k0 + BK) LOAD_B(k0 + BK) }\n"
    "        #pragma unroll\n"
    "        for (int kb = 0; kb < BK / 16; ++kb) {\n"
    "            short8 a[4];\n"
    "            int8 b[4];\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < 4; ++i)\n"
    "                a[i] = as_short8(intel_sub_group_block_read_us8(&As[kb][sgm * 32 + i * 8][0]));\n"
    "            #pragma unroll\n"
    "            for (int j = 0; j < 4; ++j)\n"
    "                b[j] = as_int8(intel_sub_group_block_read8(&Bv[sgn * 4 + j][kb * 8][0]));\n"
    "            #pragma unroll\n"
    "            for (int i = 0; i < 4; ++i)\n"
    "                #pragma unroll\n"
    "                for (int j = 0; j < 4; ++j) acc[i][j] = MAD(a[i], b[j], acc[i][j]);\n"
    "        }\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    #pragma unroll\n"
    "    for (int i = 0; i < 4; ++i) {\n"
    "        #pragma unroll\n"
    "        for (int j = 0; j < 4; ++j) {\n"
    "            const int gn = n0 + sgn * 64 + j * 16 + lane;\n"
    "            const float v8[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3,\n"
    "                                 acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7};\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int gm = m0 + sgm * 32 + i * 8 + r;\n"
    "                if (gm < M && gn < N) {\n"
    "                    const long at = (long)gm * ldc + gn;\n"
    "                    float v = alpha * v8[r];\n"
    "#if OUT == 0\n"
    "                    if (beta != 0.0f) v = fma(beta, C[at], v);\n"
    "                    C[at] = v;\n"
    "#elif OUT == 1\n"
    "                    if (beta != 0.0f) v = fma(beta, vload_half(at, (global const half *)C), v);\n"
    "                    vstore_half_rte(v, at, (global half *)C);\n"
    "#else\n"
    "                    if (beta != 0.0f) v = fma(beta, as_float((uint)C[at] << 16), v);\n"
    "                    uint u = as_uint(v);\n"
    "                    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u); /* RNE */\n"
    "                    else if (u & 0x007fffffu) u |= 0x00400000u;                              /* quiet NaN */\n"
    "                    C[at] = (ushort)(u >> 16);\n"
    "#endif\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char k_hgemm4_src[] =
    "// XMX GEMM with 2D block loads (Xe2, cl_intel_subgroup_2d_block_io): no shared memory; the\n"
    "// hardware reads A tiles in DPAS layout and B ([N x K] rows) transposed into VNNI pairs.\n"
    "// Row-major C[MxN] = alpha * A[MxK] * op(B) + beta * C; TB=1: B is [N x K] (op = transpose), TB=0: B is\n"
    "// [K x N], read with the hardware's VNNI transform. Conditions (checked by the host): K, lda, ldb\n"
    "// multiples of 8; A, B (and batch strides) 64-byte aligned; K >= 32 (TB=0: N >= 32, even).\n"
    "// Split-K: z = batch * S + slice; a slice's k range is clipped by the block reads' surface size\n"
    "// (reads outside it return 0), and its partial sums go to C at slice offset (the host reduces).\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#define TM 32\n"
    "#define TN 64\n"
    "#define WM (SGM * TM)\n"
    "#define WN (SGN * TN)\n"
    "#if BF16\n"
    "#define MAD intel_sub_group_bf16_bf16_matrix_mad_k16\n"
    "#else\n"
    "#define MAD intel_sub_group_f16_f16_matrix_mad_k16\n"
    "#endif\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGM * SGN, 1, 1)))\n"
    "kernel void ocu_hgemm4(int M, int N, int K, float alpha, float beta,\n"
    "                       global const ushort *A0, long lda, long sa,\n"
    "                       global const ushort *B0, long ldb, long sb,\n"
    "                       global void *C0v, long ldc, long sc, int S, int kc)\n"
    "{\n"
    "    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int sgm = sg % SGM, sgn = sg / SGM;\n"
    "    const int m0 = get_group_id(1) * WM + sgm * TM, n0 = get_group_id(0) * WN + sgn * TN;\n"
    "    const long bz = get_group_id(2) / S;\n"
    "    const int ks = (int)(get_group_id(2) % S);\n"
    "    const int kbeg = ks * kc, kend = min(K, kbeg + kc);\n"
    "    global const ushort *A = A0 + bz * sa;\n"
    "    global const ushort *B = B0 + bz * sb;\n"
    "#if OUT == 0\n"
    "    global float *C = (global float *)C0v + (S > 1 ? (long)get_group_id(2) : bz) * sc;\n"
    "#else\n"
    "    global ushort *C = (global ushort *)C0v + bz * sc;\n"
    "#endif\n"
    "    const int wA = kend * 2, pA = (int)lda * 2, pB = (int)ldb * 2;\n"
    "#if TB\n"
    "    const int wB = kend * 2, hB = N;\n"
    "#else\n"
    "    const int wB = N * 2, hB = kend;\n"
    "#endif\n"
    "    float8 acc[4][4];\n"
    "    for (int i = 0; i < 4; ++i)\n"
    "        for (int j = 0; j < 4; ++j) acc[i][j] = (float8)0.0f;\n"
    "    for (int k0 = kbeg; k0 < kend; k0 += 16) {\n"
    "        ushort8 a[4];\n"
    "        uint8 b[4];\n"
    "        intel_sub_group_2d_block_read_16b_32r16x1c((global void *)A, wA, M, pA, (int2)(k0, m0), (private ushort *)a);\n"
    "#if TB\n"
    "        /* 32 rows per transposed read: lane l gets rows l and l + 16 interleaved (two B tiles) */\n"
    "        for (int j = 0; j < 4; j += 2) {\n"
    "            uint16 t;\n"
    "            intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)B, wB, hB, pB, (int2)(k0 / 2, n0 + 16 * j),\n"
    "                                                                (private uint *)&t);\n"
    "            b[j] = t.even;\n"
    "            b[j + 1] = t.odd;\n"
    "        }\n"
    "#else\n"
    "        for (int j = 0; j < 4; ++j)\n"
    "            intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void *)B, wB, hB, pB, (int2)(n0 + 16 * j, k0),\n"
    "                                                                 (private uint *)&b[j]);\n"
    "#endif\n"
    "        intel_sub_group_2d_block_prefetch_16b_32r16x1c((global void *)A, wA, M, pA, (int2)(k0 + 32, m0));\n"
    "#if TB\n"
    "        intel_sub_group_2d_block_prefetch_16b_32r16x1c((global void *)B, wB, hB, pB, (int2)(k0 + 32, n0));\n"
    "        intel_sub_group_2d_block_prefetch_16b_32r16x1c((global void *)B, wB, hB, pB, (int2)(k0 + 32, n0 + 32));\n"
    "#else\n"
    "        intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void *)B, wB, hB, pB, (int2)(n0, k0 + 32));\n"
    "        intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void *)B, wB, hB, pB, (int2)(n0 + 32, k0 + 32));\n"
    "#endif\n"
    "        for (int i = 0; i < 4; ++i)\n"
    "            for (int j = 0; j < 4; ++j) acc[i][j] = MAD(as_short8(a[i]), as_int8(b[j]), acc[i][j]);\n"
    "    }\n"
    "    for (int i = 0; i < 4; ++i)\n"
    "        for (int j = 0; j < 4; ++j) {\n"
    "            const int gn = n0 + 16 * j + lane;\n"
    "            const float v8[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3,\n"
    "                                 acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7};\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int gm = m0 + 8 * i + r;\n"
    "                if (gm < M && gn < N) {\n"
    "                    const long at = (long)gm * ldc + gn;\n"
    "                    float v = alpha * v8[r];\n"
    "#if OUT == 0\n"
    "                    if (beta != 0.0f) v = fma(beta, C[at], v);\n"
    "                    C[at] = v;\n"
    "#elif OUT == 1\n"
    "                    if (beta != 0.0f) v = fma(beta, vload_half(at, (global const half *)C), v);\n"
    "                    vstore_half_rte(v, at, (global half *)C);\n"
    "#else\n"
    "                    if (beta != 0.0f) v = fma(beta, as_float((uint)C[at] << 16), v);\n"
    "                    uint u = as_uint(v);\n"
    "                    if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);\n"
    "                    else if (u & 0x007fffffu) u |= 0x00400000u;\n"
    "                    C[at] = (ushort)(u >> 16);\n"
    "#endif\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "}\n"
    "#if TB && defined(SWAP)\n"
    "// TB=1, computed as C^T = B A^T: B ([N x K], the weights) is DPAS's A operand, read with plain 2D block\n"
    "// reads; A is the B operand, one 32-row transposed read giving two 16-column tiles (lane l: rows l and\n"
    "// l + 16 interleaved). A sub-group owns 64 n x 32 m; the 16 sub-groups of a work-group share the same\n"
    "// 64 rows of B and cover 512 m, so for M <= 512 every B tile is read by one work-group only.\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGM * SGN, 1, 1)))\n"
    "kernel void ocu_hgemm4s(int M, int N, int K, float alpha, float beta,\n"
    "                        global const ushort *A0, long lda, long sa,\n"
    "                        global const ushort *B0, long ldb, long sb,\n"
    "                        global void *C0v, long ldc, long sc, int S, int kc)\n"
    "{\n"
    "    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int n0 = get_group_id(0) * 64 * SGN + (sg / SGM) * 64, m0 = get_group_id(1) * 32 * SGM + (sg % SGM) * 32;\n"
    "    const long bz = get_group_id(2) / S;\n"
    "    const int ks = (int)(get_group_id(2) % S);\n"
    "    const int kbeg = ks * kc, kend = min(K, kbeg + kc);\n"
    "    global const ushort *A = A0 + bz * sa;\n"
    "    global const ushort *B = B0 + bz * sb;\n"
    "#if OUT == 0\n"
    "    global float *C = (global float *)C0v + (S > 1 ? (long)get_group_id(2) : bz) * sc;\n"
    "#else\n"
    "    global ushort *C = (global ushort *)C0v + bz * sc;\n"
    "#endif\n"
    "    const int w = kend * 2, pA = (int)lda * 2, pB = (int)ldb * 2;\n"
    "    float8 acc[8][2];\n"
    "    for (int i = 0; i < 8; ++i) { acc[i][0] = (float8)0.0f; acc[i][1] = (float8)0.0f; }\n"
    "    for (int k0 = kbeg; k0 < kend; k0 += 16) {\n"
    "        ushort8 a[8];\n"
    "        intel_sub_group_2d_block_read_16b_32r16x1c((global void *)B, w, N, pB, (int2)(k0, n0), (private ushort *)&a[0]);\n"
    "        intel_sub_group_2d_block_read_16b_32r16x1c((global void *)B, w, N, pB, (int2)(k0, n0 + 32), (private ushort *)&a[4]);\n"
    "        uint16 t;\n"
    "        intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)A, w, M, pA, (int2)(k0 / 2, m0), (private uint *)&t);\n"
    "        const int8 b0 = as_int8(t.even), b1 = as_int8(t.odd);\n"
    "        for (int i = 0; i < 8; ++i) {\n"
    "            acc[i][0] = MAD(as_short8(a[i]), b0, acc[i][0]);\n"
    "            acc[i][1] = MAD(as_short8(a[i]), b1, acc[i][1]);\n"
    "        }\n"
    "    }\n"
    "    for (int j = 0; j < 2; ++j) {\n"
    "        const int gm = m0 + 16 * j + lane;\n"
    "        if (gm >= M) continue;\n"
    "        for (int i = 0; i < 8; ++i) {\n"
    "            const int n = n0 + 8 * i;\n"
    "            const float v8[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3,\n"
    "                                 acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7};\n"
    "#if OUT == 0\n"
    "            if (beta == 0.0f && n + 8 <= N && ((ldc | n) & 3) == 0) {\n"
    "                vstore8(alpha * acc[i][j], 0, C + (long)gm * ldc + n);\n"
    "                continue;\n"
    "            }\n"
    "#endif\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int gn = n + r;\n"
    "                if (gn >= N) break;\n"
    "                const long at = (long)gm * ldc + gn;\n"
    "                float v = alpha * v8[r];\n"
    "#if OUT == 0\n"
    "                if (beta != 0.0f) v = fma(beta, C[at], v);\n"
    "                C[at] = v;\n"
    "#elif OUT == 1\n"
    "                if (beta != 0.0f) v = fma(beta, vload_half(at, (global const half *)C), v);\n"
    "                vstore_half_rte(v, at, (global half *)C);\n"
    "#else\n"
    "                if (beta != 0.0f) v = fma(beta, as_float((uint)C[at] << 16), v);\n"
    "                uint u = as_uint(v);\n"
    "                if ((u & 0x7f800000u) != 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);\n"
    "                else if (u & 0x007fffffu) u |= 0x00400000u;\n"
    "                C[at] = (ushort)(u >> 16);\n"
    "#endif\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "#endif\n"
;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static const char k_nf4_src[] =
    "// Fused NF4 GEMM on XMX (cl_intel_subgroup_2d_block_io): C[M,N] (f32) = A[M,K] (bf16) * W[N,K]^T + beta * C,\n"
    "// W in bitsandbytes' NF4 layout: row-major, two values per byte (first in the high nibble), one f32\n"
    "// absmax per 64 consecutive values of a row (K % 64 == 0). A sub-group owns 64 rows x 16 columns;\n"
    "// per 64 k, one transposed 2D block read gives each lane its row of W (32 bytes); a byte is two\n"
    "// consecutive k, i.e. one VNNI pair, looked up in a 256-entry table of bf16 code pairs. The scale is\n"
    "// per output column and 64-k block, so the DPAS runs on the unscaled codes and the accumulator is\n"
    "// kept in units of the current block's scale (times s_prev / s_new between blocks, s at the end).\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#define TMI 8\n"
    "#define SGM 2\n"
    "#define SGN 4\n"
    "#define SM (8 * TMI)\n"
    "#define WM (SM * SGM)\n"
    "#define WN (16 * SGN)\n"
    "#define NTH (16 * SGM * SGN)\n"
    "constant float NF4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,\n"
    "    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f, 0.07958029955625534f,\n"
    "    0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f, 0.44070982933044434f,\n"
    "    0.5626170039176941f, 0.7229568362236023f, 1.0f};\n"
    "inline uint bf16_rne(float f) { uint u = as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(NTH, 1, 1)))\n"
    "kernel void ocu_nf4_gemm(int M, int N, int K, global const ushort *A, int lda, global const uchar *W,\n"
    "                         global const float *absmax, global float *C, int ldc, float beta)\n"
    "{\n"
    "    local uint lut[256];\n"
    "    for (int i = get_local_id(0); i < 256; i += NTH) lut[i] = bf16_rne(NF4[i >> 4]) | (bf16_rne(NF4[i & 15]) << 16);\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int sgm = sg % SGM, sgn = sg / SGM;\n"
    "    const int m0 = get_group_id(1) * WM + sgm * SM, n0 = get_group_id(0) * WN + sgn * 16;\n"
    "    const int wB = K / 2, kb = K / 64, n = n0 + lane;\n"
    "    float8 acc[TMI];\n"
    "    for (int i = 0; i < TMI; ++i) acc[i] = (float8)0.0f;\n"
    "    float sp = 1.0f;\n"
    "    for (int k0 = 0; k0 < K; k0 += 64) {\n"
    "        uint8 q;\n"
    "        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)W, wB, N, wB, (int2)(k0 / 8, n0), (private uint *)&q);\n"
    "        intel_sub_group_2d_block_prefetch_32b_16r8x1c((global void *)W, wB, N, wB, (int2)(k0 / 8 + 8, n0));\n"
    "        const float sn = n < N ? absmax[n * kb + k0 / 64] : 0.0f;\n"
    "        const int zero = sn == 0.0f;\n"
    "        const float snew = zero ? sp : sn;\n"
    "        const float r = sp / snew;\n"
    "        if (sub_group_any(r != 1.0f))\n"
    "            for (int i = 0; i < TMI; ++i) acc[i] *= r;\n"
    "        sp = snew;\n"
    "        const uint w[8] = {q.s0, q.s1, q.s2, q.s3, q.s4, q.s5, q.s6, q.s7};\n"
    "        for (int s = 0; s < 4; ++s) {\n"
    "            ushort8 a[TMI];\n"
    "            for (int i = 0; i < TMI; i += 4)\n"
    "                intel_sub_group_2d_block_read_16b_32r16x1c((global void *)A, K * 2, M, lda * 2, (int2)(k0 + 16 * s, m0 + 8 * i), (private ushort *)&a[i]);\n"
    "            const uint w0 = w[2 * s], w1 = w[2 * s + 1];\n"
    "            int8 b = (int8)(lut[w0 & 255u], lut[(w0 >> 8) & 255u], lut[(w0 >> 16) & 255u], lut[w0 >> 24],\n"
    "                            lut[w1 & 255u], lut[(w1 >> 8) & 255u], lut[(w1 >> 16) & 255u], lut[w1 >> 24]);\n"
    "            if (zero) b = (int8)0;\n"
    "            for (int i = 0; i < TMI; ++i) acc[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a[i]), b, acc[i]);\n"
    "        }\n"
    "    }\n"
    "    for (int i = 0; i < TMI; ++i) {\n"
    "        const float8 v = acc[i] * sp;\n"
    "        const float v8[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};\n"
    "        for (int r = 0; r < 8; ++r) {\n"
    "            const int gm = m0 + 8 * i + r;\n"
    "            if (gm < M && n < N) {\n"
    "                global float *o = C + (size_t)gm * ldc + n;\n"
    "                *o = beta == 0.0f ? v8[r] : fma(beta, *o, v8[r]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
;

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif
static const char k_q4kmoe_src[] =
    "// Grouped (mixture-of-experts) GEMM with GGML Q4_K weights on XMX: for expert e and rows r in\n"
    "// [idx[e], idx[e+1]), C[idx[E+1+r], n] = sum_k A[r,k] (f16) * dequant(W_e)[n,k], f32 accumulation.\n"
    "// One sub-group: 16 output columns (one per lane: the lane walks its column's Q4_K blocks and turns\n"
    "// 16 k at a time into binary16 VNNI pairs, q * (d*scale) - dmin*min) by up to 32 rows of the expert\n"
    "// (8-row DPAS tiles; the rows' A comes in by one 2D block read, rows past the expert's are computed\n"
    "// and dropped). Work-group: SGN sub-groups side by side; grid: column blocks x experts.\n"
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "inline void ocu_sm_k4(int j, global const uchar *q, uchar *d, uchar *m)\n"
    "{\n"
    "    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }\n"
    "    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }\n"
    "}\n"
    "// two small integers (bits 0-4 and 16-20 of x) -> half2: 0x6400 | q is the half 1024 + q\n"
    "inline half2 ocu_nib2(uint x) { return as_half2((x & 0x001F001Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h); }\n"
    "#ifndef QT\n"
    "#define QT 4\n"
    "#endif\n"
    "#if QT == 5\n"
    "#define QBLK 176\n"
    "#define QS_OFF 48\n"
    "#else\n"
    "#define QBLK 144\n"
    "#define QS_OFF 16\n"
    "#endif\n"
    "// 16 k of one column: qv = 16 bytes of 4-bit values, hv = the matching 16 high-bit bytes (Q5_K), hb = their bit\n"
    "inline int8 ocu_dq16(uint4 qv, uint4 hv, int hb, int hi, half2 scv, half2 mnv)\n"
    "{\n"
    "    const uint qw[4] = {qv.x, qv.y, qv.z, qv.w};\n"
    "    const uint hw4[4] = {hv.x, hv.y, hv.z, hv.w};\n"
    "    uint t[8];\n"
    "    for (int i = 0; i < 4; ++i) {\n"
    "        const uint w = qw[i] >> (4 * hi);\n"
    "#if QT == 5\n"
    "        const uint hs = hw4[i] >> hb;            // bit 0 of each byte: the fifth bit\n"
    "        const uint h01 = ((hs & 1u) << 4) | ((hs & 0x100u) << 12), h23 = ((hs & 0x10000u) >> 12) | ((hs & 0x1000000u) >> 4);\n"
    "#else\n"
    "        const uint h01 = 0, h23 = 0;\n"
    "#endif\n"
    "        t[2 * i] = as_uint(fma(ocu_nib2((w & 0xFu) | ((w & 0xF00u) << 8) | h01), scv, -mnv));\n"
    "        t[2 * i + 1] = as_uint(fma(ocu_nib2(((w >> 16) & 0xFu) | ((w >> 8) & 0xF0000u) | h23), scv, -mnv));\n"
    "    }\n"
    "    return as_int8((uint8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]));\n"
    "}\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGN, 1, 1)))\n"
    "kernel void ocu_q4k_moe(int N, int K, int E, int R, global const half *A, int lda, global const uchar *W,\n"
    "                        long w_expert_bytes, global const int *idx, global float *C, int ldc, int Crows)\n"
    "{\n"
    "    const int e = get_group_id(1), lane = get_sub_group_local_id(), sg = get_sub_group_id();\n"
    "    const int n = (get_group_id(0) * SGN + sg) * 16 + lane;\n"
    "    // grid z: Z work-groups share an expert's rows in 32-row chunks (chunk z, z + Z, ...), so experts with\n"
    "    // many rows spread over the GPU\n"
    "    const int rb = idx[e], re = idx[e + 1], z = get_group_id(2), Z = get_num_groups(2);\n"
    "    if (rb + 32 * z >= re) return;\n"
    "    global const int *dst_row = idx + E + 1;\n"
    "    const int nb = K / 256;\n"
    "    global const uchar *Wn = W + (long)e * w_expert_bytes + (long)min(n, N - 1) * nb * QBLK;\n"
    "    for (int m0 = rb + 32 * z; m0 < re; m0 += 32 * Z) {\n"
    "        const int r1 = min(re, m0 + 32);\n"
    "        const int tiles = min(4, (r1 - m0 + 7) / 8);\n"
    "        float8 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;\n"
    "        for (int b = 0; b < nb; ++b) {\n"
    "            global const uchar *blk = Wn + b * QBLK;\n"
    "#if QT == 5\n"
    "            const uint4 ha = vload4(0, (global const uint *)(blk + 16)), hbv = vload4(0, (global const uint *)(blk + 32));\n"
    "#else\n"
    "            const uint4 ha = 0, hbv = 0;\n"
    "#endif\n"
    "            const float d = vload_half(0, (global const half *)blk), dmin = vload_half(1, (global const half *)blk);\n"
    "            for (int j = 0; j < 4; ++j) {\n"
    "                uchar s0, mn0, s1, mn1;\n"
    "                ocu_sm_k4(2 * j, blk + 4, &s0, &mn0); ocu_sm_k4(2 * j + 1, blk + 4, &s1, &mn1);\n"
    "                const uint4 qa = vload4(0, (global const uint *)(blk + QS_OFF + 32 * j));\n"
    "                const uint4 qb = vload4(0, (global const uint *)(blk + QS_OFF + 16 + 32 * j));\n"
    "                for (int s = 0; s < 4; ++s) {\n"
    "                    const int hi = s >> 1, part = s & 1;\n"
    "                    const half2 scv = (half2)(half)(d * (hi ? s1 : s0)), mnv = (half2)(half)(dmin * (hi ? mn1 : mn0));\n"
    "                    const int8 bv = ocu_dq16(part ? qb : qa, part ? hbv : ha, 2 * j + hi, hi, scv, mnv);\n"
    "                    const int k0 = b * 256 + 64 * j + 32 * hi + 16 * part;\n"
    "                    ushort8 a[4];\n"
    "                    intel_sub_group_2d_block_read_16b_32r16x1c((global void *)A, K * 2, R, lda * 2, (int2)(k0, m0), (private ushort *)a);\n"
    "                    acc0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[0]), bv, acc0);\n"
    "                    if (tiles > 1) acc1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[1]), bv, acc1);\n"
    "                    if (tiles > 2) acc2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[2]), bv, acc2);\n"
    "                    if (tiles > 3) acc3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[3]), bv, acc3);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        const float8 accs[4] = {acc0, acc1, acc2, acc3};\n"
    "        for (int t = 0; t < tiles; ++t) {\n"
    "            const float v[8] = {accs[t].s0, accs[t].s1, accs[t].s2, accs[t].s3, accs[t].s4, accs[t].s5, accs[t].s6, accs[t].s7};\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int row = m0 + 8 * t + r;\n"
    "                if (row < r1 && n < N) { const int dr = dst_row[row]; if (dr >= 0 && dr < Crows) C[(long)dr * ldc + n] = v[r]; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#define OCU_Q4KMOE_SGN 8

/* The same grouped product for GGML's IQ2_S (QT 22, 82-byte blocks) and IQ3_S (QT 21, 110-byte blocks).
   Their values come from a codebook, which the caller puts after idx (IQ2_S: 1024 x 8 bytes, IQ3_S: 512 x 4
   bytes); the kernel only knows the block layout. Blocks are 2-byte aligned: byte loads. */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif
static const char k_iqmoe_src[] =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "#if QT == 22\n"
    "#define QBLK 82\n"
    "#else\n"
    "#define QBLK 110\n"
    "#endif\n"
    "// two codebook bytes (bits 0-7 of g0, g1) and their sign bits -> one VNNI word (half2), times sc\n"
    "inline uint ocu_g2(uint g0, uint g1, uint s0, uint s1, half sc)\n"
    "{\n"
    "    half2 v = as_half2(((g0 & 0xFFu) | ((g1 & 0xFFu) << 16)) | 0x64006400u) - (half2)(1024.0h, 1024.0h);\n"
    "    v *= (half2)(sc, sc);\n"
    "    return as_uint(v) ^ ((s0 << 15) | (s1 << 31));\n"
    "}\n"
    "// 8 values (two words of codebook bytes lo, hi) with their 8 sign bits -> 4 VNNI words at t\n"
    "inline void ocu_g8(uint lo, uint hi, uint sg, half sc, uint *t)\n"
    "{\n"
    "    t[0] = ocu_g2(lo, lo >> 8, sg & 1u, (sg >> 1) & 1u, sc);\n"
    "    t[1] = ocu_g2(lo >> 16, lo >> 24, (sg >> 2) & 1u, (sg >> 3) & 1u, sc);\n"
    "    t[2] = ocu_g2(hi, hi >> 8, (sg >> 4) & 1u, (sg >> 5) & 1u, sc);\n"
    "    t[3] = ocu_g2(hi >> 16, hi >> 24, (sg >> 6) & 1u, (sg >> 7) & 1u, sc);\n"
    "}\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGN, 1, 1)))\n"
    "kernel void ocu_iq_moe(int N, int K, int E, int R, global const half *A, int lda, global const uchar *W,\n"
    "                       long w_expert_bytes, global const int *idx, global float *C, int ldc, int Crows)\n"
    "{\n"
    "    const int e = get_group_id(1), lane = get_sub_group_local_id(), sg = get_sub_group_id();\n"
    "    const int n = (get_group_id(0) * SGN + sg) * 16 + lane;\n"
    "    const int rb = idx[e], re = idx[e + 1], z = get_group_id(2), Z = get_num_groups(2);\n"
    "    if (rb + 32 * z >= re) return;\n"
    "    global const int *dst_row = idx + E + 1;\n"
    "    global const uint *grid = (global const uint *)(idx + E + 1 + R);\n"
    "    const int nb = K / 256;\n"
    "    global const uchar *Wn = W + (long)e * w_expert_bytes + (long)min(n, N - 1) * nb * QBLK;\n"
    "    for (int m0 = rb + 32 * z; m0 < re; m0 += 32 * Z) {\n"
    "        const int r1 = min(re, m0 + 32);\n"
    "        const int tiles = min(4, (r1 - m0 + 7) / 8);\n"
    "        float8 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;\n"
    "        for (int b = 0; b < nb; ++b) {\n"
    "            global const uchar *blk = Wn + b * QBLK;\n"
    "            const float d = vload_half(0, (global const half *)blk);\n"
    "            for (int st = 0; st < 16; ++st) {       // 16 k: half of a 32-value sub-block, two groups of 8\n"
    "                const int ib32 = st >> 1, l0 = 2 * (st & 1);\n"
    "                uint t[8];\n"
    "#if QT == 22\n"
    "                // IQ2_S: qs[32] index low bits, signs[32], qh[8] index high bits, scales[8] (two 4-bit per sub-block)\n"
    "                const uint scb = blk[74 + ib32];\n"
    "                const half sc = (half)(d * (0.5f + (float)((st & 1) ? scb >> 4 : scb & 15u)) * 0.25f);\n"
    "                const uint qh = blk[66 + ib32];\n"
    "                for (int g = 0; g < 2; ++g) {\n"
    "                    const int l = l0 + g;\n"
    "                    const uint gi = blk[2 + 4 * ib32 + l] | ((qh << (8 - 2 * l)) & 0x300u);\n"
    "                    ocu_g8(grid[2 * gi], grid[2 * gi + 1], blk[2 + 32 + 4 * ib32 + l], sc, t + 4 * g);\n"
    "                }\n"
    "#else\n"
    "                // IQ3_S: qs[64], qh[8], signs[32], scales[4] (two 4-bit per pair of sub-blocks)\n"
    "                const uint scb = blk[106 + ib32 / 2];\n"
    "                const half sc = (half)(d * (float)(1 + 2 * (int)((ib32 & 1) ? scb >> 4 : scb & 15u)));\n"
    "                const uint qh = blk[66 + ib32];\n"
    "                for (int g = 0; g < 2; ++g) {\n"
    "                    const int l = l0 + g;\n"
    "                    const uint i1 = blk[2 + 8 * ib32 + 2 * l] | ((qh << (8 - 2 * l)) & 256u);\n"
    "                    const uint i2 = blk[2 + 8 * ib32 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);\n"
    "                    ocu_g8(grid[i1], grid[i2], blk[74 + 4 * ib32 + l], sc, t + 4 * g);\n"
    "                }\n"
    "#endif\n"
    "                const int8 bv = as_int8((uint8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]));\n"
    "                const int k0 = b * 256 + 16 * st;\n"
    "                ushort8 a[4];\n"
    "                intel_sub_group_2d_block_read_16b_32r16x1c((global void *)A, K * 2, R, lda * 2, (int2)(k0, m0), (private ushort *)a);\n"
    "                acc0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[0]), bv, acc0);\n"
    "                if (tiles > 1) acc1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[1]), bv, acc1);\n"
    "                if (tiles > 2) acc2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[2]), bv, acc2);\n"
    "                if (tiles > 3) acc3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[3]), bv, acc3);\n"
    "            }\n"
    "        }\n"
    "        const float8 accs[4] = {acc0, acc1, acc2, acc3};\n"
    "        for (int t2 = 0; t2 < tiles; ++t2) {\n"
    "            const float v[8] = {accs[t2].s0, accs[t2].s1, accs[t2].s2, accs[t2].s3, accs[t2].s4, accs[t2].s5, accs[t2].s6, accs[t2].s7};\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int row = m0 + 8 * t2 + r;\n"
    "                if (row < r1 && n < N) { const int dr = dst_row[row]; if (dr >= 0 && dr < Crows) C[(long)dr * ldc + n] = v[r]; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif
/* Dense C[M, N] (f32) = A[M, K] (f16) * dequant(W)[N, K]^T, W rows of GGML quantised blocks (QT: 8 q8_0, 4 Q4_K,
   5 Q5_K, 6 Q6_K, 44 IQ4_XS, 40 IQ4_NL). Swapped like ocu_hgemm4s (the weights are DPAS's A operand): a work-group
   is 64 weight rows x 512 rows of A. Per k-stage of 64 the work-group dequantises its 64 x 64 weights once into
   local memory (double buffered); each of its 16 sub-groups multiplies them with 32 rows of A read by 2D
   transposed block reads; split-K over grid z when there are few work-groups. Arc Pro B70, q8_0, M 512: N 8192 K 2048 264 us (the f16 GEMM alone 251, plus 100-150 us
   to dequantise first). */
static const char k_q8gemm_src[] =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "#define SGM 16\n"
    "#define NT (16 * SGM)\n"
    "#define BK 64\n"
    "#if QT == 8\n"
    "#define BS 34\n"
    "#define BV 32\n"
    "#elif QT == 40 || QT == 30\n"
    "#define BS 18\n"
    "#define BV 32\n"
    "#elif QT == 31\n"
    "#define BS 20\n"
    "#define BV 32\n"
    "#elif QT == 50\n"
    "#define BS 22\n"
    "#define BV 32\n"
    "#elif QT == 51\n"
    "#define BS 24\n"
    "#define BV 32\n"
    "#elif QT == 4\n"
    "#define BS 144\n"
    "#define BV 256\n"
    "#elif QT == 5\n"
    "#define BS 176\n"
    "#define BV 256\n"
    "#elif QT == 6\n"
    "#define BS 210\n"
    "#define BV 256\n"
    "#else\n"
    "#define BS 136\n"
    "#define BV 256\n"
    "#endif\n"
    "#if QT == 40 || QT == 44\n"
    "constant char kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};\n"
    "#endif\n"
    "// 16 bytes from a 2-byte aligned address\n"
    "inline uchar16 ld16(global const uchar *p) { return as_uchar16(vload8(0, (global const ushort *)p)); }\n"
    "// the 16 values k .. k+15 of the block row at blk (k: offset within the block, a multiple of 16)\n"
    "inline half16 deq16(global const uchar *blk, int k)\n"
    "{\n"
    "    const float d = vload_half(0, (global const half *)blk);\n"
    "#if QT == 8\n"
    "    return convert_half16(convert_float16(as_char16(ld16(blk + 2 + k))) * d);\n"
    "#elif QT == 40\n"
    "    const uchar8 b0 = as_uchar8(vload4(0, (global const ushort *)(blk + 2)));\n"
    "    const uchar8 b1 = as_uchar8(vload4(1, (global const ushort *)(blk + 2)));\n"
    "    const uchar16 qs = (uchar16)(b0, b1);\n"
    "    const uchar16 nib = k ? qs >> (uchar)4 : qs & (uchar)15;\n"
    "    float16 v;\n"
    "    for (int i = 0; i < 16; ++i) v[i] = kv4[nib[i]];\n"
    "    return convert_half16(v * d);\n"
    "#elif QT == 30 || QT == 31 || QT == 50 || QT == 51\n"
    "    // GGML q4_0 / q4_1 / q5_0 / q5_1: values 0..15 the low nibbles of qs, 16..31 the high ones; q5: bit k + i of qh is the\n"
    "    // fifth bit of value k + i\n"
    "#if QT == 30\n"
    "    const uchar16 qs = ld16(blk + 2);\n"
    "#elif QT == 31\n"
    "    const uchar16 qs = ld16(blk + 4);\n"
    "#elif QT == 50\n"
    "    const uchar16 qs = ld16(blk + 6);\n"
    "    const uint qh = (uint)((global const ushort *)(blk + 2))[0] | ((uint)((global const ushort *)(blk + 2))[1] << 16);\n"
    "#else\n"
    "    const uchar16 qs = ld16(blk + 8);\n"
    "    const uint qh = (uint)((global const ushort *)(blk + 4))[0] | ((uint)((global const ushort *)(blk + 4))[1] << 16);\n"
    "#endif\n"
    "    uchar16 q = k ? qs >> (uchar)4 : qs & (uchar)15;\n"
    "#if QT >= 50\n"
    "    const uint hb = qh >> k;\n"
    "    for (int i = 0; i < 16; ++i) q[i] |= (uchar)(((hb >> i) & 1u) << 4);\n"
    "#endif\n"
    "    const float16 v = convert_float16(q);\n"
    "#if QT == 30\n"
    "    return convert_half16((v - 8.0f) * d);\n"
    "#elif QT == 50\n"
    "    return convert_half16((v - 16.0f) * d);\n"
    "#else\n"
    "    return convert_half16(v * d + vload_half(1, (global const half *)blk));\n"
    "#endif\n"
    "#elif QT == 4 || QT == 5\n"
    "    const int j = k >> 5, l0 = k & 16;\n"
    "    global const uchar *sc = blk + 4;\n"
    "    int s, m;\n"
    "    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }\n"
    "    else { s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }\n"
    "    const float dmin = vload_half(1, (global const half *)blk);\n"
    "#if QT == 4\n"
    "    const uchar16 qs = vload16(0, blk + 16 + 32 * (j >> 1) + l0);\n"
    "#else\n"
    "    const uchar16 qs = vload16(0, blk + 48 + 32 * (j >> 1) + l0);\n"
    "    const uchar16 qh = vload16(0, blk + 16 + l0);\n"
    "#endif\n"
    "    uchar16 q = (j & 1) ? qs >> (uchar)4 : qs & (uchar)15;\n"
    "#if QT == 5\n"
    "    q |= ((qh >> (uchar)j) & (uchar)1) << (uchar)4;\n"
    "#endif\n"
    "    return convert_half16(convert_float16(q) * (d * (float)s) - dmin * (float)m);\n"
    "#elif QT == 6\n"
    "    const int hf = k >> 7, qu = (k >> 5) & 3, l0 = k & 16;\n"
    "    const uchar16 ql = ld16(blk + 64 * hf + 32 * (qu & 1) + l0);\n"
    "    const uchar16 qh = ld16(blk + 128 + 32 * hf + l0);\n"
    "    const char sc = ((global const char *)blk)[192 + 8 * hf + (l0 >> 4) + 2 * qu];\n"
    "    const float dd = vload_half(0, (global const half *)(blk + 208));\n"
    "    const uchar16 lo = (qu >> 1) ? ql >> (uchar)4 : ql & (uchar)15;\n"
    "    const uchar16 q = lo | (((qh >> (uchar)(2 * qu)) & (uchar)3) << (uchar)4);\n"
    "    return convert_half16((convert_float16(q) - 32.0f) * (dd * (float)sc));\n"
    "#else /* IQ4_XS */\n"
    "    const int ib = k >> 5;\n"
    "    const uint sh = *(global const ushort *)(blk + 2);\n"
    "    const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);\n"
    "    const uchar16 qs = vload16(0, blk + 8 + 16 * ib);\n"
    "    const uchar16 nib = (k & 16) ? qs >> (uchar)4 : qs & (uchar)15;\n"
    "    float16 v;\n"
    "    for (int i = 0; i < 16; ++i) v[i] = kv4[nib[i]];\n"
    "    return convert_half16(v * (d * (float)(ls - 32)));\n"
    "#endif\n"
    "}\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(NT, 1, 1)))\n"
    "kernel void ocu_qx_gemm(int M, int N, int K, global const ushort *A, int lda, global const uchar *W, long ldw,\n"
    "                        global float *C, int ldc, int kc)\n"
    "{\n"
    "    local ushort Ws[2][BK / 16][64][16];\n"
    "    const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 32 * SGM + sg * 32;\n"
    "    const int wA = K * 2, pA = lda * 2;\n"
    "    const int z = get_group_id(2), kbeg = z * kc, kend = min(K, kbeg + kc);\n"
    "    C += (long)z * M * ldc;\n"
    "    float8 acc[8][2];\n"
    "    for (int i = 0; i < 8; ++i) { acc[i][0] = (float8)0.0f; acc[i][1] = (float8)0.0f; }\n"
    "    const int row = tid & 63, kq = tid >> 6;\n"
    "    global const uchar *Wr = W + (long)min(n0 + row, N - 1) * ldw;\n"
    "    half16 h;\n"
    "#define LOADW(k0) { const int kk = (k0) + 16 * kq; h = deq16(Wr + (kk / BV) * BS, kk % BV); }\n"
    "#define STOREW(buf) { vstore8(as_ushort8(h.lo), 0, &Ws[buf][kq][row][0]); vstore8(as_ushort8(h.hi), 0, &Ws[buf][kq][row][8]); }\n"
    "    LOADW(kbeg)\n"
    "    STOREW(0)\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    int cur = 0;\n"
    "    for (int k0 = kbeg; k0 < kend; k0 += BK) {\n"
    "        const bool more = k0 + BK < kend;\n"
    "        if (more) LOADW(k0 + BK)\n"
    "        for (int kb = 0; kb < BK / 16; ++kb) {\n"
    "            uint16 t;\n"
    "            intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)A, wA, M, pA, (int2)((k0 + 16 * kb) / 2, m0), (private uint *)&t);\n"
    "            const int8 b0 = as_int8(t.even), b1 = as_int8(t.odd);\n"
    "            for (int i = 0; i < 8; ++i) {\n"
    "                const short8 a = as_short8(intel_sub_group_block_read_us8(&Ws[cur][kb][8 * i][0]));\n"
    "                acc[i][0] = intel_sub_group_f16_f16_matrix_mad_k16(a, b0, acc[i][0]);\n"
    "                acc[i][1] = intel_sub_group_f16_f16_matrix_mad_k16(a, b1, acc[i][1]);\n"
    "            }\n"
    "        }\n"
    "        if (more) STOREW(cur ^ 1)\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "        cur ^= 1;\n"
    "    }\n"
    "    for (int j = 0; j < 2; ++j) {\n"
    "        const int gm = m0 + 16 * j + lane;\n"
    "        if (gm >= M) continue;\n"
    "        for (int i = 0; i < 8; ++i) {\n"
    "            const int n = n0 + 8 * i;\n"
    "            if (n + 8 <= N && ((ldc | n) & 3) == 0) { vstore8(acc[i][j], 0, C + (long)gm * ldc + n); continue; }\n"
    "            const float v8[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3, acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7};\n"
    "            for (int r = 0; r < 8 && n + r < N; ++r) C[(long)gm * ldc + n + r] = v8[r];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"
#endif
/* FlashAttention forward (prefill) on XMX: f16 Q, K, V, f16 mask, f32 output, online softmax. A sub-group owns 8
   query rows of one head (a work-group 4 sub-groups); per 32 key positions S = Q K^T by DPAS with K read by 2D
   transposed block reads straight from the cache, the S accumulator (lane = key, component = row) is DPAS's A-operand
   layout so P = softmax goes into O += P V as is, V read with the VNNI transform; key blocks the mask hides for every
   row are skipped. Arc Pro B70: D 64, 512 x 512, 32 heads 114 us (llama.cpp's tile kernel 890). */
static const char k_fa_src[] =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable\n"
    "#ifndef MT\n"
    "#define MT 1\n"
    "#endif\n"
    "#ifndef SGW\n"
    "#define SGW 8\n"
    "#endif\n"
    "#define KC (D / 16)\n"
    "#ifndef DSPLIT\n"
    "#define DSPLIT 1\n"
    "#endif\n"
    "#define NTO (D / 16 / DSPLIT)   // O tiles this work-group owns: head dimensions [dbase, dbase + D / DSPLIT)\n"
    "#define BC 32\n"
    "\n"
    "__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGW, 1, 1)))\n"
    "kernel void ocu_fa(int nq, int nkv, int H, int Hkv, float scale,\n"
    "                   global const half *Q, int q_pitch, long q_hs,        // pitch in bytes, head stride in elements\n"
    "                   global const half *K, int k_pitch, long k_hs,\n"
    "                   global const half *V, int v_pitch, long v_hs,\n"
    "                   global const half *M, int m_pitch, int has_mask,     // mask [q, kv] (elements)\n"
    "                   global float *O, long o_qs, long o_hs)               // O[q * o_qs + h * o_hs + d]\n"
    "{\n"
    "    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();\n"
    "    const int h = get_group_id(1), hk = h / (H / Hkv);\n"
    "    const int dbase = (int)get_group_id(2) * (D / DSPLIT);\n"
    "    const int q0 = (get_group_id(0) * SGW + sg) * (8 * MT);\n"
    "    if (q0 >= nq) return;\n"
    "    global const half *Qh = Q + h * q_hs, *Kh = K + hk * k_hs, *Vh = V + hk * v_hs;\n"
    "\n"
    "#ifndef QRELOAD\n"
    "#define QRELOAD (D > 128)\n"
    "#endif\n"
    "#if !QRELOAD\n"
    "    ushort8 qa[MT][KC];\n"
    "    for (int mt = 0; mt < MT; ++mt)\n"
    "        for (int kc = 0; kc < KC; ++kc)\n"
    "            intel_sub_group_2d_block_read_16b_8r16x1c((global void *)Qh, D * 2, nq, q_pitch, (int2)(16 * kc, q0 + 8 * mt),\n"
    "                                                      (private ushort *)&qa[mt][kc]);\n"
    "#endif\n"
    "    float8 o[MT][NTO];\n"
    "    float8 mrow[MT], lrow[MT];\n"
    "    for (int mt = 0; mt < MT; ++mt) {\n"
    "        for (int i = 0; i < NTO; ++i) o[mt][i] = (float8)0.0f;\n"
    "        mrow[mt] = (float8)(-INFINITY);\n"
    "        lrow[mt] = (float8)0.0f;\n"
    "    }\n"
    "    for (int kv0 = 0; kv0 < nkv; kv0 += BC) {\n"
    "        // the mask for this block: lane = key position in tile t, component = row\n"
    "        float8 mk[MT][2];\n"
    "        int live = 0;\n"
    "        for (int mt = 0; mt < MT; ++mt)\n"
    "            for (int t = 0; t < 2; ++t) {\n"
    "                const int kv = kv0 + 16 * t + lane;\n"
    "                float v[8];\n"
    "                for (int r = 0; r < 8; ++r) {\n"
    "                    const int q = q0 + 8 * mt + r;\n"
    "                    float x = -INFINITY;\n"
    "                    if (q < nq && kv < nkv) x = has_mask ? vload_half(0, M + (long)q * m_pitch + kv) : 0.0f;\n"
    "                    v[r] = x;\n"
    "                    live |= x != -INFINITY;\n"
    "                }\n"
    "                mk[mt][t] = (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);\n"
    "            }\n"
    "        if (!sub_group_any(live)) continue;\n"
    "        // S = Q K^T\n"
    "        float8 s[MT][2];\n"
    "        for (int mt = 0; mt < MT; ++mt) { s[mt][0] = (float8)0.0f; s[mt][1] = (float8)0.0f; }\n"
    "        for (int kc = 0; kc < KC; ++kc) {\n"
    "            uint16 tk;\n"
    "            intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)Kh, D * 2, nkv, k_pitch, (int2)(8 * kc, kv0),\n"
    "                                                                (private uint *)&tk);\n"
    "            const int8 b0 = as_int8(tk.even), b1 = as_int8(tk.odd);\n"
    "            for (int mt = 0; mt < MT; ++mt) {\n"
    "#if QRELOAD\n"
    "                // large heads: Q is read again (L1) instead of held in registers for the whole loop\n"
    "                ushort8 qk;\n"
    "                intel_sub_group_2d_block_read_16b_8r16x1c((global void *)Qh, D * 2, nq, q_pitch, (int2)(16 * kc, q0 + 8 * mt), (private ushort *)&qk);\n"
    "#else\n"
    "                const ushort8 qk = qa[mt][kc];\n"
    "#endif\n"
    "                s[mt][0] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(qk), b0, s[mt][0]);\n"
    "                s[mt][1] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(qk), b1, s[mt][1]);\n"
    "            }\n"
    "        }\n"
    "        // online softmax\n"
    "        short8 pa[MT][2];\n"
    "        for (int mt = 0; mt < MT; ++mt) {\n"
    "            const float8 x0 = s[mt][0] * scale + mk[mt][0], x1 = s[mt][1] * scale + mk[mt][1];\n"
    "            const float8 mx = fmax(x0, x1);\n"
    "            float8 mb;\n"
    "            mb.s0 = sub_group_reduce_max(mx.s0); mb.s1 = sub_group_reduce_max(mx.s1);\n"
    "            mb.s2 = sub_group_reduce_max(mx.s2); mb.s3 = sub_group_reduce_max(mx.s3);\n"
    "            mb.s4 = sub_group_reduce_max(mx.s4); mb.s5 = sub_group_reduce_max(mx.s5);\n"
    "            mb.s6 = sub_group_reduce_max(mx.s6); mb.s7 = sub_group_reduce_max(mx.s7);\n"
    "            const float8 mn = fmax(mrow[mt], mb);\n"
    "            const float8 ms = select(mn, (float8)0.0f, isinf(mn) && mn < 0.0f);   // a row with nothing yet: 0\n"
    "            const float8 al = exp(mrow[mt] - ms);\n"
    "            const float8 p0 = exp(x0 - ms), p1 = exp(x1 - ms);\n"
    "            const float8 ps = p0 + p1;\n"
    "            float8 sb;\n"
    "            sb.s0 = sub_group_reduce_add(ps.s0); sb.s1 = sub_group_reduce_add(ps.s1);\n"
    "            sb.s2 = sub_group_reduce_add(ps.s2); sb.s3 = sub_group_reduce_add(ps.s3);\n"
    "            sb.s4 = sub_group_reduce_add(ps.s4); sb.s5 = sub_group_reduce_add(ps.s5);\n"
    "            sb.s6 = sub_group_reduce_add(ps.s6); sb.s7 = sub_group_reduce_add(ps.s7);\n"
    "            lrow[mt] = lrow[mt] * al + sb;\n"
    "            mrow[mt] = mn;\n"
    "            for (int i = 0; i < NTO; ++i) o[mt][i] *= al;\n"
    "            pa[mt][0] = as_short8(convert_half8(p0));\n"
    "            pa[mt][1] = as_short8(convert_half8(p1));\n"
    "        }\n"
    "        // O += P V\n"
    "        for (int t = 0; t < 2; ++t)\n"
    "            for (int dt = 0; dt < NTO; ++dt) {\n"
    "                uint8 vb;\n"
    "                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void *)Vh, D * 2, nkv, v_pitch,\n"
    "                                                                     (int2)(dbase + 16 * dt, kv0 + 16 * t), (private uint *)&vb);\n"
    "                for (int mt = 0; mt < MT; ++mt)\n"
    "                    o[mt][dt] = intel_sub_group_f16_f16_matrix_mad_k16(pa[mt][t], as_int8(vb), o[mt][dt]);\n"
    "            }\n"
    "    }\n"
    "    for (int mt = 0; mt < MT; ++mt) {\n"
    "        const float8 inv = select((float8)0.0f, 1.0f / lrow[mt], lrow[mt] > 0.0f);\n"
    "        for (int dt = 0; dt < NTO; ++dt) {\n"
    "            const float8 v = o[mt][dt] * inv;\n"
    "            const float a[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};\n"
    "            for (int r = 0; r < 8; ++r) {\n"
    "                const int q = q0 + 8 * mt + r;\n"
    "                if (q < nq) O[(long)q * o_qs + (long)h * o_hs + dbase + 16 * dt + lane] = a[r];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

typedef struct ocu_op_plan {
    ocu_device *dev;
    cl_kernel   k;
    int         M, N, K, batch;
    long        lda, ldb, ldc, sa, sb, sc;
    float       alpha, beta;
    int         S, kc;      /* split-K: S slices of kc (S == 1: none) */
    ocu_dtype   in, out;    /* input and output types */
    int         parr;       /* OCU_OP_FLAG_PTR_ARRAY: A, B, C are pointer arrays */
    cl_kernel   k4;         /* 2D-block-load XMX kernel when the shape allows it (else NULL) */
    int         sgm4, sgn4; /* its sub-group grid */
    int         bm, bn;     /* FP32 kernel tile (128 x 128 unless the shape is small) */
    int         qm;         /* OCU_OP_QMATMUL (NF4) plan */
    int         qg, E, R;   /* grouped QMATMUL plan: 4, 5 (Q4_K, Q5_K), 22, 21 (IQ2_S, IQ3_S), experts, rows of A;
                               8: the dense quantised form (M, N, K, wstride = bytes per weight row, qt) */
    int         qt;         /* dense quantised form: the kernel's QT (8, 4, 5, 6, 44, 40, 30, 31, 50, 51) */
    int         fa, fa_D, fa_H, fa_Hkv, fa_nq, fa_nkv, fa_mask;   /* OCU_OP_ATTENTION plan */
    long        fa_qs, fa_qr, fa_ks, fa_kr, fa_vs, fa_vr, fa_mr, fa_oq, fa_oh;
    float       fa_scale;
    long        wstride;    /* bytes from one expert's weights to the next */
    void       *part;       /* S x M x N partial sums when S > 1 */
    cl_kernel   reduce;
    char        name[96];   /* for OCU_OPENCL_TRACE */
} ocl_gemm_plan;

static pthread_mutex_t ops_lock = PTHREAD_MUTEX_INITIALIZER;
typedef struct { ocu_device *dev; cl_kernel k[4]; cl_kernel kp[4]; cl_kernel kt[4][4][4][2]; cl_kernel reduce; int state; int xmx; cl_kernel hk[2][3][4][2]; cl_kernel hk4[2][3][4][2]; cl_kernel nf4; int blk; cl_kernel q4kmoe[2]; cl_kernel iqmoe[2]; cl_kernel qxg[10]; cl_kernel fa[17]; } ocl_ops_dev; /* state: 0 new, 1 ok, -1 no */
static ocl_ops_dev ops_devs[16];

static int ops_enabled(ocu_device *d)
{
    const char *e = getenv("OCU_OPENCL_OPS");
    if (e != NULL && *e == '0') return 0;
    char ext[16384] = {0};
    if (ocl_load()->GetDeviceInfo(d->entry->device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, NULL) != CL_SUCCESS)
        return 0;
    return strstr(ext, "cl_intel_subgroups") && strstr(ext, "cl_intel_subgroup_local_block_io") &&
           strstr(ext, "cl_intel_required_subgroup_size");
}

/* The four transpose variants, built once per device. Called with ops_lock held. */
static ocl_ops_dev *ops_dev(ocu_device *d)
{
    ocl_ops_dev *o = NULL;
    for (int i = 0; i < 16; ++i) {
        if (ops_devs[i].dev == d) return ops_devs[i].state == 1 ? &ops_devs[i] : NULL;
        if (o == NULL && ops_devs[i].dev == NULL) o = &ops_devs[i];
    }
    if (o == NULL) return NULL;
    o->dev = d;
    o->state = -1;
    if (!ops_enabled(d)) return NULL;
    const ocl_api *a = ocl_load();
    for (int v = 0; v < 4; ++v) {
        cl_int err = CL_SUCCESS;
        const char *src = k_sgemm_src;
        cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
        if (prog == NULL) return NULL;
        char opts[256];
        const char *grf[2] = {" -cl-intel-256-GRF-per-thread", ""};
        err = CL_BUILD_PROGRAM_FAILURE;
        for (int g = 0; g < 2 && err != CL_SUCCESS; ++g) {
            snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DTA=%d -DTB=%d -DKNAME=ocu_sgemm%s", v >> 1, v & 1, grf[g]);
            err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
        }
        if (err != CL_SUCCESS) {
            if (verbose()) fprintf(stderr, "ocu opencl: the GEMM kernels do not build here (%d); CUDA kernels are used\n", (int)err);
            a->ReleaseProgram(prog);
            return NULL;
        }
        o->k[v] = a->CreateKernel(prog, "ocu_sgemm", &err);
        if (v == 0) o->reduce = a->CreateKernel(prog, "ocu_sgemm_reduce", &err);
        a->ReleaseProgram(prog); /* the kernel keeps it */
        if (o->k[v] == NULL || o->reduce == NULL) return NULL;
    }
    o->state = 1;
    return o;
}

static int xmx_enabled(ocu_device *d)
{
    char ext[16384] = {0};
    if (ocl_load()->GetDeviceInfo(d->entry->device, CL_DEVICE_EXTENSIONS, sizeof(ext) - 1, ext, NULL) != CL_SUCCESS)
        return 0;
    return strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate") != NULL && strstr(ext, "cl_khr_fp16") != NULL;
}

/* The XMX kernel for (input type, output type, transposes), built on first use. ops_lock held. */
/* The 2D-block-load XMX GEMM; cfg 0: 256 x 256 tiles, 1: 128 x 256, 2: 256 x 64 (short M: every
   work-group covers all of M, so B -- the weights, usually -- is read once); 3 (TB only): the swapped
   kernel ocu_hgemm4s, 512 x 64 tiles. */
static cl_kernel hgemm4_kernel(ocu_device *d, ocl_ops_dev *o, int bf, int out, int cfg, int tb)
{
    if (o->hk4[bf][out][cfg][tb] != NULL) return o->hk4[bf][out][cfg][tb];
    if (o->blk == 0) {
        char ext[16384] = {0};
        ocl_load()->GetDeviceInfo(d->entry->device, CL_DEVICE_EXTENSIONS, sizeof ext - 1, ext, NULL);
        const char *off = getenv("OCU_OPENCL_BLOCK2D");
        o->blk = strstr(ext, "cl_intel_subgroup_2d_block_io") != NULL && !(off != NULL && *off == '0') ? 1 : -1;
    }
    if (o->blk < 0) return NULL;
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_hgemm4_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[256];
    if (cfg == 3)
        snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DBF16=%d -DOUT=%d -DSGM=16 -DSGN=1 -DTB=1 -DSWAP=1 -cl-intel-256-GRF-per-thread", bf, out);
    else
        snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DBF16=%d -DOUT=%d -DSGM=%d -DSGN=%d -DTB=%d -cl-intel-256-GRF-per-thread",
                 bf, out, cfg == 1 ? 4 : 8, cfg == 2 ? 1 : 4, tb);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, cfg == 3 ? "ocu_hgemm4s" : "ocu_hgemm4", &err) : NULL;
    a->ReleaseProgram(prog);
    if (k == NULL) {
        if (verbose()) fprintf(stderr, "ocu opencl: the 2D-block XMX GEMM does not build here (%d)\n", (int)err);
        o->blk = -1;
        return NULL;
    }
    o->hk4[bf][out][cfg][tb] = k;
    return k;
}

/* The FP32 GEMM with a BM x BN tile (16 .. 128 each; 128 x 128 is o->k / o->kp), built on first use. */
static cl_kernel sgemm_tile_kernel(ocu_device *d, ocl_ops_dev *o, int v, int bm, int bn, int parr)
{
    const int im = bm == 16 ? 0 : bm == 32 ? 1 : bm == 64 ? 2 : 3, in = bn == 16 ? 0 : bn == 32 ? 1 : bn == 64 ? 2 : 3;
    if (o->kt[v][im][in][parr] != NULL) return o->kt[v][im][in][parr];
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_sgemm_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[256];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DTA=%d -DTB=%d -DPARR=%d -DBM=%d -DBN=%d -DKNAME=ocu_sgemm", v >> 1, v & 1,
             parr, bm, bn);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_sgemm", &err) : NULL;
    a->ReleaseProgram(prog);
    o->kt[v][im][in][parr] = k;
    return k;
}

/* The FP32 GEMM over pointer arrays (cublas*Batched), built on first use. */
static cl_kernel sgemm_parr_kernel(ocu_device *d, ocl_ops_dev *o, int v)
{
    if (o->kp[v] != NULL) return o->kp[v];
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_sgemm_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[256];
    const char *grf[2] = {" -cl-intel-256-GRF-per-thread", ""};
    err = CL_BUILD_PROGRAM_FAILURE;
    for (int g = 0; g < 2 && err != CL_SUCCESS; ++g) {
        snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DTA=%d -DTB=%d -DPARR=1 -DKNAME=ocu_sgemm%s", v >> 1, v & 1, grf[g]);
        err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    }
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_sgemm", &err) : NULL;
    a->ReleaseProgram(prog);
    o->kp[v] = k;
    return k;
}

static cl_kernel xmx_kernel(ocu_device *d, ocl_ops_dev *o, int bf, int out, int v, int parr)
{
    if (o->hk[bf][out][v][parr] != NULL) return o->hk[bf][out][v][parr];
    if (o->xmx == 0) o->xmx = xmx_enabled(d) ? 1 : -1;
    if (o->xmx < 0) return NULL;
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_hgemm_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[256];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DTA=%d -DTB=%d -DBF16=%d -DOUT=%d -DPARR=%d -DKNAME=ocu_hgemm -cl-intel-256-GRF-per-thread",
             v >> 1, v & 1, bf, out, parr);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_hgemm", &err) : NULL;
    a->ReleaseProgram(prog);
    if (k == NULL) {
        if (verbose()) fprintf(stderr, "ocu opencl: the XMX GEMM does not build here (%d)\n", (int)err);
        o->xmx = -1;
        return NULL;
    }
    o->hk[bf][out][v][parr] = k;
    return k;
}

static int gemm_matrix(const ocu_tensor_desc *t, int *rows, int *cols, long *ld, long *bs, int *batch)
{
    if ((t->dtype != OCU_DT_F32 && t->dtype != OCU_DT_F16 && t->dtype != OCU_DT_BF16) || t->rank < 2 || t->rank > 3 ||
        t->stride[t->rank - 1] != 1) return 0;
    *rows = (int)t->shape[t->rank - 2];
    *cols = (int)t->shape[t->rank - 1];
    *ld = (long)t->stride[t->rank - 2];
    *batch = t->rank == 3 ? (int)t->shape[0] : 1;
    *bs = t->rank == 3 ? (long)t->stride[0] : 0;
    return *rows >= 0 && *cols >= 0 && *ld >= (*cols > 1 ? *cols : 1);
}

static ocu_status ops_support(ocu_device *dev, ocu_op op, ocu_dtype dt, ocu_op_support *out)
{
    if (dev == NULL || out == NULL) return OCU_ERR_INVALID_VALUE;
    if (op == OCU_OP_QMATMUL && dt == OCU_DT_BF16) {
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        pthread_mutex_unlock(&ops_lock);
        if (o == NULL || !xmx_enabled(dev)) return OCU_ERR_NOT_SUPPORTED;
        memset(out, 0, sizeof *out);
        out->layouts = OCU_LAYOUT_DENSE | OCU_LAYOUT_ROW_STRIDED;
        out->max_rank = 2;
        out->align_bytes = 64;
        out->accum_dtype = OCU_DT_F32;
        out->out_dtypes = 1u << OCU_DT_F32;
        return OCU_OK;
    }
    if (op != OCU_OP_GEMM || (dt != OCU_DT_F32 && dt != OCU_DT_F16 && dt != OCU_DT_BF16)) return OCU_ERR_NOT_SUPPORTED;
    if (dt != OCU_DT_F32 && !xmx_enabled(dev)) return OCU_ERR_NOT_SUPPORTED;
    pthread_mutex_lock(&ops_lock);
    ocl_ops_dev *o = ops_dev(dev);
    pthread_mutex_unlock(&ops_lock);
    if (o == NULL) return OCU_ERR_NOT_SUPPORTED;
    memset(out, 0, sizeof *out);
    out->layouts = OCU_LAYOUT_DENSE | OCU_LAYOUT_ROW_STRIDED;
    out->max_rank = 3;
    out->align_bytes = 4;
    out->accum_dtype = OCU_DT_F32;
    out->out_dtypes = dt == OCU_DT_F32 ? 1u << OCU_DT_F32
                                       : (1u << OCU_DT_F32) | (1u << OCU_DT_F16) | (1u << OCU_DT_BF16);
    return OCU_OK;
}

static ocu_status gemm_shape(const ocu_op_desc *d, ocl_gemm_plan *p, int *ta, int *tb)
{
    memset(p, 0, sizeof *p);   /* every field starts defined (qm, k4, part ...) */
    if (d == NULL || d->op != OCU_OP_GEMM || d->num_tensors != 3 || (d->flags & ~OCU_OP_FLAG_PTR_ARRAY))
        return OCU_ERR_NOT_SUPPORTED;
    int ar, ac, br, bc, cr, cc, ab, bb, cb;
    if (!gemm_matrix(&d->tensors[0], &ar, &ac, &p->lda, &p->sa, &ab) ||
        !gemm_matrix(&d->tensors[1], &br, &bc, &p->ldb, &p->sb, &bb) ||
        !gemm_matrix(&d->tensors[2], &cr, &cc, &p->ldc, &p->sc, &cb))
        return OCU_ERR_NOT_SUPPORTED;
    *ta = d->p.gemm.trans_a != 0;
    *tb = d->p.gemm.trans_b != 0;
    const int m = *ta ? ac : ar, k = *ta ? ar : ac, kb = *tb ? bc : br, n = *tb ? br : bc;
    if (k != kb || m != cr || n != cc || ab != cb || bb != cb) return OCU_ERR_NOT_SUPPORTED;
    if (cb > 65535 || m <= 0 || n <= 0 || k <= 0) return OCU_ERR_NOT_SUPPORTED;
    const ocu_dtype in = d->tensors[0].dtype, cout = d->tensors[2].dtype;
    if (d->tensors[1].dtype != in) return OCU_ERR_NOT_SUPPORTED;
    if (in == OCU_DT_F32 && cout != OCU_DT_F32) return OCU_ERR_NOT_SUPPORTED;
    p->parr = (d->flags & OCU_OP_FLAG_PTR_ARRAY) != 0;
    if (p->parr) p->sa = p->sb = p->sc = 0;
    p->in = in;
    p->out = cout;
    p->M = m; p->N = n; p->K = k; p->batch = cb;
    p->alpha = d->p.gemm.alpha;
    p->beta = d->p.gemm.beta;
    return OCU_OK;
}

/* OCU_OP_QMATMUL: A bf16 [M, K] (row stride lda), W I8 [N, K/2] (NF4 bytes, dense), absmax F32
   [N, K/64] (dense), C F32 [M, N] (row stride ldc); C = A * dequant(W)^T + beta * C. */
static ocu_status qm_shape(const ocu_op_desc *d, ocl_gemm_plan *p)
{
    if (d == NULL || d->op != OCU_OP_QMATMUL || d->num_tensors != 4 || d->flags != 0) return OCU_ERR_NOT_SUPPORTED;
    const ocu_tensor_desc *a = &d->tensors[0], *w = &d->tensors[1], *s = &d->tensors[2], *c = &d->tensors[3];
    if (a->dtype != OCU_DT_BF16 || w->dtype != OCU_DT_I8 || s->dtype != OCU_DT_F32 || c->dtype != OCU_DT_F32) return OCU_ERR_NOT_SUPPORTED;
    if (a->rank != 2 || w->rank != 2 || s->rank != 2 || c->rank != 2) return OCU_ERR_NOT_SUPPORTED;
    const long M = a->shape[0], K = a->shape[1], N = w->shape[0];
    if (M <= 0 || N <= 0 || K < 128 || K % 64 != 0 || K > 0x7fffffffL / 2 || w->shape[1] != K / 2 || s->shape[0] != N ||
        s->shape[1] != K / 64 || c->shape[0] != M || c->shape[1] != N)
        return OCU_ERR_NOT_SUPPORTED;
    if (a->stride[1] != 1 || a->stride[0] % 8 != 0 || w->stride[0] != K / 2 || s->stride[0] != K / 64 || c->stride[1] != 1 ||
        c->stride[0] < N || N * (K / 64) > 0x7fffffffL)
        return OCU_ERR_NOT_SUPPORTED;
    memset(p, 0, sizeof *p);
    p->qm = 1;
    p->M = (int)M; p->N = (int)N; p->K = (int)K; p->batch = 1;
    p->lda = a->stride[0]; p->ldc = c->stride[0];
    p->beta = d->p.gemm.beta;
    p->in = OCU_DT_BF16; p->out = OCU_DT_F32;
    return OCU_OK;
}

static cl_kernel nf4_kernel(ocu_device *d, ocl_ops_dev *o)
{
    if (o->nf4 != NULL) return o->nf4;
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_nf4_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    err = a->BuildProgram(prog, 1, &d->entry->device, "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_nf4_gemm", &err) : NULL;
    if (k == NULL && verbose()) fprintf(stderr, "ocu opencl: the NF4 GEMM does not build here (%d)\n", (int)err);
    a->ReleaseProgram(prog);
    o->nf4 = k;
    return k;
}

/* Grouped OCU_OP_QMATMUL (W OCU_DT_Q4_K): A f16 [R, K] (row stride lda, a multiple of 8), W Q4_K [E, N, K]
   (strides in blocks: stride[1] = K/256, stride[0] = blocks from one expert to the next), idx I32 [E + 1 + R],
   C F32 [rows, N] (row stride ldc). K % 256 == 0. */
static int qg_desc(const ocu_op_desc *d)
{
    return d != NULL && d->op == OCU_OP_QMATMUL && d->num_tensors == 4 &&
           (d->tensors[1].dtype == OCU_DT_Q4_K || d->tensors[1].dtype == OCU_DT_Q5_K || d->tensors[1].dtype == OCU_DT_IQ2_S ||
            d->tensors[1].dtype == OCU_DT_IQ3_S);
}
static ocu_status qg_shape(const ocu_op_desc *d, ocl_gemm_plan *p)
{
    if (!qg_desc(d) || d->flags != 0) return OCU_ERR_NOT_SUPPORTED;
    const ocu_tensor_desc *a = &d->tensors[0], *w = &d->tensors[1], *x = &d->tensors[2], *c = &d->tensors[3];
    if (a->dtype != OCU_DT_F16 || x->dtype != OCU_DT_I32 || c->dtype != OCU_DT_F32) return OCU_ERR_NOT_SUPPORTED;
    if (a->rank != 2 || w->rank != 3 || x->rank != 1 || c->rank != 2) return OCU_ERR_NOT_SUPPORTED;
    const long R = a->shape[0], K = a->shape[1], E = w->shape[0], N = w->shape[1];
    if (R <= 0 || N <= 0 || E <= 0 || K < 256 || K % 256 != 0 || w->shape[2] != K || c->shape[1] != N ||
        x->shape[0] != E + 1 + R + (w->dtype == OCU_DT_IQ2_S ? 2048 : w->dtype == OCU_DT_IQ3_S ? 512 : 0) ||
        R > 0x7fffffffL / 2 || K > 0x7fffffL)
        return OCU_ERR_NOT_SUPPORTED;
    if (a->stride[1] != 1 || a->stride[0] < K || a->stride[0] % 8 != 0 || w->stride[2] != 1 || w->stride[1] != K / 256 ||
        w->stride[0] < N * (K / 256) || c->stride[1] != 1 || c->stride[0] < N || c->stride[0] > 0x7fffffffL ||
        a->stride[0] > 0x7fffffffL / 2)
        return OCU_ERR_NOT_SUPPORTED;
    memset(p, 0, sizeof *p);
    p->qg = w->dtype == OCU_DT_Q5_K ? 5 : w->dtype == OCU_DT_IQ2_S ? 22 : w->dtype == OCU_DT_IQ3_S ? 21 : 4;
    p->E = (int)E; p->R = (int)R; p->N = (int)N; p->K = (int)K; p->batch = 1;
    p->lda = a->stride[0]; p->ldc = c->stride[0];
    p->wstride = (long)w->stride[0] * (long)ocu_dtype_size(w->dtype);
    p->M = (int)c->shape[0];    /* rows of C: the output rows idx names must be below it */
    p->in = OCU_DT_F16; p->out = OCU_DT_F32;
    return OCU_OK;
}
static cl_kernel q4kmoe_kernel(ocu_device *d, ocl_ops_dev *o, int qt)
{
    const int iq = qt == 21 || qt == 22;
    cl_kernel *slot = iq ? &o->iqmoe[qt == 22] : &o->q4kmoe[qt == 5];
    if (*slot != NULL) return *slot;
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = iq ? k_iqmoe_src : k_q4kmoe_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[96];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DSGN=%d -DQT=%d", OCU_Q4KMOE_SGN, qt);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, iq ? "ocu_iq_moe" : "ocu_q4k_moe", &err) : NULL;
    if (k == NULL && verbose()) fprintf(stderr, "ocu opencl: the grouped Q4_K GEMM does not build here (%d)\n", (int)err);
    a->ReleaseProgram(prog);
    *slot = k;
    return k;
}

/* Dense quantised OCU_OP_QMATMUL (three tensors): A f16 [M, K] (row stride lda), W [N, K] in OCU_DT_Q8_B32, Q4_K,
   Q5_K, Q6_K, IQ4_XS or IQ4_NL blocks (stride[0] blocks per row), C F32 [M, N] (row stride ldc), overwritten.
   K % 64 == 0 and a whole number of blocks. */
static int qd_qt(ocu_dtype dt)
{
    switch ((int)dt) {
    case OCU_DT_Q8_B32: return 8;
    case OCU_DT_Q4_K: return 4;
    case OCU_DT_Q5_K: return 5;
    case OCU_DT_Q6_K: return 6;
    case OCU_DT_IQ4_XS: return 44;
    case OCU_DT_IQ4_NL: return 40;
    case OCU_DT_Q4_B32: return 30;
    case OCU_DT_Q4_1: return 31;
    case OCU_DT_Q5_0: return 50;
    case OCU_DT_Q5_1: return 51;
    default: return 0;
    }
}
static int q8_desc(const ocu_op_desc *d)
{
    return d != NULL && d->op == OCU_OP_QMATMUL && d->num_tensors == 3 && qd_qt(d->tensors[1].dtype) != 0;
}
static ocu_status q8_shape(const ocu_op_desc *d, ocl_gemm_plan *p)
{
    if (!q8_desc(d) || d->flags != 0) return OCU_ERR_NOT_SUPPORTED;
    const ocu_tensor_desc *a = &d->tensors[0], *w = &d->tensors[1], *c = &d->tensors[2];
    if (a->dtype != OCU_DT_F16 || c->dtype != OCU_DT_F32 || a->rank != 2 || w->rank != 2 || c->rank != 2)
        return OCU_ERR_NOT_SUPPORTED;
    const long M = a->shape[0], K = a->shape[1], N = w->shape[0], bv = (long)ocu_dtype_block(w->dtype);
    if (M <= 0 || N <= 0 || K < 64 || K % 64 != 0 || K % bv != 0 || w->shape[1] != K || c->shape[0] != M ||
        c->shape[1] != N || M > 0x7fffffffL || K > 0x3fffffffL)
        return OCU_ERR_NOT_SUPPORTED;
    if (a->stride[1] != 1 || a->stride[0] < K || a->stride[0] % 8 != 0 || a->stride[0] > 0x3fffffffL ||
        w->stride[1] != 1 || w->stride[0] < K / bv || c->stride[1] != 1 || c->stride[0] < N || c->stride[0] > 0x7fffffffL)
        return OCU_ERR_NOT_SUPPORTED;
    memset(p, 0, sizeof *p);
    p->qg = 8;
    p->qt = qd_qt(w->dtype);
    p->M = (int)M; p->N = (int)N; p->K = (int)K; p->batch = 1;
    p->lda = a->stride[0]; p->ldc = c->stride[0];
    p->wstride = (long)w->stride[0] * (long)ocu_dtype_size(w->dtype);
    p->E = (int)ocu_dtype_size(w->dtype);   /* bytes per block */
    p->R = (int)bv;                         /* values per block */
    p->in = OCU_DT_F16; p->out = OCU_DT_F32;
    return OCU_OK;
}
static cl_kernel q8gemm_kernel(ocu_device *d, ocl_ops_dev *o, int qt)
{
    const int slot = qt == 8 ? 0 : qt == 4 ? 1 : qt == 5 ? 2 : qt == 6 ? 3 : qt == 44 ? 4 : qt == 40 ? 5 : qt == 30 ? 6 : qt == 31 ? 7 :
                     qt == 50 ? 8 : 9;
    if (o->qxg[slot] != NULL) return o->qxg[slot];
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_q8gemm_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[96];
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DQT=%d", qt);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_qx_gemm", &err) : NULL;
    if (k == NULL && verbose()) fprintf(stderr, "ocu opencl: the quantised GEMM (QT %d) does not build here (%d)\n", qt, (int)err);
    a->ReleaseProgram(prog);
    o->qxg[slot] = k;
    return k;
}
/* OCU_OP_ATTENTION: Q f16 [H, nq, D], K, V f16 [Hkv, nkv, D] (row strides in elements), optional mask f16 [nq, nkv],
   O f32 [nq, H, D]; D a multiple of 16 from 32 to 256, H a multiple of Hkv, no ALiBi or soft-capping. */
static int fa_desc(const ocu_op_desc *d)
{
    return d != NULL && d->op == OCU_OP_ATTENTION && (d->num_tensors == 4 || d->num_tensors == 5);
}
static ocu_status fa_shape(const ocu_op_desc *d, ocl_gemm_plan *p)
{
    if (!fa_desc(d) || d->flags != 0) return OCU_ERR_NOT_SUPPORTED;
    const uint32_t n = d->num_tensors;
    const ocu_tensor_desc *q = &d->tensors[0], *k = &d->tensors[1], *v = &d->tensors[2], *o = &d->tensors[n - 1];
    const ocu_tensor_desc *m = n == 5 ? &d->tensors[3] : NULL;
    if (q->dtype != OCU_DT_F16 || k->dtype != OCU_DT_F16 || v->dtype != OCU_DT_F16 || o->dtype != OCU_DT_F32 ||
        q->rank != 3 || k->rank != 3 || v->rank != 3 || o->rank != 3 || (m != NULL && (m->dtype != OCU_DT_F16 || m->rank != 2)))
        return OCU_ERR_NOT_SUPPORTED;
    const long H = q->shape[0], nq = q->shape[1], D = q->shape[2], Hkv = k->shape[0], nkv = k->shape[1];
    if (H <= 0 || nq <= 0 || nkv <= 0 || Hkv <= 0 || H % Hkv != 0 || D < 32 || D > 256 || D % 16 != 0 ||
        k->shape[2] != D || v->shape[0] != Hkv || v->shape[1] != nkv || v->shape[2] != D ||
        o->shape[0] != nq || o->shape[1] != H || o->shape[2] != D || nq > 0x7fffffffL || nkv > 0x7fffffffL)
        return OCU_ERR_NOT_SUPPORTED;
    if (m != NULL && (m->shape[0] < nq || m->shape[1] != nkv || m->stride[1] != 1 || m->stride[0] < nkv)) return OCU_ERR_NOT_SUPPORTED;
    if (d->p.attention.max_bias != 0.0f || d->p.attention.softcap != 0.0f) return OCU_ERR_NOT_SUPPORTED;
    /* 2D block reads: row pitches a multiple of 16 bytes, head strides keep 64-byte alignment */
    if (q->stride[2] != 1 || k->stride[2] != 1 || v->stride[2] != 1 || o->stride[2] != 1 ||
        q->stride[1] < D || (q->stride[1] * 2) % 16 != 0 || (q->stride[0] * 2) % 64 != 0 ||
        k->stride[1] < D || (k->stride[1] * 2) % 16 != 0 || (k->stride[0] * 2) % 64 != 0 ||
        v->stride[1] < D || (v->stride[1] * 2) % 16 != 0 || (v->stride[0] * 2) % 64 != 0 ||
        q->stride[1] * 2 > 0x7fffffffL || k->stride[1] * 2 > 0x7fffffffL || v->stride[1] * 2 > 0x7fffffffL)
        return OCU_ERR_NOT_SUPPORTED;
    memset(p, 0, sizeof *p);
    p->fa = 1;
    p->fa_D = (int)D; p->fa_H = (int)H; p->fa_Hkv = (int)Hkv; p->fa_nq = (int)nq; p->fa_nkv = (int)nkv;
    p->fa_qs = q->stride[0]; p->fa_qr = q->stride[1]; p->fa_ks = k->stride[0]; p->fa_kr = k->stride[1];
    p->fa_vs = v->stride[0]; p->fa_vr = v->stride[1]; p->fa_oq = o->stride[0]; p->fa_oh = o->stride[1];
    p->fa_mask = m != NULL; p->fa_mr = m != NULL ? m->stride[0] : 0;
    p->fa_scale = d->p.attention.scale;
    p->in = OCU_DT_F16; p->out = OCU_DT_F32;
    return OCU_OK;
}
static cl_kernel fa_kernel(ocu_device *d, ocl_ops_dev *o, int D)
{
    if (o->fa[D / 16] != NULL) return o->fa[D / 16];
    const ocl_api *a = ocl_load();
    cl_int err = CL_SUCCESS;
    const char *src = k_fa_src;
    cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
    if (prog == NULL) return NULL;
    char opts[128];
    /* B70: head size 64 runs faster with more threads (128 registers: 942 -> 690 us at 512 x 4096 keys), 128 and up
       needs the large register file (D 128 with 128 registers: 619 -> 1104 us) */
    /* head size above 128: two work-groups per rows share the head dimension of O (each recomputes S), so a thread
       holds half of O (D 256, 16 heads, 512 x 4096 keys: 2311 -> 1762 us) */
    snprintf(opts, sizeof opts, "-cl-std=CL3.0 %s -DD=%d -DMT=1 -DSGW=4 -DQRELOAD=0 -DDSPLIT=%d",
             D <= 64 ? "" : "-cl-intel-256-GRF-per-thread", D, D > 128 ? 2 : 1);
    err = a->BuildProgram(prog, 1, &d->entry->device, opts, NULL, NULL);
    cl_kernel k = err == CL_SUCCESS ? a->CreateKernel(prog, "ocu_fa", &err) : NULL;
    if (k == NULL && verbose()) fprintf(stderr, "ocu opencl: the attention kernel (D %d) does not build here (%d)\n", D, (int)err);
    a->ReleaseProgram(prog);
    o->fa[D / 16] = k;
    return k;
}

static ocu_status ops_query(ocu_device *dev, const ocu_op_desc *d, ocu_op_caps *caps)
{
    if (fa_desc(d)) {
        ocl_gemm_plan p;
        if (dev == NULL || caps == NULL) return OCU_ERR_INVALID_VALUE;
        ocu_status st = fa_shape(d, &p);
        if (st != OCU_OK) return st;
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        pthread_mutex_unlock(&ops_lock);
        if (o == NULL || !xmx_enabled(dev)) return OCU_ERR_NOT_SUPPORTED;
        memset(caps, 0, sizeof *caps);
        caps->tol = OCU_TOL_ROW;
        caps->accum_dtype = OCU_DT_F32;
        return OCU_OK;
    }    if (qg_desc(d) || q8_desc(d)) {
        ocl_gemm_plan p;
        if (dev == NULL || caps == NULL) return OCU_ERR_INVALID_VALUE;
        ocu_status st = q8_desc(d) ? q8_shape(d, &p) : qg_shape(d, &p);
        if (st != OCU_OK) return st;
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        pthread_mutex_unlock(&ops_lock);
        if (o == NULL || !xmx_enabled(dev)) return OCU_ERR_NOT_SUPPORTED;
        memset(caps, 0, sizeof *caps);
        caps->tol = OCU_TOL_DOT;
        caps->accum_dtype = OCU_DT_F32;
        return OCU_OK;
    }
    if (d != NULL && d->op == OCU_OP_QMATMUL) {
        ocl_gemm_plan p;
        ocu_op_support sup;
        if (dev == NULL || caps == NULL) return OCU_ERR_INVALID_VALUE;
        ocu_status st = qm_shape(d, &p);
        if (st != OCU_OK) return st;
        if (ops_support(dev, OCU_OP_QMATMUL, OCU_DT_BF16, &sup) != OCU_OK) return OCU_ERR_NOT_SUPPORTED;
        memset(caps, 0, sizeof *caps);
        caps->tol = OCU_TOL_DOT;
        caps->accum_dtype = OCU_DT_F32;
        return OCU_OK;
    }
    ocl_gemm_plan p;
    int ta, tb;
    ocu_op_support sup;
    if (dev == NULL || caps == NULL) return OCU_ERR_INVALID_VALUE;
    ocu_status st = gemm_shape(d, &p, &ta, &tb);
    if (st != OCU_OK) return st;
    if (ops_support(dev, OCU_OP_GEMM, p.in, &sup) != OCU_OK) return OCU_ERR_NOT_SUPPORTED;
    memset(caps, 0, sizeof *caps);
    caps->tol = OCU_TOL_DOT;
    caps->accum_dtype = OCU_DT_F32;
    caps->scratch_bytes = 2 * 32 * 128 * 4;
    caps->tiles = (uint64_t)((p.M + 127) / 128) * ((p.N + 127) / 128) * p.batch;
    return OCU_OK;
}

static ocu_status ops_plan(ocu_device *dev, const ocu_op_desc *d, ocu_op_plan **out)
{
    if (dev == NULL || out == NULL) return OCU_ERR_INVALID_VALUE;
    if (fa_desc(d)) {
        ocl_gemm_plan p;
        ocu_status st = fa_shape(d, &p);
        if (st != OCU_OK) return st;
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        cl_kernel k = o != NULL && xmx_enabled(dev) ? fa_kernel(dev, o, p.fa_D) : NULL;
        pthread_mutex_unlock(&ops_lock);
        if (k == NULL) return OCU_ERR_NOT_SUPPORTED;
        ocl_gemm_plan *pl = malloc(sizeof *pl);
        if (pl == NULL) return OCU_ERR_OUT_OF_MEMORY;
        *pl = p;
        pl->dev = dev;
        pl->k = k;
        snprintf(pl->name, sizeof pl->name, "ocu_fa(xmx) D%d H%d/%d nq%d nkv%d", pl->fa_D, pl->fa_H, pl->fa_Hkv, pl->fa_nq, pl->fa_nkv);
        *out = pl;
        return OCU_OK;
    }    if (qg_desc(d) || q8_desc(d)) {
        ocl_gemm_plan p;
        ocu_status st = q8_desc(d) ? q8_shape(d, &p) : qg_shape(d, &p);
        if (st != OCU_OK) return st;
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        cl_kernel k = o == NULL || !xmx_enabled(dev) ? NULL : p.qg == 8 ? q8gemm_kernel(dev, o, p.qt) : q4kmoe_kernel(dev, o, p.qg);
        pthread_mutex_unlock(&ops_lock);
        if (k == NULL) return OCU_ERR_NOT_SUPPORTED;
        ocl_gemm_plan *pl = malloc(sizeof *pl);
        if (pl == NULL) return OCU_ERR_OUT_OF_MEMORY;
        *pl = p;
        pl->dev = dev;
        pl->k = k;
        if (pl->qg == 8) {
            /* Few work-groups (64 weight rows x 512 rows of A each; about 64 fit the B70 at a time) and a long K (8K+):
               split K so the last wave is not mostly empty (slices a multiple of 256, partial sums reduced after). */
            const long wg = (long)((pl->N + 63) / 64) * ((pl->M + 511) / 512);
            int S = 1;
            /* Only for a long K: the reduction is a pass over S partial products (Qwen3.6, K 4096 x 32 groups: 3% slower
               split; Qwen3.8-27B, K 17408 x 80 groups: 1955 -> 1434 us plus a 145 us reduction). */
            if (wg < 128 && pl->K >= 8192) { S = (int)((256 + wg - 1) / wg); if (S > 4) S = 4; }
            { const char *fs = getenv("OCU_OPENCL_QX_SPLIT"); if (fs != NULL) S = atoi(fs); }
            pl->S = 1;
            pl->kc = pl->K;
            if (S > 1 && o != NULL && o->reduce != NULL) {
                int kc = (pl->K + S - 1) / S;
                kc = (kc + 255) / 256 * 256;
                S = (pl->K + kc - 1) / kc;
                void *part = NULL;
                if (S > 1 && ocl_mem_alloc(dev, (size_t)S * pl->M * pl->N * sizeof(float), &part) == OCU_OK) {
                    pl->S = S; pl->kc = kc; pl->part = part; pl->reduce = o->reduce;
                }
            }
            snprintf(pl->name, sizeof pl->name, "ocu_qx_gemm(xmx %s) M%d N%d K%d split %d",
                     pl->qt == 8 ? "q8_0" : pl->qt == 4 ? "q4_K" : pl->qt == 5 ? "q5_K" : pl->qt == 6 ? "q6_K" : pl->qt == 44 ? "iq4_xs" :
                     pl->qt == 40 ? "iq4_nl" : pl->qt == 30 ? "q4_0" : pl->qt == 31 ? "q4_1" : pl->qt == 50 ? "q5_0" : "q5_1",
                     pl->M, pl->N, pl->K, pl->S);
        } else
            snprintf(pl->name, sizeof pl->name, pl->qg > 5 ? "ocu_iq%d_moe(xmx) E%d R%d N%d K%d" : "ocu_q%dk_moe(xmx) E%d R%d N%d K%d",
                     pl->qg > 5 ? (pl->qg == 22 ? 2 : 3) : pl->qg, pl->E, pl->R, pl->N, pl->K);
        *out = pl;
        return OCU_OK;
    }
    if (d != NULL && d->op == OCU_OP_QMATMUL) {
        ocl_gemm_plan p;
        ocu_status st = qm_shape(d, &p);
        if (st != OCU_OK) return st;
        pthread_mutex_lock(&ops_lock);
        ocl_ops_dev *o = ops_dev(dev);
        cl_kernel k = o != NULL && xmx_enabled(dev) ? nf4_kernel(dev, o) : NULL;
        pthread_mutex_unlock(&ops_lock);
        if (k == NULL) return OCU_ERR_NOT_SUPPORTED;
        ocl_gemm_plan *pl = malloc(sizeof *pl);
        if (pl == NULL) return OCU_ERR_OUT_OF_MEMORY;
        *pl = p;
        pl->dev = dev;
        pl->k = k;
        snprintf(pl->name, sizeof pl->name, "ocu_nf4_gemm(xmx) M%d N%d K%d", pl->M, pl->N, pl->K);
        *out = pl;
        return OCU_OK;
    }
    ocl_gemm_plan p;
    int ta, tb;
    ocu_status st = gemm_shape(d, &p, &ta, &tb);
    if (st != OCU_OK) return st;
    pthread_mutex_lock(&ops_lock);
    ocl_ops_dev *o = ops_dev(dev);
    pthread_mutex_unlock(&ops_lock);
    if (o == NULL) return OCU_ERR_NOT_SUPPORTED;
    ocl_gemm_plan *pl = malloc(sizeof *pl);
    if (pl == NULL) return OCU_ERR_OUT_OF_MEMORY;
    *pl = p;
    pl->dev = dev;
    pl->k = o->k[ta * 2 + tb];
    pl->k4 = NULL;
    if (p.in == OCU_DT_F32 && p.parr) {
        pthread_mutex_lock(&ops_lock);
        pl->k = sgemm_parr_kernel(dev, o, ta * 2 + tb);
        pthread_mutex_unlock(&ops_lock);
        if (pl->k == NULL) { free(pl); return OCU_ERR_NOT_SUPPORTED; }
    }
    pl->reduce = o->reduce;
    if (p.in != OCU_DT_F32) {
        pthread_mutex_lock(&ops_lock);
        pl->k = xmx_kernel(dev, o, p.in == OCU_DT_BF16, p.out == OCU_DT_F32 ? 0 : p.out == OCU_DT_F16 ? 1 : 2, ta * 2 + tb, p.parr);
        pl->k4 = NULL;
        if (pl->k != NULL && !p.parr && ta == 0 && (tb == 1 || (pl->N >= 32 && pl->N % 2 == 0)) && pl->K >= 32 &&
            pl->K % 8 == 0 && pl->lda % 8 == 0 &&
            pl->ldb % 8 == 0 && (pl->batch == 1 || (pl->sa % 32 == 0 && pl->sb % 32 == 0)) &&
            (long)pl->K * 2 <= 0x7fffffffL && pl->lda * 2 <= 0x7fffffffL && pl->ldb * 2 <= 0x7fffffffL) {
            const long big = (long)((pl->M + 255) / 256) * ((pl->N + 255) / 256) * pl->batch;
            int cfg = big >= 64 ? 0 : 1;
            /* Short M: 256 x 64 tiles read B once, but only pay when there are enough of them. */
            const long tall = (long)((pl->M + 255) / 256) * ((pl->N + 63) / 64) * pl->batch;
            if (pl->M <= 512 && tall >= 32 && getenv("OCU_OPENCL_NO_TALL") == NULL) cfg = 2;
            /* B transposed (weights [N x K]: a Linear layer's forward) with M >= 256 and enough 512 x 64 tiles:
               the swapped kernel (Arc B70, M 512, K 5120: N 17408 1.32 -> 0.87 ms, N 12288 0.92 -> 0.57 ms). */
            const long tsw = (long)((pl->M + 511) / 512) * ((pl->N + 63) / 64) * pl->batch;
            if (tb == 1 && pl->M >= 256 && tsw >= 48 && getenv("OCU_OPENCL_NO_SWAP") == NULL) cfg = 3;
            pl->k4 = hgemm4_kernel(dev, o, p.in == OCU_DT_BF16, p.out == OCU_DT_F32 ? 0 : p.out == OCU_DT_F16 ? 1 : 2, cfg, tb);
            if (pl->k4 == NULL && cfg == 3) {   /* the swapped kernel does not build here: the 2D kernel */
                cfg = pl->M <= 512 && tall >= 32 && getenv("OCU_OPENCL_NO_TALL") == NULL ? 2 : big >= 64 ? 0 : 1;
                o->blk = 1;
                pl->k4 = hgemm4_kernel(dev, o, p.in == OCU_DT_BF16, p.out == OCU_DT_F32 ? 0 : p.out == OCU_DT_F16 ? 1 : 2, cfg, tb);
            }
            /* sub-group grid (the work-group covers 32 sgm4 rows x 64 sgn4 columns) */
            pl->sgm4 = cfg == 3 ? 16 : cfg == 1 ? 4 : 8;
            pl->sgn4 = cfg == 2 || cfg == 3 ? 1 : 4;
        }
        pthread_mutex_unlock(&ops_lock);
        if (pl->k == NULL) { free(pl); return OCU_ERR_NOT_SUPPORTED; }
    }
    pl->S = 1;
    pl->kc = pl->K;
    pl->part = NULL;
    pl->bm = pl->bn = 128;
    if (p.in == OCU_DT_F32 && getenv("OCU_OPENCL_SGEMM_TILES") == NULL) {
        /* Small or skinny shapes (LoRA's rank-16 sides, attention heads): smaller tiles, so
           that the GPU gets enough work-groups and few computed values are thrown away. */
        int bm = 128, bn = 128;
        while (bm > 16 && bm / 2 >= pl->M) bm /= 2;
        while (bn > 16 && bn / 2 >= pl->N) bn /= 2;
        /* The 128 x 128 tile (8 x 8 values per work-item) is several times faster per
           value; smaller ones only when the shape is very small. */
        /* Both sides shrink together (square tiles): the 64 x 128 tile one side at a time gave
           (Arc Pro B70) ran several times slower than either 128 x 128 or 64 x 64 - a 256 x 512 x 2048
           product (an MoE router in prompt processing) 893 -> 69 us, 512 x 256 x 5120 2758 -> 169 us.
           OCU_OPENCL_SGEMM_SHRINK: 0 = one side at a time (before), 1 = square (default),
           2 = no shrinking for the work-group count (split-K adds the rest). */
        static int shrink = -1;
        if (shrink < 0) { const char *e = getenv("OCU_OPENCL_SGEMM_SHRINK"); shrink = e != NULL ? atoi(e) : 1; }
        for (; shrink != 2;) {
            const long wg = (long)((pl->M + bm - 1) / bm) * ((pl->N + bn - 1) / bn) * pl->batch;
            if (wg >= 16 || (bm <= 64 && bn <= 64)) break;
            if (shrink == 1 && bm > 64 && bn > 64) { bm /= 2; bn /= 2; continue; }
            if (bm >= bn && bm > 64) bm /= 2; else if (bn > 64) bn /= 2; else break;
        }
        if (bm != 128 || bn != 128) {
            pthread_mutex_lock(&ops_lock);
            cl_kernel k = sgemm_tile_kernel(dev, o, ta * 2 + tb, bm, bn, p.parr);
            pthread_mutex_unlock(&ops_lock);
            if (k != NULL) { pl->k = k; pl->bm = bm; pl->bn = bn; }
        }
    }
    /* Split-K when the C tiles cannot fill the GPU and K is long (for example
       a 256 x 128 result over K = 50304: 2 tiles). Slices of at least 512. */
    const long tiles = (long)((pl->M + pl->bm - 1) / pl->bm) * ((pl->N + pl->bn - 1) / pl->bn) * pl->batch;
    /* The 2D-block XMX kernel: split K when its tiles cannot fill the GPU (f32 output). */
    if (pl->k4 != NULL && p.out == OCU_DT_F32 && pl->batch == 1 && getenv("OCU_OPENCL_SPLITK") == NULL) {
        const long t4 = (long)((pl->M + 32 * pl->sgm4 - 1) / (32 * pl->sgm4)) * ((pl->N + 64 * pl->sgn4 - 1) / (64 * pl->sgn4));
        /* Only when the tiles are very few: the partial sums and their reduction cost a pass over C. */
        int S = t4 < 16 && pl->K >= 2048 ? (int)((32 + t4 - 1) / t4) : 1;
        /* A very long K (a vocabulary: the LM head in the backward pass) with a few hundred tiles: each
           work-group would walk the whole K. Slices of 16K or more, at most 8. */
        if (S == 1 && pl->K >= 32768 && t4 < 1024) { S = (int)((pl->K + 16383) / 16384); if (S > 8) S = 8; }
        /* A long K (8K to 32K: the down projection's input gradient, M 512 x N 5120 x K 17408) with a few
           hundred tiles: slices of about 4K, at most 4 (measured on Arc B70: 53 -> 79 TFLOPS). */
        else if (S == 1 && pl->K >= 8192 && t4 < 1024) { S = (int)((pl->K + 4095) / 4096); if (S > 4) S = 4; }
        if (S > pl->K / 1024) S = pl->K / 1024;
        { const char *fs = getenv("OCU_OPENCL_SPLIT4"); if (fs != NULL) S = atoi(fs); }
        if (S > 1) {
            int kc = (pl->K + S - 1) / S;
            kc = (kc + 31) / 32 * 32;
            S = (pl->K + kc - 1) / kc;
            void *part = NULL;
            if (S > 1 && ocl_mem_alloc(dev, (size_t)S * pl->M * pl->N * sizeof(float), &part) == OCU_OK) {
                pl->S = S;
                pl->kc = kc;
                pl->part = part;
            }
        }
    }
    /* Also for accuracy: a very long K (a vocabulary) is summed in slices of
       at most 8192, so no output adds 150000 products in one chain. */
    const int long_k = pl->K > 16384;
    /* Skinny results (LoRA's rank-16 side: a few work-groups) split even a short K, in slices of 128 or more. */
    const int skinny = tiles < 32 && pl->K >= 512;
    if (p.in == OCU_DT_F32 && pl->batch == 1 && !pl->parr && (tiles < 128 || long_k) && (pl->K >= 2048 || skinny) &&
        getenv("OCU_OPENCL_SPLITK") == NULL) {
        int S = tiles < 128 ? (int)((256 + tiles - 1) / tiles) : 1;
        if (S > pl->K / (skinny && pl->K < 2048 ? 128 : 512)) S = pl->K / (skinny && pl->K < 2048 ? 128 : 512);
        if (long_k && S < (pl->K + 8191) / 8192) S = (pl->K + 8191) / 8192;
        if (S > 1) {
            int kc = (pl->K + S - 1) / S;
            kc = (kc + 31) / 32 * 32;
            S = (pl->K + kc - 1) / kc;
            void *part = NULL;
            if (S > 1 && ocl_mem_alloc(dev, (size_t)S * pl->M * pl->N * sizeof(float), &part) == OCU_OK) {
                pl->S = S;
                pl->kc = kc;
                pl->part = part;
            }
        }
    }
    snprintf(pl->name, sizeof pl->name, pl->bm != 128 || pl->bn != 128 ? "%s %c%c M%d N%d K%d x%d split %d t" : "%s %c%c M%d N%d K%d x%d split %d",
             p.in == OCU_DT_F32 ? "ocu_sgemm" : p.in == OCU_DT_F16 ? "ocu_hgemm(xmx f16)" : "ocu_hgemm(xmx bf16)",
             ta ? 'T' : 'N', tb ? 'T' : 'N', pl->M, pl->N, pl->K, pl->batch, pl->S);
    *out = pl;
    return OCU_OK;
}

static ocu_status ops_execute(ocu_op_plan *pl, ocu_queue *q, const ocu_tensor *t, uint32_t n)
{
    if (pl != NULL && device_faulted(pl->dev)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard */
    if (pl != NULL && pl->fa) {
        const uint32_t want = pl->fa_mask ? 5u : 4u;
        if (t == NULL || n != want) return OCU_ERR_INVALID_VALUE;
        ocu_device *d = pl->dev;
        if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
        const ocu_tensor *tq = &t[0], *tk = &t[1], *tv = &t[2], *tm = pl->fa_mask ? &t[3] : NULL, *to = &t[n - 1];
        const size_t D = (size_t)pl->fa_D;
        if (!table_has(d, tq->data, ((size_t)(pl->fa_H - 1) * pl->fa_qs + (size_t)(pl->fa_nq - 1) * pl->fa_qr + D) * 2) ||
            !table_has(d, tk->data, ((size_t)(pl->fa_Hkv - 1) * pl->fa_ks + (size_t)(pl->fa_nkv - 1) * pl->fa_kr + D) * 2) ||
            !table_has(d, tv->data, ((size_t)(pl->fa_Hkv - 1) * pl->fa_vs + (size_t)(pl->fa_nkv - 1) * pl->fa_vr + D) * 2) ||
            (tm != NULL && !table_has(d, tm->data, ((size_t)(pl->fa_nq - 1) * pl->fa_mr + (size_t)pl->fa_nkv) * 2)) ||
            !table_has(d, to->data, ((size_t)(pl->fa_nq - 1) * pl->fa_oq + (size_t)(pl->fa_H - 1) * pl->fa_oh + D) * 4))
            return OCU_ERR_NOT_SUPPORTED;
        /* 2D block reads: 64-byte aligned bases */
        if (((uintptr_t)tq->data & 63) != 0 || ((uintptr_t)tk->data & 63) != 0 || ((uintptr_t)tv->data & 63) != 0)
            return OCU_ERR_NOT_SUPPORTED;
        ocu_queue *queue = q != NULL ? q : d->sync_q;
        const ocl_api *a = ocl_load();
        const int qp = (int)(pl->fa_qr * 2), kp = (int)(pl->fa_kr * 2), vp = (int)(pl->fa_vr * 2), mp = (int)pl->fa_mr;
        const int rows_wg = 8 * 4;   /* MT 1, SGW 4 */
        size_t lws[3] = {64, 1, 1}, gws[3] = {(size_t)((pl->fa_nq + rows_wg - 1) / rows_wg) * 64, (size_t)pl->fa_H,
                                              (size_t)(pl->fa_D > 128 ? 2 : 1)};
        cl_event ev = NULL;
        pthread_mutex_lock(&ops_lock);
        cl_uint i = 0;
        cl_int err = a->SetKernelArg(pl->k, i++, sizeof(int), &pl->fa_nq);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->fa_nkv);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->fa_H);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->fa_Hkv);
        err |= a->SetKernelArg(pl->k, i++, sizeof(float), &pl->fa_scale);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, tq->data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &qp);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->fa_qs);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, tk->data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &kp);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->fa_ks);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, tv->data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &vp);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->fa_vs);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, tm != NULL ? tm->data : tq->data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &mp);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->fa_mask);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, to->data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->fa_oq);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->fa_oh);
        if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, pl->k, 3, NULL, gws, lws, 0, NULL, &ev);
        pthread_mutex_unlock(&ops_lock);
        if (err == CL_SUCCESS && trace_on()) trace_add_name(pl->name, ev);
        return finish_enqueue(queue, q == NULL, err, ev);
    }
    if (pl != NULL && pl->qg == 8) {        if (t == NULL || n != 3) return OCU_ERR_INVALID_VALUE;
        ocu_device *d = pl->dev;
        if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
        if (!table_has(d, t[0].data, ((size_t)(pl->M - 1) * pl->lda + pl->K) * 2) ||
            !table_has(d, t[1].data, (size_t)(pl->N - 1) * pl->wstride + (size_t)(pl->K / pl->R) * pl->E) ||
            !table_has(d, t[2].data, ((size_t)(pl->M - 1) * pl->ldc + pl->N) * 4))
            return OCU_ERR_NOT_SUPPORTED;
        /* 2D block reads of A: 64-byte aligned base, row pitch a multiple of 16 bytes; weights by 2-byte loads */
        if (((uintptr_t)t[0].data & 63) != 0 || (pl->lda * 2) % 16 != 0 || ((uintptr_t)t[1].data & 1) != 0 || pl->wstride % 2 != 0)
            return OCU_ERR_NOT_SUPPORTED;
        ocu_queue *queue = q != NULL ? q : d->sync_q;
        const ocl_api *a = ocl_load();
        const int lda = (int)pl->lda, ldc = (int)pl->ldc;
        const int split = pl->S > 1, ldp = pl->N, kc = split ? pl->kc : pl->K;
        size_t lws[3] = {256, 1, 1}, gws[3] = {(size_t)((pl->N + 63) / 64) * 256, (size_t)((pl->M + 511) / 512), (size_t)(split ? pl->S : 1)};
        cl_event ev = NULL, ev_main = NULL;
        pthread_mutex_lock(&ops_lock);
        cl_uint i = 0;
        cl_int err = a->SetKernelArg(pl->k, i++, sizeof(int), &pl->M);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->N);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->K);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[0].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &lda);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[1].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->wstride);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, split ? pl->part : t[2].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), split ? &ldp : &ldc);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &kc);
        if (err == CL_SUCCESS)
            err = a->EnqueueNDRangeKernel(queue->q, pl->k, 3, NULL, gws, lws, 0, NULL, split ? (trace_on() ? &ev_main : NULL) : &ev);
        if (err == CL_SUCCESS && split) {   /* C = sum of the S partial products (in slice order) */
            const float one = 1.0f, zero = 0.0f;
            const long ldc_l = pl->ldc;
            cl_uint r = 0;
            err = a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->M);
            err |= a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->N);
            err |= a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->S);
            err |= a->SetKernelArg(pl->reduce, r++, sizeof(float), &one);
            err |= a->SetKernelArg(pl->reduce, r++, sizeof(float), &zero);
            err |= a->SetKernelArgSVMPointer(pl->reduce, r++, pl->part);
            err |= a->SetKernelArgSVMPointer(pl->reduce, r++, t[2].data);
            err |= a->SetKernelArg(pl->reduce, r++, sizeof(long), &ldc_l);
            size_t rl[3] = {16, 16, 1}, rg[3] = {(size_t)(pl->N + 15) / 16 * 16, (size_t)(pl->M + 15) / 16 * 16, 1};
            if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, pl->reduce, 3, NULL, rg, rl, 0, NULL, &ev);
        }
        pthread_mutex_unlock(&ops_lock);
        if (err == CL_SUCCESS && trace_on()) {
            if (ev_main != NULL) { trace_add_name(pl->name, ev_main); trace_add_name("[qx split-K reduce]", ev); }
            else trace_add_name(pl->name, ev);
        }
        if (ev_main != NULL) a->ReleaseEvent(ev_main);
        return finish_enqueue(queue, q == NULL, err, ev);
    }
    if (pl != NULL && pl->qg) {
        if (t == NULL || n != 4) return OCU_ERR_INVALID_VALUE;
        ocu_device *d = pl->dev;
        if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
        /* every byte the kernel can touch is in this backend's allocations */
        const size_t bsz = pl->qg == 5 ? 176 : pl->qg == 22 ? 82 : pl->qg == 21 ? 110 : 144;
        const size_t grid_words = pl->qg == 22 ? 2048 : pl->qg == 21 ? 512 : 0;
        if (!table_has(d, t[0].data, (size_t)pl->R * pl->lda * 2) || !table_has(d, t[2].data, (size_t)(pl->E + 1 + pl->R + grid_words) * 4) ||
            !table_has(d, t[1].data, (size_t)(pl->E - 1) * pl->wstride + (size_t)pl->N * (pl->K / 256) * bsz) ||
            !table_has(d, t[3].data, ((size_t)(pl->M - 1) * pl->ldc + pl->N) * 4))
            return OCU_ERR_NOT_SUPPORTED;
        /* 2D block reads of A: 64-byte aligned base, row pitch a multiple of 16 bytes */
        /* K-quant weights by 16-byte loads (IQ types: byte loads, any alignment) */
        if (((uintptr_t)t[0].data & 63) != 0 || (pl->lda * 2) % 16 != 0 ||
            (pl->qg <= 5 && (((uintptr_t)t[1].data & 15) != 0 || pl->wstride % 16 != 0)))
            return OCU_ERR_NOT_SUPPORTED;
        ocu_queue *queue = q != NULL ? q : d->sync_q;
        const ocl_api *a = ocl_load();
        const int lda = (int)pl->lda, ldc = (int)pl->ldc;
        const int cols = 16 * OCU_Q4KMOE_SGN;
        /* grid z: work-groups per expert (32-row chunks, strided); chunks past an expert's rows return at once */
        const int zc = (pl->R + 31) / 32 < 8 ? (pl->R + 31) / 32 : 8;
        size_t lws[3] = {(size_t)cols, 1, 1}, gws[3] = {(size_t)((pl->N + cols - 1) / cols) * cols, (size_t)pl->E, (size_t)zc};
        cl_event ev = NULL;
        pthread_mutex_lock(&ops_lock);
        cl_uint i = 0;
        cl_int err = a->SetKernelArg(pl->k, i++, sizeof(int), &pl->N);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->K);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->E);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->R);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[0].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &lda);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[1].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(long), &pl->wstride);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[2].data);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[3].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &ldc);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->M);
        if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, pl->k, 3, NULL, gws, lws, 0, NULL, &ev);
        pthread_mutex_unlock(&ops_lock);
        if (err == CL_SUCCESS && trace_on()) trace_add_name(pl->name, ev);
        return finish_enqueue(queue, q == NULL, err, ev);
    }
    if (pl != NULL && pl->qm) {
        if (t == NULL || n != 4) return OCU_ERR_INVALID_VALUE;
        ocu_device *d = pl->dev;
        if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
        for (int i = 0; i < 4; ++i)
            if (!table_has(d, t[i].data, 1)) return OCU_ERR_NOT_SUPPORTED;
        if ((((uintptr_t)t[0].data | (uintptr_t)t[1].data) & 63) != 0) return OCU_ERR_NOT_SUPPORTED;
        ocu_queue *queue = q != NULL ? q : d->sync_q;
        const ocl_api *a = ocl_load();
        const int lda = (int)pl->lda, ldc = (int)pl->ldc;
        size_t lws[3] = {128, 1, 1}, gws[3] = {(size_t)((pl->N + 63) / 64) * 128, (size_t)((pl->M + 127) / 128), 1};
        cl_event ev = NULL;
        pthread_mutex_lock(&ops_lock);
        cl_uint i = 0;
        cl_int err = a->SetKernelArg(pl->k, i++, sizeof(int), &pl->M);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->N);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &pl->K);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[0].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &lda);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[1].data);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[2].data);
        err |= a->SetKernelArgSVMPointer(pl->k, i++, t[3].data);
        err |= a->SetKernelArg(pl->k, i++, sizeof(int), &ldc);
        err |= a->SetKernelArg(pl->k, i++, sizeof(float), &pl->beta);
        if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, pl->k, 3, NULL, gws, lws, 0, NULL, &ev);
        pthread_mutex_unlock(&ops_lock);
        if (err == CL_SUCCESS && trace_on()) trace_add_name(pl->name, ev);
        return finish_enqueue(queue, q == NULL, err, ev);
    }
    if (pl == NULL || t == NULL || n != 3) return OCU_ERR_INVALID_VALUE;
    ocu_device *d = pl->dev;
    if (q != NULL && q->dev != d) return OCU_ERR_INVALID_HANDLE;
    /* only memory this backend allocated (SVM pointers) */
    if (!table_has(d, t[0].data, 2) || !table_has(d, t[1].data, 2) || !table_has(d, t[2].data, 2))
        return OCU_ERR_NOT_SUPPORTED;
    ocu_queue *queue = q != NULL ? q : d->sync_q;
    const ocl_api *a = ocl_load();
    const int xmx = pl->in != OCU_DT_F32;
    size_t lws[3] = {xmx ? 128 : 16, xmx ? 1 : 16, 1};
    size_t gws[3] = {(size_t)((pl->N + 127) / 128) * (xmx ? 128 : 16), (size_t)((pl->M + 127) / 128) * (xmx ? 1 : 16),
                     (size_t)pl->batch * pl->S};
    if (!xmx) {
        gws[0] = (size_t)((pl->N + pl->bn - 1) / pl->bn) * 16;
        gws[1] = (size_t)((pl->M + pl->bm - 1) / pl->bm) * 16;
    }
    /* The block loads need 64-byte aligned matrices. */
    cl_kernel kern = pl->k;
    if (pl->k4 != NULL && ((uintptr_t)t[0].data & 63) == 0 && ((uintptr_t)t[1].data & 63) == 0) {
        kern = pl->k4;
        const int wm = 32 * pl->sgm4, wn = 64 * pl->sgn4;
        lws[0] = (size_t)16 * pl->sgm4 * pl->sgn4;
        gws[0] = (size_t)((pl->N + wn - 1) / wn) * lws[0];
        gws[1] = (size_t)((pl->M + wm - 1) / wm);
    }
    /* A split plan of the 2D kernel runs unsplit on the fallback kernel (misaligned matrices). */
    const int S_run = (xmx && kern != pl->k4) ? 1 : pl->S;
    const int split = S_run > 1;
    gws[2] = (size_t)pl->batch * S_run;
    const float one = 1.0f, zero = 0.0f;
    const long ldp = pl->N, sp = (long)pl->M * pl->N;
    cl_event ev = NULL;
    pthread_mutex_lock(&ops_lock);
    cl_uint i = 0;
    cl_int err = a->SetKernelArg(kern, i++, sizeof(int), &pl->M);
    err |= a->SetKernelArg(kern, i++, sizeof(int), &pl->N);
    err |= a->SetKernelArg(kern, i++, sizeof(int), &pl->K);
    err |= a->SetKernelArg(kern, i++, sizeof(float), split ? &one : &pl->alpha);
    err |= a->SetKernelArg(kern, i++, sizeof(float), split ? &zero : &pl->beta);
    err |= a->SetKernelArgSVMPointer(kern, i++, t[0].data);
    err |= a->SetKernelArg(kern, i++, sizeof(long), &pl->lda);
    err |= a->SetKernelArg(kern, i++, sizeof(long), &pl->sa);
    err |= a->SetKernelArgSVMPointer(kern, i++, t[1].data);
    err |= a->SetKernelArg(kern, i++, sizeof(long), &pl->ldb);
    err |= a->SetKernelArg(kern, i++, sizeof(long), &pl->sb);
    err |= a->SetKernelArgSVMPointer(kern, i++, split ? pl->part : t[2].data);
    err |= a->SetKernelArg(kern, i++, sizeof(long), split ? &ldp : &pl->ldc);
    err |= a->SetKernelArg(kern, i++, sizeof(long), split ? &sp : &pl->sc);
    if (!xmx || kern == pl->k4) {
        const int kc_run = split ? pl->kc : pl->K;
        err |= a->SetKernelArg(kern, i++, sizeof(int), &S_run);
        err |= a->SetKernelArg(kern, i++, sizeof(int), &kc_run);
    }
    if (err == CL_SUCCESS && pl->parr) {
        /* The matrices are reached through the arrays: name every allocation. */
        pthread_mutex_lock(&d->lock);
        size_t na = d->count;
        void **ptrs = malloc((na ? na : 1) * sizeof(void *));
        if (ptrs == NULL) err = CL_OUT_OF_HOST_MEMORY;
        else {
            for (size_t j = 0; j < na; ++j) ptrs[j] = d->allocs[j].ptr;
            if (na > 0) err = a->SetKernelExecInfo(kern, ocl_load()->usm_device_memory ? CL_KERNEL_EXEC_INFO_USM_PTRS_INTEL : CL_KERNEL_EXEC_INFO_SVM_PTRS, na * sizeof(void *), ptrs);
            free(ptrs);
        }
        pthread_mutex_unlock(&d->lock);
    }
    /* With the trace on, a split run's main kernel gets its own event too: the reduction alone
       used to carry the plan's name, and the main kernel's time showed up as a gap. */
    cl_event ev_main = NULL;
    if (err == CL_SUCCESS)
        err = a->EnqueueNDRangeKernel(queue->q, kern, 3, NULL, gws, lws, 0, NULL, split ? (trace_on() ? &ev_main : NULL) : &ev);
    if (err == CL_SUCCESS && split) {
        cl_uint r = 0;
        err = a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->M);
        err |= a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->N);
        err |= a->SetKernelArg(pl->reduce, r++, sizeof(int), &pl->S);
        err |= a->SetKernelArg(pl->reduce, r++, sizeof(float), &pl->alpha);
        err |= a->SetKernelArg(pl->reduce, r++, sizeof(float), &pl->beta);
        err |= a->SetKernelArgSVMPointer(pl->reduce, r++, pl->part);
        err |= a->SetKernelArgSVMPointer(pl->reduce, r++, t[2].data);
        err |= a->SetKernelArg(pl->reduce, r++, sizeof(long), &pl->ldc);
        size_t rl[3] = {16, 16, 1}, rg[3] = {(size_t)(pl->N + 15) / 16 * 16, (size_t)(pl->M + 15) / 16 * 16, 1};
        if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, pl->reduce, 3, NULL, rg, rl, 0, NULL, &ev);
    }
    pthread_mutex_unlock(&ops_lock);
    if (err == CL_SUCCESS && trace_on()) {
        if (kern == pl->k4 && pl->name[0] != '2') { memmove(pl->name + 3, pl->name, sizeof pl->name - 3); memcpy(pl->name, "2d ", 3); pl->name[sizeof pl->name - 1] = 0; }
        if (ev_main != NULL) {
            trace_add_name(pl->name, ev_main);   /* retains it */
            trace_add_name("[gemm split-K reduce]", ev);
        } else {
            trace_add_name(pl->name, ev);
        }
    }
    if (ev_main != NULL) a->ReleaseEvent(ev_main);
    return finish_enqueue(queue, q == NULL, err, ev);
}

static ocu_status ops_destroy(ocu_op_plan *pl)
{
    if (pl != NULL && pl->part != NULL) ocl_mem_free(pl->dev, pl->part); /* waits for queued work */
    free(pl);
    return OCU_OK;
}

static const ocu_op_table ocl_ops = {
    .version = OCU_OPS_VERSION,
    .struct_size = sizeof(ocu_op_table),
    .support = ops_support,
    .query = ops_query,
    .plan = ops_plan,
    .execute = ops_execute,
    .destroy = ops_destroy,
    .stats = NULL,
};

/* ---- 2D device-to-device copies as one kernel (card runtime-memcpy2d-provider) ----
   cudaMemcpy2D rows used to be one clEnqueueSVMMemcpy each; llama.cpp issues such
   copies with up to ~10^5 short rows per call. One work item per element of
   16, 4 or 1 bytes, chosen from the alignment of pointers, pitches and width. */
static const char *k_copy2d_src =
    "#define K(NAME, T) kernel void NAME(global uchar *dst, ulong dpitch, global const uchar *src, ulong spitch,\\\n"
    "    ulong w, ulong n) {\\\n"
    "    ulong i = get_global_id(0); if (i >= n) return;\\\n"
    "    ulong r = i / w, c = i - r * w;\\\n"
    "    ((global T *)(dst + r * dpitch))[c] = ((global const T *)(src + r * spitch))[c]; }\n"
    "K(ocu_copy2d_16, uint4)\n"
    "K(ocu_copy2d_4, uint)\n"
    "K(ocu_copy2d_1, uchar)\n";

typedef struct { ocu_device *dev; int state; cl_kernel k[3]; pthread_mutex_t lock; } ocl_copy2d_dev;
static ocl_copy2d_dev copy2d_devs[16];
static pthread_mutex_t copy2d_lock = PTHREAD_MUTEX_INITIALIZER;

static ocl_copy2d_dev *copy2d_dev(ocu_device *d)
{
    pthread_mutex_lock(&copy2d_lock);
    ocl_copy2d_dev *o = NULL;
    for (int i = 0; i < 16 && o == NULL; ++i)
        if (copy2d_devs[i].dev == d) o = &copy2d_devs[i];
    if (o == NULL) {
        for (int i = 0; i < 16 && o == NULL; ++i)
            if (copy2d_devs[i].dev == NULL) o = &copy2d_devs[i];
        if (o != NULL) {
            const ocl_api *a = ocl_load();
            o->dev = d;
            o->state = -1;
            pthread_mutex_init(&o->lock, NULL);
            cl_int err = CL_SUCCESS;
            const char *src = k_copy2d_src;
            cl_program prog = a->CreateProgramWithSource(d->ctx, 1, &src, NULL, &err);
            if (prog != NULL && a->BuildProgram(prog, 1, &d->entry->device, "-cl-std=CL3.0", NULL, NULL) == CL_SUCCESS) {
                const char *names[3] = {"ocu_copy2d_16", "ocu_copy2d_4", "ocu_copy2d_1"};
                o->state = 1;
                for (int v = 0; v < 3; ++v) {
                    o->k[v] = a->CreateKernel(prog, names[v], &err);
                    if (o->k[v] == NULL) o->state = -1;
                }
            } else if (verbose()) {
                fprintf(stderr, "ocu opencl: the 2D copy kernel does not build here; rows are copied one by one\n");
            }
            if (prog != NULL) a->ReleaseProgram(prog); /* the kernels keep it */
        }
    }
    pthread_mutex_unlock(&copy2d_lock);
    return o != NULL && o->state == 1 ? o : NULL;
}

static ocu_status ocl_copy_2d(ocu_device *d, ocu_queue *q, void *dst, size_t dpitch, const void *src,
                              size_t spitch, size_t width, size_t height, ocu_copy_dir dir)
{
    if (d == NULL || (q != NULL && q->dev != d)) return OCU_ERR_INVALID_HANDLE;
    if (device_faulted(d)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard */
    if (dir != OCU_COPY_DEVICE_TO_DEVICE) return OCU_ERR_NOT_SUPPORTED;
    if (width == 0 || height == 0) return OCU_OK;
    if (dst == NULL || src == NULL || width > dpitch || width > spitch) return OCU_ERR_INVALID_VALUE;
    size_t dspan, sspan;
    if (__builtin_mul_overflow(height - 1, dpitch, &dspan) || __builtin_add_overflow(dspan, width, &dspan) ||
        __builtin_mul_overflow(height - 1, spitch, &sspan) || __builtin_add_overflow(sspan, width, &sspan))
        return OCU_ERR_INVALID_VALUE;
    if (!table_has(d, dst, dspan) || !table_has(d, src, sspan)) return OCU_ERR_INVALID_VALUE;
    ocl_copy2d_dev *o = copy2d_dev(d);
    if (o == NULL) return OCU_ERR_NOT_SUPPORTED;
    uintptr_t al = (uintptr_t)dst | (uintptr_t)src | dpitch | spitch | width;
    int v = (al & 15) == 0 ? 0 : (al & 3) == 0 ? 1 : 2;
    cl_ulong elem = v == 0 ? 16 : v == 1 ? 4 : 1;
    cl_ulong w = width / elem, n, dp = dpitch, sp = spitch;
    if (__builtin_mul_overflow(w, (cl_ulong)height, &n)) return OCU_ERR_INVALID_VALUE;
    const ocl_api *a = ocl_load();
    ocu_queue *queue = q != NULL ? q : d->sync_q;
    size_t local = 256, global = (size_t)((n + local - 1) / local * local);
    cl_event ev = NULL;
    pthread_mutex_lock(&o->lock);
    cl_kernel k = o->k[v];
    cl_int err = a->SetKernelArgSVMPointer(k, 0, dst);
    err |= a->SetKernelArg(k, 1, sizeof dp, &dp);
    err |= a->SetKernelArgSVMPointer(k, 2, src);
    err |= a->SetKernelArg(k, 3, sizeof sp, &sp);
    err |= a->SetKernelArg(k, 4, sizeof w, &w);
    err |= a->SetKernelArg(k, 5, sizeof n, &n);
    if (err == CL_SUCCESS) err = a->EnqueueNDRangeKernel(queue->q, k, 1, NULL, &global, &local, 0, NULL, &ev);
    pthread_mutex_unlock(&o->lock);
    if (err == CL_SUCCESS && trace_on()) trace_add_name("[memcpy2D D2D]", ev);
    return finish_enqueue(queue, q == NULL, err, ev);
}

static const ocu_copy_provider ocl_copy = {
    .version = OCU_COPY_PROVIDER_VERSION,
    .struct_size = sizeof(ocu_copy_provider),
    .copy_2d = ocl_copy_2d,
};

static const void *ocl_get_provider(const char *library)
{
    if (library != NULL && strcmp(library, OCU_OPS_PROVIDER) == 0) return &ocl_ops;
    if (library != NULL && strcmp(library, OCU_COPY_PROVIDER) == 0) return &ocl_copy;
    return NULL;
}

static ocu_status ocl_kernel_launch(ocu_queue *q, ocu_kernel *k, const ocu_launch_params *p)
{
    if (q != NULL && device_faulted(q->dev)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard */
    HP_B(HP_LAUNCH);
    ocu_status r_ = ocl_kernel_launch_impl(q, k, p);
    HP_E(HP_LAUNCH);
    return r_;
}

static ocu_status ocl_mem_copy(ocu_device *d, ocu_queue *q, void *dst, const void *src, size_t bytes, ocu_copy_dir dir)
{
    if (device_faulted(d)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard */
    HP_B(HP_COPY);
    ocu_status r_ = ocl_mem_copy_impl(d, q, dst, src, bytes, dir);
    HP_E(HP_COPY);
    return r_;
}

static ocu_status ocl_mem_set(ocu_device *d, ocu_queue *q, void *dst, int value, size_t bytes)
{
    if (device_faulted(d)) return OCU_ERR_LAUNCH_FAILED;  /* fault guard */
    HP_B(HP_SET);
    ocu_status r_ = ocl_mem_set_impl(d, q, dst, value, bytes);
    HP_E(HP_SET);
    return r_;
}

static ocu_status ocl_queue_sync(ocu_queue *q)
{
    HP_B(HP_SYNC);
    ocu_status r_ = ocl_queue_sync_impl(q);
    HP_E(HP_SYNC);
    return r_;
}

static ocu_status ocl_marker_record(ocu_marker *m, ocu_queue *q)
{
    HP_B(HP_MARK);
    ocu_status r_ = ocl_marker_record_impl(m, q);
    HP_E(HP_MARK);
    return r_;
}

static ocu_status ocl_mem_alloc(ocu_device *d, size_t bytes, void **ptr)
{
    HP_B(HP_ALLOC);
    ocu_status r_ = ocl_mem_alloc_impl(d, bytes, ptr);
    HP_E(HP_ALLOC);
    return r_;
}

static ocu_status ocl_mem_free(ocu_device *d, void *ptr)
{
    HP_B(HP_FREE);
    ocu_status r_ = ocl_mem_free_impl(d, ptr);
    HP_E(HP_FREE);
    return r_;
}

static const ocu_backend g_opencl = {
    .abi = OCU_BACKEND_ABI,
    .name = "opencl",
    .dev_count = ocl_dev_count,
    .dev_info = ocl_dev_info,
    .dev_open = ocl_dev_open,
    .dev_close = ocl_dev_close,
    .mem_alloc = ocl_mem_alloc,
    .mem_free = ocl_mem_free,
    .mem_copy = ocl_mem_copy,
    .mem_set = ocl_mem_set,
    .mem_info = ocl_mem_info,
    .host_alloc_pinned = ocl_host_alloc_pinned,
    .host_free_pinned = ocl_host_free_pinned,
    .queue_create = ocl_queue_create,
    .queue_destroy = ocl_queue_destroy,
    .queue_sync = ocl_queue_sync,
    .queue_query = ocl_queue_query,
    .module_load = ocl_module_load,
    .module_unload = ocl_module_unload,
    .module_get_kernel = ocl_module_get_kernel,
    .kernel_launch = ocl_kernel_launch,
    .marker_create = ocl_marker_create,
    .marker_destroy = ocl_marker_destroy,
    .marker_record = ocl_marker_record,
    .marker_wait = ocl_marker_wait,
    .marker_query = ocl_marker_query,
    .marker_elapsed_ms = ocl_marker_elapsed_ms,
    .get_provider = ocl_get_provider,
    .module_get_global = ocl_module_get_global,
    .kernel_arg_sizes = ocl_kernel_arg_sizes,
    .mem_alloc_shared = ocl_mem_alloc_shared,
    .host_register = NULL,
    .host_unregister = NULL,
};

const ocu_backend *ocu_backend_opencl(void) { return &g_opencl; }
