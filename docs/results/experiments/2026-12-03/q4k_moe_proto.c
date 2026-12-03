// Prototype: grouped (MoE) q4_K x f16 GEMM on Intel XMX (DPAS), OpenCL C, for llama.cpp's MUL_MAT_ID in prompt processing.
// C[dst_row(r), n] = sum_k A[r, k] * dequant(W[e(r)])[n, k], rows r of A grouped by expert (bounds[e] .. bounds[e+1]).
// Qwen3.6-35B-A3B shapes: E 256 experts, N 512, K 2048, R 4096 rows (512 tokens x 8 experts used).
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *src =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable\n"
"// q4_K block: half d, half dmin, uchar scales[12], uchar qs[128] (144 bytes, 256 values)\n"
"inline void get_scale_min_k4(int j, global const uchar *q, uchar *d, uchar *m) {\n"
"    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }\n"
"    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }\n"
"}\n"
"// one work-group = one expert x 16*SGN columns; each sub-group 16 columns (one per lane) x all rows of the expert, TM row tiles of 8 at a time\n"
"#define SGN 4\n"
"#define TM 4\n"
"__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGN, 1, 1)))\n"
"kernel void q4k_moe(int N, int K, global const half *A, global const uchar *W, long w_expert_bytes,\n"
"                    global const int *bounds, global const int *dst_row, global float *C, int ldc)\n"
"{\n"
"    const int e = get_group_id(1), lane = get_sub_group_local_id(), sg = get_sub_group_id();\n"
"    const int n = get_group_id(0) * 16 * SGN + sg * 16 + lane;\n"
"    const int r0 = bounds[e], r1 = bounds[e + 1];\n"
"    if (r0 >= r1) return;\n"
"    const int nb = K / 256;\n"
"    global const uchar *Wn = W + (long)e * w_expert_bytes + (long)min(n, N - 1) * nb * 144;\n"
"    for (int m0 = r0; m0 < r1; m0 += 8 * TM) {\n"
"        float8 acc[TM];\n"
"        for (int t = 0; t < TM; ++t) acc[t] = (float8)0.0f;\n"
"        for (int b = 0; b < nb; ++b) {\n"
"            global const uchar *blk = Wn + b * 144;\n"
"            const float d = vload_half(0, (global const half *)blk), dmin = vload_half(1, (global const half *)blk);\n"
"            global const uchar *sc = blk + 4;\n"
"            global const uchar *qs = blk + 16;\n"
"            for (int j = 0; j < 4; ++j) {            // 64 k: sub-blocks 2j (low nibbles) and 2j+1 (high nibbles)\n"
"                uchar s0, m0_, s1, m1;\n"
"                get_scale_min_k4(2 * j, sc, &s0, &m0_); get_scale_min_k4(2 * j + 1, sc, &s1, &m1);\n"
"                const half2 dl = (half2)((half)(d * s0), (half)(d * s1));\n"
"                const half2 ml = (half2)((half)(dmin * m0_), (half)(dmin * m1));\n"
"                const uint4 qa = vload4(0, (global const uint *)(qs + 32 * j));\n"
"                const uint4 qb = vload4(0, (global const uint *)(qs + 32 * j + 16));\n"
"                const uint qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};\n"
"                for (int s = 0; s < 4; ++s) {        // 16 k each: s 0,1 low nibbles of bytes 0-15 / 16-31, s 2,3 high nibbles\n"
"                    const int hi = s >> 1, part = s & 1;\n"
"                    const half sc_ = hi ? dl.y : dl.x, mn_ = hi ? ml.y : ml.x;\n"
"                    int8 bv;\n"
"                    int tmp[8];\n"
"                    for (int i = 0; i < 4; ++i) {      // 4 bytes per uint -> 4 values -> 2 VNNI pairs\n"
"                        const uint w = qw[4 * part + i] >> (4 * hi);\n"
"                        const half v0 = (half)(w & 15) * sc_ - mn_, v1 = (half)((w >> 8) & 15) * sc_ - mn_;\n"
"                        const half v2 = (half)((w >> 16) & 15) * sc_ - mn_, v3 = (half)((w >> 24) & 15) * sc_ - mn_;\n"
"                        tmp[2 * i] = as_int((half2)(v0, v1));\n"
"                        tmp[2 * i + 1] = as_int((half2)(v2, v3));\n"
"                    }\n"
"                    bv = (int8)(tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7]);\n"
"                    const int k0 = b * 256 + 64 * j + 32 * hi + 16 * part;\n"
"                    for (int t = 0; t < TM; ++t) {\n"
"                        short8 a;\n"
"                        for (int r = 0; r < 8; ++r) {\n"
"                            const int row = min(m0 + 8 * t + r, r1 - 1);\n"
"                            a[r] = as_short(intel_sub_group_block_read_us((global const ushort *)(A + (long)row * K + k0)));\n"
"                        }\n"
"                        acc[t] = intel_sub_group_f16_f16_matrix_mad_k16(a, bv, acc[t]);\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"        for (int t = 0; t < TM; ++t) {\n"
"            const float v[8] = {acc[t].s0, acc[t].s1, acc[t].s2, acc[t].s3, acc[t].s4, acc[t].s5, acc[t].s6, acc[t].s7};\n"
"            for (int r = 0; r < 8; ++r) {\n"
"                const int row = m0 + 8 * t + r;\n"
"                if (row < r1 && n < N) C[(long)dst_row[row] * ldc + n] = v[r];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n";

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static uint32_t rs = 1;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }

int main(int argc, char **argv)
{
    const int E = 256, N = 512, K = 2048, R = 4096, nb = K / 256;
    const long wexp = (long)N * nb * 144;
    uint8_t *W = malloc(wexp * E);
    for (long i = 0; i < wexp * E; ++i) W[i] = (uint8_t)rnd();
    for (long blk = 0; blk < (long)E * N * nb; ++blk) {      // sane d, dmin
        uint16_t d = f2h(0.001f + (rnd() % 1000) * 1e-5f), dm = f2h((rnd() % 1000) * 1e-5f);
        memcpy(W + blk * 144, &d, 2); memcpy(W + blk * 144 + 2, &dm, 2);
    }
    uint16_t *A = malloc((size_t)R * K * 2);
    for (long i = 0; i < (long)R * K; ++i) A[i] = f2h(((int)(rnd() % 2001) - 1000) * 1e-3f);
    int *bounds = malloc((E + 1) * 4), *dst = malloc(R * 4);
    { // rows per expert: random around R/E
        int cnt[256] = {0};
        for (int r = 0; r < R; ++r) cnt[(rnd() % E + rnd() % E) / 2]++;
        bounds[0] = 0; for (int e = 0; e < E; ++e) bounds[e + 1] = bounds[e] + cnt[e];
        for (int r = 0; r < R; ++r) dst[r] = (r * 7919) % R;   // a permutation (7919 prime, R power of 2)
    }
    cl_platform_id plats[8]; cl_uint np; clGetPlatformIDs(8, plats, &np);
    cl_device_id dev = 0;
    for (cl_uint i = 0; i < np && !dev; ++i) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_int err; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    if (argc > 1) { FILE *fk = fopen(argv[1], "rb"); static char buf[1 << 20]; size_t nr = fread(buf, 1, sizeof buf - 1, fk); buf[nr] = 0; fclose(fk); src = buf; }
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    const int NBv = getenv("NB") ? atoi(getenv("NB")) : 1, SGNv = getenv("SGN") ? atoi(getenv("SGN")) : 4; char bopt[128]; snprintf(bopt, sizeof bopt, "-cl-std=CL3.0 -DNB=%d -DSGN=%d %s", NBv, SGNv, getenv("BOPT") ? getenv("BOPT") : ""); err = clBuildProgram(p, 1, &dev, bopt, NULL, NULL);
    if (err) { char log[20000]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("build %d\n%s\n", err, log); return 1; }
    cl_kernel kk = clCreateKernel(p, "q4k_moe", &err);
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)R * K * 2, A, &err);
    cl_mem dW = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wexp * E, W, &err);
    cl_mem dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (E + 1) * 4, bounds, &err);
    cl_mem dD = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, R * 4, dst, &err);
    cl_mem dC = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)R * N * 4, NULL, &err);
    int ldc = N;
    clSetKernelArg(kk, 0, 4, &N); clSetKernelArg(kk, 1, 4, &K); clSetKernelArg(kk, 2, sizeof dA, &dA); clSetKernelArg(kk, 3, sizeof dW, &dW);
    clSetKernelArg(kk, 4, 8, &wexp); clSetKernelArg(kk, 5, sizeof dB, &dB); clSetKernelArg(kk, 6, sizeof dD, &dD); clSetKernelArg(kk, 7, sizeof dC, &dC); clSetKernelArg(kk, 8, 4, &ldc); if (argc > 1) clSetKernelArg(kk, 9, 4, &R);
    size_t lws[2] = {(size_t)(16 * SGNv), 1}, gws[2] = {(size_t)((N + 16 * SGNv * NBv - 1) / (16 * SGNv * NBv)) * 16 * SGNv, (size_t)E};
    double best = 1e30;
    for (int it = 0; it < 20; ++it) {
        cl_event ev; err = clEnqueueNDRangeKernel(q, kk, 2, NULL, gws, lws, 0, NULL, &ev);
        if (err) { printf("enqueue %d\n", err); return 1; }
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
        if ((t1 - t0) / 1e3 < best) best = (t1 - t0) / 1e3;
        clReleaseEvent(ev);
    }
    float *C = malloc((size_t)R * N * 4);
    clEnqueueReadBuffer(q, dC, CL_TRUE, 0, (size_t)R * N * 4, C, 0, NULL, NULL);
    // reference for a sample of (row, n)
    double maxrel = 0; int checked = 0;
    for (int smp = 0; smp < 400; ++smp) {
        const int r = rnd() % R, n = rnd() % N;
        int e = 0; while (bounds[e + 1] <= r) ++e;
        const uint8_t *Wn = W + (long)e * wexp + (long)n * nb * 144;
        double s = 0, sa = 0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = Wn + b * 144; uint16_t du, mu; memcpy(&du, blk, 2); memcpy(&mu, blk + 2, 2);
            const float d = h2f(du), dmin = h2f(mu); const uint8_t *scl = blk + 4, *qs = blk + 16;
            for (int j = 0; j < 8; ++j) {
                uint8_t sc, m;
                if (j < 4) { sc = scl[j] & 63; m = scl[j + 4] & 63; } else { sc = (scl[j + 4] & 0xF) | ((scl[j - 4] >> 6) << 4); m = (scl[j + 4] >> 4) | ((scl[j] >> 6) << 4); }
                for (int l = 0; l < 32; ++l) {
                    const int qv = (qs[32 * (j / 2) + l] >> (4 * (j & 1))) & 15;
                    const double w = d * sc * qv - dmin * m, a = h2f(A[(long)r * K + b * 256 + 32 * j + l]);
                    s += w * a; sa += fabs(w * a);
                }
            }
        }
        const double got = C[(long)dst[r] * N + n], rel = fabs(got - s) / (sa > 0 ? sa : 1);
        if (rel > maxrel) maxrel = rel;
        ++checked;
    }
    const double flops = 2.0 * R * N * K, wbytes = (double)wexp * E;
    printf("q4k_moe XMX: %.1f us (best of 20), %.1f TFLOPS, weights %.0f GB/s; max error / sum|terms| over %d samples: %.2e\n",
           best, flops / best / 1e6, wbytes / best / 1e3, checked, maxrel);
    return 0;
}
