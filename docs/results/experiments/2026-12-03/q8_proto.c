// Prototype host: dense q8_0 x f16 GEMM (q8_kernel.cl) on the B70. Usage: q8_proto kernel.cl M N K
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static uint32_t rs = 1;
static uint32_t rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }

static double timeit(cl_command_queue q, cl_kernel k, int dim, const size_t *gws, const size_t *lws)
{
    double best = 1e30;
    for (int it = 0; it < 300; ++it) clEnqueueNDRangeKernel(q, k, dim, NULL, gws, lws, 0, NULL, NULL);   // clocks up
    clFinish(q);
    for (int it = 0; it < 50; ++it) {
        cl_event ev;
        cl_int err = clEnqueueNDRangeKernel(q, k, dim, NULL, gws, lws, 0, NULL, &ev);
        if (err) { printf("enqueue %d\n", err); exit(1); }
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1;
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL);
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
        if ((t1 - t0) / 1e3 < best) best = (t1 - t0) / 1e3;
        clReleaseEvent(ev);
    }
    return best;
}

int main(int argc, char **argv)
{
    const int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]);
    const int SGMv = getenv("SGM") ? atoi(getenv("SGM")) : 16;
    const long ldw = (long)(K / 32) * 34;
    uint8_t *W = malloc((size_t)ldw * N);
    for (long i = 0; i < ldw * N; ++i) W[i] = (uint8_t)rnd();
    for (long n = 0; n < N; ++n)
        for (int b = 0; b < K / 32; ++b) { uint16_t d = f2h(0.001f + (rnd() % 1000) * 1e-5f); memcpy(W + n * ldw + b * 34, &d, 2); }
    const int lda = K;
    uint16_t *A = malloc((size_t)M * lda * 2);
    for (long i = 0; i < (long)M * lda; ++i) A[i] = f2h(((int)(rnd() % 2001) - 1000) * 1e-3f);
    cl_platform_id plats[8]; cl_uint np; clGetPlatformIDs(8, plats, &np);
    cl_device_id dev = 0;
    for (cl_uint i = 0; i < np && !dev; ++i) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_int err; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    FILE *fk = fopen(argv[1], "rb"); static char buf[1 << 20]; size_t nr = fread(buf, 1, sizeof buf - 1, fk); buf[nr] = 0; fclose(fk);
    const char *src = buf;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    char bopt[128]; snprintf(bopt, sizeof bopt, "-cl-std=CL3.0 -DSGM=%d %s", SGMv, getenv("BOPT") ? getenv("BOPT") : "");
    err = clBuildProgram(p, 1, &dev, bopt, NULL, NULL);
    if (err) { static char log[200000]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("build %d\n%s\n", err, log); return 1; }
    cl_kernel kk = clCreateKernel(p, "q8gemm", &err), kd = clCreateKernel(p, "q8deq", &err);
    cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)M * lda * 2, A, &err);
    cl_mem dW = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)ldw * N, W, &err);
    cl_mem dC = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)M * N * 4, NULL, &err);
    cl_mem dO = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)N * K * 2, NULL, &err);
    int ldc = N;
    clSetKernelArg(kk, 0, 4, &M); clSetKernelArg(kk, 1, 4, &N); clSetKernelArg(kk, 2, 4, &K);
    clSetKernelArg(kk, 3, sizeof dA, &dA); clSetKernelArg(kk, 4, 4, &lda); clSetKernelArg(kk, 5, sizeof dW, &dW);
    clSetKernelArg(kk, 6, 8, &ldw); clSetKernelArg(kk, 7, sizeof dC, &dC); clSetKernelArg(kk, 8, 4, &ldc);
    size_t lws[2] = {(size_t)(16 * SGMv), 1}, gws[2] = {(size_t)((N + 63) / 64) * 16 * SGMv, (size_t)((M + 32 * SGMv - 1) / (32 * SGMv))};
    clSetKernelArg(kd, 0, sizeof dW, &dW); clSetKernelArg(kd, 1, 8, &ldw); clSetKernelArg(kd, 2, 4, &K); clSetKernelArg(kd, 3, sizeof dO, &dO);
    size_t g2[2] = {(size_t)K / 2, (size_t)N};
    const double td = timeit(q, kd, 2, g2, NULL);
    const double t = timeit(q, kk, 2, gws, lws);
    float *C = malloc((size_t)M * N * 4);
    clEnqueueReadBuffer(q, dC, CL_TRUE, 0, (size_t)M * N * 4, C, 0, NULL, NULL);
    double maxrel = 0;
    for (int smp = 0; smp < 400; ++smp) {
        const int m = rnd() % M, n = rnd() % N;
        double s = 0, sa = 0;
        for (int k = 0; k < K; ++k) {
            const uint8_t *blk = W + (long)n * ldw + (k / 32) * 34; uint16_t du; memcpy(&du, blk, 2);
            const double w = h2f(du) * (double)(int8_t)blk[2 + k % 32], a = h2f(A[(long)m * lda + k]);
            s += w * a; sa += fabs(w * a);
        }
        const double rel = fabs(C[(long)m * N + n] - s) / (sa > 0 ? sa : 1);
        if (rel > maxrel) maxrel = rel;
    }
    printf("M%d N%d K%d SGM%d: q8gemm %.1f us (%.1f TFLOPS); dequant alone %.1f us; max err/sum|t| %.2e\n", M, N, K, SGMv, t,
           2.0 * M * N * K / t / 1e6, td, maxrel);
    return 0;
}
