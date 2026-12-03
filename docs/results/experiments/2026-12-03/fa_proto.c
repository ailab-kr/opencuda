// Prototype host for fa_kernel.cl: usage fa_proto kernel.cl D nq nkv H Hkv [MT SGW]
// Q [H][nq][D] f16; K, V [nkv][Hkv][D] f16 (llama.cpp's KV cache rows: all heads of a position together);
// causal mask (the nq queries are the last nq positions); O [nq][H][D] f32. Checks sampled rows against double.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static uint32_t rs = 3;
static float rndf(void) { rs = rs * 1664525u + 1013904223u; return ((int)((rs >> 8) % 2001) - 1000) * 1e-3f; }

int main(int argc, char **argv)
{
    const int D = atoi(argv[2]), nq = atoi(argv[3]), nkv = atoi(argv[4]), H = atoi(argv[5]), Hkv = atoi(argv[6]);
    const int MTv = argc > 7 ? atoi(argv[7]) : 1, SGWv = argc > 8 ? atoi(argv[8]) : 8;
    const float scale = 1.0f / sqrtf((float)D);
    uint16_t *Q = malloc((size_t)H * nq * D * 2), *K = malloc((size_t)nkv * Hkv * D * 2), *V = malloc((size_t)nkv * Hkv * D * 2);
    uint16_t *Mk = malloc((size_t)nq * nkv * 2);
    for (size_t i = 0; i < (size_t)H * nq * D; ++i) Q[i] = f2h(rndf() * 2);
    for (size_t i = 0; i < (size_t)nkv * Hkv * D; ++i) { K[i] = f2h(rndf() * 2); V[i] = f2h(rndf()); }
    for (int q = 0; q < nq; ++q)
        for (int k = 0; k < nkv; ++k) Mk[(size_t)q * nkv + k] = k <= nkv - nq + q ? f2h(0.0f) : 0xFC00;   // -inf
    cl_platform_id plats[8]; cl_uint np; clGetPlatformIDs(8, plats, &np);
    cl_device_id dev = 0;
    for (cl_uint i = 0; i < np && !dev; ++i) clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_int err; cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue cq = clCreateCommandQueueWithProperties(ctx, dev, qp, &err);
    FILE *fk = fopen(argv[1], "rb"); static char buf[1 << 20]; size_t nr = fread(buf, 1, sizeof buf - 1, fk); buf[nr] = 0; fclose(fk);
    const char *src = buf;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    char opt[256]; snprintf(opt, sizeof opt, "-cl-std=CL3.0 -DD=%d -DMT=%d -DSGW=%d -DDSPLIT=%s %s %s", D, MTv, SGWv, getenv("DSPLIT") ? getenv("DSPLIT") : "1", getenv("GRF128") ? "" : "-cl-intel-256-GRF-per-thread", getenv("BOPT") ? getenv("BOPT") : "");
    err = clBuildProgram(p, 1, &dev, opt, NULL, NULL);
    if (err) { static char log[200000]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("build %d\n%s\n", err, log); return 1; }
    cl_kernel k = clCreateKernel(p, "ocu_fa", &err);
    cl_mem dQ = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)H * nq * D * 2, Q, &err);
    cl_mem dK = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)nkv * Hkv * D * 2, K, &err);
    cl_mem dV = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)nkv * Hkv * D * 2, V, &err);
    cl_mem dM = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)nq * nkv * 2, Mk, &err);
    cl_mem dO = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)nq * H * D * 4, NULL, &err);
    int qpitch = D * 2, kpitch = Hkv * D * 2, mp = nkv; long qhs = (long)nq * D, khs = D, ohs = (long)H * D;
    int a = 0;
    clSetKernelArg(k, a++, 4, &nq); clSetKernelArg(k, a++, 4, &nkv); clSetKernelArg(k, a++, 4, &H); clSetKernelArg(k, a++, 4, &Hkv);
    clSetKernelArg(k, a++, 4, &scale);
    clSetKernelArg(k, a++, sizeof dQ, &dQ); clSetKernelArg(k, a++, 4, &qpitch); clSetKernelArg(k, a++, 8, &qhs);
    clSetKernelArg(k, a++, sizeof dK, &dK); clSetKernelArg(k, a++, 4, &kpitch); clSetKernelArg(k, a++, 8, &khs);
    clSetKernelArg(k, a++, sizeof dV, &dV); clSetKernelArg(k, a++, 4, &kpitch); clSetKernelArg(k, a++, 8, &khs);
    int hm = 1; long ohh = D;
    clSetKernelArg(k, a++, sizeof dM, &dM); clSetKernelArg(k, a++, 4, &mp); clSetKernelArg(k, a++, 4, &hm);
    clSetKernelArg(k, a++, sizeof dO, &dO); clSetKernelArg(k, a++, 8, &ohs); clSetKernelArg(k, a++, 8, &ohh);
    const int rows_wg = 8 * MTv * SGWv;
    const int DS = getenv("DSPLIT") ? atoi(getenv("DSPLIT")) : 1;
    size_t lws[3] = {(size_t)16 * SGWv, 1, 1}, gws[3] = {(size_t)((nq + rows_wg - 1) / rows_wg) * 16 * SGWv, (size_t)H, (size_t)DS};
    for (int i = 0; i < 100; ++i) clEnqueueNDRangeKernel(cq, k, 3, NULL, gws, lws, 0, NULL, NULL);
    clFinish(cq);
    double best = 1e30;
    for (int i = 0; i < 20; ++i) {
        cl_event ev; err = clEnqueueNDRangeKernel(cq, k, 3, NULL, gws, lws, 0, NULL, &ev);
        if (err) { printf("enqueue %d\n", err); return 1; }
        clWaitForEvents(1, &ev);
        cl_ulong t0, t1; clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
        if ((t1 - t0) / 1e3 < best) best = (t1 - t0) / 1e3;
        clReleaseEvent(ev);
    }
    float *O = malloc((size_t)nq * H * D * 4);
    clEnqueueReadBuffer(cq, dO, CL_TRUE, 0, (size_t)nq * H * D * 4, O, 0, NULL, NULL);
    if (getenv("DBG")) {
        for (int q = 0; q < 2; ++q) for (int j = 0; j < 4; ++j) {
            double d = 0; for (int e = 0; e < D; ++e) d += (double)h2f(Q[(size_t)q * D + e]) * h2f(K[((size_t)j * Hkv) * D + e]);
            printf("S[%d][%d] gpu %g ref %g   mask gpu %g\n", q, j, O[(size_t)q * H * D + j], d, O[(size_t)q * H * D + 32 + j]);
        }
        return 0;
    }
    double worst = 0;
    double *s = malloc(nkv * sizeof(double));
    for (int smp = 0; smp < 48; ++smp) {
        const int q = (smp * 7919 + 13) % nq, h = (smp * 31) % H, hk = h / (H / Hkv);
        double mx = -1e300;
        for (int j = 0; j < nkv; ++j) {
            if (j > nkv - nq + q) { s[j] = -1e300; continue; }
            double d = 0;
            for (int e = 0; e < D; ++e) d += (double)h2f(Q[((size_t)h * nq + q) * D + e]) * h2f(K[((size_t)j * Hkv + hk) * D + e]);
            s[j] = d * scale; if (s[j] > mx) mx = s[j];
        }
        double l = 0;
        for (int j = 0; j < nkv; ++j) { s[j] = s[j] < -1e299 ? 0 : exp(s[j] - mx); l += s[j]; }
        for (int e = 0; e < D; ++e) {
            double o = 0;
            for (int j = 0; j < nkv; ++j) o += s[j] * h2f(V[((size_t)j * Hkv + hk) * D + e]);
            o /= l;
            const double err2 = fabs(O[((size_t)q * H + h) * D + e] - o);
            if (!(err2 <= worst)) worst = err2;   /* NaN too */
        }
    }
    // causal: about half the score matrix is computed (the skipped blocks are not counted)
    const double flops = 4.0 * D * H * (double)nq * (nkv - nq / 2.0);
    printf("O[0..3] %g %g %g %g\n", O[0], O[1], O[2], O[3]);
    printf("D%d nq%d nkv%d H%d Hkv%d MT%d SGW%d: %.1f us, %.1f TFLOPS (causal), max |err| %.2e\n", D, nq, nkv, H, Hkv, MTv, SGWv,
           best, flops / best / 1e6, worst);
    return 0;
}
