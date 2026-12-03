// ocublasAttentionF16 (OpenGPU extension): attention forward against a double reference. Grouped-query heads,
// query and key counts that are not multiples of the kernel's blocks, a causal mask and no mask, padded strides
// (llama.cpp's KV cache layout: all heads of a position in one row), head sizes 64, 128 and 256.
// Where the backend has no such operation (the CPU path), the call must return CUBLAS_STATUS_NOT_SUPPORTED: SKIP.
//   ocu-nvcc [--ocu-target=spirv] tests/libs/cublas_attention.cu -lcublas -o cublas_attention
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "ocu_cublas_ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static uint32_t rs = 5;
static float rndf() { rs = rs * 1664525u + 1013904223u; return ((int)((rs >> 8) % 2001) - 1000) * 1e-3f; }
static float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

static int run(cublasHandle_t h, int H, int Hkv, int nq, int nkv, int D, bool causal, bool &skipped)
{
    const long long qr = D, qh = (long long)nq * D;              // Q [H][nq][D]
    const long long kr = (long long)Hkv * D + 32, kh = D;        // K, V rows of all heads, padded
    const long long mr = nkv + 8;                                // mask rows padded
    const long long orow = (long long)H * D + 16, oh = D;        // O rows padded
    std::vector<uint16_t> Q((size_t)H * qh), K((size_t)nkv * kr), V((size_t)nkv * kr), M((size_t)nq * mr);
    for (auto &x : Q) x = f2h(rndf() * 2);
    for (auto &x : K) x = f2h(rndf() * 2);
    for (auto &x : V) x = f2h(rndf());
    for (int q = 0; q < nq; ++q)
        for (int j = 0; j < mr; ++j) M[(size_t)q * mr + j] = j <= nkv - nq + q ? f2h(0.0f) : (uint16_t)0xFC00;
    std::vector<float> O((size_t)nq * orow, -7.0f);
    void *dQ, *dK, *dV, *dM; float *dO;
    cudaMalloc(&dQ, Q.size() * 2); cudaMalloc(&dK, K.size() * 2); cudaMalloc(&dV, V.size() * 2);
    cudaMalloc(&dM, M.size() * 2); cudaMalloc(&dO, O.size() * 4);
    cudaMemcpy(dQ, Q.data(), Q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), K.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), V.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dM, M.data(), M.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dO, O.data(), O.size() * 4, cudaMemcpyHostToDevice);
    const float scale = 1.0f / std::sqrt((float)D);
    const cublasStatus_t st = ocublasAttentionF16(h, H, Hkv, nq, nkv, D, dQ, qh, qr, dK, kh, kr, dV, kh, kr,
                                                  causal ? dM : nullptr, mr, scale, dO, orow, oh);
    cudaDeviceSynchronize();
    int bad = 0;
    if (st == CUBLAS_STATUS_NOT_SUPPORTED) {
        skipped = true;
    } else if (st != CUBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: status %d\n", (int)st);
        bad = 1;
    } else {
        cudaMemcpy(O.data(), dO, O.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        std::vector<double> s(nkv);
        for (int q = 0; q < nq; ++q)
            for (int hh = 0; hh < H; ++hh) {
                const int hk = hh / (H / Hkv);
                double mx = -1e300;
                for (int j = 0; j < nkv; ++j) {
                    if (causal && j > nkv - nq + q) { s[j] = -1e300; continue; }
                    double d = 0;
                    for (int e = 0; e < D; ++e) d += (double)h2f(Q[hh * qh + q * qr + e]) * h2f(K[j * kr + hk * kh + e]);
                    s[j] = d * scale;
                    if (s[j] > mx) mx = s[j];
                }
                double l = 0;
                for (int j = 0; j < nkv; ++j) { s[j] = s[j] < -1e299 ? 0 : std::exp(s[j] - mx); l += s[j]; }
                for (int e = 0; e < D; ++e) {
                    double o = 0;
                    for (int j = 0; j < nkv; ++j) o += s[j] * h2f(V[j * kr + hk * kh + e]);
                    o /= l;
                    const double err = std::fabs(O[(size_t)q * orow + hh * oh + e] - o);
                    if (!(err <= worst)) worst = err;
                    if (!(err <= 2e-3) && bad++ < 5)
                        std::printf("FAIL: q %d h %d d %d: %g, want %g\n", q, hh, e, O[(size_t)q * orow + hh * oh + e], o);
                }
            }
        for (int q = 0; q < nq; ++q)                                      // the row padding stays untouched
            for (long long e = (long long)H * D; e < orow; ++e)
                if (O[(size_t)q * orow + e] != -7.0f && bad++ < 10) std::printf("FAIL: wrote padding of row %d\n", q);
        std::printf("H%d/%d nq%d nkv%d D%d %s: max |error| %.2e %s\n", H, Hkv, nq, nkv, D, causal ? "causal" : "no mask", worst,
                    bad ? "FAIL" : "ok");
    }
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dM); cudaFree(dO);
    return bad;
}

int main()
{
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL: cublasCreate\n"); return 1; }
    bool skipped = false;
    int bad = 0;
    bad += run(h, 4, 2, 70, 100, 64, true, skipped);      // nq, nkv not multiples of 64 / 32
    bad += run(h, 4, 4, 33, 33, 64, false, skipped);      // no mask, no grouping
    bad += run(h, 8, 2, 128, 300, 128, true, skipped);
    bad += run(h, 2, 1, 17, 64, 256, true, skipped);
    bad += run(h, 6, 3, 1, 50, 128, true, skipped);       // one query row
    cublasDestroy(h);
    if (skipped) { std::printf("SKIP: no attention operation on this backend (CUBLAS_STATUS_NOT_SUPPORTED)\n"); return bad ? 1 : 0; }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
