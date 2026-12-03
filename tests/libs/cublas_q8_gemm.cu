// ocublasGemmQ8 (OpenGPU extension): dense GEMM with q8 (GGML q8_0) weights, against a double reference.
// Shapes with N not a multiple of the 64-row weight tile, M not a multiple of 32 or above 512 (several work-group
// rows), lda > K, ldc > N, and a gap between weight rows (ldw > K/32). Columns past N must stay untouched.
// Where the backend has no such product (the CPU path), the call must return CUBLAS_STATUS_NOT_SUPPORTED: SKIP.
//   ocu-nvcc [--ocu-target=spirv] tests/libs/cublas_q8_gemm.cu -lcublas -o cublas_q8_gemm
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "ocu_cublas_ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rs = 11;
static uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

static int run(cublasHandle_t h, int M, int N, int K, int lda, int ldc, long long ldw, bool &skipped)
{
    std::vector<uint8_t> W((size_t)ldw * 34 * N);
    for (auto &v : W) v = (uint8_t)rnd();
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < K / 32; ++b) {
            const uint16_t d = f2h(0.001f + (rnd() % 1000) * 1e-5f);
            std::memcpy(&W[((size_t)n * ldw + b) * 34], &d, 2);
        }
    std::vector<uint16_t> A((size_t)M * lda, 0);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k) A[(size_t)m * lda + k] = f2h(((int)(rnd() % 2001) - 1000) * 1e-3f);
    std::vector<float> C((size_t)M * ldc, -7.0f);
    void *dA, *dW; float *dC;
    cudaMalloc(&dA, A.size() * 2); cudaMalloc(&dW, W.size()); cudaMalloc(&dC, C.size() * 4);
    cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice);
    const cublasStatus_t st = ocublasGemmQ8(h, M, N, K, dA, lda, dW, ldw, dC, ldc);
    cudaDeviceSynchronize();
    int bad = 0;
    if (st == CUBLAS_STATUS_NOT_SUPPORTED) {
        skipped = true;
    } else if (st != CUBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: M%d N%d K%d status %d\n", M, N, K, (int)st);
        bad = 1;
    } else {
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        std::vector<double> wrow(K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const uint8_t *blk = &W[((size_t)n * ldw + k / 32) * 34];
                uint16_t du; std::memcpy(&du, blk, 2);
                wrow[k] = h2f(du) * (double)(int8_t)blk[2 + k % 32];
            }
            for (int m = 0; m < M; ++m) {
                double s = 0, sa = 0;
                for (int k = 0; k < K; ++k) { const double t = h2f(A[(size_t)m * lda + k]) * wrow[k]; s += t; sa += std::fabs(t); }
                const double err = std::fabs(C[(size_t)m * ldc + n] - s) / (sa > 0 ? sa : 1);
                if (err > worst) worst = err;
                if (err > 1e-3 && bad++ < 5) std::printf("FAIL: M%d N%d K%d C[%d][%d] = %g, want %g\n", M, N, K, m, n, C[(size_t)m * ldc + n], s);
            }
        }
        for (int m = 0; m < M; ++m)
            for (int n = N; n < ldc; ++n)
                if (C[(size_t)m * ldc + n] != -7.0f && bad++ < 10) std::printf("FAIL: M%d N%d K%d wrote C[%d][%d] past N\n", M, N, K, m, n);
        std::printf("M%d N%d K%d lda %d ldc %d ldw %lld: worst error / sum|terms| %.2e %s\n", M, N, K, lda, ldc, ldw, worst, bad ? "FAIL" : "ok");
    }
    cudaFree(dA); cudaFree(dW); cudaFree(dC);
    return bad;
}

int main()
{
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL: cublasCreate\n"); return 1; }
    bool skipped = false;
    int bad = 0;
    bad += run(h, 512, 200, 256, 256, 200, 8, skipped);      // N not a multiple of 64
    bad += run(h, 37, 64, 128, 136, 70, 5, skipped);         // M not a multiple of 32, lda > K, ldc > N, ldw > K/32
    bad += run(h, 600, 96, 2048, 2048, 101, 64, skipped);    // M > 512, odd ldc (scalar stores)
    bad += run(h, 1, 130, 512, 512, 130, 16, skipped);       // one row
    if (skipped) { std::printf("SKIP: no q8 GEMM on this backend (CUBLAS_STATUS_NOT_SUPPORTED)\n"); return bad ? 1 : 0; }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
