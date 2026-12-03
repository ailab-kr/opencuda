// ocublasGemmQ8 / ocublasGemmQuant (OpenGPU extensions): dense GEMM with GGML quantised weights (q8_0, Q4_K, Q5_K,
// Q6_K, IQ4_XS, IQ4_NL), against a double reference that dequantises the blocks as GGML does.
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

static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static int bsize(ocublasQuantType t)
{
    switch (t) {
    case OCUBLAS_QUANT_Q8_0: return 34;
    case OCUBLAS_QUANT_Q4_K: return 144;
    case OCUBLAS_QUANT_Q5_K: return 176;
    case OCUBLAS_QUANT_Q6_K: return 210;
    case OCUBLAS_QUANT_IQ4_XS: return 136;
    case OCUBLAS_QUANT_Q4_1: return 20;
    case OCUBLAS_QUANT_Q5_0: return 22;
    case OCUBLAS_QUANT_Q5_1: return 24;
    default: return 18;   /* IQ4_NL, q4_0 */
    }
}
static int bvals(ocublasQuantType t)
{
    return t == OCUBLAS_QUANT_Q4_K || t == OCUBLAS_QUANT_Q5_K || t == OCUBLAS_QUANT_Q6_K || t == OCUBLAS_QUANT_IQ4_XS ? 256 : 32;
}
static const char *tname(ocublasQuantType t)
{
    static const char *n[] = {"q8_0", "q4_K", "q5_K", "q6_K", "iq4_xs", "iq4_nl", "q4_0", "q4_1", "q5_0", "q5_1"};
    return n[t];
}
// value i (< bvals) of block b
static double deq(ocublasQuantType t, const uint8_t *b, int i)
{
    uint16_t du; std::memcpy(&du, t == OCUBLAS_QUANT_Q6_K ? b + 208 : b, 2);
    const double d = h2f(du);
    switch (t) {
    case OCUBLAS_QUANT_Q8_0: return d * (int8_t)b[2 + i];
    case OCUBLAS_QUANT_IQ4_NL: return d * kv4[(b[2 + i % 16] >> (i < 16 ? 0 : 4)) & 15];
    case OCUBLAS_QUANT_Q4_0: case OCUBLAS_QUANT_Q4_1: case OCUBLAS_QUANT_Q5_0: case OCUBLAS_QUANT_Q5_1: {   // GGML dequantize_row_q4_0 ...
        const int qs_off = t == OCUBLAS_QUANT_Q4_0 ? 2 : t == OCUBLAS_QUANT_Q4_1 ? 4 : t == OCUBLAS_QUANT_Q5_0 ? 6 : 8;
        int q = (b[qs_off + i % 16] >> (i < 16 ? 0 : 4)) & 15;
        if (t == OCUBLAS_QUANT_Q5_0 || t == OCUBLAS_QUANT_Q5_1) {
            uint32_t qh; std::memcpy(&qh, b + (t == OCUBLAS_QUANT_Q5_0 ? 2 : 4), 4);
            q |= ((qh >> i) & 1) << 4;
        }
        if (t == OCUBLAS_QUANT_Q4_0) return d * (q - 8);
        if (t == OCUBLAS_QUANT_Q5_0) return d * (q - 16);
        uint16_t mu; std::memcpy(&mu, b + 2, 2);
        return d * q + h2f(mu);
    }
    case OCUBLAS_QUANT_Q4_K: case OCUBLAS_QUANT_Q5_K: {   // GGML dequantize_row_q4_K / q5_K, get_scale_min_k4
        uint16_t mu; std::memcpy(&mu, b + 2, 2);
        const int j = i / 32, l = i % 32;
        const uint8_t *q = b + 4;
        int sc, m;
        if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
        else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
        const int off = t == OCUBLAS_QUANT_Q5_K ? 48 : 16;
        int v = (b[off + 32 * (j / 2) + l] >> (4 * (j & 1))) & 15;
        if (t == OCUBLAS_QUANT_Q5_K) v |= ((b[16 + l] >> j) & 1) << 4;
        return d * sc * v - h2f(mu) * m;
    }
    case OCUBLAS_QUANT_Q6_K: {                            // GGML dequantize_row_q6_K
        const int hf = i / 128, w = i % 128, qu = w / 32, l = w % 32;
        const int lo = (b[64 * hf + l + 32 * (qu & 1)] >> (4 * (qu >> 1))) & 15;
        const int hi = (b[128 + 32 * hf + l] >> (2 * qu)) & 3;
        return d * (int8_t)b[192 + 8 * hf + l / 16 + 2 * qu] * ((lo | (hi << 4)) - 32);
    }
    default: {                                            // IQ4_XS: GGML dequantize_row_iq4_xs
        uint16_t sh; std::memcpy(&sh, b + 2, 2);
        const int ib = i / 32, l = i % 32;
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        return d * (ls - 32) * kv4[(b[8 + 16 * ib + l % 16] >> (l < 16 ? 0 : 4)) & 15];
    }
    }
}

static int run(cublasHandle_t h, ocublasQuantType qt, int M, int N, int K, int lda, int ldc, long long ldw, bool &skipped)
{
    const int bs = bsize(qt), bv = bvals(qt);
    std::vector<uint8_t> W((size_t)ldw * bs * N);
    for (auto &v : W) v = (uint8_t)rnd();
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < K / bv; ++b) {
            uint8_t *blk = &W[((size_t)n * ldw + b) * bs];
            const uint16_t d = f2h(0.001f + (rnd() % 1000) * 1e-5f), dm = f2h((rnd() % 1000) * 1e-5f);
            std::memcpy(qt == OCUBLAS_QUANT_Q6_K ? blk + 208 : blk, &d, 2);
            if (qt == OCUBLAS_QUANT_Q4_K || qt == OCUBLAS_QUANT_Q5_K || qt == OCUBLAS_QUANT_Q4_1 || qt == OCUBLAS_QUANT_Q5_1)
                std::memcpy(blk + 2, &dm, 2);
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
    const cublasStatus_t st = qt == OCUBLAS_QUANT_Q8_0 ? ocublasGemmQ8(h, M, N, K, dA, lda, dW, ldw, dC, ldc)
                                                       : ocublasGemmQuant(h, qt, M, N, K, dA, lda, dW, ldw, dC, ldc);
    cudaDeviceSynchronize();
    int bad = 0;
    if (st == CUBLAS_STATUS_NOT_SUPPORTED) {
        skipped = true;
    } else if (st != CUBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: %s M%d N%d K%d status %d\n", tname(qt), M, N, K, (int)st);
        bad = 1;
    } else {
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        std::vector<double> wrow(K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) wrow[k] = deq(qt, &W[((size_t)n * ldw + k / bv) * bs], k % bv);
            for (int m = 0; m < M; ++m) {
                double s = 0, sa = 0;
                for (int k = 0; k < K; ++k) { const double t = h2f(A[(size_t)m * lda + k]) * wrow[k]; s += t; sa += std::fabs(t); }
                const double err = std::fabs(C[(size_t)m * ldc + n] - s) / (sa > 0 ? sa : 1);
                if (err > worst) worst = err;
                if (err > 1e-3 && bad++ < 5) std::printf("FAIL: %s M%d N%d K%d C[%d][%d] = %g, want %g\n", tname(qt), M, N, K, m, n, C[(size_t)m * ldc + n], s);
            }
        }
        for (int m = 0; m < M; ++m)
            for (int n = N; n < ldc; ++n)
                if (C[(size_t)m * ldc + n] != -7.0f && bad++ < 10) std::printf("FAIL: M%d N%d K%d wrote C[%d][%d] past N\n", M, N, K, m, n);
        std::printf("%s M%d N%d K%d lda %d ldc %d ldw %lld: worst error / sum|terms| %.2e %s\n", tname(qt), M, N, K, lda, ldc, ldw, worst, bad ? "FAIL" : "ok");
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
    for (int q = 0; q < 10; ++q) {
        const ocublasQuantType qt = (ocublasQuantType)q;
        const int bv = bvals(qt);
        bad += run(h, qt, 512, 200, 256, 256, 200, 256 / bv, skipped);         // N not a multiple of 64
        bad += run(h, qt, 37, 64, 512, 520, 70, 512 / bv + 1, skipped);        // M not a multiple of 32, lda > K, ldc > N, ldw > K/bv
        bad += run(h, qt, 600, 96, 2048, 2048, 101, 2048 / bv, skipped);       // M > 512, odd ldc (scalar stores)
        bad += run(h, qt, 1, 130, 512, 512, 130, 512 / bv, skipped);           // one row
        bad += run(h, qt, 300, 130, 4352, 4352, 130, 4352 / bv, skipped);      // few work-groups, long K: split-K, short last slice
    }
    cublasDestroy(h);
    if (skipped) { std::printf("SKIP: no quantised GEMM on this backend (CUBLAS_STATUS_NOT_SUPPORTED)\n"); return bad ? 1 : 0; }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
