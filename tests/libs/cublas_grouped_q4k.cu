// ocublasGemmGroupedQ4K / ocublasGemmGroupedQ5K (OpenGPU extensions): grouped mixture-of-experts product with GGML
// Q4_K / Q5_K weights, against a double reference that dequantises the blocks exactly as GGML does.
// Shapes with empty experts, an expert with one row, row counts that are not multiples of 8 or 32, N not a
// multiple of the column block, output rows in a scrambled order with some outside C (skipped), and lda > K.
// Where the backend has no such product (the CPU path), the call must return CUBLAS_STATUS_NOT_SUPPORTED: SKIP.
//   ocu-nvcc [--ocu-target=spirv] tests/libs/cublas_grouped_q4k.cu -lcublas -o cublas_grouped_q4k
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "ocu_cublas_ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint32_t rs = 7;
static uint32_t rnd() { rs = rs * 1664525u + 1013904223u; return rs >> 8; }
static float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
static uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

// GGML's get_scale_min_k4
static void scale_min(int j, const uint8_t *q, int *d, int *m)
{
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void dequant_row(const uint8_t *row, int K, int qt, std::vector<double> &out)
{
    const int bs = qt == 5 ? 176 : 144, qs_off = qt == 5 ? 48 : 16;
    out.assign(K, 0.0);
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t *blk = row + (size_t)b * bs;
        uint16_t du, mu; std::memcpy(&du, blk, 2); std::memcpy(&mu, blk + 2, 2);
        const double d = h2f(du), dmin = h2f(mu);
        for (int j = 0; j < 8; ++j) {
            int sc, m; scale_min(j, blk + 4, &sc, &m);
            for (int l = 0; l < 32; ++l) {
                int q = (blk[qs_off + 32 * (j / 2) + l] >> (4 * (j & 1))) & 15;
                if (qt == 5) q |= ((blk[16 + l] >> j) & 1) << 4;   // qh: bit j of byte l (GGML: u1/u2 shift by 2 per pair)
                out[b * 256 + 32 * j + l] = d * sc * q - dmin * m;
            }
        }
    }
}

static int run(cublasHandle_t h, int qt, int E, int N, int K, const std::vector<int> &rows_per_expert, int lda, int c_rows, bool &skipped)
{
    const int bs = qt == 5 ? 176 : 144;
    int R = 0;
    for (int c : rows_per_expert) R += c;
    const long long wexp = (long long)N * (K / 256) * bs + bs * 3;   // a gap between experts
    std::vector<uint8_t> W((size_t)wexp * E);
    for (auto &v : W) v = (uint8_t)rnd();
    for (int e = 0; e < E; ++e)
        for (int n = 0; n < N; ++n)
            for (int b = 0; b < K / 256; ++b) {
                uint8_t *blk = &W[(size_t)e * wexp + ((size_t)n * (K / 256) + b) * bs];
                const uint16_t d = f2h(0.002f + (rnd() % 1000) * 2e-5f), dm = f2h((rnd() % 1000) * 2e-5f);
                std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &dm, 2);
            }
    std::vector<uint16_t> A((size_t)R * lda, 0);
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) A[(size_t)r * lda + k] = f2h(((int)(rnd() % 2001) - 1000) * 1e-3f);
    std::vector<int> idx(E + 1 + R);
    idx[0] = 0;
    for (int e = 0; e < E; ++e) idx[e + 1] = idx[e] + rows_per_expert[e];
    // output rows: a shuffled, one-to-one choice of C's rows; every 7th row outside [0, c_rows) (skipped)
    std::vector<int> perm(c_rows);
    for (int i = 0; i < c_rows; ++i) perm[i] = i;
    for (int i = c_rows - 1; i > 0; --i) { const int j = (int)(rnd() % (unsigned)(i + 1)); const int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (int r = 0; r < R; ++r) idx[E + 1 + r] = r % 7 == 3 ? (r % 2 ? -1 : c_rows + 2) : (r < c_rows ? perm[r] : -1);
    const int ldc = N + 5;
    std::vector<float> C((size_t)c_rows * ldc, -7.0f);

    void *dA, *dW; int *dI; float *dC;
    cudaMalloc(&dA, A.size() * 2); cudaMalloc(&dW, W.size()); cudaMalloc(&dI, idx.size() * 4); cudaMalloc(&dC, C.size() * 4);
    cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dI, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice);
    const cublasStatus_t st = qt == 5 ? ocublasGemmGroupedQ5K(h, E, R, N, K, dA, lda, dW, wexp, dI, dC, c_rows, ldc)
                                      : ocublasGemmGroupedQ4K(h, E, R, N, K, dA, lda, dW, wexp, dI, dC, c_rows, ldc);
    cudaDeviceSynchronize();
    int bad = 0;
    if (st == CUBLAS_STATUS_NOT_SUPPORTED) {
        skipped = true;
    } else if (st != CUBLAS_STATUS_SUCCESS) {
        std::printf("FAIL: Q%d_K E%d N%d K%d status %d\n", qt, E, N, K, (int)st);
        bad = 1;
    } else {
        cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<char> written((size_t)c_rows, 0);
        std::vector<double> wrow;
        double worst = 0;
        for (int e = 0; e < E; ++e)
            for (int n = 0; n < N; ++n) {
                dequant_row(&W[(size_t)e * wexp + (size_t)n * (K / 256) * bs], K, qt, wrow);
                for (int r = idx[e]; r < idx[e + 1]; ++r) {
                    const int dr = idx[E + 1 + r];
                    if (dr < 0 || dr >= c_rows) continue;
                    written[dr] = 1;
                    double s = 0, sa = 0;
                    for (int k = 0; k < K; ++k) { const double t = h2f(A[(size_t)r * lda + k]) * wrow[k]; s += t; sa += std::fabs(t); }
                    const double err = std::fabs(C[(size_t)dr * ldc + n] - s) / (sa > 0 ? sa : 1);
                    if (err > worst) worst = err;
                    if (err > 2e-3 && bad++ < 5) std::printf("FAIL: E%d N%d K%d expert %d row %d col %d: %g, want %g\n", E, N, K, e, r, n, C[(size_t)dr * ldc + n], s);
                }
            }
        // rows not named by idx, columns past N: untouched
        for (int dr = 0; dr < c_rows; ++dr)
            for (int n = 0; n < ldc; ++n)
                if ((!written[dr] || n >= N) && C[(size_t)dr * ldc + n] != -7.0f && bad++ < 10)
                    std::printf("FAIL: E%d N%d K%d wrote C[%d][%d] it should not\n", E, N, K, dr, n);
        std::printf("Q%d_K E%d R%d N%d K%d lda %d: worst error / sum|terms| %.2e %s\n", qt, E, R, N, K, lda, worst, bad ? "FAIL" : "ok");
    }
    cudaFree(dA); cudaFree(dW); cudaFree(dI); cudaFree(dC);
    return bad;
}

int main()
{
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL: cublasCreate\n"); return 1; }
    bool skipped = false;
    int bad = 0;
    for (int qt : {4, 5}) {
        bad += run(h, qt, 4, 160, 512, {5, 0, 1, 40}, 512, 50, skipped);           // empty expert, 1 row, > 32 rows
        bad += run(h, qt, 8, 96, 256, {3, 9, 0, 0, 17, 8, 33, 2}, 264, 80, skipped); // lda > K, N not a multiple of 128
        bad += run(h, qt, 2, 256, 1024, {64, 7}, 1024, 75, skipped);
        bad += run(h, qt, 3, 64, 256, {300, 2, 0}, 256, 310, skipped);            // > 8 x 32 rows: several chunks per work-group
    }
    if (skipped) { std::printf("SKIP: no grouped Q4_K product on this backend (CUBLAS_STATUS_NOT_SUPPORTED)\n"); return bad ? 1 : 0; }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
