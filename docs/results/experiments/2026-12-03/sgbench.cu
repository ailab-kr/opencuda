// The MoE router GEMM of Qwen3.6 prompt processing through OpenGPU's cuBLAS: f32, 256 experts x 512 tokens x K 2048
// (llama.cpp: cublasSgemm(T, N, 256, 512, 2048)), plus two more skinny f32 shapes.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <chrono>
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main()
{
    const int shapes[9][3] = {{256, 512, 2048}, {128, 512, 4096}, {512, 512, 2048}, {16, 512, 4096}, {4096, 512, 16},
                              {256, 256, 2048}, {128, 128, 4096}, {512, 256, 5120}, {256, 1024, 2048}};
    cublasHandle_t h; cublasCreate(&h);
    for (auto &s : shapes) {
        const int m = s[0], n = s[1], k = s[2];
        float *A, *B, *C; cudaMalloc(&A, (size_t)m * k * 4); cudaMalloc(&B, (size_t)n * k * 4); cudaMalloc(&C, (size_t)m * n * 4);
        cudaMemset(A, 0, (size_t)m * k * 4); cudaMemset(B, 0, (size_t)n * k * 4);
        const float al = 1, be = 0;
        for (int w = 0; w < 3; ++w) cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &al, A, k, B, k, &be, C, m);
        cudaDeviceSynchronize();
        const int R = 50; double t0 = now_ms();
        for (int r = 0; r < R; ++r) cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &al, A, k, B, k, &be, C, m);
        cudaDeviceSynchronize(); double t1 = now_ms();
        const double us = (t1 - t0) * 1000 / R;
        printf("sgemm T,N m=%d n=%d k=%d: %.1f us, %.2f TFLOPS\n", m, n, k, us, 2.0 * m * n * k / us / 1e6);
        cudaFree(A); cudaFree(B); cudaFree(C);
    }
    return 0;
}
