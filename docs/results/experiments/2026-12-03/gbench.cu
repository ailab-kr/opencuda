// Where does the time go in a llama.cpp-like f16 GEMM (TN, M=4096 weights rows, N=512 tokens, K=14336)?
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>

__global__ void cvt(const float *x, __half *y, long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

static double now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    const int M = 4096, N = argc > 1 ? atoi(argv[1]) : 512, K = 14336, R = 50;
    __half *A, *B; float *Bf, *C;
    cudaMalloc(&A, (size_t)M * K * 2); cudaMalloc(&B, (size_t)N * K * 2); cudaMalloc(&Bf, (size_t)N * K * 4); cudaMalloc(&C, (size_t)M * N * 4);
    cudaMemset(A, 0, (size_t)M * K * 2); cudaMemset(Bf, 0, (size_t)N * K * 4);
    cublasHandle_t h; cublasCreate(&h);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); cublasSetStream(h, s);
    const float al = 1.f, be = 0.f;
    const long nb = (long)N * K;
    auto gemm = [&]() {
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &al, A, CUDA_R_16F, K, B, CUDA_R_16F, K, &be, C, CUDA_R_32F, M,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    for (int w = 0; w < 3; ++w) { cvt<<<(nb + 255) / 256, 256, 0, s>>>(Bf, B, nb); gemm(); }
    cudaStreamSynchronize(s);
    for (int mode = 0; mode < 4; ++mode) {
        double t0 = now_ms();
        for (int r = 0; r < R; ++r) {
            if (mode != 1) cvt<<<(nb + 255) / 256, 256, 0, s>>>(Bf, B, nb);
            if (mode != 2) { cublasStatus_t st = gemm(); if (st) { printf("gemm %d\n", st); return 1; } }
            if (mode == 3) cudaStreamSynchronize(s);
        }
        double t1 = now_ms();
        cudaStreamSynchronize(s);
        double t2 = now_ms();
        printf("N=%d mode %d (%s): %.1f us/iter (enqueue %.1f us/iter)\n", N, mode,
               mode == 0 ? "cvt+gemm" : mode == 1 ? "gemm only" : mode == 2 ? "cvt only" : "cvt+gemm, sync each", (t2 - t0) * 1000 / R,
               (t1 - t0) * 1000 / R);
    }
    return 0;
}
