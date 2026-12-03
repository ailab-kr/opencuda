// Probe: does the B70's driver run SPIR-V OpReadClockKHR (SPV_KHR_shader_clock), and at what rate do the
// device- and sub-group-scope clocks tick? A kernel reads both clocks around a busy loop; the host times it.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

__device__ unsigned long __spirv_ReadClockKHR(int scope);

__global__ void probe(unsigned long long *out, int iters)
{
    const unsigned long d0 = __spirv_ReadClockKHR(1), s0 = __spirv_ReadClockKHR(3);   // Device, Subgroup
    float v = threadIdx.x;
    for (int i = 0; i < iters; ++i) v = v * 0.9999f + 1.0f;
    const unsigned long d1 = __spirv_ReadClockKHR(1), s1 = __spirv_ReadClockKHR(3);
    if (threadIdx.x == 0) { out[0] = d0; out[1] = d1; out[2] = s0; out[3] = s1; out[4] = (unsigned long long)v; }
}

int main()
{
    unsigned long long *d, h[5];
    cudaMalloc(&d, sizeof h);
    for (int iters : {1000, 100000, 10000000}) {
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        probe<<<1, 32>>>(d, iters);
        cudaError_t e = cudaDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
        printf("iters %8d: %s, host %.0f us, device clock +%llu, sub-group clock +%llu\n", iters, cudaGetErrorString(e), us,
               h[1] - h[0], h[3] - h[2]);
    }
    return 0;
}
