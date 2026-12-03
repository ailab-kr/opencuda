// clock64(): a counter that only moves forward and moves more over a longer loop, in every thread.
// On the SPIR-V path it is OpReadClockKHR (the GPU's cycle counter), on the CPU path the host's steady clock.
//   ocu-nvcc [--ocu-target=spirv] tests/runtime/rt_clock.cu -o rt_clock
#include <cuda_runtime.h>
#include <cstdio>

__global__ void spin(long long *dt, float *sink, int iters)
{
    const long long t0 = clock64();
    float v = threadIdx.x;
    for (int i = 0; i < iters; ++i) v = v * 0.9999f + 1.0f;
    const long long t1 = clock64();
    dt[threadIdx.x] = t1 - t0;
    sink[threadIdx.x] = v;
}

int main()
{
    const int n = 64;
    long long *d_dt, h[3][n];
    float *d_sink;
    cudaMalloc(&d_dt, n * sizeof(long long));
    cudaMalloc(&d_sink, n * sizeof(float));
    const int iters[3] = {10, 10000, 1000000};
    for (int r = 0; r < 3; ++r) {
        spin<<<1, n>>>(d_dt, d_sink, iters[r]);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL: launch\n"); return 1; }
        cudaMemcpy(h[r], d_dt, sizeof h[r], cudaMemcpyDeviceToHost);
    }
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        if (h[0][i] < 0 || h[1][i] <= 0 || h[2][i] <= h[1][i]) {
            if (bad++ < 5) std::printf("FAIL: thread %d: %lld, %lld, %lld\n", i, h[0][i], h[1][i], h[2][i]);
        }
    }
    std::printf("clock64 deltas (thread 0): %lld, %lld, %lld\n%s\n", h[0][0], h[1][0], h[2][0], bad ? "FAIL" : "PASS");
    cudaFree(d_dt);
    cudaFree(d_sink);
    return bad ? 1 : 0;
}
