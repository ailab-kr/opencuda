#include <cuda_runtime.h>
#include <cstdio>
__global__ void add(const float *a, float *b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] += a[i]; }
int main() { int n = 1 << 20; float *a, *b; cudaMalloc(&a, n * 4); cudaMalloc(&b, n * 4); cudaMemset(a, 0, n * 4); cudaMemset(b, 0, n * 4);
  add<<<n / 256, 256>>>(a, b, n); cudaError_t e = cudaDeviceSynchronize(); cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s: %s\n", p.name, cudaGetErrorString(e)); }
