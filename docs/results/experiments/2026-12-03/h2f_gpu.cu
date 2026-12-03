// half -> float forms on the GPU through OpenGPU, every one of the 65536 bit patterns against the CPU's own conversion.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

__device__ __forceinline__ float form_native(uint16_t h) { return (float)__builtin_bit_cast(_Float16, h); }
__device__ __forceinline__ float form_select(uint16_t h)
{
    const uint32_t o = (uint32_t)(h & 0x7fffu) << 13, sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu;
    const float scaled = __builtin_bit_cast(float, o + (112u << 23));
    const float sub = (float)(h & 0x3ffu) * 5.9604644775390625e-8f;
    uint32_t bits = exp == 0 ? __builtin_bit_cast(uint32_t, sub) : __builtin_bit_cast(uint32_t, scaled);
    bits = exp == 0x1fu ? (0x7f800000u | (o & 0x7fffffu)) : bits;
    return __builtin_bit_cast(float, bits | sign);
}
// magic multiply: (h&0x7fff)<<13 as float, times 2^112; then fix Inf/NaN. Depends on denormal floats not being flushed.
__device__ __forceinline__ float form_magic(uint16_t h)
{
    const uint32_t o = (uint32_t)(h & 0x7fffu) << 13;
    float f = __builtin_bit_cast(float, o) * 5.192296858534828e+33f;   // 2^112
    uint32_t bits = __builtin_bit_cast(uint32_t, f);
    bits = o >= (0x1fu << 23) ? (bits | 0x7f800000u) : bits;
    return __builtin_bit_cast(float, bits | ((uint32_t)(h & 0x8000u) << 16));
}
template <int F>
__global__ void conv(float *out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 65536) out[i] = F == 0 ? form_native((uint16_t)i) : F == 1 ? form_select((uint16_t)i) : form_magic((uint16_t)i);
}
static float ref(uint16_t h) { return (float)*(_Float16 *)&h; }
int main()
{
    float *d, *hv = new float[65536];
    cudaMalloc(&d, 65536 * 4);
    const char *names[3] = {"native", "select", "magic"};
    for (int f = 0; f < 3; ++f) {
        cudaMemset(d, 0xff, 65536 * 4);
        if (f == 0) conv<0><<<256, 256>>>(d);
        if (f == 1) conv<1><<<256, 256>>>(d);
        if (f == 2) conv<2><<<256, 256>>>(d);
        cudaMemcpy(hv, d, 65536 * 4, cudaMemcpyDeviceToHost);
        int bad = 0, nan_ok = 0;
        for (int i = 0; i < 65536; ++i) {
            float r = ref((uint16_t)i); uint32_t a, b; memcpy(&a, &r, 4); memcpy(&b, &hv[i], 4);
            if (a != b) { if (r != r && hv[i] != hv[i]) { nan_ok++; continue; } if (bad++ < 4) printf("  %s h=%04x want %08x got %08x\n", names[f], i, a, b); }
        }
        printf("%s: %d wrong of 65536 (NaN payload differences %d)\n", names[f], bad, nan_ok);
    }
    printf("last error: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 0;
}
