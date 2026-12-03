// How fast can an OpenGPU-compiled kernel stream weights on the B70, and what does a q4_K-like matrix-vector access
// pattern get? 1.5 GiB of "weights" (beyond any cache), cycled through 30 matrices of 17408 x 5120 q4_K (50 MB each).
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <chrono>

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 1. pure streaming, 16 bytes per load, grid-stride
__global__ void stream16(const uint4 *w, size_t n16, unsigned *out)
{
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = w[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
// 2. q4_K-like, AoS blocks of 144 B (4 B d/dmin, 12 B scales, 128 B qs). 64 threads, 2 rows per block (llama c2122):
//    16 lanes per block, each 8 qs bytes + its scale byte pair + d; 4 blocks per iteration.
struct blk { uint32_t dm; uint8_t sc[12]; uint8_t qs[128]; };
__global__ void q4k_aos(const blk *w, int nb, const int *y, float *out)
{
    const int tid = threadIdx.x, row0 = blockIdx.x * 2;
    float acc[2] = {0, 0};
    for (int kb = tid / 16; kb < nb; kb += 4) {
        const int l = tid % 16;
        const int *yv = y + kb * 64 + l * 4;
        for (int r = 0; r < 2; ++r) {
            const blk *b = w + (size_t)(row0 + r) * nb + kb;
            const int *q = (const int *)b->qs + l * 2;
            int q0 = q[0], q1 = q[1];
            int s = __dp4a(q0 & 0x0f0f0f0f, yv[0], 0); s = __dp4a((q0 >> 4) & 0x0f0f0f0f, yv[1], s);
            s = __dp4a(q1 & 0x0f0f0f0f, yv[2], s); s = __dp4a((q1 >> 4) & 0x0f0f0f0f, yv[3], s);
            acc[r] += (float)s * (float)(b->sc[l % 12] & 63) * __int_as_float(b->dm & 0x3fffffff);
        }
    }
    for (int r = 0; r < 2; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        __shared__ float red[2][2];
        if (tid % 32 == 0) red[tid / 32][r] = v;
        __syncthreads();
        if (tid == 0) out[row0 + r] = red[0][r] + red[1][r];
        __syncthreads();
    }
}
// 3. the same work, reordered per row: [qs of every block][scales][dm] (bytes per row unchanged)
__global__ void q4k_soa(const uint8_t *w, int nb, const int *y, float *out)
{
    const int tid = threadIdx.x, row0 = blockIdx.x * 2;
    float acc[2] = {0, 0};
    const size_t rowb = (size_t)nb * 144;
    for (int kb = tid / 16; kb < nb; kb += 4) {
        const int l = tid % 16;
        const int *yv = y + kb * 64 + l * 4;
        for (int r = 0; r < 2; ++r) {
            const uint8_t *base = w + (size_t)(row0 + r) * rowb;
            const int2 q = *(const int2 *)(base + (size_t)kb * 128 + l * 8);
            const uint8_t sc = base[(size_t)nb * 128 + kb * 12 + l % 12];
            const uint32_t dm = *(const uint32_t *)(base + (size_t)nb * 140 + kb * 4);
            int s = __dp4a(q.x & 0x0f0f0f0f, yv[0], 0); s = __dp4a((q.x >> 4) & 0x0f0f0f0f, yv[1], s);
            s = __dp4a(q.y & 0x0f0f0f0f, yv[2], s); s = __dp4a((q.y >> 4) & 0x0f0f0f0f, yv[3], s);
            acc[r] += (float)s * (float)(sc & 63) * __int_as_float(dm & 0x3fffffff);
        }
    }
    for (int r = 0; r < 2; ++r) {
        float v = acc[r];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        __shared__ float red[2][2];
        if (tid % 32 == 0) red[tid / 32][r] = v;
        __syncthreads();
        if (tid == 0) out[row0 + r] = red[0][r] + red[1][r];
        __syncthreads();
    }
}

// random bytes: compressible constant data reads faster than DRAM allows (Xe2 memory compression)
__global__ void fill_random(uint32_t *p, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
        p[i] = x;
    }
}

int main()
{
    const int rows = 17408, nb = 5120 / 256, mats = 30;
    const size_t mbytes = (size_t)rows * nb * 144, total = mbytes * mats;
    uint8_t *w; int *y; float *out; unsigned *o1;
    cudaMalloc(&w, total); cudaMalloc(&y, nb * 64 * 4); cudaMalloc(&out, rows * 4); cudaMalloc(&o1, 4);
    fill_random<<<4096, 256>>>((uint32_t *)w, total / 4); cudaMemset(y, 1, nb * 64 * 4);
    cudaDeviceSynchronize();
    for (int rep = 0; rep < 2; ++rep) {
        double t0 = now_ms();
        for (int i = 0; i < 3; ++i) stream16<<<32 * 64, 256>>>((const uint4 *)w, total / 16, o1);
        cudaDeviceSynchronize();
        double t1 = now_ms();
        printf("stream16: %.0f GB/s\n", 3.0 * total / (t1 - t0) / 1e6);
        for (int k = 0; k < 2; ++k) {
            t0 = now_ms();
            for (int i = 0; i < 3 * mats; ++i) {
                const uint8_t *m = w + (size_t)(i % mats) * mbytes;
                if (k == 0) q4k_aos<<<rows / 2, 64>>>((const blk *)m, nb, y, out);
                else q4k_soa<<<rows / 2, 64>>>(m, nb, y, out);
            }
            cudaDeviceSynchronize();
            t1 = now_ms();
            printf("%s: %.1f us per 50 MB matrix, %.0f GB/s\n", k == 0 ? "q4k_aos" : "q4k_soa", (t1 - t0) * 1000 / (3 * mats), 3.0 * total / (t1 - t0) / 1e6);
        }
    }
    cudaError_t e = cudaGetLastError();
    printf("last error: %s\n", cudaGetErrorString(e));
    return 0;
}
