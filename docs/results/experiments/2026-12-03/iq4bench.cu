// IQ4_XS-style 4-bit table lookups on the B70 through OpenGPU: which form streams fastest?
// 28 matrices of 17408 x 5120 (47 MB each, random), llama.cpp's lane mapping (8 lanes per 256-weight block, 16 qs bytes each).
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <chrono>
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__device__ const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
struct blk { uint16_t d; uint16_t sh; uint8_t sl[4]; uint8_t qs[128]; };   // 136 B

// table lookup forms: q4 -> (even nibbles' values, odd nibbles' values) as packed int8x4
__device__ __forceinline__ int2 lut_global(int q4)
{
    const int a = q4 & 0x0F0F0F0F, b = (q4 >> 4) & 0x0F0F0F0F;
    const uint8_t *pa = (const uint8_t *)&a, *pb = (const uint8_t *)&b;
    char4 x = make_char4(kv[pa[0]], kv[pa[1]], kv[pa[2]], kv[pa[3]]);
    char4 y = make_char4(kv[pb[0]], kv[pb[1]], kv[pb[2]], kv[pb[3]]);
    return make_int2(*(int *)&x, *(int *)&y);
}
__device__ __forceinline__ int2 lut_perm(int q4, const uint32_t *t)
{
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t[0], t[1], q4 >> sh), hi = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ int2 lut_shfl(int q4, int mine)   // lane L holds kv[L % 16] in `mine`
{
    int r0 = 0, r1 = 0;
    for (int k = 0; k < 4; ++k) {
        const int e = __shfl_sync(0xffffffff, mine, (q4 >> (8 * k)) & 15), o = __shfl_sync(0xffffffff, mine, (q4 >> (8 * k + 4)) & 15);
        r0 |= (e & 0xff) << (8 * k); r1 |= (o & 0xff) << (8 * k);
    }
    return make_int2(r0, r1);
}

// byte -> (value of low nibble) | (value of high nibble) << 8: one lookup per two weights
__device__ uint16_t kv2[256];
__global__ void make_kv2() { const int b = threadIdx.x; kv2[b] = (uint16_t)((uint8_t)kv[b & 15] | ((uint8_t)kv[b >> 4] << 8)); }
__device__ __forceinline__ int2 pack_pairs(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3)
{
    // p_k = lo_k | hi_k << 8 ; want x = lo0 lo1 lo2 lo3, y = hi0 hi1 hi2 hi3
    const uint32_t w0 = p0 | (p1 << 16), w1 = p2 | (p3 << 16);   // lo0 hi0 lo1 hi1 | lo2 hi2 lo3 hi3
    return make_int2((int)__byte_perm(w0, w1, 0x6420), (int)__byte_perm(w0, w1, 0x7531));
}
template <bool SLM>
__device__ __forceinline__ int2 lut_pair(int q4, const uint16_t *tab)
{
    const uint32_t q = (uint32_t)q4;
    return pack_pairs(tab[q & 0xff], tab[(q >> 8) & 0xff], tab[(q >> 16) & 0xff], tab[q >> 24]);
}

template <int MODE>
__global__ void iq4(const blk *w, int nb, const int *y, float *out)
{
    const int tid = threadIdx.x, row0 = blockIdx.x * 2;
    __shared__ uint16_t skv2[256];
    if (MODE == 4) { for (int i = tid; i < 256; i += blockDim.x) skv2[i] = kv2[i]; __syncthreads(); }
    uint32_t t[4];
    for (int i = 0; i < 4; ++i) t[i] = *(const uint32_t *)(kv + 4 * i);
    const int mine = kv[tid % 16];
    float acc[2] = {0, 0};
    for (int kb = tid / 8; kb < nb; kb += 8) {         // 64 threads, 8 lanes per block -> 8 blocks per iteration
        const int l = tid % 8;
        const int *yv = y + kb * 64 + (l / 2) * 8;     // the q8_1 block of these 32 weights (8 ints)
        for (int r = 0; r < 2; ++r) {
            const blk *b = w + (size_t)(row0 + r) * nb + kb;
            const int4 q = *(const int4 *)(b->qs + 16 * l);
            const int qq[4] = {q.x, q.y, q.z, q.w};
            int s = 0;
            for (int j = 0; j < 4; ++j) {
                const int2 v = MODE == 0 ? lut_global(qq[j]) : MODE == 1 ? lut_perm(qq[j], t) : MODE == 2 ? lut_shfl(qq[j], mine)
                             : MODE == 3 ? lut_pair<false>(qq[j], kv2) : lut_pair<true>(qq[j], skv2);
                s = __dp4a(v.x, yv[j], s); s = __dp4a(v.y, yv[j + 4], s);
            }
            const int ls = ((b->sl[l / 2] >> (4 * (l & 1))) & 15) | (((b->sh >> (2 * (l / 2))) & 3) << 4);
            acc[r] += (float)(s * (ls - 32)) * (float)(b->d & 0x3ff);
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

__global__ void fill_random(uint32_t *p, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16; p[i] = x;
    }
}

int main()
{
    const int rows = 17408, nb = 5120 / 256, mats = 28;
    const size_t mbytes = (size_t)rows * nb * sizeof(blk), total = mbytes * mats;
    uint8_t *w; int *y; float *out[5];
    cudaMalloc(&w, total); cudaMalloc(&y, nb * 64 * 4);
    for (int i = 0; i < 5; ++i) cudaMalloc(&out[i], rows * 4);
    fill_random<<<4096, 256>>>((uint32_t *)w, total / 4); fill_random<<<64, 256>>>((uint32_t *)y, nb * 64);
    make_kv2<<<1, 256>>>();
    cudaDeviceSynchronize();
    const char *names[5] = {"global-table", "byte_perm", "shuffle", "pair-global", "pair-shared"};
    for (int rep = 0; rep < 2; ++rep)
        for (int k = 0; k < 5; ++k) {
            if (k == 2) continue;   // shuffle: 113 GB/s in the first run
            double t0 = now_ms();
            for (int i = 0; i < 3 * mats; ++i) {
                const blk *m = (const blk *)(w + (size_t)(i % mats) * mbytes);
                if (k == 0) iq4<0><<<rows / 2, 64>>>(m, nb, y, out[0]);
                if (k == 1) iq4<1><<<rows / 2, 64>>>(m, nb, y, out[1]);
                if (k == 3) iq4<3><<<rows / 2, 64>>>(m, nb, y, out[3]);
                if (k == 4) iq4<4><<<rows / 2, 64>>>(m, nb, y, out[4]);
            }
            cudaDeviceSynchronize();
            double t1 = now_ms();
            printf("%-12s %.1f us per 47 MB matrix, %.0f GB/s\n", names[k], (t1 - t0) * 1000 / (3 * mats), 3.0 * total / (t1 - t0) / 1e6);
        }
    float h[5][8];
    for (int i = 0; i < 5; ++i) cudaMemcpy(h[i], out[i], sizeof h[i], cudaMemcpyDeviceToHost);
    int same = 1;
    for (int j = 0; j < 8; ++j) same &= h[0][j] == h[1][j] && h[0][j] == h[3][j] && h[0][j] == h[4][j];
    printf("results agree: %s (%g %g %g %g)\nlast error: %s\n", same ? "yes" : "NO", h[0][0], h[1][0], h[3][0], h[4][0], cudaGetErrorString(cudaGetLastError()));
    return 0;
}
