// cudaMemcpy2D / cudaMemcpy2DAsync device to device (card runtime-memcpy2d-provider):
// byte-exact rows for many widths, pitches, offsets and row counts, gaps left alone,
// stream order with kernels, cudaMemcpyDefault, errors, and host 2D copies unchanged.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail, g_checks;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define OK(call) CHECK((call) == cudaSuccess)

__global__ void fill_pattern(unsigned char *p, size_t n, unsigned seed)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (unsigned char)((i * 2654435761u + seed) >> 7);
}

__global__ void add_one(unsigned char *p, size_t pitch, size_t width, size_t height)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * height) p[(i / width) * pitch + i % width] += 1;
}

static unsigned char pat(size_t i, unsigned seed) { return (unsigned char)((i * 2654435761u + seed) >> 7); }

// One D2D 2D copy, checked byte by byte against the host model.
static bool one_case(size_t width, size_t spitch, size_t dpitch, size_t height, size_t soff, size_t doff, bool async,
                     bool use_default)
{
    const size_t sbytes = soff + (height - 1) * spitch + width, dbytes = doff + (height - 1) * dpitch + width;
    unsigned char *src = nullptr, *dst = nullptr;
    if (cudaMalloc(&src, sbytes) != cudaSuccess || cudaMalloc(&dst, dbytes) != cudaSuccess) return false;
    fill_pattern<<<(unsigned)((sbytes + 255) / 256), 256>>>(src, sbytes, 1u);
    fill_pattern<<<(unsigned)((dbytes + 255) / 256), 256>>>(dst, dbytes, 7u);
    cudaMemcpyKind kind = use_default ? cudaMemcpyDefault : cudaMemcpyDeviceToDevice;
    cudaError_t e = async ? cudaMemcpy2DAsync(dst + doff, dpitch, src + soff, spitch, width, height, kind, 0)
                          : cudaMemcpy2D(dst + doff, dpitch, src + soff, spitch, width, height, kind);
    std::vector<unsigned char> h(dbytes);
    cudaError_t e2 = cudaMemcpy(h.data(), dst, dbytes, cudaMemcpyDeviceToHost);
    bool good = e == cudaSuccess && e2 == cudaSuccess;
    for (size_t i = 0; good && i < dbytes; ++i) {
        size_t rel = i - doff;
        bool inside = i >= doff && rel % dpitch < width && rel / dpitch < height;
        unsigned char want = inside ? pat(soff + (rel / dpitch) * spitch + rel % dpitch, 1u) : pat(i, 7u);
        if (h[i] != want) {
            std::printf("  mismatch w=%zu sp=%zu dp=%zu h=%zu so=%zu do=%zu at %zu: %u != %u\n", width, spitch, dpitch,
                        height, soff, doff, i, h[i], want);
            good = false;
        }
    }
    cudaFree(src);
    cudaFree(dst);
    return good;
}

static void test_shapes()
{
    const size_t widths[] = {1, 3, 4, 16, 17, 64, 256};
    const size_t heights[] = {1, 2, 1000};
    const size_t offs[] = {0, 1, 4, 16};
    int bad = 0, n = 0;
    for (size_t w : widths)
        for (size_t h : heights)
            for (size_t extra : {(size_t)0, (size_t)5, (size_t)48})
                for (size_t so : offs) {
                    size_t sp = w + extra, dp = w + (extra ? extra + 16 : 0), dof = (so * 3) % 17;
                    ++n;
                    bad += !one_case(w, sp, dp, h, so, dof, (n & 1) != 0, (n % 5) == 0);
                }
    std::printf("  shapes: %d cases, %d bad\n", n, bad);
    CHECK(bad == 0);
}

static void test_many_rows()
{
    CHECK(one_case(16, 64, 48, 100000, 0, 0, true, false));
    CHECK(one_case(3, 7, 5, 100000, 1, 2, true, false));
    // timing note only (the speed target is checked on the GPU by hand, card item 6)
    unsigned char *a = nullptr, *b = nullptr;
    OK(cudaMalloc(&a, 64 * 100000));
    OK(cudaMalloc(&b, 64 * 100000));
    OK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 10; ++r) OK(cudaMemcpy2DAsync(b, 64, a, 64 + 0, 16, 100000, cudaMemcpyDeviceToDevice, 0));
    OK(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  100000 rows x 16 B, 10 copies: %.2f ms\n", ms);
    cudaFree(a);
    cudaFree(b);
}

static void test_stream_order()
{
    const size_t w = 40, sp = 64, dp = 96, h = 3000;
    unsigned char *src = nullptr, *dst = nullptr;
    OK(cudaMalloc(&src, sp * h));
    OK(cudaMalloc(&dst, dp * h));
    cudaStream_t s;
    OK(cudaStreamCreate(&s));
    OK(cudaMemsetAsync(src, 10, sp * h, s));
    OK(cudaMemsetAsync(dst, 0, dp * h, s));
    add_one<<<(unsigned)((w * h + 255) / 256), 256, 0, s>>>(src, sp, w, h);   // src rows: 11
    OK(cudaMemcpy2DAsync(dst, dp, src, sp, w, h, cudaMemcpyDeviceToDevice, s));
    add_one<<<(unsigned)((w * h + 255) / 256), 256, 0, s>>>(dst, dp, w, h);   // dst rows: 12
    std::vector<unsigned char> back(dp * h);
    OK(cudaMemcpyAsync(back.data(), dst, dp * h, cudaMemcpyDeviceToHost, s));
    OK(cudaStreamSynchronize(s));
    int bad = 0;
    for (size_t i = 0; i < dp * h; ++i) bad += back[i] != ((i % dp) < w ? 12 : 0);
    CHECK(bad == 0);
    OK(cudaStreamDestroy(s));
    cudaFree(src);
    cudaFree(dst);
}

static void test_errors()
{
    unsigned char *a = nullptr, *b = nullptr;
    OK(cudaMalloc(&a, 1024));
    OK(cudaMalloc(&b, 1024));
    OK(cudaMemset(b, 0x5a, 1024));
    CHECK(cudaMemcpy2D(b, 8, a, 16, 12, 4, cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue); // width > dpitch
    (void)cudaGetLastError();
    CHECK(cudaMemcpy2D(b, 16, a, 8, 12, 4, cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue); // width > spitch
    (void)cudaGetLastError();
    CHECK(cudaMemcpy2D(b, 64, a, 64, 32, 17, cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue); // past b's end
    (void)cudaGetLastError();
    CHECK(cudaMemcpy2D(b, 32, a, 128, 32, 9, cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue); // past a's end
    (void)cudaGetLastError();
    OK(cudaMemcpy2D(b, 64, a, 64, 0, 5, cudaMemcpyDeviceToDevice)); // nothing to do
    OK(cudaMemcpy2D(b, 64, a, 64, 5, 0, cudaMemcpyDeviceToDevice));
    std::vector<unsigned char> h(1024);
    OK(cudaMemcpy(h.data(), b, 1024, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (unsigned char c : h) bad += c != 0x5a;
    CHECK(bad == 0); // the rejected copies wrote nothing
    cudaFree(a);
    cudaFree(b);
}

static void test_host_2d()
{
    const size_t w = 24, hp = 40, dp = 32, h = 50;
    std::vector<unsigned char> host(hp * h), back(hp * h, 0);
    for (size_t i = 0; i < host.size(); ++i) host[i] = (unsigned char)(i * 13 + 1);
    unsigned char *d = nullptr;
    OK(cudaMalloc(&d, dp * h));
    OK(cudaMemcpy2D(d, dp, host.data(), hp, w, h, cudaMemcpyHostToDevice));
    OK(cudaMemcpy2D(back.data(), hp, d, dp, w, h, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < hp * h; ++i) bad += (i % hp) < w ? back[i] != host[i] : back[i] != 0;
    CHECK(bad == 0);
    cudaFree(d);
}

int main()
{
    test_shapes();
    test_many_rows();
    test_stream_order();
    test_errors();
    test_host_2d();
    std::printf("rt_memcpy2d: %s (%d checks, %d failed)\n", g_fail ? "FAIL" : "ok", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
