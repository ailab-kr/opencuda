/*
 * The BLAS library API (cublas_v2.h) on the runtime API.
 *
 * One CUDA source for every backend: the host side is chip-neutral C++
 * that only calls the runtime API, and the arithmetic is done by the CUDA
 * kernels below, compiled by the project's toolchain for each target (see
 * libs/cublas/CMakeLists.txt). Nothing here knows which chip it runs on.
 *
 * Semantics follow the public cuBLAS documentation and, where it defers to
 * it, the reference BLAS: column-major matrices; vector increments where a
 * negative value starts at the far end; quick returns for empty problems;
 * alpha == 0 (or k == 0) never reads A and B; beta == 0 never reads C.
 *
 * Precision: every real compute type accumulates in at least the
 * precision it names (16F and 32F accumulate in binary32, 64F in
 * binary64), so results are never less accurate than the documented
 * compute type. Combinations that would need something else (integer and
 * complex types, CUBLAS_COMPUTE_16F_PEDANTIC, which prescribes binary16
 * arithmetic) return CUBLAS_STATUS_NOT_SUPPORTED.
 */
#include <cuda_runtime.h>

#include "cublas_v2.h"
#include "cublasLt.h"
#include "ocu_cublas_ext.h"
#include "ocu_ops.h"
#include "ocu_rt.h"

#include <math.h>
#include <mutex>
#include <new>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CB_HD __host__ __device__

struct ocu_cublas_context {
    cudaStream_t stream;
    cublasPointerMode_t pointer_mode;
    cublasAtomicsMode_t atomics;
    cublasMath_t math;
    void *workspace;
    size_t workspace_bytes;
    float *scratch; /* device memory for host-mode scalar results */
    int sm_count;
    /* Operator-table GEMM plans (see gemm_by_op), cached per handle. */
    struct plan_slot {
        ocu_device *dev;
        ocu_op_desc desc;
        ocu_op_plan *plan;
    };
    /* Open addressing by a hash of (device, descriptor): programs such as a
       training loop use dozens of GEMM shapes, and replacing a plan frees its
       split-K buffer, which waits for the device. */
    static constexpr int kPlanSlots = 1024;
    std::mutex plans_lock;
    const ocu_op_table *plans_table;
    plan_slot plans[kPlanSlots];
    int plans_next;
};

namespace {

/* ---- element types ------------------------------------------------------ */

struct f16 { uint16_t v; };  /* IEEE binary16 bits (CUDA_R_16F, __half) */
struct bf16 { uint16_t v; }; /* bfloat16 bits (CUDA_R_16BF) */

CB_HD inline float bits_to_float(uint32_t b) { return __builtin_bit_cast(float, b); }
CB_HD inline uint32_t float_to_bits(float f) { return __builtin_bit_cast(uint32_t, f); }

/* Exact: every binary16 value is a binary32 value. Moving the exponent and
   mantissa bits into place and scaling by 2^112 is exact for normal and
   subnormal halves alike; infinities and NaNs get the all-ones exponent.
   No branches, which matters inside the GEMM loads. */
CB_HD inline float half_to_float(uint16_t h)
{
    const uint32_t mag = uint32_t(h & 0x7fffu) << 13;
    float v = bits_to_float(mag) * 5.192296858534828e33f; /* 2^112 */
    const uint32_t special = (h & 0x7c00u) == 0x7c00u ? (0x7f800000u | mag) : float_to_bits(v);
    return bits_to_float(special | (uint32_t(h & 0x8000u) << 16));
}

/* Round to nearest even. Normal results: add the rounding bias to the bit
   pattern (carries into the exponent are correct, up to infinity from
   65520 on). Subnormal results: one binary32 addition of 0.5, whose own
   rounding to nearest even is the rounding wanted. Short and nearly
   branch-free: it is inlined many times into the GEMM epilogue. */
CB_HD inline uint16_t float_to_half(float x)
{
    uint32_t f = float_to_bits(x);
    const uint32_t sign = f & 0x80000000u;
    f ^= sign;
    uint32_t o;
    if (f >= 0x47800000u) { /* >= 65536: infinity, or NaN */
        o = f > 0x7f800000u ? 0x7e00u : 0x7c00u;
    } else if (f < 0x38800000u) { /* below 2^-14 */
        o = float_to_bits(bits_to_float(f) + 0.5f) - 0x3f000000u;
    } else {
        f += 0xc8000fffu + ((f >> 13) & 1u); /* rebias exponent, round half to even */
        o = f >> 13;
    }
    return uint16_t(o | (sign >> 16));
}

CB_HD inline float bf16_to_float(uint16_t b) { return bits_to_float(uint32_t(b) << 16); }

CB_HD inline uint16_t float_to_bf16(float f)
{
    uint32_t x = float_to_bits(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return uint16_t((x >> 16) | 0x40u); /* quiet NaN */
    return uint16_t((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

template <class Acc> CB_HD inline Acc ld(const int8_t *p) { return Acc(*p); }
template <class Acc> CB_HD inline Acc ld(const int32_t *p) { return Acc(*p); }
template <class Acc> CB_HD inline void st(int32_t *p, Acc v) { *p = int32_t(v); }
template <class Acc> CB_HD inline Acc ld(const float *p) { return Acc(*p); }
template <class Acc> CB_HD inline Acc ld(const double *p) { return Acc(*p); }
template <class Acc> CB_HD inline Acc ld(const f16 *p) { return Acc(half_to_float(p->v)); }
template <class Acc> CB_HD inline Acc ld(const bf16 *p) { return Acc(bf16_to_float(p->v)); }

template <class Acc> CB_HD inline void st(float *p, Acc v) { *p = float(v); }
template <class Acc> CB_HD inline void st(double *p, Acc v) { *p = double(v); }
template <class Acc> CB_HD inline void st(f16 *p, Acc v) { p->v = float_to_half(float(v)); }
template <class Acc> CB_HD inline void st(bf16 *p, Acc v) { p->v = float_to_bf16(float(v)); }

/* ---- GEMM kernel -------------------------------------------------------- */

struct gemm_params {
    int m, n, k;
    int opa, opb; /* 0: as stored, 1: transposed */
    const void *a, *b;
    void *c;
    const void *const *a_arr; /* pointer-array batches (else NULL) */
    const void *const *b_arr;
    void *const *c_arr;
    long long lda, ldb, ldc;
    long long sa, sb, sc; /* strided batches */
    double alpha, beta;              /* host pointer mode */
    const void *alpha_dev, *beta_dev; /* device pointer mode (else NULL) */
    int batch_offset;
};

/*
 * C = alpha op(A) op(B) + beta C for one BM x BN tile of one batch.
 * 256 threads; thread (tx, ty) owns TM x TN outputs strided by the thread
 * grid (rows tx + i*RX, columns ty + j*RY), so shared-memory reads do not
 * conflict and global stores are contiguous along columns. Tiles of A and
 * B are staged in shared memory in the accumulation type, with the load
 * order chosen per transpose so neighbouring threads read neighbouring
 * addresses. Elements outside the matrix read as zero.
 */
template <class TA, class TC, class TS, class Acc, int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__(256) gemm_kernel(gemm_params p)
{
    constexpr int RX = BM / TM, RY = BN / TN, NT = RX * RY;
    static_assert(NT == 256, "256 threads per block");
    static_assert((BM * BK) % NT == 0 && (BN * BK) % NT == 0, "whole tiles per thread");
    __shared__ Acc As[BK][BM + 1];
    __shared__ Acc Bs[BK][BN + 1];

    const long long batch = (long long)blockIdx.z + p.batch_offset;
    const TA *A, *B;
    TC *C;
    if (p.a_arr != nullptr) {
        A = static_cast<const TA *>(p.a_arr[batch]);
        B = static_cast<const TA *>(p.b_arr[batch]);
        C = static_cast<TC *>(p.c_arr[batch]);
    } else {
        A = static_cast<const TA *>(p.a) + batch * p.sa;
        B = static_cast<const TA *>(p.b) + batch * p.sb;
        C = static_cast<TC *>(p.c) + batch * p.sc;
    }
    const Acc alpha = p.alpha_dev ? ld<Acc>(static_cast<const TS *>(p.alpha_dev)) : Acc(p.alpha);
    const Acc beta = p.beta_dev ? ld<Acc>(static_cast<const TS *>(p.beta_dev)) : Acc(p.beta);

    const int tid = threadIdx.x, tx = tid % RX, ty = tid / RX;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    Acc acc[TM][TN]; /* fully unrolled loops only: stays in registers */
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = Acc(0);

    const bool product = alpha != Acc(0) && p.k > 0; /* same for the whole block */
    constexpr int LA = BM * BK / NT, LB = BN * BK / NT;
    /* The next tiles, read while the current one is used. Kept as stored
       (converted when written to shared memory), so the loads stay in
       flight during the arithmetic instead of waiting for a conversion. */
    TA ra[LA], rb[LB];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int r = 0; r < LA; ++r) {
            const int idx = tid + r * NT;
            int i, kk;
            if (p.opa == 0) { i = idx % BM; kk = idx / BM; }
            else { kk = idx % BK; i = idx / BK; }
            const int gi = m0 + i, gk = k0 + kk;
            ra[r] = gi < p.m && gk < p.k ? A[p.opa == 0 ? gi + gk * p.lda : gk + gi * p.lda] : TA{};
        }
#pragma unroll
        for (int r = 0; r < LB; ++r) {
            const int idx = tid + r * NT;
            int j, kk;
            if (p.opb == 0) { kk = idx % BK; j = idx / BK; }
            else { j = idx % BN; kk = idx / BN; }
            const int gj = n0 + j, gk = k0 + kk;
            rb[r] = gj < p.n && gk < p.k ? B[p.opb == 0 ? gk + gj * p.ldb : gj + gk * p.ldb] : TA{};
        }
    };
    if (product) {
        fetch(0);
        for (int k0 = 0; k0 < p.k; k0 += BK) {
#pragma unroll
            for (int r = 0; r < LA; ++r) {
                const int idx = tid + r * NT;
                if (p.opa == 0) As[idx / BM][idx % BM] = ld<Acc>(&ra[r]);
                else As[idx % BK][idx / BK] = ld<Acc>(&ra[r]);
            }
#pragma unroll
            for (int r = 0; r < LB; ++r) {
                const int idx = tid + r * NT;
                if (p.opb == 0) Bs[idx % BK][idx / BK] = ld<Acc>(&rb[r]);
                else Bs[idx / BN][idx % BN] = ld<Acc>(&rb[r]);
            }
            __syncthreads();
            if (k0 + BK < p.k) fetch(k0 + BK);
#pragma unroll
            for (int kk = 0; kk < BK; ++kk) {
                Acc a[TM], b[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) a[i] = As[kk][tx + i * RX];
#pragma unroll
                for (int j = 0; j < TN; ++j) b[j] = Bs[kk][ty + j * RY];
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int gj = n0 + ty + j * RY;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int gi = m0 + tx + i * RX;
            if (gi < p.m && gj < p.n) {
                TC *out = C + gi + gj * p.ldc;
                Acc r = product ? alpha * acc[i][j] : Acc(0);
                if (beta != Acc(0)) r += beta * ld<Acc>(out); /* beta == 0: C is not read */
                st<Acc>(out, r);
            }
        }
    }
}

/* ---- level 1 and 2 kernels ---------------------------------------------- */

CB_HD inline long long vec_index(long long i, int n, int inc)
{
    return inc >= 0 ? i * inc : (long long)(n - 1 - i) * -(long long)inc;
}

__global__ void axpy_kernel(int n, float alpha, const float *alpha_dev, const float *x,
                            int incx, float *y, int incy)
{
    const float a = alpha_dev ? *alpha_dev : alpha;
    if (a == 0.0f) return; /* reference BLAS: y unchanged */
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        float *yi = y + vec_index(i, n, incy);
        *yi = a * x[vec_index(i, n, incx)] + *yi;
    }
}

__global__ void scal_kernel(int n, float alpha, const float *alpha_dev, float *x, int incx)
{
    const float a = alpha_dev ? *alpha_dev : alpha;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        x[i * incx] *= a;
    }
}

constexpr int RED_THREADS = 256;

/* One block: each thread sums a strided share, then a tree in shared memory. */
__global__ void dot_kernel(int n, const float *x, int incx, const float *y, int incy,
                           float *result)
{
    __shared__ float part[RED_THREADS];
    float s = 0.0f;
    for (long long i = threadIdx.x; i < n; i += RED_THREADS)
        s += x[vec_index(i, n, incx)] * y[vec_index(i, n, incy)];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = part[0];
}

/*
 * Euclidean norm without overflow or underflow: each thread keeps a scale
 * (largest |x| seen) and a sum of squares relative to it, as LAPACK's
 * slassq does; pairs are merged in shared memory. Infinities and NaNs are
 * tracked separately (NaN wins).
 */
__global__ void nrm2_kernel(int n, const float *x, int incx, float *result)
{
    __shared__ float sc[RED_THREADS], sq[RED_THREADS];
    __shared__ int special[RED_THREADS]; /* bit 0: inf seen, bit 1: NaN seen */
    float scale = 0.0f, ssq = 1.0f;
    int flags = 0;
    for (long long i = threadIdx.x; i < n; i += RED_THREADS) {
        const float v = x[i * incx];
        const float a = v < 0.0f ? -v : v;
        if (a != a) { flags |= 2; continue; }
        if (a > 3.402823466e38f) { flags |= 1; continue; }
        if (a == 0.0f) continue;
        if (scale < a) {
            const float r = scale / a;
            ssq = 1.0f + ssq * r * r;
            scale = a;
        } else {
            const float r = a / scale;
            ssq += r * r;
        }
    }
    sc[threadIdx.x] = scale;
    sq[threadIdx.x] = ssq;
    special[threadIdx.x] = flags;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) {
            const int o = threadIdx.x + w;
            float s1 = sc[threadIdx.x], q1 = sq[threadIdx.x], s2 = sc[o], q2 = sq[o];
            if (s2 > s1) { float t = s1; s1 = s2; s2 = t; t = q1; q1 = q2; q2 = t; }
            if (s2 > 0.0f) { const float r = s2 / s1; q1 += q2 * r * r; }
            sc[threadIdx.x] = s1;
            sq[threadIdx.x] = q1;
            special[threadIdx.x] |= special[o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int f = special[0];
        float r;
        if (f & 2) r = bits_to_float(0x7fc00000u);
        else if (f & 1) r = bits_to_float(0x7f800000u);
        else r = sc[0] == 0.0f ? 0.0f : sc[0] * sqrtf(sq[0]);
        *result = r;
    }
}

/* y = alpha A x + beta y, one thread per row. */
__global__ void gemv_n_kernel(int m, int n, float alpha, const float *alpha_dev,
                              const float *a, long long lda, const float *x, int incx,
                              float beta, const float *beta_dev, float *y, int incy)
{
    const float al = alpha_dev ? *alpha_dev : alpha;
    const float be = beta_dev ? *beta_dev : beta;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    float s = 0.0f;
    if (al != 0.0f)
        for (int j = 0; j < n; ++j) s += a[i + j * lda] * x[vec_index(j, n, incx)];
    float *yi = y + vec_index(i, m, incy);
    float r = al != 0.0f ? al * s : 0.0f;
    if (be != 0.0f) r += be * *yi;
    *yi = r;
}

/* y = alpha A^T x + beta y, one block per output element. */
__global__ void gemv_t_kernel(int m, int n, float alpha, const float *alpha_dev,
                              const float *a, long long lda, const float *x, int incx,
                              float beta, const float *beta_dev, float *y, int incy)
{
    __shared__ float part[RED_THREADS];
    const float al = alpha_dev ? *alpha_dev : alpha;
    const float be = beta_dev ? *beta_dev : beta;
    const long long j = blockIdx.x;
    float s = 0.0f;
    if (al != 0.0f)
        for (int i = threadIdx.x; i < m; i += RED_THREADS)
            s += a[i + j * lda] * x[vec_index(i, m, incx)];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float *yj = y + vec_index(j, n, incy);
        float r = al != 0.0f ? al * part[0] : 0.0f;
        if (be != 0.0f) r += be * *yj;
        *yj = r;
    }
}

/*
 * Triangular solve, one batch per blockIdx.z (+ offset), one thread per
 * independent right-hand side: a column of B (left side: op(A) X = alpha B)
 * or a row of B (right side: X op(A) = alpha B). Plain substitution in the
 * order the triangle requires; X overwrites B. alpha == 0 sets B to zero
 * without reading A or B, as the reference BLAS does.
 */
struct trsm_params {
    int left, upper_op, unit; /* upper_op: op(A) is upper triangular */
    int trans;                /* op(A)(i, j) = trans ? A(j, i) : A(i, j) */
    int m, n;
    float alpha;
    const float *alpha_dev;
    const float *const *a_arr;
    float *const *b_arr;
    long long lda, ldb;
    int batch_offset;
};

__global__ void trsm_kernel(trsm_params p)
{
    const long long batch = (long long)blockIdx.z + p.batch_offset;
    const float *A = p.a_arr[batch];
    float *B = p.b_arr[batch];
    const float alpha = p.alpha_dev ? *p.alpha_dev : p.alpha;
    const int rhs = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = p.left ? p.m : p.n; /* order of A */
    if (rhs >= (p.left ? p.n : p.m)) return;
    /* element e of this right-hand side */
    const long long base = p.left ? (long long)rhs * p.ldb : rhs;
    const long long step = p.left ? 1 : p.ldb;
#define OCU_T(i, j) (p.trans ? A[(j) + (long long)(i) * p.lda] : A[(i) + (long long)(j) * p.lda])
    if (alpha == 0.0f) {
        for (int e = 0; e < size; ++e) B[base + e * step] = 0.0f;
        return;
    }
    for (int e = 0; e < size; ++e) B[base + e * step] *= alpha;
    /* Left: T x = b. Right: x T = b, i.e. sum_i x_i T(i, j) = b_j. */
    const bool forward = p.left ? !p.upper_op : p.upper_op;
    for (int s = 0; s < size; ++s) {
        const int e = forward ? s : size - 1 - s;
        float v = B[base + e * step];
        if (forward) {
            for (int q = 0; q < e; ++q) v -= (p.left ? OCU_T(e, q) : OCU_T(q, e)) * B[base + q * step];
        } else {
            for (int q = e + 1; q < size; ++q) v -= (p.left ? OCU_T(e, q) : OCU_T(q, e)) * B[base + q * step];
        }
        if (!p.unit) v /= OCU_T(e, e);
        B[base + e * step] = v;
    }
#undef OCU_T
}

/* ---- geam and getrf kernels --------------------------------------------- */

/* C = alpha op(A) + beta op(B), one element per thread (grid-stride). A is
   not read when alpha == 0, B not when beta == 0. Each element is read and
   written by the same thread, so C may be A or B (op N, same ld). */
template <class T>
__global__ void geam_kernel(int m, int n, T alpha, const T *alpha_dev, const T *A, long long lda,
                            int ta, T beta, const T *beta_dev, const T *B, long long ldb, int tb,
                            T *C, long long ldc)
{
    const T a = alpha_dev ? *alpha_dev : alpha;
    const T b = beta_dev ? *beta_dev : beta;
    const long long total = (long long)m * n;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (long long)gridDim.x * blockDim.x) {
        const long long i = e % m, j = e / m;
        T v = T(0);
        if (a != T(0)) v = a * (ta ? A[j + i * lda] : A[i + j * lda]);
        if (b != T(0)) v += b * (tb ? B[j + i * ldb] : B[i + j * ldb]);
        C[i + j * ldc] = v;
    }
}

/* Unblocked right-looking LU with partial pivoting (LAPACK's getf2 order):
   column k's pivot is the first entry of largest magnitude on or below the
   diagonal; a zero pivot records info = k + 1 (first one) and the column is
   not scaled. One block per matrix. The pointer array travels in a struct,
   as trsm's does (the OpenCL path takes no pointer-to-pointer parameter). */
struct getrf_params {
    int n;
    float *const *a_arr;
    long long lda;
    int *piv, *info;
    int batch_offset;
};

__global__ void getrf_kernel(getrf_params gp)
{
    const int n = gp.n;
    const long long lda = gp.lda;
    int *const piv = gp.piv;
    const long long batch = (long long)blockIdx.x + gp.batch_offset;
    float *A = gp.a_arr[batch];
    __shared__ int s_p, s_info;
    __shared__ float s_pv; /* read before the swap below changes it */
    if (threadIdx.x == 0) s_info = 0;
    for (int k = 0; k < n; ++k) {
        if (threadIdx.x == 0) {
            int p = k;
            if (piv) {
                float best = fabsf(A[k + k * lda]);
                for (int i = k + 1; i < n; ++i) {
                    const float v = fabsf(A[i + k * lda]);
                    if (v > best) { best = v; p = i; }
                }
                piv[batch * n + k] = p + 1;
            }
            s_p = p;
            s_pv = A[p + k * lda];
        }
        __syncthreads();
        const int p = s_p;
        const float pv = s_pv;
        if (pv != 0.0f) {
            if (p != k)
                for (int j = threadIdx.x; j < n; j += blockDim.x) {
                    const float t = A[k + j * lda];
                    A[k + j * lda] = A[p + j * lda];
                    A[p + j * lda] = t;
                }
            __syncthreads();
            for (int i = k + 1 + threadIdx.x; i < n; i += blockDim.x) A[i + k * lda] /= pv;
        } else if (threadIdx.x == 0 && s_info == 0) {
            s_info = k + 1;
        }
        __syncthreads();
        const int r = n - k - 1;
        for (long long e = threadIdx.x; e < (long long)r * r; e += blockDim.x) {
            const int i = k + 1 + (int)(e % r), j = k + 1 + (int)(e / r);
            A[i + j * lda] -= A[i + k * lda] * A[k + j * lda];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) gp.info[batch] = s_info;
}

/* ---- host side ---------------------------------------------------------- */

cublasStatus_t from_cuda(cudaError_t e)
{
    switch (e) {
    case cudaSuccess: return CUBLAS_STATUS_SUCCESS;
    case cudaErrorMemoryAllocation: return CUBLAS_STATUS_ALLOC_FAILED;
    case cudaErrorNotSupported: return CUBLAS_STATUS_NOT_SUPPORTED;
    default: return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

bool device_mode(cublasHandle_t h) { return h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE; }

/* Optional override for tuning: OCU_CUBLAS_TILE=64 or 128. */
int tile_override()
{
    static const int v = [] {
        const char *s = getenv("OCU_CUBLAS_TILE");
        return s ? atoi(s) : 0;
    }();
    return v;
}

template <class TA, class TC, class TS, class Acc, int BM, int BN, int BK, int TM, int TN>
cublasStatus_t launch_gemm_cfg(cublasHandle_t h, gemm_params p, int batch)
{
    const long long gx = (p.m + BM - 1) / BM, gy = (p.n + BN - 1) / BN;
    if (gx > 0x7fffffffLL || gy > 65535) return CUBLAS_STATUS_NOT_SUPPORTED;
    for (int off = 0; off < batch; off += 65535) {
        p.batch_offset = off;
        const int nz = batch - off < 65535 ? batch - off : 65535;
        void *args[] = {&p};
        cudaError_t e = cudaLaunchKernel(gemm_kernel<TA, TC, TS, Acc, BM, BN, BK, TM, TN>,
                                         dim3((unsigned)gx, (unsigned)gy, (unsigned)nz),
                                         dim3(256), args, 0, h->stream);
        if (e != cudaSuccess) return from_cuda(e);
    }
    return CUBLAS_STATUS_SUCCESS;
}

/* Large tiles (more arithmetic per load) once they keep at least half the
   multiprocessors busy; small ones for small problems. Measured on a 70-SM
   GPU: 1024^2 is 1.7x faster with large tiles (64 blocks), 512^2 2x faster
   with small ones (16 large blocks), 768^2 the same. */
template <class TA, class TC, class TS, class Acc>
cublasStatus_t launch_gemm(cublasHandle_t h, const gemm_params &p, int batch)
{
    const long long big_tiles = (long long)((p.m + 127) / 128) * ((p.n + 127) / 128) * batch;
    bool big = p.m >= 128 && p.n >= 128 && 2 * big_tiles >= h->sm_count;
    if (tile_override() == 64) big = false;
    if (tile_override() == 128) big = true;
    if (big) return launch_gemm_cfg<TA, TC, TS, Acc, 128, 128, 16, 8, 8>(h, p, batch);
    return launch_gemm_cfg<TA, TC, TS, Acc, 64, 64, 16, 4, 4>(h, p, batch);
}

enum class combo { none, s, d, h16, h_s, h_f, bf_s, bf_f, i8_i32 };

bool valid_op(cublasOperation_t o)
{
    return o == CUBLAS_OP_N || o == CUBLAS_OP_T || o == CUBLAS_OP_C; /* C == T for real types */
}

bool valid_algo(cublasGemmAlgo_t a)
{
    const int v = (int)a;
    return (v >= -1 && v <= 23) || (v >= 99 && v <= 115);
}

combo pick(cudaDataType_t at, cudaDataType_t bt, cudaDataType_t ct, int compute)
{
    /* older cudaDataType_t compute values */
    if (compute == CUDA_R_16F) compute = CUBLAS_COMPUTE_16F;
    else if (compute == CUDA_R_32F) compute = CUBLAS_COMPUTE_32F;
    else if (compute == CUDA_R_64F) compute = CUBLAS_COMPUTE_64F;
    if (at != bt) return combo::none;
    switch (compute) {
    case CUBLAS_COMPUTE_16F:
        return at == CUDA_R_16F && ct == CUDA_R_16F ? combo::h16 : combo::none;
    case CUBLAS_COMPUTE_32F:
    case CUBLAS_COMPUTE_32F_PEDANTIC:
        if (at == CUDA_R_32F && ct == CUDA_R_32F) return combo::s;
        if (at == CUDA_R_16F && ct == CUDA_R_16F) return combo::h_s;
        if (at == CUDA_R_16F && ct == CUDA_R_32F) return combo::h_f;
        if (at == CUDA_R_16BF && ct == CUDA_R_16BF) return combo::bf_s;
        if (at == CUDA_R_16BF && ct == CUDA_R_32F) return combo::bf_f;
        return combo::none;
    case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF:
    case CUBLAS_COMPUTE_32F_FAST_TF32:
        return at == CUDA_R_32F && ct == CUDA_R_32F ? combo::s : combo::none;
#ifndef OCU_CUBLAS_NO_FP64
    case CUBLAS_COMPUTE_64F:
    case CUBLAS_COMPUTE_64F_PEDANTIC:
        return at == CUDA_R_64F && ct == CUDA_R_64F ? combo::d : combo::none;
#endif
    /* 8-bit integers, 32-bit integer sums and result, int32 alpha and beta */
    case CUBLAS_COMPUTE_32I:
    case CUBLAS_COMPUTE_32I_PEDANTIC:
    case CUDA_R_32I: /* the older cudaDataType_t compute value */
        return at == CUDA_R_8I && ct == CUDA_R_32I ? combo::i8_i32 : combo::none;
    default:
        return combo::none; /* 16F_PEDANTIC and complex compute */
    }
}

enum class scale { f32, f64, f16, i32 };

scale scale_of(combo c)
{
    return c == combo::d ? scale::f64 : c == combo::h16 ? scale::f16 : c == combo::i8_i32 ? scale::i32 : scale::f32;
}

double host_scalar(scale s, const void *p)
{
    switch (s) {
    case scale::f64: return *static_cast<const double *>(p);
    case scale::f16: return half_to_float(static_cast<const f16 *>(p)->v);
    case scale::i32: return (double)*static_cast<const int32_t *>(p); /* exact */
    default: return *static_cast<const float *>(p);
    }
}

/* ---- operator-table path -------------------------------------------------
 * A backend may offer an operator table (docs/spec/op-table.md) whose GEMM
 * runs the product in its own way (on the CPU backend: a blocked, vectorised
 * routine instead of 256 GPU threads per tile). Section 8 of that spec is
 * followed: query the exact descriptor, plan once (cached per handle), and
 * execute on the stream's queue with the launch ordering rules. Whether this
 * path is taken depends only on the table's answers, never on which backend
 * is active; anything the table refuses runs on the kernels above.
 *
 * Taken only where the result keeps the kernels' contract: host-mode
 * scalars, alpha != 0 and k > 0 (so A and B are read), strided rather than
 * pointer-array batches, and binary32 accumulation (caps.accum_dtype).
 */
ocu_dtype op_dtype(cudaDataType_t t)
{
    switch (t) {
    case CUDA_R_32F: return OCU_DT_F32;
    case CUDA_R_16F: return OCU_DT_F16;
    case CUDA_R_16BF: return OCU_DT_BF16;
    default: return OCU_DT_NONE;
    }
}

/* Row-major view [rows, cols] with row stride ld (a column-major matrix with
   leading dimension ld seen from the other side), batched when batch > 1. */
bool op_matrix(ocu_tensor_desc &d, ocu_dtype dt, int batch, long long bstride, bool may_broadcast,
               long long rows, long long cols, long long ld)
{
    d.dtype = dt;
    if (batch == 1) {
        d.rank = 2;
        d.shape[0] = rows; d.shape[1] = cols;
        d.stride[0] = ld; d.stride[1] = 1;
        return true;
    }
    if (bstride < 0 || (bstride == 0 && !may_broadcast)) return false;
    d.rank = 3;
    d.shape[0] = bstride == 0 ? 1 : batch; /* stride 0: the same matrix for every entry */
    d.shape[1] = rows; d.shape[2] = cols;
    d.stride[0] = bstride == 0 ? ld * rows : bstride;
    d.stride[1] = ld; d.stride[2] = 1;
    return true;
}

struct op_submission {
    const ocu_op_table *t;
    ocu_op_plan *plan;
    ocu_tensor ts[OCU_OPS_MAX_TENSORS];
    uint32_t n = 3;
};

ocu_status op_execute(ocu_queue *q, void *ctx)
{
    op_submission *s = static_cast<op_submission *>(ctx);
    return s->t->execute(s->plan, q, s->ts, s->n);
}

/* The cached plan for `d`, planning it (after a query) when new. NULL when
   the table refuses it. Called with h->plans_lock held. */
ocu_op_plan *op_plan_for(cublasHandle_t h, const ocu_op_table *t, ocu_device *dev,
                         const ocu_op_desc &d)
{
    if (h->plans_table != nullptr && h->plans_table != t) return nullptr; /* backend changed */
    uint64_t hs = 1469598103934665603ull ^ (uint64_t)(uintptr_t)dev;
    const unsigned char *bytes = reinterpret_cast<const unsigned char *>(&d);
    for (size_t i = 0; i < sizeof d; ++i) hs = (hs ^ bytes[i]) * 1099511628211ull;
    const int home = (int)(hs % ocu_cublas_context::kPlanSlots);
    int free_slot = -1;
    for (int probe = 0; probe < 16; ++probe) {
        auto &s = h->plans[(home + probe) % ocu_cublas_context::kPlanSlots];
        if (s.plan == nullptr) {
            if (free_slot < 0) free_slot = (home + probe) % ocu_cublas_context::kPlanSlots;
            continue;
        }
        if (s.dev == dev && memcmp(&s.desc, &d, sizeof d) == 0) return s.plan;
    }
    ocu_op_caps caps;
    if (t->query(dev, &d, &caps) != OCU_OK || caps.accum_dtype != OCU_DT_F32) return nullptr;
    ocu_op_plan *plan = nullptr;
    if (t->plan(dev, &d, &plan) != OCU_OK || plan == nullptr) return nullptr;
    auto &slot = h->plans[free_slot >= 0 ? free_slot : home]; /* full run: replace the home slot */
    if (slot.plan != nullptr) t->destroy(slot.plan);
    slot.dev = dev;
    slot.desc = d;
    slot.plan = plan;
    h->plans_table = t;
    return plan;
}

/* true: done (or failed with *status set); false: use the kernels. */
bool gemm_by_op(cublasHandle_t h, const gemm_params &p, cudaDataType_t at, cudaDataType_t ct,
                int batch, cublasStatus_t *status)
{
    const bool parr = p.a_arr != nullptr;
    if (parr && (p.b_arr == nullptr || p.c_arr == nullptr || batch < 2)) return false;
    if (p.alpha_dev != nullptr || p.alpha == 0.0 || p.k <= 0) return false;
    const ocu_dtype in = op_dtype(at), out = op_dtype(ct);
    if (in == OCU_DT_NONE || out == OCU_DT_NONE) return false;
    const ocu_backend *b = ocu_rt_backend();
    const ocu_op_table *t = b != nullptr ? ocu_ops_of(b) : nullptr;
    if (t == nullptr) return false;
    ocu_device *dev = ocu_rt_device();
    if (dev == nullptr) return false;

    /* Column-major C(m x n) = op(A) op(B) is the row-major
       C'(n x m) = op(B)'(n x k) op(A)'(k x m) (spec section 8). */
    ocu_op_desc d;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.op = OCU_OP_GEMM;
    d.num_tensors = 3;
    d.p.gemm.trans_a = (uint32_t)p.opb;
    d.p.gemm.trans_b = (uint32_t)p.opa;
    d.p.gemm.alpha = (float)p.alpha;
    d.p.gemm.beta = (float)p.beta;
    /* Pointer arrays: one matrix per entry, reached through the arrays
       (OCU_OP_FLAG_PTR_ARRAY); the stride argument only shapes the descriptor. */
    const long long one_b = (long long)(p.opb ? p.n : p.k) * p.ldb, one_a = (long long)(p.opa ? p.k : p.m) * p.lda,
                    one_c = (long long)p.m * p.ldc;
    const bool ok =
        op_matrix(d.tensors[0], in, batch, parr ? one_b : p.sb, true, p.opb ? p.k : p.n, p.opb ? p.n : p.k, p.ldb) &&
        op_matrix(d.tensors[1], in, batch, parr ? one_a : p.sa, true, p.opa ? p.m : p.k, p.opa ? p.k : p.m, p.lda) &&
        op_matrix(d.tensors[2], out, batch, parr ? one_c : p.sc, false, p.n, p.m, p.ldc);
    if (!ok) return false;
    if (parr) d.flags |= OCU_OP_FLAG_PTR_ARRAY;

    std::lock_guard<std::mutex> guard(h->plans_lock);
    op_submission s;
    s.t = t;
    s.plan = op_plan_for(h, t, dev, d);
    if (s.plan == nullptr) return false;
    s.ts[0].data = parr ? (void *)p.b_arr : const_cast<void *>(p.b); s.ts[0].desc = d.tensors[0];
    s.ts[1].data = parr ? (void *)p.a_arr : const_cast<void *>(p.a); s.ts[1].desc = d.tensors[1];
    s.ts[2].data = parr ? (void *)p.c_arr : p.c;                     s.ts[2].desc = d.tensors[2];
    ocu_status st = OCU_ERR_NOT_SUPPORTED;
    cudaError_t e = ocu_rt_submit(h->stream, op_execute, &s, &st);
    if (e != cudaSuccess) {
        *status = from_cuda(e);
        return true;
    }
    /* Refused before anything was queued (for example memory the backend
       did not allocate): the kernels handle it. */
    if (st != OCU_OK) return false;
    *status = CUBLAS_STATUS_SUCCESS;
    return true;
}

/* Every GEMM entry point ends here. Pointer arrays (a_arr...) or strides. */
cublasStatus_t gemm_any(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                        int m, int n, int k, const void *alpha, const void *a,
                        const void *const *a_arr, cudaDataType_t at, int lda, long long sa,
                        const void *b, const void *const *b_arr, cudaDataType_t bt, int ldb,
                        long long sb, const void *beta, void *c, void *const *c_arr,
                        cudaDataType_t ct, int ldc, long long sc, int batch, int compute,
                        cublasGemmAlgo_t algo)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid_op(transa) || !valid_op(transb) || m < 0 || n < 0 || k < 0 || batch < 0 ||
        !valid_algo(algo))
        return CUBLAS_STATUS_INVALID_VALUE;
    const int opa = transa == CUBLAS_OP_N ? 0 : 1, opb = transb == CUBLAS_OP_N ? 0 : 1;
    const int arows = opa == 0 ? m : k, brows = opb == 0 ? k : n;
    if (lda < (arows > 1 ? arows : 1) || ldb < (brows > 1 ? brows : 1) || ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    const combo cb = pick(at, bt, ct, compute);
    if (cb == combo::none) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (alpha == nullptr || beta == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;

    gemm_params p{};
    p.m = m; p.n = n; p.k = k; p.opa = opa; p.opb = opb;
    p.a = a; p.b = b; p.c = c; p.a_arr = a_arr; p.b_arr = b_arr; p.c_arr = c_arr;
    p.lda = lda; p.ldb = ldb; p.ldc = ldc; p.sa = sa; p.sb = sb; p.sc = sc;
    if (device_mode(h)) {
        p.alpha_dev = alpha;
        p.beta_dev = beta;
    } else {
        p.alpha = host_scalar(scale_of(cb), alpha);
        p.beta = host_scalar(scale_of(cb), beta);
        if ((p.alpha == 0.0 || k == 0) && p.beta == 1.0) return CUBLAS_STATUS_SUCCESS;
    }
    cublasStatus_t st;
    if (gemm_by_op(h, p, at, ct, batch, &st)) return st;
    if (getenv("OCU_CUBLAS_LOG") != nullptr)
        fprintf(stderr, "ocu cublas: kernel path: combo %d at %d ct %d op %d%d m%d n%d k%d lda %lld ldb %lld ldc %lld "
                        "sa %lld sb %lld sc %lld batch %d arr %d\n", (int)cb, (int)at, (int)ct, p.opa, p.opb, m, n, k,
                (long long)lda, (long long)ldb, (long long)ldc, sa, sb, sc, batch, a_arr != nullptr);
    switch (cb) {
    case combo::s: return launch_gemm<float, float, float, float>(h, p, batch);
#ifndef OCU_CUBLAS_NO_FP64
    case combo::d: return launch_gemm<double, double, double, double>(h, p, batch);
#endif
    case combo::h16: return launch_gemm<f16, f16, f16, float>(h, p, batch);
    case combo::h_s: return launch_gemm<f16, f16, float, float>(h, p, batch);
    case combo::h_f: return launch_gemm<f16, float, float, float>(h, p, batch);
    case combo::bf_s: return launch_gemm<bf16, bf16, float, float>(h, p, batch);
    case combo::bf_f: return launch_gemm<bf16, float, float, float>(h, p, batch);
    /* int32 sums: exact while |sum| < 2^31 (k <= 2^17 for any int8 values) */
    case combo::i8_i32: return launch_gemm<int8_t, int32_t, int32_t, int32_t>(h, p, batch);
    default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}

/* Scalar results: straight to the caller's device memory, or through the
   handle's scratch to host memory (then the call waits for the result). */
cublasStatus_t finish_scalar(cublasHandle_t h, float *result, float *dev)
{
    if (device_mode(h)) return CUBLAS_STATUS_SUCCESS;
    cudaError_t e = cudaMemcpyAsync(result, dev, sizeof(float), cudaMemcpyDeviceToHost, h->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(h->stream);
    return from_cuda(e);
}

cublasStatus_t zero_scalar(cublasHandle_t h, float *result)
{
    if (!device_mode(h)) {
        *result = 0.0f;
        return CUBLAS_STATUS_SUCCESS;
    }
    return from_cuda(cudaMemsetAsync(result, 0, sizeof(float), h->stream));
}

unsigned blocks_for(long long n)
{
    long long b = (n + 255) / 256;
    return (unsigned)(b > 4096 ? 4096 : b < 1 ? 1 : b);
}


template <class T>
cublasStatus_t geam_any(cublasHandle_t h, cublasOperation_t transa, cublasOperation_t transb,
                        int m, int n, const T *alpha, const T *A, int lda, const T *beta,
                        const T *B, int ldb, T *C, int ldc)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    const int ar = transa == CUBLAS_OP_N ? m : n, br = transb == CUBLAS_OP_N ? m : n;
    if (!valid_op(transa) || !valid_op(transb) || m < 0 || n < 0 || alpha == nullptr ||
        beta == nullptr || lda < (ar > 1 ? ar : 1) || ldb < (br > 1 ? br : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    /* In place only where every element maps to itself. */
    if ((C == A && (transa != CUBLAS_OP_N || lda != ldc)) ||
        (C == B && (transb != CUBLAS_OP_N || ldb != ldc)))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    T al = T(0), be = T(0);
    const T *al_dev = nullptr, *be_dev = nullptr;
    if (device_mode(h)) {
        al_dev = alpha;
        be_dev = beta;
    } else {
        al = *alpha;
        be = *beta;
    }
    long long la = lda, lb = ldb, lc = ldc;
    int ta = transa != CUBLAS_OP_N, tb = transb != CUBLAS_OP_N;
    void *args[] = {&m, &n, &al, &al_dev, &A, &la, &ta, &be, &be_dev, &B, &lb, &tb, &C, &lc};
    return from_cuda(cudaLaunchKernel(geam_kernel<T>, dim3(blocks_for((long long)m * n)), dim3(256),
                                      args, 0, h->stream));
}

bool copy_args_ok(int rows, int cols, int elemSize, int lda, int ldb)
{
    return rows >= 0 && cols >= 0 && elemSize > 0 && lda > 0 && ldb > 0;
}

cublasStatus_t copy_matrix(int rows, int cols, int elemSize, const void *A, int lda, void *B,
                           int ldb, cudaMemcpyKind kind, bool async, cudaStream_t stream)
{
    if (!copy_args_ok(rows, cols, elemSize, lda, ldb)) return CUBLAS_STATUS_INVALID_VALUE;
    if (rows == 0 || cols == 0) return CUBLAS_STATUS_SUCCESS;
    const size_t es = (size_t)elemSize;
    cudaError_t e = async ? cudaMemcpy2DAsync(B, ldb * es, A, lda * es, rows * es, cols, kind, stream)
                          : cudaMemcpy2D(B, ldb * es, A, lda * es, rows * es, cols, kind);
    return e == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_MAPPING_ERROR;
}

cublasStatus_t copy_vector(int n, int elemSize, const void *x, int incx, void *y, int incy,
                           cudaMemcpyKind kind, bool async, cudaStream_t stream)
{
    if (elemSize <= 0 || incx <= 0 || incy <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    /* n elements of elemSize bytes, strides incx and incy: rows of a 2D copy. */
    return copy_matrix(1, n, elemSize, x, incx, y, incy, kind, async, stream);
}

} // namespace

/* ---- helper functions --------------------------------------------------- */

extern "C" {

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle)
{
    if (handle == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *handle = nullptr;
    ocu_cublas_context *h = new (std::nothrow) ocu_cublas_context();
    if (h == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    h->stream = nullptr;
    h->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    h->atomics = CUBLAS_ATOMICS_NOT_ALLOWED;
    h->math = CUBLAS_DEFAULT_MATH;
    cudaError_t e = cudaMalloc(reinterpret_cast<void **>(&h->scratch), 256);
    if (e != cudaSuccess) {
        delete h;
        if (e == cudaErrorMemoryAllocation) return CUBLAS_STATUS_ALLOC_FAILED;
        return CUBLAS_STATUS_NOT_INITIALIZED; /* no device, no driver */
    }
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms < 1)
        sms = 1;
    h->sm_count = sms;
    *handle = h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    cudaError_t e = cudaFree(handle->scratch); /* waits for work using it */
    if (handle->plans_table != nullptr) {
        for (auto &s : handle->plans) {
            if (s.plan != nullptr) handle->plans_table->destroy(s.plan); /* waits too */
        }
    }
    delete handle;
    return e == cudaSuccess ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}

cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int *version)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (version == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *version = CUBLAS_VERSION;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetProperty(libraryPropertyType type, int *value)
{
    if (value == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION: *value = CUBLAS_VER_MAJOR; return CUBLAS_STATUS_SUCCESS;
    case MINOR_VERSION: *value = CUBLAS_VER_MINOR; return CUBLAS_STATUS_SUCCESS;
    case PATCH_LEVEL: *value = CUBLAS_VER_PATCH; return CUBLAS_STATUS_SUCCESS;
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

size_t cublasGetCudartVersion(void) { return CUDART_VERSION; }

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *streamId)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (streamId == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

/* Accepted and kept; the kernels here need no workspace. */
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *workspace,
                                     size_t workspaceSizeInBytes)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->workspace = workspace;
    handle->workspace_bytes = workspace ? workspaceSizeInBytes : 0;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t *mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    handle->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t *mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->atomics;
    return CUBLAS_STATUS_SUCCESS;
}

/* Kept; no kernel here uses atomics, so results never depend on it. */
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode != CUBLAS_ATOMICS_NOT_ALLOWED && mode != CUBLAS_ATOMICS_ALLOWED)
        return CUBLAS_STATUS_INVALID_VALUE;
    handle->atomics = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (mode == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->math;
    return CUBLAS_STATUS_SUCCESS;
}

/* Kept. Modes only permit reduced precision; the kernels here always use
   the full precision of the compute type, which every mode allows. */
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    const int base = (int)mode & ~(int)CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION;
    if (base < CUBLAS_DEFAULT_MATH || base > CUBLAS_TF32_TENSOR_OP_MATH)
        return CUBLAS_STATUS_INVALID_VALUE;
    handle->math = mode;
    return CUBLAS_STATUS_SUCCESS;
}

const char *cublasGetStatusName(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    }
    return "CUBLAS_STATUS_UNKNOWN";
}

const char *cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "the library was not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "resource allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "an invalid value was passed";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "the device does not support this operation";
    case CUBLAS_STATUS_MAPPING_ERROR: return "access to device memory failed";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "the device program failed to execute";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "an internal operation failed";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "the functionality requested is not supported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "license error";
    }
    return "unknown error";
}

/* ---- level 1 ------------------------------------------------------------ */

cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n, const float *alpha,
                              const float *x, int incx, float *y, int incy)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (alpha == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (incy == 0 && n > 1) return CUBLAS_STATUS_NOT_SUPPORTED; /* every element writes y[0] */
    float a = 0.0f;
    const float *a_dev = nullptr;
    if (device_mode(handle)) a_dev = alpha;
    else if ((a = *alpha) == 0.0f) return CUBLAS_STATUS_SUCCESS;
    void *args[] = {&n, &a, &a_dev, &x, &incx, &y, &incy};
    return from_cuda(cudaLaunchKernel(axpy_kernel, dim3(blocks_for(n)), dim3(256), args, 0,
                                      handle->stream));
}

cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n, const float *alpha, float *x,
                              int incx)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (alpha == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS; /* reference BLAS */
    float a = 0.0f;
    const float *a_dev = nullptr;
    if (device_mode(handle)) a_dev = alpha;
    else a = *alpha;
    void *args[] = {&n, &a, &a_dev, &x, &incx};
    return from_cuda(cudaLaunchKernel(scal_kernel, dim3(blocks_for(n)), dim3(256), args, 0,
                                      handle->stream));
}

cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n, const float *x, int incx,
                             const float *y, int incy, float *result)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return zero_scalar(handle, result);
    float *dev = device_mode(handle) ? result : handle->scratch;
    void *args[] = {&n, &x, &incx, &y, &incy, &dev};
    cudaError_t e = cudaLaunchKernel(dot_kernel, dim3(1), dim3(RED_THREADS), args, 0,
                                     handle->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar(handle, result, dev);
}

cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n, const float *x, int incx,
                              float *result)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return zero_scalar(handle, result);
    float *dev = device_mode(handle) ? result : handle->scratch;
    void *args[] = {&n, &x, &incx, &dev};
    cudaError_t e = cudaLaunchKernel(nrm2_kernel, dim3(1), dim3(RED_THREADS), args, 0,
                                     handle->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar(handle, result, dev);
}

/* ---- level 2 ------------------------------------------------------------ */

cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n,
                              const float *alpha, const float *A, int lda, const float *x,
                              int incx, const float *beta, float *y, int incy)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid_op(trans) || m < 0 || n < 0 || lda < (m > 1 ? m : 1) || incx == 0 || incy == 0 ||
        alpha == nullptr || beta == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    float al = 0.0f, be = 0.0f;
    const float *al_dev = nullptr, *be_dev = nullptr;
    if (device_mode(handle)) {
        al_dev = alpha;
        be_dev = beta;
    } else {
        al = *alpha;
        be = *beta;
        if (al == 0.0f && be == 1.0f) return CUBLAS_STATUS_SUCCESS;
    }
    long long ld = lda;
    void *args[] = {&m, &n, &al, &al_dev, &A, &ld, &x, &incx, &be, &be_dev, &y, &incy};
    cudaError_t e;
    if (trans == CUBLAS_OP_N) {
        e = cudaLaunchKernel(gemv_n_kernel, dim3((unsigned)((m + 255) / 256)), dim3(256), args, 0,
                             handle->stream);
    } else {
        e = cudaLaunchKernel(gemv_t_kernel, dim3((unsigned)n), dim3(RED_THREADS), args, 0,
                             handle->stream);
    }
    return from_cuda(e);
}

/* ---- level 3 ------------------------------------------------------------ */

cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side,
                                  cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const float *alpha,
                                  const float *const A[], int lda, float *const B[], int ldb,
                                  int batchCount)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    const int order = side == CUBLAS_SIDE_LEFT ? m : n;
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) || !valid_op(trans) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) || m < 0 || n < 0 ||
        batchCount < 0 || lda < (order > 1 ? order : 1) || ldb < (m > 1 ? m : 1) ||
        alpha == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
    trsm_params p{};
    p.left = side == CUBLAS_SIDE_LEFT;
    p.trans = trans != CUBLAS_OP_N;
    p.upper_op = (uplo == CUBLAS_FILL_MODE_UPPER) != (p.trans != 0);
    p.unit = diag == CUBLAS_DIAG_UNIT;
    p.m = m;
    p.n = n;
    if (device_mode(handle)) p.alpha_dev = alpha;
    else p.alpha = *alpha;
    p.a_arr = A;
    p.b_arr = B;
    p.lda = lda;
    p.ldb = ldb;
    const int rhs = p.left ? n : m;
    for (int off = 0; off < batchCount; off += 65535) {
        p.batch_offset = off;
        const int nz = batchCount - off < 65535 ? batchCount - off : 65535;
        void *args[] = {&p};
        cudaError_t e = cudaLaunchKernel(trsm_kernel, dim3((unsigned)((rhs + 63) / 64), 1, (unsigned)nz),
                                         dim3(64), args, 0, handle->stream);
        if (e != cudaSuccess) return from_cuda(e);
    }
    return CUBLAS_STATUS_SUCCESS;
}

/* ---- BLAS-like extensions and LAPACK-like functions --------------------- */

cublasStatus_t cublasSgeam(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int m, int n, const float *alpha,
                           const float *A, int lda, const float *beta, const float *B, int ldb,
                           float *C, int ldc)
{
    return geam_any<float>(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
}

cublasStatus_t cublasDgeam(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int m, int n, const double *alpha,
                           const double *A, int lda, const double *beta, const double *B,
                           int ldb, double *C, int ldc)
{
#ifdef OCU_CUBLAS_NO_FP64
    (void)transa; (void)transb; (void)m; (void)n; (void)alpha; (void)A; (void)lda;
    (void)beta; (void)B; (void)ldb; (void)C; (void)ldc;
    return handle == nullptr ? CUBLAS_STATUS_NOT_INITIALIZED : CUBLAS_STATUS_NOT_SUPPORTED;
#else
    return geam_any<double>(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
#endif
}

cublasStatus_t cublasSgetrfBatched(cublasHandle_t handle, int n, float *const A[], int lda,
                                   int *P, int *info, int batchSize)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n < 0 || lda < (n > 1 ? n : 1) || batchSize < 0 || info == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batchSize == 0) return CUBLAS_STATUS_SUCCESS;
    if (n == 0)
        return from_cuda(cudaMemsetAsync(info, 0, sizeof(int) * (size_t)batchSize, handle->stream));
    getrf_params gp{n, A, lda, P, info, 0};
    for (int off = 0; off < batchSize; off += 65535) {
        const int nb = batchSize - off < 65535 ? batchSize - off : 65535;
        gp.batch_offset = off;
        void *args[] = {&gp};
        cudaError_t e = cudaLaunchKernel(getrf_kernel, dim3((unsigned)nb), dim3(256), args, 0,
                                         handle->stream);
        if (e != cudaSuccess) return from_cuda(e);
    }
    return CUBLAS_STATUS_SUCCESS;
}

/* ---- host <-> device copies --------------------------------------------- */

cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void *A, int lda,
                               void *B, int ldb)
{
    return copy_matrix(rows, cols, elemSize, A, lda, B, ldb, cudaMemcpyHostToDevice, false, nullptr);
}

cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void *A, int lda,
                               void *B, int ldb)
{
    return copy_matrix(rows, cols, elemSize, A, lda, B, ldb, cudaMemcpyDeviceToHost, false, nullptr);
}

cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int elemSize, const void *A, int lda,
                                    void *B, int ldb, cudaStream_t stream)
{
    return copy_matrix(rows, cols, elemSize, A, lda, B, ldb, cudaMemcpyHostToDevice, true, stream);
}

cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int elemSize, const void *A, int lda,
                                    void *B, int ldb, cudaStream_t stream)
{
    return copy_matrix(rows, cols, elemSize, A, lda, B, ldb, cudaMemcpyDeviceToHost, true, stream);
}

cublasStatus_t cublasSetVector(int n, int elemSize, const void *x, int incx, void *y, int incy)
{
    return copy_vector(n, elemSize, x, incx, y, incy, cudaMemcpyHostToDevice, false, nullptr);
}

cublasStatus_t cublasGetVector(int n, int elemSize, const void *x, int incx, void *y, int incy)
{
    return copy_vector(n, elemSize, x, incx, y, incy, cudaMemcpyDeviceToHost, false, nullptr);
}

cublasStatus_t cublasSetVectorAsync(int n, int elemSize, const void *x, int incx, void *y,
                                    int incy, cudaStream_t stream)
{
    return copy_vector(n, elemSize, x, incx, y, incy, cudaMemcpyHostToDevice, true, stream);
}

cublasStatus_t cublasGetVectorAsync(int n, int elemSize, const void *x, int incx, void *y,
                                    int incy, cudaStream_t stream)
{
    return copy_vector(n, elemSize, x, incx, y, incy, cudaMemcpyDeviceToHost, true, stream);
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const float *alpha, const float *A, int lda, const float *B,
                              int ldb, const float *beta, float *C, int ldc)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_32F, lda, 0, B,
                    nullptr, CUDA_R_32F, ldb, 0, beta, C, nullptr, CUDA_R_32F, ldc, 0, 1,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasDgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k,
                              const double *alpha, const double *A, int lda,
                              const double *B, int ldb, const double *beta, double *C,
                              int ldc)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_64F, lda, 0, B,
                    nullptr, CUDA_R_64F, ldb, 0, beta, C, nullptr, CUDA_R_64F, ldc, 0, 1,
                    CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasHgemm(cublasHandle_t handle, cublasOperation_t transa,
                           cublasOperation_t transb, int m, int n, int k,
                           const __half *alpha, const __half *A, int lda, const __half *B,
                           int ldb, const __half *beta, __half *C, int ldc)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_16F, lda, 0, B,
                    nullptr, CUDA_R_16F, ldb, 0, beta, C, nullptr, CUDA_R_16F, ldc, 0, 1,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
}

#define OCU_ARR(p) reinterpret_cast<const void *const *>(p)
#define OCU_OUT_ARR(p) reinterpret_cast<void *const *>(p)

cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const float *alpha, const float *const Aarray[], int lda,
                                  const float *const Barray[], int ldb, const float *beta,
                                  float *const Carray[], int ldc, int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, nullptr, OCU_ARR(Aarray),
                    CUDA_R_32F, lda, 0, nullptr, OCU_ARR(Barray), CUDA_R_32F, ldb, 0, beta,
                    nullptr, OCU_OUT_ARR(Carray), CUDA_R_32F, ldc, 0, batchCount,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasDgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const double *alpha, const double *const Aarray[],
                                  int lda, const double *const Barray[], int ldb,
                                  const double *beta, double *const Carray[], int ldc,
                                  int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, nullptr, OCU_ARR(Aarray),
                    CUDA_R_64F, lda, 0, nullptr, OCU_ARR(Barray), CUDA_R_64F, ldb, 0, beta,
                    nullptr, OCU_OUT_ARR(Carray), CUDA_R_64F, ldc, 0, batchCount,
                    CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasHgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k,
                                  const __half *alpha, const __half *const Aarray[], int lda,
                                  const __half *const Barray[], int ldb, const __half *beta,
                                  __half *const Carray[], int ldc, int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, nullptr, OCU_ARR(Aarray),
                    CUDA_R_16F, lda, 0, nullptr, OCU_ARR(Barray), CUDA_R_16F, ldb, 0, beta,
                    nullptr, OCU_OUT_ARR(Carray), CUDA_R_16F, ldc, 0, batchCount,
                    CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n, int k,
                                         const float *alpha, const float *A, int lda,
                                         long long int strideA, const float *B, int ldb,
                                         long long int strideB, const float *beta, float *C,
                                         int ldc, long long int strideC, int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_32F, lda,
                    strideA, B, nullptr, CUDA_R_32F, ldb, strideB, beta, C, nullptr,
                    CUDA_R_32F, ldc, strideC, batchCount, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasDgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n, int k,
                                         const double *alpha, const double *A, int lda,
                                         long long int strideA, const double *B, int ldb,
                                         long long int strideB, const double *beta,
                                         double *C, int ldc, long long int strideC,
                                         int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_64F, lda,
                    strideA, B, nullptr, CUDA_R_64F, ldb, strideB, beta, C, nullptr,
                    CUDA_R_64F, ldc, strideC, batchCount, CUBLAS_COMPUTE_64F,
                    CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n, int k,
                                         const __half *alpha, const __half *A, int lda,
                                         long long int strideA, const __half *B, int ldb,
                                         long long int strideB, const __half *beta,
                                         __half *C, int ldc, long long int strideC,
                                         int batchCount)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, CUDA_R_16F, lda,
                    strideA, B, nullptr, CUDA_R_16F, ldb, strideB, beta, C, nullptr,
                    CUDA_R_16F, ldc, strideC, batchCount, CUBLAS_COMPUTE_16F,
                    CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k,
                            const void *alpha, const void *A, cudaDataType_t Atype, int lda,
                            const void *B, cudaDataType_t Btype, int ldb, const void *beta,
                            void *C, cudaDataType_t Ctype, int ldc,
                            cublasComputeType_t computeType, cublasGemmAlgo_t algo)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, Atype, lda, 0, B,
                    nullptr, Btype, ldb, 0, beta, C, nullptr, Ctype, ldc, 0, 1,
                    (int)computeType, algo);
}

cublasStatus_t cublasGemmBatchedEx(cublasHandle_t handle, cublasOperation_t transa,
                                   cublasOperation_t transb, int m, int n, int k,
                                   const void *alpha, const void *const Aarray[],
                                   cudaDataType_t Atype, int lda, const void *const Barray[],
                                   cudaDataType_t Btype, int ldb, const void *beta,
                                   void *const Carray[], cudaDataType_t Ctype, int ldc,
                                   int batchCount, cublasComputeType_t computeType,
                                   cublasGemmAlgo_t algo)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, nullptr, Aarray, Atype, lda, 0,
                    nullptr, Barray, Btype, ldb, 0, beta, nullptr, Carray, Ctype, ldc, 0,
                    batchCount, (int)computeType, algo);
}

cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa,
                                          cublasOperation_t transb, int m, int n, int k,
                                          const void *alpha, const void *A,
                                          cudaDataType_t Atype, int lda,
                                          long long int strideA, const void *B,
                                          cudaDataType_t Btype, int ldb,
                                          long long int strideB, const void *beta, void *C,
                                          cudaDataType_t Ctype, int ldc,
                                          long long int strideC, int batchCount,
                                          cublasComputeType_t computeType,
                                          cublasGemmAlgo_t algo)
{
    return gemm_any(handle, transa, transb, m, n, k, alpha, A, nullptr, Atype, lda, strideA, B,
                    nullptr, Btype, ldb, strideB, beta, C, nullptr, Ctype, ldc, strideC,
                    batchCount, (int)computeType, algo);
}

} /* extern "C" */

/* ---- OpenGPU extension: NF4 GEMM (ocu_cublas_ext.h) ---------------------- */

extern "C" cublasStatus_t ocublasGemmNF4(cublasHandle_t h, int M, int N, int K, const void *A, int lda,
                                         const unsigned char *W, const float *absmax, float beta, float *C, int ldc)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (M <= 0 || N <= 0 || K <= 0 || lda < K || ldc < N || A == nullptr || W == nullptr || absmax == nullptr || C == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    const ocu_backend *b = ocu_rt_backend();
    const ocu_op_table *t = b != nullptr ? ocu_ops_of(b) : nullptr;
    ocu_device *dev = ocu_rt_device();
    if (t == nullptr || dev == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    ocu_op_desc d;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.op = OCU_OP_QMATMUL;
    d.num_tensors = 4;
    d.p.gemm.alpha = 1.0f;
    d.p.gemm.beta = beta;
    auto mat = [](ocu_tensor_desc &x, ocu_dtype dt, long long r, long long c, long long ld) {
        x.dtype = dt; x.rank = 2; x.shape[0] = r; x.shape[1] = c; x.stride[0] = ld; x.stride[1] = 1;
    };
    mat(d.tensors[0], OCU_DT_BF16, M, K, lda);
    mat(d.tensors[1], OCU_DT_I8, N, K / 2, K / 2);
    mat(d.tensors[2], OCU_DT_F32, N, K / 64, K / 64);
    mat(d.tensors[3], OCU_DT_F32, M, N, ldc);
    if (K % 64 != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    std::lock_guard<std::mutex> guard(h->plans_lock);
    op_submission s;
    s.t = t;
    s.n = 4;
    /* op_plan_for wants accum f32 from the query, which the NF4 plan reports */
    s.plan = op_plan_for(h, t, dev, d);
    if (s.plan == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    s.ts[0].data = const_cast<void *>(A);                           s.ts[0].desc = d.tensors[0];
    s.ts[1].data = const_cast<unsigned char *>(W);                  s.ts[1].desc = d.tensors[1];
    s.ts[2].data = const_cast<float *>(absmax);                     s.ts[2].desc = d.tensors[2];
    s.ts[3].data = C;                                               s.ts[3].desc = d.tensors[3];
    ocu_status st = OCU_ERR_NOT_SUPPORTED;
    cudaError_t e = ocu_rt_submit(h->stream, op_execute, &s, &st);
    if (e != cudaSuccess) return from_cuda(e);
    return st == OCU_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}

/* ---- OpenGPU extension: grouped (mixture-of-experts) GEMM with GGML Q4_K / Q5_K / IQ2_S / IQ3_S weights ---- */
static cublasStatus_t grouped_qk(cublasHandle_t h, ocu_dtype wdt, int E, int R, int N, int K, const void *A, int lda,
                                 const void *W, long long w_expert_stride, const int *idx, float *C, int c_rows, int ldc)
{
    const long long bsz = (long long)ocu_dtype_size(wdt);
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (E <= 0 || R <= 0 || N <= 0 || K <= 0 || lda < K || ldc < N || c_rows <= 0 || A == nullptr || W == nullptr ||
        idx == nullptr || C == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (K % 256 != 0 || w_expert_stride % bsz != 0 || w_expert_stride / bsz < (long long)N * (K / 256))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    const ocu_backend *b = ocu_rt_backend();
    const ocu_op_table *t = b != nullptr ? ocu_ops_of(b) : nullptr;
    ocu_device *dev = ocu_rt_device();
    if (t == nullptr || dev == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    ocu_op_desc d;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.op = OCU_OP_QMATMUL;
    d.num_tensors = 4;
    d.p.gemm.alpha = 1.0f;
    ocu_tensor_desc &a = d.tensors[0], &w = d.tensors[1], &x = d.tensors[2], &c = d.tensors[3];
    a.dtype = OCU_DT_F16; a.rank = 2; a.shape[0] = R; a.shape[1] = K; a.stride[0] = lda; a.stride[1] = 1;
    w.dtype = wdt; w.rank = 3; w.shape[0] = E; w.shape[1] = N; w.shape[2] = K;
    w.stride[0] = w_expert_stride / bsz; w.stride[1] = K / 256; w.stride[2] = 1;
    const long long grid_words = wdt == OCU_DT_IQ2_S ? 2048 : wdt == OCU_DT_IQ3_S ? 512 : 0;   // codebook after idx
    x.dtype = OCU_DT_I32; x.rank = 1; x.shape[0] = (long long)E + 1 + R + grid_words; x.stride[0] = 1;
    c.dtype = OCU_DT_F32; c.rank = 2; c.shape[0] = c_rows; c.shape[1] = N; c.stride[0] = ldc; c.stride[1] = 1;
    std::lock_guard<std::mutex> guard(h->plans_lock);
    op_submission s;
    s.t = t;
    s.n = 4;
    s.plan = op_plan_for(h, t, dev, d);
    if (s.plan == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    s.ts[0].data = const_cast<void *>(A);  s.ts[0].desc = a;
    s.ts[1].data = const_cast<void *>(W);  s.ts[1].desc = w;
    s.ts[2].data = const_cast<int *>(idx); s.ts[2].desc = x;
    s.ts[3].data = C;                      s.ts[3].desc = c;
    ocu_status st = OCU_ERR_NOT_SUPPORTED;
    cudaError_t e = ocu_rt_submit(h->stream, op_execute, &s, &st);
    if (e != cudaSuccess) return from_cuda(e);
    return st == OCU_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}

extern "C" cublasStatus_t ocublasGemmGroupedQ4K(cublasHandle_t h, int E, int R, int N, int K, const void *A, int lda,
                                                const void *W, long long w_expert_stride, const int *idx, float *C,
                                                int c_rows, int ldc)
{
    return grouped_qk(h, OCU_DT_Q4_K, E, R, N, K, A, lda, W, w_expert_stride, idx, C, c_rows, ldc);
}

extern "C" cublasStatus_t ocublasGemmGroupedQ5K(cublasHandle_t h, int E, int R, int N, int K, const void *A, int lda,
                                                const void *W, long long w_expert_stride, const int *idx, float *C,
                                                int c_rows, int ldc)
{
    return grouped_qk(h, OCU_DT_Q5_K, E, R, N, K, A, lda, W, w_expert_stride, idx, C, c_rows, ldc);
}

/* ---- cuBLASLt (cublasLt.h) ------------------------------------------------
 * cublasLtMatmul on cublasGemmStridedBatchedEx: D = alpha op(A) op(B) +
 * beta C, C copied to D first when they differ, then the epilogue (bias per
 * row of D, ReLU, GELU) as one more kernel over D. Row-major problems are
 * the column-major problem of the transposes (D^T = op(B)^T op(A)^T, same
 * op flags, operands swapped, the bias then per column of the column-major
 * view). The gradient / AUX epilogues, FP8 and scale pointers are not done
 * (CUBLAS_STATUS_NOT_SUPPORTED). */

struct ocu_cublaslt_context {
    cublasHandle_t blas;
};
struct ocu_cublaslt_matmul_desc {
    int32_t compute, scale, pointer_mode, transa, transb, transc, fill, bias_type;
    uint32_t epilogue;
    const void *bias;
    int64_t bias_stride;
    int32_t sm_target;
    int8_t fast_accum;
    bool unsupported; /* an attribute that needs what is not done here was set */
};
struct ocu_cublaslt_matrix_layout {
    int32_t type, order;
    uint64_t rows, cols;
    int64_t ld;
    int32_t batch;
    int64_t stride;
};
struct ocu_cublaslt_matmul_preference {
    uint32_t mode;
    uint64_t max_ws;
};
static_assert(sizeof(ocu_cublaslt_matmul_desc) <= sizeof(cublasLtMatmulDescOpaque_t), "descriptor storage");
static_assert(sizeof(ocu_cublaslt_matrix_layout) <= sizeof(cublasLtMatrixLayoutOpaque_t), "layout storage");
static_assert(sizeof(ocu_cublaslt_matmul_preference) <= sizeof(cublasLtMatmulPreferenceOpaque_t), "preference storage");

namespace {

/* the objects inside the caller-visible storage */
ocu_cublaslt_matmul_desc *lt_desc(cublasLtMatmulDesc_t d) { return reinterpret_cast<ocu_cublaslt_matmul_desc *>(d->data); }
ocu_cublaslt_matrix_layout *lt_layout(cublasLtMatrixLayout_t l) { return reinterpret_cast<ocu_cublaslt_matrix_layout *>(l->data); }
ocu_cublaslt_matmul_preference *lt_pref(cublasLtMatmulPreference_t p)
{
    return reinterpret_cast<ocu_cublaslt_matmul_preference *>(p->data);
}

/* GELU as the tanh form: x/2 (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) */
template <class T, class TB, class Acc>
__global__ void lt_epilogue(T *d, long long ldd, long long stride, int rows, int cols, const TB *bias,
                            long long bias_stride, int bias_on_rows, int relu, int gelu)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    int b = blockIdx.y;
    int r = (int)(i % rows), c = (int)(i / rows);
    T *p = d + b * stride + (long long)c * ldd + r;
    Acc v = ld<Acc>(p);
    if (bias != nullptr) v += ld<Acc>(bias + b * bias_stride + (bias_on_rows ? r : c));
    if (relu) v = v > Acc(0) ? v : Acc(0);
    if (gelu) {
        Acc u = Acc(0.7978845608028654) * (v + Acc(0.044715) * v * v * v);
        Acc t;
        if constexpr (sizeof(Acc) == 4) t = tanhf(u);
        else t = tanh(u);
        v = Acc(0.5) * v * (Acc(1) + t);
    }
    st(p, v);
}

template <class T, class TB, class Acc>
cudaError_t launch_lt_epilogue(cudaStream_t s, void *d, long long ldd, long long stride, int rows, int cols, int batch,
                               const void *bias, long long bias_stride, int bias_on_rows, int relu, int gelu)
{
    const long long n = (long long)rows * cols;
    T *dp = static_cast<T *>(d);
    const TB *bp = static_cast<const TB *>(bias);
    void *args[] = {&dp, &ldd, &stride, &rows, &cols, &bp, &bias_stride, &bias_on_rows, &relu, &gelu};
    for (int off = 0; off < batch; off += 65535) {
        const int nz = batch - off < 65535 ? batch - off : 65535;
        dp = static_cast<T *>(d) + off * stride;
        bp = bias != nullptr ? static_cast<const TB *>(bias) + off * bias_stride : nullptr;
        cudaError_t e = cudaLaunchKernel(lt_epilogue<T, TB, Acc>, dim3((unsigned)((n + 255) / 256), (unsigned)nz),
                                         dim3(256), args, 0, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

size_t lt_type_size(int t)
{
    switch (t) {
    case CUDA_R_32F: case CUDA_R_32I: return 4;
    case CUDA_R_64F: return 8;
    case CUDA_R_16F: case CUDA_R_16BF: return 2;
    case CUDA_R_8I: return 1;
    default: return 0;
    }
}

bool lt_epilogue_known(uint32_t e)
{
    return e == CUBLASLT_EPILOGUE_DEFAULT || e == CUBLASLT_EPILOGUE_RELU || e == CUBLASLT_EPILOGUE_BIAS ||
           e == CUBLASLT_EPILOGUE_RELU_BIAS || e == CUBLASLT_EPILOGUE_GELU || e == CUBLASLT_EPILOGUE_GELU_BIAS;
}

template <class T>
cublasStatus_t lt_put(T &field, const void *buf, size_t size)
{
    if (size != sizeof(T)) return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(&field, buf, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

template <class T>
cublasStatus_t lt_get(const T &field, void *buf, size_t size, size_t *written)
{
    if (written != nullptr) *written = sizeof(T);
    if (size == 0 && buf == nullptr && written != nullptr) return CUBLAS_STATUS_SUCCESS; /* size query */
    if (buf == nullptr || size < sizeof(T)) return CUBLAS_STATUS_INVALID_VALUE;
    memcpy(buf, &field, sizeof(T));
    return CUBLAS_STATUS_SUCCESS;
}

} // namespace

extern "C" {

cublasStatus_t cublasLtCreate(cublasLtHandle_t *handle)
{
    if (handle == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *h = new (std::nothrow) ocu_cublaslt_context();
    if (h == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    cublasStatus_t st = cublasCreate(&h->blas);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete h;
        return st;
    }
    *handle = h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t handle)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    cublasStatus_t st = cublasDestroy(handle->blas);
    delete handle;
    return st;
}

size_t cublasLtGetVersion(void) { return 120300; }

cublasStatus_t cublasLtMatmulDescInit(cublasLtMatmulDesc_t desc, cublasComputeType_t computeType,
                                      cudaDataType_t scaleType)
{
    if (desc == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *d = new (desc->data) ocu_cublaslt_matmul_desc();
    d->compute = (int32_t)computeType;
    d->scale = (int32_t)scaleType;
    d->pointer_mode = CUBLASLT_POINTER_MODE_HOST;
    d->transa = d->transb = d->transc = CUBLAS_OP_N;
    d->fill = CUBLAS_FILL_MODE_FULL;
    d->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    d->bias_type = -1; /* D's type */
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *desc, cublasComputeType_t computeType,
                                        cudaDataType_t scaleType)
{
    if (desc == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *o = new (std::nothrow) cublasLtMatmulDescOpaque_t();
    if (o == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    cublasLtMatmulDescInit(o, computeType, scaleType);
    *desc = o;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t desc)
{
    delete desc;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                                              const void *buf, size_t sizeInBytes)
{
    if (desc == nullptr || buf == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto &d = *lt_desc(desc);
    const void *ptr = nullptr;
    int64_t i64 = 0;
    int32_t i32 = 0;
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return lt_put(d.compute, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return lt_put(d.scale, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: return lt_put(d.pointer_mode, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSA: return lt_put(d.transa, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSB: return lt_put(d.transb, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_TRANSC: return lt_put(d.transc, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_FILL_MODE: return lt_put(d.fill, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_EPILOGUE: return lt_put(d.epilogue, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return lt_put(d.bias, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return lt_put(d.bias_stride, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return lt_put(d.bias_type, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET: return lt_put(d.sm_target, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_FAST_ACCUM: return lt_put(d.fast_accum, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER:
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER:
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER: {
        cublasStatus_t st = lt_put(ptr, buf, sizeInBytes);
        if (st == CUBLAS_STATUS_SUCCESS && ptr != nullptr) d.unsupported = true; /* kept as given: not done */
        return st;
    }
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD:
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE:
    case CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE: return lt_put(i64, buf, sizeInBytes);
    case CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE: return lt_put(i32, buf, sizeInBytes);
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
                                              void *buf, size_t sizeInBytes, size_t *sizeWritten)
{
    if (desc == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    const auto &d = *lt_desc(desc);
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return lt_get(d.compute, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return lt_get(d.scale, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: return lt_get(d.pointer_mode, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSA: return lt_get(d.transa, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSB: return lt_get(d.transb, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_TRANSC: return lt_get(d.transc, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_FILL_MODE: return lt_get(d.fill, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_EPILOGUE: return lt_get(d.epilogue, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return lt_get(d.bias, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return lt_get(d.bias_stride, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return lt_get(d.bias_type, buf, sizeInBytes, sizeWritten);
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatrixLayoutInit(cublasLtMatrixLayout_t layout, cudaDataType type, uint64_t rows,
                                        uint64_t cols, int64_t ld)
{
    if (layout == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *l = new (layout->data) ocu_cublaslt_matrix_layout();
    l->type = (int32_t)type;
    l->order = CUBLASLT_ORDER_COL;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->batch = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *layout, cudaDataType type, uint64_t rows,
                                          uint64_t cols, int64_t ld)
{
    if (layout == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *o = new (std::nothrow) cublasLtMatrixLayoutOpaque_t();
    if (o == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    cublasLtMatrixLayoutInit(o, type, rows, cols, ld);
    *layout = o;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t layout)
{
    delete layout;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t attr,
                                                const void *buf, size_t sizeInBytes)
{
    if (layout == nullptr || buf == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto &l = *lt_layout(layout);
    int64_t plane = 0;
    switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return lt_put(l.type, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return lt_put(l.order, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return lt_put(l.rows, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return lt_put(l.cols, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_LD: return lt_put(l.ld, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return lt_put(l.batch, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return lt_put(l.stride, buf, sizeInBytes);
    case CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET: return lt_put(plane, buf, sizeInBytes);
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t attr,
                                                void *buf, size_t sizeInBytes, size_t *sizeWritten)
{
    if (layout == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    const auto &l = *lt_layout(layout);
    switch (attr) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return lt_get(l.type, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return lt_get(l.order, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return lt_get(l.rows, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return lt_get(l.cols, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_LD: return lt_get(l.ld, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return lt_get(l.batch, buf, sizeInBytes, sizeWritten);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return lt_get(l.stride, buf, sizeInBytes, sizeWritten);
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

cublasStatus_t cublasLtMatmulPreferenceInit(cublasLtMatmulPreference_t pref)
{
    if (pref == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    new (pref->data) ocu_cublaslt_matmul_preference();
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref)
{
    if (pref == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    auto *o = new (std::nothrow) cublasLtMatmulPreferenceOpaque_t();
    if (o == nullptr) return CUBLAS_STATUS_ALLOC_FAILED;
    cublasLtMatmulPreferenceInit(o);
    *pref = o;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref)
{
    delete pref;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t pref,
                                                    cublasLtMatmulPreferenceAttributes_t attr, const void *buf,
                                                    size_t sizeInBytes)
{
    if (pref == nullptr || buf == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    switch (attr) {
    case CUBLASLT_MATMUL_PREF_SEARCH_MODE: return lt_put(lt_pref(pref)->mode, buf, sizeInBytes);
    case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: return lt_put(lt_pref(pref)->max_ws, buf, sizeInBytes);
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
}

/* One algorithm, no workspace: the GEMM kernels choose their tiles at run time. */
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t handle, cublasLtMatmulDesc_t operationDesc,
                                              cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                                              cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                                              cublasLtMatmulPreference_t preference, int requestedAlgoCount,
                                              cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
                                              int *returnAlgoCount)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (operationDesc == nullptr || Adesc == nullptr || Bdesc == nullptr || Cdesc == nullptr || Ddesc == nullptr ||
        preference == nullptr || requestedAlgoCount < 1 || heuristicResultsArray == nullptr || returnAlgoCount == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    *returnAlgoCount = 0;
    if (lt_desc(operationDesc)->unsupported || !lt_epilogue_known(lt_desc(operationDesc)->epilogue))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    memset(&heuristicResultsArray[0], 0, sizeof(heuristicResultsArray[0]));
    heuristicResultsArray[0].algo.data[0] = 1;
    heuristicResultsArray[0].workspaceSize = 0;
    heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
    heuristicResultsArray[0].wavesCount = 1.0f;
    *returnAlgoCount = 1;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t handle, cublasLtMatmulDesc_t computeDesc, const void *alpha,
                              const void *A, cublasLtMatrixLayout_t Adesc, const void *B,
                              cublasLtMatrixLayout_t Bdesc, const void *beta, const void *C,
                              cublasLtMatrixLayout_t Cdesc, void *D, cublasLtMatrixLayout_t Ddesc,
                              const cublasLtMatmulAlgo_t *algo, void *workspace, size_t workspaceSizeInBytes,
                              cudaStream_t stream)
{
    (void)algo;
    (void)workspace;
    (void)workspaceSizeInBytes;
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (computeDesc == nullptr || Adesc == nullptr || Bdesc == nullptr || Cdesc == nullptr || Ddesc == nullptr ||
        alpha == nullptr || beta == nullptr || D == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    const auto &op = *lt_desc(computeDesc);
    const auto &la = *lt_layout(Adesc), &lb = *lt_layout(Bdesc), &lc = *lt_layout(Cdesc), &lD = *lt_layout(Ddesc);
    if (op.unsupported || !lt_epilogue_known(op.epilogue) || op.transc != CUBLAS_OP_N) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (op.pointer_mode != CUBLASLT_POINTER_MODE_HOST && op.pointer_mode != CUBLASLT_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    const int order = lD.order;
    if ((order != CUBLASLT_ORDER_COL && order != CUBLASLT_ORDER_ROW) || la.order != order || lb.order != order ||
        lc.order != order)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (lc.type != lD.type || lc.rows != lD.rows || lc.cols != lD.cols) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool ta = op.transa != CUBLAS_OP_N, tb = op.transb != CUBLAS_OP_N;
    const uint64_t m = lD.rows, n = lD.cols;
    const uint64_t am = ta ? la.cols : la.rows, k = ta ? la.rows : la.cols;
    const uint64_t bk = tb ? lb.cols : lb.rows, bn = tb ? lb.rows : lb.cols;
    if (am != m || bk != k || bn != n) return CUBLAS_STATUS_INVALID_VALUE;
    if (m > 0x7fffffffu || n > 0x7fffffffu || k > 0x7fffffffu) return CUBLAS_STATUS_NOT_SUPPORTED;
    const int batch = lD.batch < 1 ? 1 : lD.batch;
    if (la.batch != lD.batch || lb.batch != lD.batch || lc.batch != lD.batch) return CUBLAS_STATUS_INVALID_VALUE;
    const bool has_bias = op.epilogue == CUBLASLT_EPILOGUE_BIAS || op.epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
                          op.epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
    if (has_bias && op.bias == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    const size_t es = lt_type_size(lD.type);
    if (es == 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    cublasHandle_t h = handle->blas;
    cublasStatus_t st = cublasSetStream(h, stream);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    /* the column-major problem: as given, or of the transposes */
    const bool row = order == CUBLASLT_ORDER_ROW;
    const int vm = (int)(row ? n : m), vn = (int)(row ? m : n); /* D's column-major view: vm x vn */
    if (C != D && C != nullptr) {
        for (int b = 0; b < batch; ++b) {
            cudaError_t e = cudaMemcpy2DAsync(static_cast<char *>(D) + (size_t)b * lD.stride * es, (size_t)lD.ld * es,
                                              static_cast<const char *>(C) + (size_t)b * lc.stride * es, (size_t)lc.ld * es,
                                              (size_t)vm * es, (size_t)vn, cudaMemcpyDeviceToDevice, stream);
            if (e != cudaSuccess) return from_cuda(e);
        }
    }
    cublasPointerMode_t saved;
    cublasGetPointerMode(h, &saved);
    cublasSetPointerMode(h, op.pointer_mode == CUBLASLT_POINTER_MODE_DEVICE ? CUBLAS_POINTER_MODE_DEVICE
                                                                              : CUBLAS_POINTER_MODE_HOST);
    if (!row) {
        st = cublasGemmStridedBatchedEx(h, (cublasOperation_t)op.transa, (cublasOperation_t)op.transb, (int)m, (int)n,
                                        (int)k, alpha, A, (cudaDataType_t)la.type, (int)la.ld, la.stride, B,
                                        (cudaDataType_t)lb.type, (int)lb.ld, lb.stride, beta, D,
                                        (cudaDataType_t)lD.type, (int)lD.ld, lD.stride, batch,
                                        (cublasComputeType_t)op.compute, CUBLAS_GEMM_DEFAULT);
    } else {
        st = cublasGemmStridedBatchedEx(h, (cublasOperation_t)op.transb, (cublasOperation_t)op.transa, (int)n, (int)m,
                                        (int)k, alpha, B, (cudaDataType_t)lb.type, (int)lb.ld, lb.stride, A,
                                        (cudaDataType_t)la.type, (int)la.ld, la.stride, beta, D,
                                        (cudaDataType_t)lD.type, (int)lD.ld, lD.stride, batch,
                                        (cublasComputeType_t)op.compute, CUBLAS_GEMM_DEFAULT);
    }
    cublasSetPointerMode(h, saved);
    if (st != CUBLAS_STATUS_SUCCESS || op.epilogue == CUBLASLT_EPILOGUE_DEFAULT) return st;
    const int relu = op.epilogue == CUBLASLT_EPILOGUE_RELU || op.epilogue == CUBLASLT_EPILOGUE_RELU_BIAS;
    const int gelu = op.epilogue == CUBLASLT_EPILOGUE_GELU || op.epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
    const void *bias = has_bias ? op.bias : nullptr;
    const int bt = op.bias_type < 0 ? lD.type : op.bias_type;
    const int on_rows = row ? 0 : 1; /* one bias value per row of D */
    const long long ld = lD.ld, stride = lD.stride, bstride = op.bias_stride;
    cudaError_t e;
    if (lD.type == CUDA_R_32F && bt == CUDA_R_32F)
        e = launch_lt_epilogue<float, float, float>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else if (lD.type == CUDA_R_64F && bt == CUDA_R_64F)
        e = launch_lt_epilogue<double, double, double>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else if (lD.type == CUDA_R_16F && bt == CUDA_R_16F)
        e = launch_lt_epilogue<f16, f16, float>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else if (lD.type == CUDA_R_16F && bt == CUDA_R_32F)
        e = launch_lt_epilogue<f16, float, float>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else if (lD.type == CUDA_R_16BF && bt == CUDA_R_16BF)
        e = launch_lt_epilogue<bf16, bf16, float>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else if (lD.type == CUDA_R_16BF && bt == CUDA_R_32F)
        e = launch_lt_epilogue<bf16, float, float>(stream, D, ld, stride, vm, vn, batch, bias, bstride, on_rows, relu, gelu);
    else
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return from_cuda(e);
}

} /* extern "C" */
/* ---- level 1 and 2 for the other real types --------------------------------
 * The same reference-BLAS rules as the single-precision functions above
 * (negative increments start at the far end; asum, nrm2, scal, iamax and
 * iamin do nothing / give 0 for incx <= 0; quick returns for n <= 0). */

namespace {

template <class T> CB_HD inline T absv(T v) { return v < T(0) ? -v : v; }
template <class T> CB_HD inline T big_value();
template <> CB_HD inline float big_value<float>() { return 3.402823466e38f; }
template <> CB_HD inline double big_value<double>() { return 1.7976931348623157e308; }

template <class T>
__global__ void copy_kernel_t(int n, const T *x, int incx, T *y, int incy)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[vec_index(i, n, incy)] = x[vec_index(i, n, incx)];
}

template <class T>
__global__ void swap_kernel_t(int n, T *x, int incx, T *y, int incy)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        T *a = x + vec_index(i, n, incx), *b = y + vec_index(i, n, incy);
        T t = *a;
        *a = *b;
        *b = t;
    }
}

template <class T>
__global__ void axpy_kernel_t(int n, T alpha, const T *alpha_dev, const T *x, int incx, T *y, int incy)
{
    const T a = alpha_dev ? *alpha_dev : alpha;
    if (a == T(0)) return;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        T *yi = y + vec_index(i, n, incy);
        *yi = a * x[vec_index(i, n, incx)] + *yi;
    }
}

template <class T>
__global__ void scal_kernel_t(int n, T alpha, const T *alpha_dev, T *x, int incx)
{
    const T a = alpha_dev ? *alpha_dev : alpha;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        x[i * incx] *= a;
}

/* dot (x of TX, sums in Acc, result of TR) and asum: one block, a tree in shared memory */
template <class TX, class TR, class Acc>
__global__ void dot_kernel_t(int n, const TX *x, int incx, const TX *y, int incy, TR *result)
{
    __shared__ Acc part[RED_THREADS];
    Acc s = Acc(0);
    for (long long i = threadIdx.x; i < n; i += RED_THREADS)
        s += ld<Acc>(x + vec_index(i, n, incx)) * ld<Acc>(y + vec_index(i, n, incy));
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) st(result, part[0]);
}

template <class T>
__global__ void asum_kernel_t(int n, const T *x, int incx, T *result)
{
    __shared__ T part[RED_THREADS];
    T s = T(0);
    for (long long i = threadIdx.x; i < n; i += RED_THREADS) s += absv(x[i * incx]);
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = part[0];
}

/* isamax / isamin as the reference loop gives them: x(1) is the first
   candidate and a later |x(i)| replaces it only when strictly larger
   (smaller), so the result is the first index of the extreme value, NaNs
   never replace a candidate, and a NaN in x(1) is never replaced (1). */
template <class T>
__global__ void iamax_kernel_t(int n, const T *x, int incx, int *result, int want_max)
{
    __shared__ T bv[RED_THREADS];
    __shared__ int bi[RED_THREADS];
    T best = T(0);
    int idx = -1; /* -1: no number seen by this thread */
    for (long long i = threadIdx.x; i < n; i += RED_THREADS) {
        const T a = absv(x[i * incx]);
        if (!(a == a)) continue;
        if (idx < 0 || (want_max ? a > best : a < best)) { best = a; idx = (int)i; }
    }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = idx;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) {
            const int o = threadIdx.x + w;
            const T v1 = bv[threadIdx.x], v2 = bv[o];
            const int i1 = bi[threadIdx.x], i2 = bi[o];
            const bool take = i2 >= 0 && (i1 < 0 || (want_max ? v2 > v1 : v2 < v1) || (v2 == v1 && i2 < i1));
            if (take) { bv[threadIdx.x] = v2; bi[threadIdx.x] = i2; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const T a0 = absv(x[0]);
        *result = (!(a0 == a0) || bi[0] < 0) ? 1 : bi[0] + 1;
    }
}
/* Euclidean norm without overflow or underflow (as nrm2_kernel above) */
template <class T>
__global__ void nrm2_kernel_t(int n, const T *x, int incx, T *result)
{
    __shared__ T sc[RED_THREADS], sq[RED_THREADS];
    __shared__ int special[RED_THREADS];
    T scale = T(0), ssq = T(1);
    int flags = 0;
    for (long long i = threadIdx.x; i < n; i += RED_THREADS) {
        const T a = absv(x[i * incx]);
        if (a != a) { flags |= 2; continue; }
        if (a > big_value<T>()) { flags |= 1; continue; }
        if (a == T(0)) continue;
        if (scale < a) { const T r = scale / a; ssq = T(1) + ssq * r * r; scale = a; }
        else { const T r = a / scale; ssq += r * r; }
    }
    sc[threadIdx.x] = scale;
    sq[threadIdx.x] = ssq;
    special[threadIdx.x] = flags;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) {
            const int o = threadIdx.x + w;
            T s1 = sc[threadIdx.x], q1 = sq[threadIdx.x], s2 = sc[o], q2 = sq[o];
            if (s2 > s1) { T t = s1; s1 = s2; s2 = t; t = q1; q1 = q2; q2 = t; }
            if (s2 > T(0)) { const T r = s2 / s1; q1 += q2 * r * r; }
            sc[threadIdx.x] = s1;
            sq[threadIdx.x] = q1;
            special[threadIdx.x] |= special[o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int f = special[0];
        T r;
        if (f & 2) r = (T)NAN;
        else if (f & 1) r = (T)INFINITY;
        else r = sc[0] == T(0) ? T(0) : sc[0] * sqrt(sq[0]);
        *result = r;
    }
}

template <class T>
__global__ void gemv_n_kernel_t(int m, int n, T alpha, const T *alpha_dev, const T *a, long long lda, const T *x, int incx,
                                T beta, const T *beta_dev, T *y, int incy)
{
    const T al = alpha_dev ? *alpha_dev : alpha;
    const T be = beta_dev ? *beta_dev : beta;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    T s = T(0);
    if (al != T(0))
        for (int j = 0; j < n; ++j) s += a[i + j * lda] * x[vec_index(j, n, incx)];
    T *yi = y + vec_index(i, m, incy);
    T r = al != T(0) ? al * s : T(0);
    if (be != T(0)) r += be * *yi;
    *yi = r;
}

template <class T>
__global__ void gemv_t_kernel_t(int m, int n, T alpha, const T *alpha_dev, const T *a, long long lda, const T *x, int incx,
                                T beta, const T *beta_dev, T *y, int incy)
{
    __shared__ T part[RED_THREADS];
    const T al = alpha_dev ? *alpha_dev : alpha;
    const T be = beta_dev ? *beta_dev : beta;
    const long long j = blockIdx.x;
    T s = T(0);
    if (al != T(0))
        for (int i = threadIdx.x; i < m; i += RED_THREADS) s += a[i + j * lda] * x[vec_index(i, m, incx)];
    part[threadIdx.x] = s;
    __syncthreads();
    for (int w = RED_THREADS / 2; w > 0; w /= 2) {
        if ((int)threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        T *yj = y + vec_index(j, n, incy);
        T r = al != T(0) ? al * part[0] : T(0);
        if (be != T(0)) r += be * *yj;
        *yj = r;
    }
}

template <class T>
cublasStatus_t finish_scalar_t(cublasHandle_t h, T *result, T *dev)
{
    if (device_mode(h)) return CUBLAS_STATUS_SUCCESS;
    cudaError_t e = cudaMemcpyAsync(result, dev, sizeof(T), cudaMemcpyDeviceToHost, h->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(h->stream);
    return from_cuda(e);
}

template <class T>
cublasStatus_t zero_scalar_t(cublasHandle_t h, T *result)
{
    if (!device_mode(h)) {
        *result = T(0);
        return CUBLAS_STATUS_SUCCESS;
    }
    return from_cuda(cudaMemsetAsync(result, 0, sizeof(T), h->stream));
}

template <class T>
cublasStatus_t copy_any(cublasHandle_t h, int n, const T *x, int incx, T *y, int incy)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (incy == 0 && n > 1) return CUBLAS_STATUS_NOT_SUPPORTED; /* every element writes y[0] */
    void *args[] = {&n, &x, &incx, &y, &incy};
    return from_cuda(cudaLaunchKernel(copy_kernel_t<T>, dim3(blocks_for(n)), dim3(256), args, 0, h->stream));
}

template <class T>
cublasStatus_t swap_any(cublasHandle_t h, int n, T *x, int incx, T *y, int incy)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if ((incx == 0 || incy == 0) && n > 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    void *args[] = {&n, &x, &incx, &y, &incy};
    return from_cuda(cudaLaunchKernel(swap_kernel_t<T>, dim3(blocks_for(n)), dim3(256), args, 0, h->stream));
}

template <class T>
cublasStatus_t asum_any(cublasHandle_t h, int n, const T *x, int incx, T *result)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return zero_scalar_t(h, result);
    T *dev = device_mode(h) ? result : reinterpret_cast<T *>(h->scratch);
    void *args[] = {&n, &x, &incx, &dev};
    cudaError_t e = cudaLaunchKernel(asum_kernel_t<T>, dim3(1), dim3(RED_THREADS), args, 0, h->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar_t(h, result, dev);
}

template <class T>
cublasStatus_t iamax_any(cublasHandle_t h, int n, const T *x, int incx, int *result, int want_max)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return zero_scalar_t(h, result);
    int *dev = device_mode(h) ? result : reinterpret_cast<int *>(h->scratch);
    void *args[] = {&n, &x, &incx, &dev, &want_max};
    cudaError_t e = cudaLaunchKernel(iamax_kernel_t<T>, dim3(1), dim3(RED_THREADS), args, 0, h->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar_t(h, result, dev);
}

template <class TX, class TR, class Acc>
cublasStatus_t dot_launch(cublasHandle_t h, int n, const void *x, int incx, const void *y, int incy, void *result)
{
    TR *dev = device_mode(h) ? static_cast<TR *>(result) : reinterpret_cast<TR *>(h->scratch);
    const TX *xp = static_cast<const TX *>(x), *yp = static_cast<const TX *>(y);
    void *args[] = {&n, &xp, &incx, &yp, &incy, &dev};
    cudaError_t e = cudaLaunchKernel(dot_kernel_t<TX, TR, Acc>, dim3(1), dim3(RED_THREADS), args, 0, h->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar_t(h, static_cast<TR *>(result), dev);
}

template <class T>
cublasStatus_t gemv_any(cublasHandle_t h, cublasOperation_t trans, int m, int n, const T *alpha, const T *A, int lda,
                        const T *x, int incx, const T *beta, T *y, int incy)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid_op(trans) || m < 0 || n < 0 || lda < (m > 1 ? m : 1) || incx == 0 || incy == 0 || alpha == nullptr ||
        beta == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    T al = T(0), be = T(0);
    const T *al_dev = nullptr, *be_dev = nullptr;
    if (device_mode(h)) {
        al_dev = alpha;
        be_dev = beta;
    } else {
        al = *alpha;
        be = *beta;
        if (al == T(0) && be == T(1)) return CUBLAS_STATUS_SUCCESS;
    }
    long long ldl = lda;
    void *args[] = {&m, &n, &al, &al_dev, &A, &ldl, &x, &incx, &be, &be_dev, &y, &incy};
    cudaError_t e;
    if (trans == CUBLAS_OP_N)
        e = cudaLaunchKernel(gemv_n_kernel_t<T>, dim3((unsigned)((m + 255) / 256)), dim3(256), args, 0, h->stream);
    else
        e = cudaLaunchKernel(gemv_t_kernel_t<T>, dim3((unsigned)n), dim3(RED_THREADS), args, 0, h->stream);
    return from_cuda(e);
}

} // namespace

extern "C" {

cublasStatus_t cublasDaxpy_v2(cublasHandle_t handle, int n, const double *alpha, const double *x, int incx, double *y,
                              int incy)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (alpha == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (incy == 0 && n > 1) return CUBLAS_STATUS_NOT_SUPPORTED;
    double a = 0.0;
    const double *a_dev = nullptr;
    if (device_mode(handle)) a_dev = alpha;
    else if ((a = *alpha) == 0.0) return CUBLAS_STATUS_SUCCESS;
    void *args[] = {&n, &a, &a_dev, &x, &incx, &y, &incy};
    return from_cuda(cudaLaunchKernel(axpy_kernel_t<double>, dim3(blocks_for(n)), dim3(256), args, 0, handle->stream));
}

cublasStatus_t cublasDscal_v2(cublasHandle_t handle, int n, const double *alpha, double *x, int incx)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (alpha == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    double a = 0.0;
    const double *a_dev = nullptr;
    if (device_mode(handle)) a_dev = alpha;
    else a = *alpha;
    void *args[] = {&n, &a, &a_dev, &x, &incx};
    return from_cuda(cudaLaunchKernel(scal_kernel_t<double>, dim3(blocks_for(n)), dim3(256), args, 0, handle->stream));
}

cublasStatus_t cublasDdot_v2(cublasHandle_t handle, int n, const double *x, int incx, const double *y, int incy,
                             double *result)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0) return zero_scalar_t(handle, result);
    return dot_launch<double, double, double>(handle, n, x, incx, y, incy, result);
}

cublasStatus_t cublasDnrm2_v2(cublasHandle_t handle, int n, const double *x, int incx, double *result)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (n <= 0 || incx <= 0) return zero_scalar_t(handle, result);
    double *dev = device_mode(handle) ? result : reinterpret_cast<double *>(handle->scratch);
    void *args[] = {&n, &x, &incx, &dev};
    cudaError_t e = cudaLaunchKernel(nrm2_kernel_t<double>, dim3(1), dim3(RED_THREADS), args, 0, handle->stream);
    if (e != cudaSuccess) return from_cuda(e);
    return finish_scalar_t(handle, result, dev);
}

cublasStatus_t cublasScopy_v2(cublasHandle_t h, int n, const float *x, int incx, float *y, int incy) { return copy_any(h, n, x, incx, y, incy); }
cublasStatus_t cublasDcopy_v2(cublasHandle_t h, int n, const double *x, int incx, double *y, int incy) { return copy_any(h, n, x, incx, y, incy); }
cublasStatus_t cublasSswap_v2(cublasHandle_t h, int n, float *x, int incx, float *y, int incy) { return swap_any(h, n, x, incx, y, incy); }
cublasStatus_t cublasDswap_v2(cublasHandle_t h, int n, double *x, int incx, double *y, int incy) { return swap_any(h, n, x, incx, y, incy); }
cublasStatus_t cublasSasum_v2(cublasHandle_t h, int n, const float *x, int incx, float *r) { return asum_any(h, n, x, incx, r); }
cublasStatus_t cublasDasum_v2(cublasHandle_t h, int n, const double *x, int incx, double *r) { return asum_any(h, n, x, incx, r); }
cublasStatus_t cublasIsamax_v2(cublasHandle_t h, int n, const float *x, int incx, int *r) { return iamax_any(h, n, x, incx, r, 1); }
cublasStatus_t cublasIdamax_v2(cublasHandle_t h, int n, const double *x, int incx, int *r) { return iamax_any(h, n, x, incx, r, 1); }
cublasStatus_t cublasIsamin_v2(cublasHandle_t h, int n, const float *x, int incx, int *r) { return iamax_any(h, n, x, incx, r, 0); }
cublasStatus_t cublasIdamin_v2(cublasHandle_t h, int n, const double *x, int incx, int *r) { return iamax_any(h, n, x, incx, r, 0); }

cublasStatus_t cublasDgemv_v2(cublasHandle_t handle, cublasOperation_t trans, int m, int n, const double *alpha,
                              const double *A, int lda, const double *x, int incx, const double *beta, double *y,
                              int incy)
{
    return gemv_any(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

cublasStatus_t cublasDotEx(cublasHandle_t handle, int n, const void *x, cudaDataType xType, int incx, const void *y,
                           cudaDataType yType, int incy, void *result, cudaDataType resultType,
                           cudaDataType executionType)
{
    if (handle == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (result == nullptr) return CUBLAS_STATUS_INVALID_VALUE;
    if (xType != yType) return CUBLAS_STATUS_NOT_SUPPORTED;
    const bool f32 = executionType == CUDA_R_32F, f64 = executionType == CUDA_R_64F;
    if (n <= 0) {
        switch (resultType) {
        case CUDA_R_32F: return zero_scalar_t(handle, static_cast<float *>(result));
        case CUDA_R_64F: return zero_scalar_t(handle, static_cast<double *>(result));
        case CUDA_R_16F: case CUDA_R_16BF: return zero_scalar_t(handle, static_cast<uint16_t *>(result));
        default: return CUBLAS_STATUS_NOT_SUPPORTED;
        }
    }
    if (xType == CUDA_R_32F && resultType == CUDA_R_32F && f32) return dot_launch<float, float, float>(handle, n, x, incx, y, incy, result);
    if (xType == CUDA_R_64F && resultType == CUDA_R_64F && f64) return dot_launch<double, double, double>(handle, n, x, incx, y, incy, result);
    if (xType == CUDA_R_16F && resultType == CUDA_R_16F && f32) return dot_launch<f16, f16, float>(handle, n, x, incx, y, incy, result);
    if (xType == CUDA_R_16F && resultType == CUDA_R_32F && f32) return dot_launch<f16, float, float>(handle, n, x, incx, y, incy, result);
    if (xType == CUDA_R_16BF && resultType == CUDA_R_16BF && f32) return dot_launch<bf16, bf16, float>(handle, n, x, incx, y, incy, result);
    if (xType == CUDA_R_16BF && resultType == CUDA_R_32F && f32) return dot_launch<bf16, float, float>(handle, n, x, incx, y, incy, result);
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

/* real types only: the conjugate changes nothing */
cublasStatus_t cublasDotcEx(cublasHandle_t handle, int n, const void *x, cudaDataType xType, int incx, const void *y,
                            cudaDataType yType, int incy, void *result, cudaDataType resultType,
                            cudaDataType executionType)
{
    return cublasDotEx(handle, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
}

} /* extern "C" */

extern "C" cublasStatus_t ocublasGemmGroupedIQ2S(cublasHandle_t h, int E, int R, int N, int K, const void *A, int lda,
                                                 const void *W, long long w_expert_stride, const int *idx, float *C,
                                                 int c_rows, int ldc)
{
    return grouped_qk(h, OCU_DT_IQ2_S, E, R, N, K, A, lda, W, w_expert_stride, idx, C, c_rows, ldc);
}

extern "C" cublasStatus_t ocublasGemmGroupedIQ3S(cublasHandle_t h, int E, int R, int N, int K, const void *A, int lda,
                                                 const void *W, long long w_expert_stride, const int *idx, float *C,
                                                 int c_rows, int ldc)
{
    return grouped_qk(h, OCU_DT_IQ3_S, E, R, N, K, A, lda, W, w_expert_stride, idx, C, c_rows, ldc);
}

/* ---- OpenGPU extension: dense GEMM with GGML quantised weights (q8_0, q4_0, q4_1, q5_0, q5_1, Q4_K, Q5_K, Q6_K, IQ4_XS,
   IQ4_NL) ---- */
extern "C" cublasStatus_t ocublasGemmQuant(cublasHandle_t h, ocublasQuantType type, int M, int N, int K, const void *A, int lda,
                                           const void *W, long long ldw, float *C, int ldc)
{
    ocu_dtype wdt;
    switch (type) {
    case OCUBLAS_QUANT_Q8_0: wdt = OCU_DT_Q8_B32; break;
    case OCUBLAS_QUANT_Q4_K: wdt = OCU_DT_Q4_K; break;
    case OCUBLAS_QUANT_Q5_K: wdt = OCU_DT_Q5_K; break;
    case OCUBLAS_QUANT_Q6_K: wdt = OCU_DT_Q6_K; break;
    case OCUBLAS_QUANT_IQ4_XS: wdt = OCU_DT_IQ4_XS; break;
    case OCUBLAS_QUANT_IQ4_NL: wdt = OCU_DT_IQ4_NL; break;
    case OCUBLAS_QUANT_Q4_0: wdt = OCU_DT_Q4_B32; break;
    case OCUBLAS_QUANT_Q4_1: wdt = OCU_DT_Q4_1; break;
    case OCUBLAS_QUANT_Q5_0: wdt = OCU_DT_Q5_0; break;
    case OCUBLAS_QUANT_Q5_1: wdt = OCU_DT_Q5_1; break;
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    const int bv = (int)ocu_dtype_block(wdt);
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (M <= 0 || N <= 0 || K <= 0 || lda < K || ldc < N || A == nullptr || W == nullptr || C == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (K % bv != 0) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (ldw < K / bv) return CUBLAS_STATUS_INVALID_VALUE;
    const ocu_backend *b = ocu_rt_backend();
    const ocu_op_table *t = b != nullptr ? ocu_ops_of(b) : nullptr;
    ocu_device *dev = ocu_rt_device();
    if (t == nullptr || dev == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    ocu_op_desc d;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.op = OCU_OP_QMATMUL;
    d.num_tensors = 3;
    d.p.gemm.alpha = 1.0f;
    ocu_tensor_desc &a = d.tensors[0], &w = d.tensors[1], &c = d.tensors[2];
    a.dtype = OCU_DT_F16; a.rank = 2; a.shape[0] = M; a.shape[1] = K; a.stride[0] = lda; a.stride[1] = 1;
    w.dtype = wdt; w.rank = 2; w.shape[0] = N; w.shape[1] = K; w.stride[0] = ldw; w.stride[1] = 1;
    c.dtype = OCU_DT_F32; c.rank = 2; c.shape[0] = M; c.shape[1] = N; c.stride[0] = ldc; c.stride[1] = 1;
    std::lock_guard<std::mutex> guard(h->plans_lock);
    op_submission s;
    s.t = t;
    s.n = 3;
    s.plan = op_plan_for(h, t, dev, d);
    if (s.plan == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    s.ts[0].data = const_cast<void *>(A); s.ts[0].desc = a;
    s.ts[1].data = const_cast<void *>(W); s.ts[1].desc = w;
    s.ts[2].data = C;                     s.ts[2].desc = c;
    ocu_status st = OCU_ERR_NOT_SUPPORTED;
    cudaError_t e = ocu_rt_submit(h->stream, op_execute, &s, &st);
    if (e != cudaSuccess) return from_cuda(e);
    return st == OCU_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}

extern "C" cublasStatus_t ocublasGemmQ8(cublasHandle_t h, int M, int N, int K, const void *A, int lda, const void *W,
                                        long long ldw, float *C, int ldc)
{
    return ocublasGemmQuant(h, OCUBLAS_QUANT_Q8_0, M, N, K, A, lda, W, ldw, C, ldc);
}

/* ---- OpenGPU extension: attention forward (FlashAttention) with f16 Q, K, V ---- */
extern "C" cublasStatus_t ocublasAttentionF16(cublasHandle_t h, int H, int Hkv, int nq, int nkv, int D,
                                              const void *Q, long long q_head_stride, long long q_row_stride,
                                              const void *K, long long k_head_stride, long long k_row_stride,
                                              const void *V, long long v_head_stride, long long v_row_stride,
                                              const void *mask, long long mask_row_stride, float scale, float *O,
                                              long long o_row_stride, long long o_head_stride)
{
    if (h == nullptr) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (H <= 0 || Hkv <= 0 || nq <= 0 || nkv <= 0 || D <= 0 || H % Hkv != 0 || Q == nullptr || K == nullptr ||
        V == nullptr || O == nullptr)
        return CUBLAS_STATUS_INVALID_VALUE;
    const ocu_backend *b = ocu_rt_backend();
    const ocu_op_table *t = b != nullptr ? ocu_ops_of(b) : nullptr;
    ocu_device *dev = ocu_rt_device();
    if (t == nullptr || dev == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    ocu_op_desc d;
    memset(&d, 0, sizeof d);
    d.struct_size = sizeof d;
    d.op = OCU_OP_ATTENTION;
    d.num_tensors = mask != nullptr ? 5 : 4;
    d.p.attention.scale = scale;
    ocu_tensor_desc &q = d.tensors[0], &k = d.tensors[1], &v = d.tensors[2], &o = d.tensors[d.num_tensors - 1];
    q.dtype = OCU_DT_F16; q.rank = 3; q.shape[0] = H; q.shape[1] = nq; q.shape[2] = D;
    q.stride[0] = q_head_stride; q.stride[1] = q_row_stride; q.stride[2] = 1;
    k.dtype = OCU_DT_F16; k.rank = 3; k.shape[0] = Hkv; k.shape[1] = nkv; k.shape[2] = D;
    k.stride[0] = k_head_stride; k.stride[1] = k_row_stride; k.stride[2] = 1;
    v = k; v.stride[0] = v_head_stride; v.stride[1] = v_row_stride;
    if (mask != nullptr) {
        ocu_tensor_desc &m = d.tensors[3];
        m.dtype = OCU_DT_F16; m.rank = 2; m.shape[0] = nq; m.shape[1] = nkv; m.stride[0] = mask_row_stride; m.stride[1] = 1;
    }
    o.dtype = OCU_DT_F32; o.rank = 3; o.shape[0] = nq; o.shape[1] = H; o.shape[2] = D;
    o.stride[0] = o_row_stride; o.stride[1] = o_head_stride; o.stride[2] = 1;
    std::lock_guard<std::mutex> guard(h->plans_lock);
    op_submission s;
    s.t = t;
    s.n = d.num_tensors;
    s.plan = op_plan_for(h, t, dev, d);
    if (s.plan == nullptr) return CUBLAS_STATUS_NOT_SUPPORTED;
    s.ts[0].data = const_cast<void *>(Q); s.ts[0].desc = q;
    s.ts[1].data = const_cast<void *>(K); s.ts[1].desc = k;
    s.ts[2].data = const_cast<void *>(V); s.ts[2].desc = v;
    if (mask != nullptr) { s.ts[3].data = const_cast<void *>(mask); s.ts[3].desc = d.tensors[3]; }
    s.ts[s.n - 1].data = O; s.ts[s.n - 1].desc = o;
    ocu_status st = OCU_ERR_NOT_SUPPORTED;
    cudaError_t e = ocu_rt_submit(h->stream, op_execute, &s, &st);
    if (e != cudaSuccess) return from_cuda(e);
    return st == OCU_OK ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}