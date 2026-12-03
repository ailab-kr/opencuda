// Dense C[M, N] (f32) = A[M, K] (f16) * dequant(W)[N, K]^T, W GGML q8_0 rows (34-byte blocks: half d, 32 x int8).
// Swapped form (weights are DPAS's A operand): a work-group = 64 weight rows x (32 * SGM) rows of A.
// Per k-stage of 64 the work-group dequantises its 64 x 64 weights once into local memory (f16, DPAS A layout);
// each sub-group then multiplies them with its 32 rows of A (2D transposed block reads, as ocu_hgemm4s).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#ifndef SGM
#define SGM 16
#endif
#define NT (16 * SGM)
#define BK 64
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(NT, 1, 1)))
kernel void q8gemm(int M, int N, int K, global const ushort *A, int lda, global const uchar *W, long ldw,
                   global float *C, int ldc)
{
    local ushort Ws[2][BK / 16][64][16];   // double buffer
    const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 32 * SGM + sg * 32;
    const int wA = K * 2, pA = lda * 2;
    float8 acc[8][2];
    for (int i = 0; i < 8; ++i) { acc[i][0] = (float8)0.0f; acc[i][1] = (float8)0.0f; }
    const int LPW = 256 / NT;
    ushort8 q[LPW];
    half dd[LPW];
#if MAP
#define ROWKQ(id) const int row = (id) & 63, kq = (id) >> 6;
#else
#define ROWKQ(id) const int row = (id) >> 2, kq = (id) & 3;
#endif
#define LOADW(k0)                                                                          \
    for (int u = 0; u < LPW; ++u) {                                                         \
        ROWKQ(tid + u * NT)                                                                 \
        const int kk = (k0) + 16 * kq;                                                      \
        global const uchar *blk = W + (long)min(n0 + row, N - 1) * ldw + (kk >> 5) * 34;    \
        dd[u] = vload_half(0, (global const half *)blk);                                    \
        q[u] = vload8(0, (global const ushort *)(blk + 2 + (kk & 16)));                     \
    }
#define STOREW(buf)                                                                         \
    for (int u = 0; u < LPW; ++u) {                                                         \
        ROWKQ(tid + u * NT)                                                                 \
        const half16 h = convert_half16(as_char16(q[u])) * dd[u];                           \
        vstore8(as_ushort8(h.lo), 0, &Ws[buf][kq][row][0]);                                 \
        vstore8(as_ushort8(h.hi), 0, &Ws[buf][kq][row][8]);                                 \
    }
    LOADW(0)
    STOREW(0)
    barrier(CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) { LOADW(k0 + BK) }
        for (int kb = 0; kb < BK / 16; ++kb) {
            uint16 t;
            intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)A, wA, M, pA, (int2)((k0 + 16 * kb) / 2, m0), (private uint *)&t);
            const int8 b0 = as_int8(t.even), b1 = as_int8(t.odd);
            for (int i = 0; i < 8; ++i) {
                const short8 a = as_short8(intel_sub_group_block_read_us8(&Ws[cur][kb][8 * i][0]));
                acc[i][0] = intel_sub_group_f16_f16_matrix_mad_k16(a, b0, acc[i][0]);
                acc[i][1] = intel_sub_group_f16_f16_matrix_mad_k16(a, b1, acc[i][1]);
            }
        }
        if (more) { STOREW(cur ^ 1) }
        barrier(CLK_LOCAL_MEM_FENCE);
        cur ^= 1;
    }
    for (int j = 0; j < 2; ++j) {
        const int gm = m0 + 16 * j + lane;
        if (gm >= M) continue;
        for (int i = 0; i < 8; ++i) {
            const int n = n0 + 8 * i;
            if (n + 8 <= N && ((ldc | n) & 3) == 0) { vstore8(acc[i][j], 0, C + (long)gm * ldc + n); continue; }
            const float v8[8] = {acc[i][j].s0, acc[i][j].s1, acc[i][j].s2, acc[i][j].s3, acc[i][j].s4, acc[i][j].s5, acc[i][j].s6, acc[i][j].s7};
            for (int r = 0; r < 8 && n + r < N; ++r) C[(long)gm * ldc + n + r] = v8[r];
        }
    }
}

// baseline: llama.cpp's path = dequantise to f16, then an f16 GEMM (here only the dequantisation, the GEMM is timed by the trace)
kernel void q8deq(global const uchar *W, long ldw, int K, global half *O)
{
    const int n = get_global_id(1), k = get_global_id(0) * 2;
    if (k >= K) return;
    global const uchar *blk = W + (long)n * ldw + (k >> 5) * 34;
    const half d = vload_half(0, (global const half *)blk);
    const char2 c = as_char2(*(global const ushort *)(blk + 2 + (k & 31)));
    vstore_half2(convert_float2(c) * (float)d, 0, (global half *)(O + (long)n * K + k));
}
