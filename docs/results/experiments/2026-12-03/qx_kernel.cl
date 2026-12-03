/ Dense C[M, N] (f32) = A[M, K] (f16) * dequant(W)[N, K]^T, W rows of GGML quantised blocks, QT selecting the format:
// 8 q8_0 (34 B / 32), 4 Q4_K (144 B / 256), 5 Q5_K (176 B / 256), 6 Q6_K (210 B / 256), 44 IQ4_XS (136 B / 256),
// 40 IQ4_NL (18 B / 32), 30 q4_0 (18 B / 32), 31 q4_1 (20 B), 50 q5_0 (22 B), 51 q5_1 (24 B). Swapped like ocu_hgemm4s (the weights are DPAS's A operand): a work-group is 64 weight rows
// x 512 rows of A. Per k-stage of 64 the work-group dequantises its 64 x 64 weights once into local memory (double
// buffered): work-item tid takes 16 consecutive k (group tid / 64) of weight row tid % 64. Each of the 16 sub-groups
// multiplies them with 32 rows of A read by 2D transposed block reads. Split-K: group z covers k in [z kc, (z+1) kc)
// and writes its partial sums to C + z M ldc (the host reduces).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#define SGM 16
#define NT (16 * SGM)
#define BK 64
#if QT == 8
#define BS 34
#define BV 32
#elif QT == 40 || QT == 30
#define BS 18
#define BV 32
#elif QT == 31
#define BS 20
#define BV 32
#elif QT == 50
#define BS 22
#define BV 32
#elif QT == 51
#define BS 24
#define BV 32
#elif QT == 4
#define BS 144
#define BV 256
#elif QT == 5
#define BS 176
#define BV 256
#elif QT == 6
#define BS 210
#define BV 256
#else
#define BS 136
#define BV 256
#endif
#if QT == 40 || QT == 44
constant char kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#endif
// 16 bytes from a 2-byte aligned address
inline uchar16 ld16(global const uchar *p) { return as_uchar16(vload8(0, (global const ushort *)p)); }
// the 16 values k .. k+15 of the block row at blk (k: offset within the block, a multiple of 16)
inline half16 deq16(global const uchar *blk, int k)
{
    const float d = vload_half(0, (global const half *)blk);
#if QT == 8
    return convert_half16(convert_float16(as_char16(ld16(blk + 2 + k))) * d);
#elif QT == 40
    const uchar8 b0 = as_uchar8(vload4(0, (global const ushort *)(blk + 2)));
    const uchar8 b1 = as_uchar8(vload4(1, (global const ushort *)(blk + 2)));
    const uchar16 qs = (uchar16)(b0, b1);
    const uchar16 nib = k ? qs >> (uchar)4 : qs & (uchar)15;
    float16 v;
    for (int i = 0; i < 16; ++i) v[i] = kv4[nib[i]];
    return convert_half16(v * d);
#elif QT == 30 || QT == 31 || QT == 50 || QT == 51
    // GGML q4_0 / q4_1 / q5_0 / q5_1: values 0..15 the low nibbles of qs, 16..31 the high ones; q5: bit k + i of qh is the
    // fifth bit of value k + i
#if QT == 30
    const uchar16 qs = ld16(blk + 2);
#elif QT == 31
    const uchar16 qs = ld16(blk + 4);
#elif QT == 50
    const uchar16 qs = ld16(blk + 6);
    const uint qh = (uint)((global const ushort *)(blk + 2))[0] | ((uint)((global const ushort *)(blk + 2))[1] << 16);
#else
    const uchar16 qs = ld16(blk + 8);
    const uint qh = (uint)((global const ushort *)(blk + 4))[0] | ((uint)((global const ushort *)(blk + 4))[1] << 16);
#endif
    uchar16 q = k ? qs >> (uchar)4 : qs & (uchar)15;
#if QT >= 50
    const uint hb = qh >> k;
    for (int i = 0; i < 16; ++i) q[i] |= (uchar)(((hb >> i) & 1u) << 4);
#endif
    const float16 v = convert_float16(q);
#if QT == 30
    return convert_half16((v - 8.0f) * d);
#elif QT == 50
    return convert_half16((v - 16.0f) * d);
#else
    return convert_half16(v * d + vload_half(1, (global const half *)blk));
#endif
#elif QT == 4 || QT == 5
    const int j = k >> 5, l0 = k & 16;
    global const uchar *sc = blk + 4;
    int s, m;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
    else { s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    const float dmin = vload_half(1, (global const half *)blk);
#if QT == 4
    const uchar16 qs = vload16(0, blk + 16 + 32 * (j >> 1) + l0);
#else
    const uchar16 qs = vload16(0, blk + 48 + 32 * (j >> 1) + l0);
    const uchar16 qh = vload16(0, blk + 16 + l0);
#endif
    uchar16 q = (j & 1) ? qs >> (uchar)4 : qs & (uchar)15;
#if QT == 5
    q |= ((qh >> (uchar)j) & (uchar)1) << (uchar)4;
#endif
    return convert_half16(convert_float16(q) * (d * (float)s) - dmin * (float)m);
#elif QT == 6
    const int hf = k >> 7, qu = (k >> 5) & 3, l0 = k & 16;
    const uchar16 ql = ld16(blk + 64 * hf + 32 * (qu & 1) + l0);
    const uchar16 qh = ld16(blk + 128 + 32 * hf + l0);
    const char sc = ((global const char *)blk)[192 + 8 * hf + (l0 >> 4) + 2 * qu];
    const float dd = vload_half(0, (global const half *)(blk + 208));
    const uchar16 lo = (qu >> 1) ? ql >> (uchar)4 : ql & (uchar)15;
    const uchar16 q = lo | (((qh >> (uchar)(2 * qu)) & (uchar)3) << (uchar)4);
    return convert_half16((convert_float16(q) - 32.0f) * (dd * (float)sc));
#else /* IQ4_XS */
    const int ib = k >> 5;
    const uint sh = *(global const ushort *)(blk + 2);
    const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
    const uchar16 qs = vload16(0, blk + 8 + 16 * ib);
    const uchar16 nib = (k & 16) ? qs >> (uchar)4 : qs & (uchar)15;
    float16 v;
    for (int i = 0; i < 16; ++i) v[i] = kv4[nib[i]];
    return convert_half16(v * (d * (float)(ls - 32)));
#endif
}
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(NT, 1, 1)))
kernel void ocu_qx_gemm(int M, int N, int K, global const ushort *A, int lda, global const uchar *W, long ldw,
                        global float *C, int ldc, int kc)
{
    local ushort Ws[2][BK / 16][64][16];
    const int tid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 32 * SGM + sg * 32;
    const int wA = K * 2, pA = lda * 2;
    const int z = get_group_id(2), kbeg = z * kc, kend = min(K, kbeg + kc);
    C += (long)z * M * ldc;
    float8 acc[8][2];
    for (int i = 0; i < 8; ++i) { acc[i][0] = (float8)0.0f; acc[i][1] = (float8)0.0f; }
    const int row = tid & 63, kq = tid >> 6;
    global const uchar *Wr = W + (long)min(n0 + row, N - 1) * ldw;
    half16 h;
#define LOADW(k0) { const int kk = (k0) + 16 * kq; h = deq16(Wr + (kk / BV) * BS, kk % BV); }
#define STOREW(buf) { vstore8(as_ushort8(h.lo), 0, &Ws[buf][kq][row][0]); vstore8(as_ushort8(h.hi), 0, &Ws[buf][kq][row][8]); }
    LOADW(kbeg)
    STOREW(0)
    barrier(CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        const bool more = k0 + BK < kend;
        if (more) LOADW(k0 + BK)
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
        if (more) STOREW(cur ^ 1)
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
