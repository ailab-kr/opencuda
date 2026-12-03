#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
// v3: each sub-group NB column blocks of 16 (lane's columns n + 16 c), one activation read per k-step for all of them.
inline void scale_min_k4(int j, global const uchar *q, uchar *d, uchar *m)
{
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}
inline half2 nib2(uint x) { return as_half2((x & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h); }
// 16 k of one column as 8 VNNI words: qw = the 4 words of the bytes, hi = which nibble, scale and min
inline int8 dq16(const uint *qw, int hi, half2 scv, half2 mnv)
{
    uint t[8];
    for (int i = 0; i < 4; ++i) {
        const uint w = qw[i] >> (4 * hi);
        t[2 * i] = as_uint(fma(nib2((w & 0xFu) | ((w & 0xF00u) << 8)), scv, -mnv));
        t[2 * i + 1] = as_uint(fma(nib2(((w >> 16) & 0xFu) | ((w >> 8) & 0xF0000u)), scv, -mnv));
    }
    return as_int8((uint8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]));
}
#ifndef SGN
#define SGN 4
#endif
#ifndef NB
#define NB 2
#endif
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGN, 1, 1)))
kernel void q4k_moe(int N, int K, global const half *A, global const uchar *W, long w_expert_bytes,
                    global const int *bounds, global const int *dst_row, global float *C, int ldc, int R)
{
    const int e = get_group_id(1), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int n0 = (get_group_id(0) * SGN + sg) * 16 * NB + lane;      // column of block c: n0 + 16 c
    const int r0 = bounds[e], r1 = bounds[e + 1];
    if (r0 >= r1) return;
    const int nb = K / 256;
    global const uchar *Wc[NB];
    for (int c = 0; c < NB; ++c) Wc[c] = W + (long)e * w_expert_bytes + (long)min(n0 + 16 * c, N - 1) * nb * 144;
    for (int m0 = r0; m0 < r1; m0 += 32) {
        const int tiles = min(4, (r1 - m0 + 7) / 8);
        float8 acc[NB][4];
        for (int c = 0; c < NB; ++c) for (int t = 0; t < 4; ++t) acc[c][t] = 0;
        for (int b = 0; b < nb; ++b) {
            half2 sc[NB][8], mn[NB][8];
            uint q[NB][32];
            for (int c = 0; c < NB; ++c) {
                global const uchar *blk = Wc[c] + b * 144;
                const float d = vload_half(0, (global const half *)blk), dmin = vload_half(1, (global const half *)blk);
                for (int j = 0; j < 8; ++j) {
                    uchar s_, m_; scale_min_k4(j, blk + 4, &s_, &m_);
                    sc[c][j] = (half2)(half)(d * s_); mn[c][j] = (half2)(half)(dmin * m_);
                }
                for (int i = 0; i < 8; ++i) {
                    const uint4 v = vload4(i, (global const uint *)(blk + 16));
                    q[c][4 * i] = v.x; q[c][4 * i + 1] = v.y; q[c][4 * i + 2] = v.z; q[c][4 * i + 3] = v.w;
                }
            }
            for (int j = 0; j < 4; ++j) {
                for (int s = 0; s < 4; ++s) {
                    const int hi = s >> 1, part = s & 1;
                    const int k0 = b * 256 + 64 * j + 32 * hi + 16 * part;
                    ushort8 a[4];
                    intel_sub_group_2d_block_read_16b_32r16x1c((global void *)A, K * 2, R, K * 2, (int2)(k0, m0), (private ushort *)a);
                    for (int c = 0; c < NB; ++c) {
                        const int8 bv = dq16(&q[c][8 * j + 4 * part], hi, sc[c][2 * j + hi], mn[c][2 * j + hi]);
                        acc[c][0] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[0]), bv, acc[c][0]);
                        if (tiles > 1) acc[c][1] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[1]), bv, acc[c][1]);
                        if (tiles > 2) acc[c][2] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[2]), bv, acc[c][2]);
                        if (tiles > 3) acc[c][3] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a[3]), bv, acc[c][3]);
                    }
                }
            }
        }
        for (int c = 0; c < NB; ++c) {
            const int n = n0 + 16 * c;
            for (int t = 0; t < tiles; ++t) {
                const float v[8] = {acc[c][t].s0, acc[c][t].s1, acc[c][t].s2, acc[c][t].s3, acc[c][t].s4, acc[c][t].s5, acc[c][t].s6, acc[c][t].s7};
                for (int r = 0; r < 8; ++r) {
                    const int row = m0 + 8 * t + r;
                    if (row < r1 && n < N) C[(long)dst_row[row] * ldc + n] = v[r];
                }
            }
        }
    }
}
