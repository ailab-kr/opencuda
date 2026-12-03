// FlashAttention forward (prefill) on Intel XMX, f16 inputs, f32 accumulation, online softmax.
// O[q, h, :] = softmax(scale * Q[h, q, :] . K[hk, :, :]^T + mask[q, :]) . V[hk, :, :], hk = h / (H / Hkv).
// A sub-group owns 8*MT query rows of one head; the work-group SGW sub-groups (consecutive rows, same head).
// Per block of 32 key positions: S = Q K^T by DPAS (K read as the B operand by 2D transposed block reads, straight
// from the cache), mask and online softmax with sub-group reductions, then O += P V by DPAS: the S accumulator
// (lane = key position, component = query row) is already DPAS's A-operand layout, so P goes in as is; V is
// read by 2D block reads with the VNNI transform. Blocks whose mask is -inf for every row are skipped.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#ifndef MT
#define MT 1
#endif
#ifndef SGW
#define SGW 8
#endif
#define KC (D / 16)
#ifndef DSPLIT
#define DSPLIT 1
#endif
#define NTO (D / 16 / DSPLIT)   // O tiles this work-group owns: head dimensions [dbase, dbase + D / DSPLIT)
#define BC 32

__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * SGW, 1, 1)))
kernel void ocu_fa(int nq, int nkv, int H, int Hkv, float scale,
                   global const half *Q, int q_pitch, long q_hs,        // pitch in bytes, head stride in elements
                   global const half *K, int k_pitch, long k_hs,
                   global const half *V, int v_pitch, long v_hs,
                   global const half *M, int m_pitch, int has_mask,     // mask [q, kv] (elements)
                   global float *O, long o_qs, long o_hs)               // O[q * o_qs + h * o_hs + d]
{
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int h = get_group_id(1), hk = h / (H / Hkv);
    const int dbase = (int)get_group_id(2) * (D / DSPLIT);
    const int q0 = (get_group_id(0) * SGW + sg) * (8 * MT);
    if (q0 >= nq) return;
    global const half *Qh = Q + h * q_hs, *Kh = K + hk * k_hs, *Vh = V + hk * v_hs;

#ifndef QRELOAD
#define QRELOAD (D > 128)
#endif
#if !QRELOAD
    ushort8 qa[MT][KC];
    for (int mt = 0; mt < MT; ++mt)
        for (int kc = 0; kc < KC; ++kc)
            intel_sub_group_2d_block_read_16b_8r16x1c((global void *)Qh, D * 2, nq, q_pitch, (int2)(16 * kc, q0 + 8 * mt),
                                                      (private ushort *)&qa[mt][kc]);
#endif
    float8 o[MT][NTO];
    float8 mrow[MT], lrow[MT];
    for (int mt = 0; mt < MT; ++mt) {
        for (int i = 0; i < NTO; ++i) o[mt][i] = (float8)0.0f;
        mrow[mt] = (float8)(-INFINITY);
        lrow[mt] = (float8)0.0f;
    }
    for (int kv0 = 0; kv0 < nkv; kv0 += BC) {
        // the mask for this block: lane = key position in tile t, component = row
        float8 mk[MT][2];
        int live = 0;
        for (int mt = 0; mt < MT; ++mt)
            for (int t = 0; t < 2; ++t) {
                const int kv = kv0 + 16 * t + lane;
                float v[8];
                for (int r = 0; r < 8; ++r) {
                    const int q = q0 + 8 * mt + r;
                    float x = -INFINITY;
                    if (q < nq && kv < nkv) x = has_mask ? vload_half(0, M + (long)q * m_pitch + kv) : 0.0f;
                    v[r] = x;
                    live |= x != -INFINITY;
                }
                mk[mt][t] = (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            }
        if (!sub_group_any(live)) continue;
        // S = Q K^T
        float8 s[MT][2];
        for (int mt = 0; mt < MT; ++mt) { s[mt][0] = (float8)0.0f; s[mt][1] = (float8)0.0f; }
        for (int kc = 0; kc < KC; ++kc) {
            uint16 tk;
            intel_sub_group_2d_block_read_transpose_32b_32r8x1c((global void *)Kh, D * 2, nkv, k_pitch, (int2)(8 * kc, kv0),
                                                                (private uint *)&tk);
            const int8 b0 = as_int8(tk.even), b1 = as_int8(tk.odd);
            for (int mt = 0; mt < MT; ++mt) {
#if QRELOAD
                // large heads: Q is read again (L1) instead of held in registers for the whole loop
                ushort8 qk;
                intel_sub_group_2d_block_read_16b_8r16x1c((global void *)Qh, D * 2, nq, q_pitch, (int2)(16 * kc, q0 + 8 * mt), (private ushort *)&qk);
#else
                const ushort8 qk = qa[mt][kc];
#endif
                s[mt][0] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(qk), b0, s[mt][0]);
                s[mt][1] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(qk), b1, s[mt][1]);
            }
        }
        // online softmax
        short8 pa[MT][2];
        for (int mt = 0; mt < MT; ++mt) {
            const float8 x0 = s[mt][0] * scale + mk[mt][0], x1 = s[mt][1] * scale + mk[mt][1];
            const float8 mx = fmax(x0, x1);
            float8 mb;
            mb.s0 = sub_group_reduce_max(mx.s0); mb.s1 = sub_group_reduce_max(mx.s1);
            mb.s2 = sub_group_reduce_max(mx.s2); mb.s3 = sub_group_reduce_max(mx.s3);
            mb.s4 = sub_group_reduce_max(mx.s4); mb.s5 = sub_group_reduce_max(mx.s5);
            mb.s6 = sub_group_reduce_max(mx.s6); mb.s7 = sub_group_reduce_max(mx.s7);
            const float8 mn = fmax(mrow[mt], mb);
            const float8 ms = select(mn, (float8)0.0f, isinf(mn) && mn < 0.0f);   // a row with nothing yet: 0
            const float8 al = exp(mrow[mt] - ms);
            const float8 p0 = exp(x0 - ms), p1 = exp(x1 - ms);
            const float8 ps = p0 + p1;
            float8 sb;
            sb.s0 = sub_group_reduce_add(ps.s0); sb.s1 = sub_group_reduce_add(ps.s1);
            sb.s2 = sub_group_reduce_add(ps.s2); sb.s3 = sub_group_reduce_add(ps.s3);
            sb.s4 = sub_group_reduce_add(ps.s4); sb.s5 = sub_group_reduce_add(ps.s5);
            sb.s6 = sub_group_reduce_add(ps.s6); sb.s7 = sub_group_reduce_add(ps.s7);
            lrow[mt] = lrow[mt] * al + sb;
            mrow[mt] = mn;
            for (int i = 0; i < NTO; ++i) o[mt][i] *= al;
            pa[mt][0] = as_short8(convert_half8(p0));
            pa[mt][1] = as_short8(convert_half8(p1));
        }
        // O += P V
        for (int t = 0; t < 2; ++t)
            for (int dt = 0; dt < NTO; ++dt) {
                uint8 vb;
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void *)Vh, D * 2, nkv, v_pitch,
                                                                     (int2)(dbase + 16 * dt, kv0 + 16 * t), (private uint *)&vb);
                for (int mt = 0; mt < MT; ++mt)
                    o[mt][dt] = intel_sub_group_f16_f16_matrix_mad_k16(pa[mt][t], as_int8(vb), o[mt][dt]);
            }
    }
    for (int mt = 0; mt < MT; ++mt) {
        const float8 inv = select((float8)0.0f, 1.0f / lrow[mt], lrow[mt] > 0.0f);
        for (int dt = 0; dt < NTO; ++dt) {
            const float8 v = o[mt][dt] * inv;
            const float a[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
            for (int r = 0; r < 8; ++r) {
                const int q = q0 + 8 * mt + r;
                if (q < nq) O[(long)q * o_qs + (long)h * o_hs + dbase + 16 * dt + lane] = a[r];
            }
        }
    }
}
