"""llama.cpp gated_delta_net.cu (OpenGPU only): software-pipeline the token loop of the autoregressive kernel --
the next token's q, k (this lane's rows), v (this column), g and beta are loaded into registers while the
current token is computed, so the loads' latency is off the per-token dependency chain."""
import sys
p = sys.argv[1]
s = open(p).read()

loop = "    for (int t = 0; t < n_tokens; t++) {\n        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;\n"
assert s.count(loop) == 1
pre = r'''#if defined(OCU_SPIRV_PATH)
#define GDN_PF 1
    // next token's inputs, loaded one step ahead
    float k_pf[rows_per_lane];
    float q_pf[rows_per_lane];
    float v_pf = 0.0f, g_pf = 0.0f, b_pf = 0.0f;
    auto gdn_fetch = [&](const int tt) {
        const float * q_n = q + iq3 * sq3 + tt * sq2 + iq1 * sq1;
        const float * k_n = k + iq3 * sq3 + tt * sq2 + iq1 * sq1;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_pf[r] = k_n[i];
            q_pf[r] = q_n[i];
        }
        const int64_t gbo = sequence * sb3 + tt * sb2 + h_idx * sb1;
        b_pf = beta[gbo];
        if constexpr (!KDA) {
            g_pf = g[gbo];
        }
        v_pf = v[sequence * sv3 + tt * sv2 + h_idx * sv1 + col];
    };
    if (n_tokens > 0) {
        gdn_fetch(0);
    }
#endif
'''
s = s.replace(loop, pre + loop)

old = """        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }
"""
assert s.count(old) == 1
new = """#if defined(GDN_PF)
        const float beta_val = b_pf;
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            k_reg[r] = k_pf[r];
            q_reg[r] = q_pf[r];
        }
        const float v_cur = v_pf;
        const float g_cur = g_pf;
        if (t + 1 < n_tokens) {
            gdn_fetch(t + 1);
        }
#else
""" + old + """        const float v_cur = v_t[col];
        const float g_cur = KDA ? 0.0f : *g_t;
#endif
"""
s = s.replace(old, new)

o1 = "            const float g_val = expf(*g_t);\n"
assert s.count(o1) == 1
s = s.replace(o1, "            const float g_val = expf(g_cur);\n")
o2 = "            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;\n"
assert s.count(o2) == 1
s = s.replace(o2, "            float delta_col = (v_cur - g_val * kv_col) * beta_val;\n")
o3 = "            float delta_col = (v_t[col] - kv_col) * beta_val;\n"
assert s.count(o3) == 1
s = s.replace(o3, "            float delta_col = (v_cur - kv_col) * beta_val;\n")
open(p, "w").write(s)
print("patched", p)
