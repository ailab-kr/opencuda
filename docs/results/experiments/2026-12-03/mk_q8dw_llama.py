"""llama.cpp vecdotq.cuh (OpenGPU SPIR-V path): q8_0's two quants words per call from three 4-byte aligned loads and a
shift (34-byte blocks are 2-byte aligned: get_int_b2 made it four 2-byte loads). GGML_OCU_Q8_B2 at build time
(-DOCU_Q8_SPLIT) keeps the old form."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));"""
assert s.count(old) == 1
new = """#if defined(OCU_SPIRV_PATH) && !defined(OCU_Q8_SPLIT) && VDR_Q8_0_Q8_1_MMVQ == 2
    {
        const uintptr_t a = (uintptr_t) (bq8_0->qs + 4*iqs);
        const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
        const uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
        if (a & 2) {
            v[0] = (int) ((w0 >> 16) | (w1 << 16));
            v[1] = (int) ((w1 >> 16) | (w2 << 16));
        } else {
            v[0] = (int) w0;
            v[1] = (int) w1;
        }
        u[0] = get_int_b4(bq8_1->qs, iqs + 0);
        u[1] = get_int_b4(bq8_1->qs, iqs + 1);
    }
#else
""" + old.split("\n\n")[0] + """
#endif

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));"""
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)