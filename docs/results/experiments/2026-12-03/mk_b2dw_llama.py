"""llama.cpp vecdotq.cuh (OpenGPU SPIR-V path): get_int_b2 (2-byte aligned quants: q6_K, q4_0, q5_0, q3_K, IQ...) from
4-byte aligned loads: one when the word is aligned, two and a shift when it sits at 2 mod 4 (instead of two 2-byte loads)."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment
"""
assert s.count(old) == 1
new = """static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
#if defined(OCU_SPIRV_PATH) && !defined(OCU_B2_SPLIT)
    {
        const uintptr_t a = (uintptr_t) x + 4*i32;
        const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
        return (a & 2) ? (int) ((w[0] >> 16) | (w[1] << 16)) : (int) w[0];
    }
#endif
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment
"""
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)