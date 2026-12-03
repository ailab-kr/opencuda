"""llama.cpp vecdotq.cuh (OpenGPU SPIR-V path): get_int_b2 as one 4-byte load with 2-byte alignment (memcpy) instead
of two 2-byte loads, so the driver can pick the load (q6_K, q8_0, q4_0, q5_0, IQ blocks are 2-byte aligned)."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment
"""
assert s.count(old) == 1
new = """static __device__ __forceinline__ int get_int_b2(const void * x, const int & i32) {
#if defined(OCU_SPIRV_PATH) && !defined(OCU_B2_SPLIT)
    int v;
    __builtin_memcpy(&v, (const char *) x + 4*i32, 4);   // a 2-byte aligned 4-byte load
    return v;
#endif
    const uint16_t * x16 = (const uint16_t *) x; // assume at least 2 byte alignment
"""
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)