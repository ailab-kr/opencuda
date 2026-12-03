"""llama.cpp vecdotq.cuh (OpenGPU SPIR-V path): IQ4_NL / IQ4_XS table lookups without memory loads. The generic
path reads kvalues_iq4nl[] once per 4-bit index (8 byte gathers per 32-bit word); here the 16 table bytes are four
constants and each index picks its byte by two selects and a shift (GGML's published table:
-127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113)."""
import sys
p = sys.argv[1]
s = open(p).read()

anchor = "static __device__ __forceinline__ int2 get_int_from_table_16(const int & q4, const int8_t * table) {\n"
assert s.count(anchor) == 1
helper = r'''#if defined(OCU_SPIRV_PATH)
// one byte of the IQ4 table for each of the 4 low nibble positions selected by sh (0 or 4) in q4
static __device__ __forceinline__ int ocu_iq4nl_4(const uint32_t q4, const int sh) {
    uint32_t r = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t i  = (q4 >> (8*b + sh)) & 15u;
        const uint32_t lo = (i & 4u) ? 0xF6EADDCFu : 0xBFAD9881u;   // indices 4-7 : 0-3
        const uint32_t hi = (i & 4u) ? 0x71594535u : 0x26190D01u;   // indices 12-15 : 8-11
        const uint32_t w  = (i & 8u) ? hi : lo;
        r |= ((w >> (8u*(i & 3u))) & 0xFFu) << (8*b);
    }
    return (int) r;
}
static __device__ __forceinline__ int2 ocu_iq4nl_int2(const int & q4) {
    return make_int2(ocu_iq4nl_4((uint32_t) q4, 0), ocu_iq4nl_4((uint32_t) q4, 4));
}
#endif
'''
s = s.replace(anchor, helper + anchor)
n = s.count("get_int_from_table_16(aux_q4, kvalues_iq4nl)")
assert n >= 2, n
s = s.replace("get_int_from_table_16(aux_q4, kvalues_iq4nl)", "OCU_IQ4NL_INT2(aux_q4)")
macro = r'''#if defined(OCU_SPIRV_PATH) && !defined(OCU_IQ4_TABLE)
#define OCU_IQ4NL_INT2(q) ocu_iq4nl_int2(q)
#else
#define OCU_IQ4NL_INT2(q) get_int_from_table_16(q, kvalues_iq4nl)
#endif
'''
s = s.replace("static __device__ __forceinline__ uint32_t unpack_ksigns(", macro + "\nstatic __device__ __forceinline__ uint32_t unpack_ksigns(", 1)
open(p, "w").write(s)
print("patched", p, "calls", n)
