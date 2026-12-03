"""llama.cpp vecdotq.cuh: for code compiled by OpenGPU, q4_K's mat-vec lanes read their 8 weight bytes contiguously
(4 lanes cover one 32-byte run of a sub-block pair) instead of two 4-byte pieces 16 bytes apart; the matching q8_1
values are then 2 adjacent ints. Every lane still covers the same 16 weights of the same sub-block pair (same scales),
so the sum is the same set of products in another order."""
import sys
p = sys.argv[1]
s = open(p).read()
old = """    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];
"""
new = """#if defined(OCU_SPIRV_PATH)
    // contiguous: lane l of a sub-block pair reads bytes 8*l .. 8*l+7 of its 32 (Intel: one wide load per 16 lanes)
    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 8 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[1];
#else
    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];
#endif
"""
assert s.count(old) == 1, "q4 anchor"
s = s.replace(old, new)
# the q8_1 values that go with them, in the same function (first occurrence after the q4_K vec_dot start)
start = s.index("static __device__ __forceinline__ float vec_dot_q4_K_q8_1(")
old_u = """        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
"""
new_u = """#if defined(OCU_SPIRV_PATH)
        const int * q8 = (const int *)bq8i->qs + 2*((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[1];
#else
        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
#endif
"""
i = s.index(old_u, start)
assert i - start < 4000, "u anchor too far"
s = s[:i] + new_u + s[i + len(old_u):]
open(p, "w").write(s)
print("patched", p)
