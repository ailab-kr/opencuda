"""llama.cpp vecdotq.cuh: q5_K mat-vec lanes read their 8 low-bit bytes and the 8 matching high-bit bytes contiguously
(OpenGPU only), as for q4_K: same weights per lane (same sub-block pair, same scales), another order."""
import sys
p = sys.argv[1]
s = open(p).read()
start = s.index("static __device__ __forceinline__ float vec_dot_q5_K_q8_1(")
end = s.index("return vec_dot_q5_K_q8_1_impl_vmmq", start)
body = s[start:end]
old = """    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
"""
new = """#if defined(OCU_SPIRV_PATH)
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 8 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 8 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[1];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[1] >> bq8_offset;
#else
    const int * ql = (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    const int * qh = (const int *)(bq5_K->qh + 4 * ((iqs/2)%4));

    vl[0] = ql[0];
    vl[1] = ql[4];

    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
#endif
"""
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
assert body.count(old) == 1 and body.count(old_u) == 1, "anchors"
body = body.replace(old, new).replace(old_u, new_u)
open(p, "w").write(s[:start] + body + s[end:])
print("patched q5_K", p)
