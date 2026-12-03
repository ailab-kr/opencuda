"""llama.cpp vecdotq.cuh (OpenGPU only): the half -> float conversions written in this header use the device's own
conversion (__ocu_half2float_native); the macros are undefined at the end of the header so other files (mmq, ...)
keep the default form. q6_K's block scale, converted implicitly, is converted explicitly."""
import sys
p = sys.argv[1]
s = open(p).read()
head = s.index("\n", s.index("#pragma once")) + 1 if "#pragma once" in s else 0
pre = """
#if defined(OCU_SPIRV_PATH)
static __device__ __forceinline__ float2 ocu_vd_h22f2(const half2 h) {
    return make_float2(__ocu_half2float_native(__low2half(h)), __ocu_half2float_native(__high2half(h)));
}
#define OCU_VD_NATIVE_H2F 1
#define __low2float(x)    __ocu_half2float_native(__low2half(x))
#define __high2float(x)   __ocu_half2float_native(__high2half(x))
#define __half22float2(x) ocu_vd_h22f2(x)
#define __half2float(x)   __ocu_half2float_native(x)
#endif
"""
post = """
#if defined(OCU_VD_NATIVE_H2F)
#undef __low2float
#undef __high2float
#undef __half22float2
#undef __half2float
#undef OCU_VD_NATIVE_H2F
#endif
"""
# insert after the includes at the top
i = s.index("\n\n", s.index("#include"))
s = s[:i + 1] + pre + s[i + 1:] + post
old = "return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);"
assert s.count(old) == 1
s = s.replace(old, "return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, __half2float(bq6_K->d), d8);")
open(p, "w").write(s)
print("vecdotq native conversions", p)
