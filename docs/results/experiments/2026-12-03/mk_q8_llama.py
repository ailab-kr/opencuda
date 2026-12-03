""llama.cpp ggml-cuda.cu (OpenGPU only): a quantised weight (q8_0, q4_0, q4_1, q5_0, q5_1, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL) times a batch of activations by OpenGPU's ocublasGemmQuant
(dequantisation inside the XMX GEMM) instead of dequantising the whole weight to f16 and calling cublasGemmEx.
Any refusal (CUBLAS_STATUS_NOT_SUPPORTED) falls back to the cuBLAS path. GGML_OCU_NO_Q8GEMM=1 turns it off."""
import sys
p = sys.argv[1]
s = open(p).read()

anchor = "static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {\n"
assert s.count(anchor) == 1
helper = r'''#if defined(OCU_SPIRV_PATH) || defined(OCU_OPENCL_HOST_PASS)
#include "ocu_cublas_ext.h"
#endif
#if defined(OCU_CUBLAS_HAVE_QUANT_GEMM)
// quantised weights [ne01, ne00] (one matrix) x f32 activations [ne11, ne10]: activations to f16, then ocublasGemmQ8
static bool ggml_cuda_mul_mat_ocu_q8(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    int qt = -1;
    switch (src0->type) {
        case GGML_TYPE_Q8_0:   qt = OCUBLAS_QUANT_Q8_0;   break;
        case GGML_TYPE_Q4_K:   qt = OCUBLAS_QUANT_Q4_K;   break;
        case GGML_TYPE_Q5_K:   qt = OCUBLAS_QUANT_Q5_K;   break;
        case GGML_TYPE_Q6_K:   qt = OCUBLAS_QUANT_Q6_K;   break;
        case GGML_TYPE_IQ4_XS: qt = OCUBLAS_QUANT_IQ4_XS; break;
        case GGML_TYPE_IQ4_NL: qt = OCUBLAS_QUANT_IQ4_NL; break;
        case GGML_TYPE_Q4_0:   qt = OCUBLAS_QUANT_Q4_0;   break;
        case GGML_TYPE_Q4_1:   qt = OCUBLAS_QUANT_Q4_1;   break;
        case GGML_TYPE_Q5_0:   qt = OCUBLAS_QUANT_Q5_0;   break;
        case GGML_TYPE_Q5_1:   qt = OCUBLAS_QUANT_Q5_1;   break;
        default: break;
    }
    if (qt < 0 || src0->ne[0] % ggml_blck_size(src0->type) != 0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[0] % 64 != 0 || src0->nb[0] != ggml_type_size(src0->type) || src0->nb[1] % ggml_type_size(src0->type) != 0 ||
        !ggml_is_contiguous(src1) || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
        getenv("GGML_OCU_NO_Q8GEMM") != nullptr) {
        return false;
    }
    const int64_t M = src1->ne[1], K = src0->ne[0], N = src0->ne[1];
    // the kernel's work-group is 64 weight rows x 512 rows of A: below 32 of them the f16 GEMM (split-K) is faster
    const int64_t min_wg = getenv("GGML_OCU_Q8GEMM_MIN_WG") ? atoll(getenv("GGML_OCU_Q8GEMM_MIN_WG")) : 32;
    if (((N + 63)/64) * ((M + 511)/512) < min_wg) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> a(ctx.pool(), M*K);
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, a.get(), M*K, stream);
    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, stream));
    return ocublasGemmQuant(h, (ocublasQuantType) qt, (int) M, (int) N, (int) K, a.get(), (int) K, src0->data,
        (long long) (src0->nb[1] / ggml_type_size(src0->type)), (float *) dst->data, (int) (dst->nb[1] / sizeof(float))) == CUBLAS_STATUS_SUCCESS;
}
#endif

'''
s = s.replace(anchor, helper + anchor)

old = """    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);"""
assert s.count(old) == 1
new = """#if defined(OCU_CUBLAS_HAVE_QUANT_GEMM)
    if (compute_type == GGML_TYPE_F16 && ggml_cuda_mul_mat_ocu_q8(ctx, src0, src1, dst)) {
        return;
    }
#endif
""" + old
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)
