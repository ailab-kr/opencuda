"""llama.cpp fattn.cu (OpenGPU only): FLASH_ATTN_EXT with 16 or more query rows (prompt processing) by OpenGPU's
XMX attention (ocublasAttentionF16): Q converted to f16 [H][nq][D], K / V / mask passed as they are (f16), the
result written straight into dst. One sequence, no sinks, no ALiBi, no soft-capping; anything else, and any
refusal (CUBLAS_STATUS_NOT_SUPPORTED), takes llama.cpp's kernels. GGML_OCU_NO_FA=1 turns it off."""
import sys
p = sys.argv[1]
s = open(p).read()

anchor = "void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);\n"
assert s.count(anchor) == 1
helper = r'''#if defined(OCU_SPIRV_PATH) || defined(OCU_OPENCL_HOST_PASS)
#include "ocu_cublas_ext.h"
#endif
#if defined(OCU_CUBLAS_HAVE_ATTENTION)
static __global__ void ocu_fa_q_f16(const char * Q, const int64_t nb1, const int64_t nb2, const int D, const int nq, half * dst) {
    const int q = blockIdx.x, h = blockIdx.y;
    const float * x = (const float *) (Q + q*nb1 + h*nb2);
    half * y = dst + ((int64_t) h*nq + q)*D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        y[d] = __float2half(x[d]);
    }
}
static bool ggml_cuda_flash_attn_ext_ocu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int D = (int) Q->ne[0], nq = (int) Q->ne[1], H = (int) Q->ne[2], nkv = (int) K->ne[1], Hkv = (int) K->ne[2];
    if (getenv("GGML_OCU_NO_FA") != nullptr || nq < 16 || Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 ||
        V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 || sinks != nullptr || max_bias != 0.0f || softcap != 0.0f ||
        Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || V->ne[0] != D || K->ne[0] != D || V->ne[1] != nkv || V->ne[2] != Hkv ||
        D % 16 != 0 || D < 32 || D > 256 || H % Hkv != 0 || Q->nb[0] != sizeof(float) || K->nb[0] != 2 || V->nb[0] != 2 ||
        K->nb[1] % 2 != 0 || K->nb[2] % 2 != 0 || V->nb[1] % 2 != 0 || V->nb[2] % 2 != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[0] != nkv || mask->ne[1] < nq || mask->ne[2] != 1 ||
                            mask->ne[3] != 1 || mask->nb[0] != 2 || mask->nb[1] % 2 != 0)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> q16(ctx.pool(), (size_t) H*nq*D);
    ocu_fa_q_f16<<<dim3(nq, H), 128, 0, stream>>>((const char *) Q->data, Q->nb[1], Q->nb[2], D, nq, q16.get());
    CUDA_CHECK(cudaGetLastError());
    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, stream));
    // dst [D, H, nq]: row (query) stride H*D, head stride D
    return ocublasAttentionF16(h, H, Hkv, nq, nkv, D, q16.get(), (long long) nq*D, D,
        K->data, (long long) (K->nb[2]/2), (long long) (K->nb[1]/2), V->data, (long long) (V->nb[2]/2), (long long) (V->nb[1]/2),
        mask != nullptr ? mask->data : nullptr, mask != nullptr ? (long long) (mask->nb[1]/2) : 0, scale,
        (float *) dst->data, (long long) H*D, D) == CUBLAS_STATUS_SUCCESS;
}
#endif

'''
new = anchor + '''#if defined(OCU_CUBLAS_HAVE_ATTENTION)
    if (ggml_cuda_flash_attn_ext_ocu(ctx, dst)) {
        return;
    }
#endif
'''
s = s.replace(anchor, helper + new)
open(p, "w").write(s)
print("patched", p)
