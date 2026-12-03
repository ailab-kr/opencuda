"""llama.cpp mmq.cu (OpenGPU only): MUL_MAT_ID with Q4_K weights and enough rows (prompt processing) by OpenGPU's
grouped XMX product (ocublasGemmGroupedQ4K) instead of MMQ: rows sorted by expert with the existing mm_ids_helper,
per-expert bounds by a count + scan, the activation rows gathered as f16, the product writes the output rows.
Any refusal (CUBLAS_STATUS_NOT_SUPPORTED) falls back to MMQ. GGML_OCU_NO_GROUPED=1 turns it off."""
import sys
p = sys.argv[1]
s = open(p).read()

helpers = r'''
#if defined(OCU_SPIRV_PATH) || defined(OCU_OPENCL_HOST_PASS)
#include "ocu_cublas_ext.h"
#if defined(OCU_CUBLAS_HAVE_GROUPED_Q4K_GEMM) && defined(OCU_CUBLAS_HAVE_GROUPED_Q5K_GEMM)
#define GGML_OCU_GROUPED_Q4K 1
#if defined(OCU_CUBLAS_HAVE_GROUPED_IQ_GEMM)
#define GGML_OCU_GROUPED_IQ 1
// the IQ codebooks after idx (the grouped product reads them from there)
static __global__ void ocu_moe_grid(const int type, int * dst) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (type == (int) GGML_TYPE_IQ2_S) {
        if (i < 1024) { const uint64_t g = iq2s_grid[i]; dst[2*i] = (int) (uint32_t) g; dst[2*i + 1] = (int) (uint32_t) (g >> 32); }
    } else if (i < 512) {
        dst[i] = (int) iq3s_grid[i];
    }
}
#endif
static __global__ void ocu_moe_count(const int32_t * ids, const int si1, const int n_tokens, const int n_used, const int E, int * cnt) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_tokens*n_used) {
        return;
    }
    const int e = ids[(i / n_used)*si1 + i % n_used];
    if (e >= 0 && e < E) {
        atomicAdd(&cnt[e], 1);
    }
}
static __global__ void ocu_moe_scan(const int * cnt, const int E, int * idx) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int s = 0;
        idx[0] = 0;
        for (int e = 0; e < E; ++e) {
            s += cnt[e];
            idx[e + 1] = s;
        }
    }
}
static __global__ void ocu_moe_gather(const float * src1, const int32_t * ids_src1, const int64_t s11, const int K, const int lda, half * A) {
    const int c = blockIdx.x;
    const float * x = src1 + (int64_t) ids_src1[c]*s11;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        A[(int64_t) c*lda + k] = __float2half(x[k]);
    }
}
#endif
#endif
'''
anchor = "void ggml_cuda_mul_mat_q(\n"
assert s.count(anchor) == 1
s = s.replace(anchor, helpers + "\n" + anchor)

old = """    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
"""
new = old + r'''
#if defined(GGML_OCU_GROUPED_Q4K)
    // Q4_K experts in prompt processing: OpenGPU's grouped XMX product (MMQ below if it refuses)
    bool ocu_iq = false;
#if defined(GGML_OCU_GROUPED_IQ)
    ocu_iq = src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_S;
#endif
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || ocu_iq) && !fusion && src1->type == GGML_TYPE_F32 && ne_get_rows >= 64 && ne00 % 256 == 0 &&
        nb2 == ne1*nb1 && getenv("GGML_OCU_NO_GROUPED") == nullptr) {
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ false, stream);
        CUDA_CHECK(cudaGetLastError());
        const int R   = (int) ne_get_rows;
        const int E   = (int) ne02;
        const int lda = (int) GGML_PAD(ne00, 64);
        ggml_cuda_pool_alloc<int> cnt(ctx.pool(), E);
        const int grid_words = src0->type == GGML_TYPE_IQ2_S ? 2048 : src0->type == GGML_TYPE_IQ3_S ? 512 : 0;
        ggml_cuda_pool_alloc<int> idx(ctx.pool(), E + 1 + R + grid_words);
        ggml_cuda_pool_alloc<half> A(ctx.pool(), (size_t) R*lda);
        CUDA_CHECK(cudaMemsetAsync(cnt.get(), 0, E*sizeof(int), stream));
        ocu_moe_count<<<(R + 255)/256, 256, 0, stream>>>((const int32_t *) ids->data, si1, (int) ne12, (int) n_expert_used, E, cnt.get());
        ocu_moe_scan<<<1, 1, 0, stream>>>(cnt.get(), E, idx.get());
        CUDA_CHECK(cudaMemcpyAsync(idx.get() + E + 1, ids_dst.get(), R*sizeof(int), cudaMemcpyDeviceToDevice, stream));
#if defined(GGML_OCU_GROUPED_IQ)
        if (grid_words) {
            ocu_moe_grid<<<4, 256, 0, stream>>>((int) src0->type, idx.get() + E + 1 + R);
        }
#endif
        ocu_moe_gather<<<R, 256, 0, stream>>>((const float *) src1->data, ids_src1.get(), nb11/sizeof(float), (int) ne00, lda, A.get());
        CUDA_CHECK(cudaGetLastError());
        cublasHandle_t h = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(h, stream));
        auto fn = src0->type == GGML_TYPE_Q5_K ? ocublasGemmGroupedQ5K : ocublasGemmGroupedQ4K;
#if defined(GGML_OCU_GROUPED_IQ)
        if (src0->type == GGML_TYPE_IQ2_S) fn = ocublasGemmGroupedIQ2S;
        if (src0->type == GGML_TYPE_IQ3_S) fn = ocublasGemmGroupedIQ3S;
#endif
        const cublasStatus_t st = fn(h, E, R, (int) ne01, (int) ne00, A.get(), lda, src0_d, (long long) nb02,
            idx.get(), dst_d, (int) (ne1*ne2), (int) (nb1/sizeof(float)));
        if (st == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
#endif
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p, "w").write(s)
print("patched", p)
