/*
 * ocu_cublas_ext.h -- OpenGPU extensions to the cuBLAS API (not part of CUDA).
 *
 * Programs test OCU_CUBLAS_HAVE_NF4_GEMM and keep their portable path otherwise
 * (for example bitsandbytes' dequantisation followed by cublasGemmEx).
 */
#ifndef OCU_CUBLAS_EXT_H
#define OCU_CUBLAS_EXT_H
#include "cublas_v2.h"
#define OCU_CUBLAS_HAVE_NF4_GEMM 1
#ifdef __cplusplus
extern "C" {
#endif
/*
 * C[M,N] (f32, row stride ldc) = A[M,K] (bf16, row stride lda) * dequant(W)[N,K]^T + beta * C, row-major.
 * W: bitsandbytes NF4 with blocksize 64 (two values per byte, first in the high nibble; absmax f32 per
 * 64 consecutive values of a row). K % 64 == 0. The scale is applied to the f32 partial sums of each
 * 64-k block, so results can differ from dequantise-to-bf16-then-GEMM in the last bits.
 * CUBLAS_STATUS_NOT_SUPPORTED when the device or the arguments are not supported (use the portable path).
 */
cublasStatus_t ocublasGemmNF4(cublasHandle_t handle, int M, int N, int K, const void *A, int lda,
                              const unsigned char *W, const float *absmax, float beta, float *C, int ldc);

#define OCU_CUBLAS_HAVE_GROUPED_Q4K_GEMM 1
/*
 * Grouped (mixture-of-experts) product with GGML Q4_K weights, row-major:
 * for each expert e < E and each row r in [idx[e], idx[e+1]),
 *     C[idx[E+1+r] * ldc + n] = sum_k A[r * lda + k] * dequant(W_e)[n, k],  n < N  (overwritten, no beta).
 * A: f16 (__half) [R, K], lda a multiple of 8, 64-byte aligned. W: expert e at W + e * w_expert_stride bytes,
 * N rows of K/256 Q4_K blocks (144 bytes: binary16 d and dmin, 12 bytes of 6-bit sub-block scales and mins,
 * 128 bytes of 4-bit values; GGML's block_q4_K), 16-byte aligned. idx: int32 [E + 1 + R] on the device:
 * nondecreasing row bounds per expert (idx[0] = 0, idx[E] = R), then the output row of each row of A
 * (rows outside [0, c_rows) are skipped). C: f32 with c_rows rows of stride ldc. K % 256 == 0.
 * Weights are converted to binary16 for the product (f32 accumulation): results match a dequantise-to-f16
 * GEMM, not llama.cpp's integer MMQ, in the last bits.
 * CUBLAS_STATUS_NOT_SUPPORTED when the device or the arguments are not supported.
 */
cublasStatus_t ocublasGemmGroupedQ4K(cublasHandle_t handle, int E, int R, int N, int K, const void *A, int lda,
                                     const void *W, long long w_expert_stride, const int *idx, float *C,
                                     int c_rows, int ldc);
/* The same with GGML Q5_K weights (176-byte blocks: d, dmin, 12 bytes of scales and mins, 32 bytes of
   fifth bits, 128 bytes of low 4 bits; GGML's block_q5_K). */
#define OCU_CUBLAS_HAVE_GROUPED_Q5K_GEMM 1
cublasStatus_t ocublasGemmGroupedQ5K(cublasHandle_t handle, int E, int R, int N, int K, const void *A, int lda,
                                     const void *W, long long w_expert_stride, const int *idx, float *C,
                                     int c_rows, int ldc);
/* The same with GGML IQ2_S (82-byte blocks) / IQ3_S (110-byte blocks) weights. Their values come from GGML's
   codebooks, which the caller appends to idx: idx is int32 [E + 1 + R + 2048] with iq2s_grid (1024 x 8 bytes)
   for IQ2_S, [E + 1 + R + 512] with iq3s_grid (512 x 4 bytes) for IQ3_S. Blocks need only 2-byte alignment. */
#define OCU_CUBLAS_HAVE_GROUPED_IQ_GEMM 1
cublasStatus_t ocublasGemmGroupedIQ2S(cublasHandle_t handle, int E, int R, int N, int K, const void *A, int lda,
                                      const void *W, long long w_expert_stride, const int *idx, float *C,
                                      int c_rows, int ldc);
cublasStatus_t ocublasGemmGroupedIQ3S(cublasHandle_t handle, int E, int R, int N, int K, const void *A, int lda,
                                      const void *W, long long w_expert_stride, const int *idx, float *C,
                                      int c_rows, int ldc);
/*
 * Dense C[M,N] (f32, row stride ldc, overwritten) = A[M,K] (f16, row stride lda) * dequant(W)[N,K]^T, row-major.
 * W: N rows of K/32 q8 blocks (34 bytes: binary16 d, 32 x int8; GGML's block_q8_0), ldw blocks from one row to the
 * next, 2-byte aligned. A 64-byte aligned, lda a multiple of 8. Weights are converted to binary16 for the product
 * (f32 accumulation). CUBLAS_STATUS_NOT_SUPPORTED when the device or the arguments are not supported.
 */
#define OCU_CUBLAS_HAVE_Q8_GEMM 1
cublasStatus_t ocublasGemmQ8(cublasHandle_t handle, int M, int N, int K, const void *A, int lda, const void *W,
                             long long ldw, float *C, int ldc);
/* The same with other GGML block formats (block_q4_K, block_q5_K, block_q6_K, block_iq4_xs: 256 values;
   block_q8_0, block_iq4_nl, block_q4_0, block_q4_1, block_q5_0, block_q5_1: 32 values); ldw counts blocks. K a multiple
   of 64 and of the block. */
typedef enum {
    OCUBLAS_QUANT_Q8_0 = 0, OCUBLAS_QUANT_Q4_K = 1, OCUBLAS_QUANT_Q5_K = 2, OCUBLAS_QUANT_Q6_K = 3,
    OCUBLAS_QUANT_IQ4_XS = 4, OCUBLAS_QUANT_IQ4_NL = 5, OCUBLAS_QUANT_Q4_0 = 6, OCUBLAS_QUANT_Q4_1 = 7,
    OCUBLAS_QUANT_Q5_0 = 8, OCUBLAS_QUANT_Q5_1 = 9
} ocublasQuantType;
#define OCU_CUBLAS_HAVE_QUANT_GEMM 1
cublasStatus_t ocublasGemmQuant(cublasHandle_t handle, ocublasQuantType type, int M, int N, int K, const void *A, int lda,
                                const void *W, long long ldw, float *C, int ldc);
/*
 * Attention forward (FlashAttention), row-major, f16 inputs, f32 output:
 *   O[q, h, :] = softmax(scale * Q[h, q, :] . K[hk, :, :]^T + mask[q, :]) . V[hk, :, :],  hk = h / (H / Hkv).
 * Q [H, nq, D], K and V [Hkv, nkv, D] with the given head and row strides (elements; rows dense in D), mask f16
 * [nq, nkv] (row stride mask_row_stride; -inf hides a key) or NULL, O f32 with row (query) and head strides.
 * Q, K, V 64-byte aligned, head strides keep that, row strides a multiple of 8. D a multiple of 16, 32 .. 256.
 * CUBLAS_STATUS_NOT_SUPPORTED when the device or the arguments are not supported.
 */
#define OCU_CUBLAS_HAVE_ATTENTION 1
cublasStatus_t ocublasAttentionF16(cublasHandle_t handle, int H, int Hkv, int nq, int nkv, int D,
                                   const void *Q, long long q_head_stride, long long q_row_stride,
                                   const void *K, long long k_head_stride, long long k_row_stride,
                                   const void *V, long long v_head_stride, long long v_row_stride,
                                   const void *mask, long long mask_row_stride, float scale, float *O,
                                   long long o_row_stride, long long o_head_stride);
#ifdef __cplusplus
}
#endif
#endif
