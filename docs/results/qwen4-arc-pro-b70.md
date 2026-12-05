# Qwen4-35B-A3B on the Arc Pro B70: OpenGPU vs llama.cpp SYCL (2026-12-04 .. 12-05)

[한국어](qwen4-arc-pro-b70.ko.md)

Qwen4-35B-A3B was released on 2026-12-03 with new operators (a sparse-attention indexer, multi-branch hyper-connections, n-gram embeddings). This page records how llama.cpp runs it on one Intel Arc Pro B70 through OpenGPU (llama.cpp's CUDA backend translated to SPIR-V) and through llama.cpp's own SYCL backend, which is Intel's supported path.

**Short version.** OpenGPU runs every Qwen4 operator correctly (22,467 / 22,467 operator tests, identical perplexity and HumanEval) and ran 60 minutes of serving without an error. It is not faster: a correctly built SYCL backend is ahead on prompt processing (1.13x), generation (1.07x) and especially concurrent decoding (1.7x at 8 sequences). The gaps are in FlashAttention and Gated DeltaNet kernels, tracked in #30 to #34.

## Setup

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB, Linux 7.0 `xe`, compute-runtime 26.35, oneAPI 2026.2 |
| llama.cpp | 017c3a785 (2026-12-04) |
| OpenGPU build | CUDA backend + [`llama-opengpu-intel.patch`](experiments/2026-12-03/llama-opengpu-intel.patch) (one hunk in `mmvq.cu` re-applied by hand for this llama.cpp), recipe as in the [final B70 report](arc-pro-b70-final.md) |
| SYCL build | `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON` (see the build note below) |
| Model | `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL (33.7 GiB including the n-gram table, which stays in host memory) |

Benchmarks use `llama-bench -fa 1 -r 3`, run twice in interleaved order. No GPU fault occurred in about ten hours of runs.

## Speed

| tok/s | SYCL (F16) | OpenGPU | OpenGPU / SYCL |
|---|---|---|---|
| pp512 | 2,390 | 2,113 | 0.88 |
| pp4096, ubatch 512 | 2,400 | 2,115 | 0.88 |
| pp4096, ubatch 2048 | 2,707 | 2,390 | 0.88 |
| tg128 | 78.1 - 79.3 | 73.4 - 73.6 | 0.93 |
| pp512 at 32K context | 1,465 | 1,294 | 0.88 |
| tg64 at 32K context | 52.0 | 49.2 | 0.95 |

Batched decoding (`llama-batched-bench -npp 512 -ntg 128`, total generation tok/s):

| sequences | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| SYCL (F16) | 62 | 96 | 128 | 159 | 203 | 246 |
| OpenGPU | 67 | 95 | 115 | 124 | 119 | 143 |

OpenGPU stops scaling at 3-6 sequences (#33). In a 4-slot `llama-server`, four concurrent requests got less total throughput than two.

### Where the time goes

Single-operator timings (`test-backend-ops perf`, us/run) explain the model numbers:

| operator, shape | SYCL (F16) | OpenGPU |
|---|---|---|
| `MUL_MAT_ID` q4_K, 128 experts, 8 used, n=4 / 32 / 512 | 95 / 433 / 728 | **41 / 284 / 675** |
| `GATED_DELTA_NET` 4 heads, 2048 tokens | 636 | 1,877 (#32) |
| `FLASH_ATTN_EXT` hsk 256, kv 32K, nb 1, f16 KV | 539 | 1,055 (#31) |
| same, nb 4 | 524 | 2,066 (#31) |
| same, nb 1, q4_0 KV | 90 | 3,328 (#30) |

The MoE matrix products, which the earlier B70 work optimized (XMX grouped GEMM, in-GEMM dequantization), are faster through OpenGPU. Qwen4 has 30 Gated DeltaNet layers out of 40, and those are 2.5-3x slower, which more than cancels the gain.

## Correctness and stability

- `test-backend-ops test -b CUDA0`, all operators: 22,467 / 22,467 pass. Qwen4's new operators (`LIGHTNING_INDEXER`, `DSV4_HC_*`, `TOP_K_MASK`, `GATED_DELTA_NET`, `SSM_CONV`, `CUMSUM`, `FILL`, `SOFTPLUS`) all run on the GPU. llama.cpp's SYCL backend has no `TOP_K_MASK` at 017c3a785; it builds the mask from other GPU operators instead (about 300 more graph nodes, a few percent slower; upstream [PR #33697](https://github.com/ggml-org/llama.cpp/pull/33697) adds the kernel).
- Perplexity (wikitext-2, 2048 context, 40 chunks): 6.2280 through OpenGPU, 6.2243 on SYCL (default F32 build).
- HumanEval (164, thinking off, temperature 0): 92.1 % through OpenGPU, 92.7 % on SYCL (default F32 build). With `reasoning_effort` low and high (OpenGPU): 93.9 % and 98.2 %.
- 60 minutes of continuous `llama-server` requests (1K-16K-token prompts): 468 requests, 0 errors, 5-minute generation averages within +-3 %, about 204 W, VRAM sensor peak 86 C.

## Long context

- With f16 KV, OpenGPU loads a 262,144-token context. A 524,288-token f16 context does not fit and aborts with "unspecified launch failure" instead of an out-of-memory error (#34).
- q8_0 KV makes OpenGPU slower, not faster (32K generation 49.1 -> 30.9 tok/s), because quantized-KV FlashAttention is 14-37x slower than on SYCL (#30). A 485K-token prompt with q8_0 KV took 25 minutes on SYCL (default F32 build); OpenGPU had processed 380K tokens after an hour.
- Needle retrieval (a passphrase in wikitext): found at 32K, 118K, 181K, 250K and 262K, and at 485K on SYCL. One particular 241K haystack failed on every backend and KV type (5 of 5), while shifted haystacks of the same length passed, so that failure is input-specific, not a length limit. Use more than one haystack per length.

## Other observations

- Multi-token prediction (`--spec-type draft-mtp`, the Q8_0 MTP head): about 50 % draft acceptance, and 15-20 % slower generation on both backends. Leave it off on this card.
- Intel's own serving stack does not run Qwen4 on Intel GPUs yet: vLLM XPU raises `Qwen4Exp currently supports CUDA and ROCm only` ([vllm#54595](https://github.com/vllm-project/vllm/issues/54595)), and Intel's AutoRound MXFP4 checkpoint does not convert to GGUF ([llama.cpp#33764](https://github.com/ggml-org/llama.cpp/issues/33764)). llama.cpp with the unsloth GGUFs is the working path.
- Qwen4 mixes Chinese words into Korean answers at reasoning efforts off, low and high. Blocking Han, kana and Cyrillic tokens with `logit_bias` (77,808 tokens of the 248,320-token vocabulary, UTF-8 fragments included, Hangul and CJK punctuation kept) removed it with no change in speed or task accuracy.

## Build note: `GGML_SYCL_F16`

llama.cpp's SYCL backend defaults to `GGML_SYCL_F16=OFF`. Without it, Qwen4 prompt processing on the B70 is about half (pp4096 1,123-1,352 tok/s instead of 2,400-2,709), while generation is unchanged. Our first Qwen4 comparison used such a build and wrongly showed OpenGPU 1.6-1.8x ahead on prompts; the numbers above are from the corrected build. The SYCL baselines in the earlier B70 reports were built with F16 on.

## Open issues

- #30 FlashAttention with quantized KV (14-37x)
- #31 decode-shaped FlashAttention, 2-8 rows per GQA group (2.3-4x)
- #32 `GATED_DELTA_NET` prompt processing (2.5-3.1x)
- #33 batched decode stops scaling at 3-6 sequences
- #34 out of memory reported as a launch failure
