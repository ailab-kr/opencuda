# Intel Arc Pro B70: final report (2026-11-25 .. 2026-12-03)

**English** · [한국어](arc-pro-b70-final.ko.md) · details: [results](arc-pro-b70.md),
[2026-11-28 log](arc-pro-b70-log-2026-11-28.md), [incidents](arc-pro-b70-incidents.md),
[2026-12-03 experiments](experiments/2026-12-03/README.md)

The evaluation machine (one Arc Pro B70, 32 GB, shared with other work) is returned on 2026-12-03. This page
gathers what OpenGPU reached on it, how, and what was learned, so the work can continue on any Xe2 GPU.

## Where it ended

llama.cpp's **CUDA backend, unmodified apart from a small patch (below), compiled by OpenGPU for SPIR-V/OpenCL**,
against llama.cpp's own SYCL backend on the same GPU (llama-bench, t/s).

Prompt processing (FlashAttention on unless noted):

| model | prompt | OpenGPU | SYCL | ratio |
|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M (dense) | 512 / 4096 | **930 / 900** | 778 / 780 | **1.20x / 1.15x** |
| Qwen3.6-35B-A3B UD-Q4_K_XL (MoE) | 512 / 4096 | 3275 / 3104 | 3236 / 3224 | 1.01x / 0.96x |
| Qwen3.6-35B-A3B UD-IQ3_S (MoE), FA off | 512 | 2685-2730 | 2394 | 1.12-1.14x |
| Inkling-2-Mini Q4_K_M (MoE) | 512 | 1182 | 414 | 2.9x |
| Llama-3.2-1B Q4_K_M | 512 / 4096 | 19456 / 17908 | 20977 / 18999 | 0.93x / 0.94x |
| Gemma-3-1B Q4_K_M | 512 / 4096 | 14831 / 15329 | 15363 / 16619 | 0.97x / 0.92x |

Token generation (tg128, FA on):

| model | OpenGPU | SYCL | ratio |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 108-109 | 97.3 | **1.12x** |
| Inkling-2-Mini Q4_K_M | 54.7-56.1 | 46.9 | **1.17x** |
| Gemma-3-1B Q4_K_M | 252 | 149 | **1.7x** |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 105.8 | 106.0 | 1.00x |
| Qwen3.8-27B UD-Q4_K_M | 24.5 | 24.6 | 1.00x |
| Llama-3.2-1B Q4_K_M | 410.5 | 435.9 | 0.94x |
| Qwen3-0.6B Q8_0 | 307 | 399 | 0.77x (launch-bound) |

With 8192 tokens of context the generation ratios stay the same (27B 19.7 vs 20.7, Qwen3.6 89.6 vs 91.6,
Llama-3.2-1B 272 vs 249).

Correctness: test-backend-ops passes for every llama.cpp operator that has tests (MUL_MAT 2815/2815,
MUL_MAT_ID 1097/1097, FLASH_ATTN_EXT 4465/4465; SLEEP after `clock64()`), perplexity equals SYCL's to four
digits on Llama-3.2-1B, Gemma-3-1B, LFM2-1.2B and Qwen3-0.6B, and llama.cpp **training** (`llama-finetune`, full
fine-tuning) runs with the same loss and speed as SYCL, bit-for-bit repeatable; `test-backend-ops grad` fails
only where the CPU backend fails too.

Two weeks earlier the same llama.cpp build ran at about 60% of SYCL, and Inkling generated 1.3 t/s.

## History

| date | step |
|---|---|
| 11-25 | Evaluation starts. |
| 11-27/28 | HeCBench, 570 unmodified CUDA programs: 323 run to completion with OpenGPU, 272 with chipStar ([results](arc-pro-b70.md)). One batch kept faulting the GPU (5,497 resets in two hours): the GPU fault guard and the operating rules ([incidents](arc-pro-b70-incidents.md)). |
| 11-30 .. 12-01 | Platform measurements outside OpenGPU (PyTorch XPU, llama.cpp SYCL/Vulkan, vLLM): see "B70 platform notes" below. |
| 12-02 | llama.cpp's CUDA backend through OpenGPU: 30 of 31 model operators pass; generation 46-77% of SYCL; GPU training through OpenGPU works where SYCL stops (non-contiguous OUT_PROD). |
| 12-03 night | Launch shape for Intel (2 warps instead of 4 per mat-vec block), 32-bit intrinsics: MoE generation reaches SYCL (PR #17). |
| 12-03 | Native half->float, an IGC miscompile worked around (PR #18); square f32 GEMM tiles (#19); XMX grouped MoE GEMM for Q4_K, Q5_K, IQ2_S, IQ3_S (#20, #21); dequantisation inside the XMX GEMM for 10 GGML formats (#22, #27); `clock64()` (#24); MoE row sort without llama.cpp's helper (#25); XMX FlashAttention, `OCU_OP_ATTENTION` (#26); aligned loads for 2-byte aligned blocks and the final mat-vec shape (#28 and this page). |

## What OpenGPU gained

- `ocublasGemmGroupedQ4K / Q5K / IQ2S / IQ3S`: mixture-of-experts GEMM on XMX (DPAS), rows sorted by expert,
  each expert's rows spread over up to eight work-groups.
- `ocublasGemmQuant` (q8_0, q4_0, q4_1, q5_0, q5_1, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL) and `ocublasGemmQ8`: dense
  GEMM that dequantises a 64x64 weight tile per k-stage into local memory, shared by 16 sub-groups; split-K for
  few work-groups and long K.
- `OCU_OP_ATTENTION` / `ocublasAttentionF16`: FlashAttention forward on XMX without local memory; head size 32-256,
  grouped-query heads, optional mask.
- `clock64()` on the SPIR-V path (OpReadClockKHR), the 32-bit `__byte_perm` / SWAR byte intrinsics, native
  binary16 conversion with a guard for the IGC 2.41 miscompile.
- New block dtypes (OCU_DT_Q4_K .. Q5_1), `OCU_OPS_MAX_TENSORS` 5, spec updated.

The llama.cpp side is one patch, `experiments/2026-12-03/llama-opengpu-intel.patch` (against llama.cpp
559afe3: mmvq.cu, vecdotq.cuh, mmq.cu, ggml-cuda.cu, fattn.cu, sleep.cu). It routes MUL_MAT_ID, quantised
MUL_MAT and FLASH_ATTN_EXT to the functions above and adds an Intel table for the mat-vec launch shape.

## Reproduce

1. Build OpenGPU (`docs/` build guide), with the oneAPI-free OpenCL ICD of the Intel compute-runtime.
2. Apply `experiments/2026-12-03/llama-opengpu-intel.patch` to llama.cpp 559afe3 (`patch -p0` in the source root).
3. Configure llama.cpp with OpenGPU's CMake toolchain:
   `-DCMAKE_TOOLCHAIN_FILE=<opengpu build>/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv -DGGML_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON
   -DGGML_CUDA_NO_PEER_COPY=ON -DBUILD_SHARED_LIBS=OFF`; build with `OCU_SPV_KEEP_GOING=1`.
4. Run with `OCU_COMPUTE_CAPABILITY=7.0` and `OCU_PREBUILD_THREADS=0` (see open items).

Every experiment's script, prototype kernel and result table is in `experiments/2026-12-03/` (`README.md`
lists them in order, exp 10 to exp 30).

## Know-how

Measurement
- Use random data: Xe2 memory compression makes constant test data read faster than DRAM.
- Warm the clocks (hundreds of launches) and build big-accumulator kernels with `-cl-intel-256-GRF-per-thread`:
  the same kernel measured 6-10 TFLOPS cold with the default register file and 63-73 TFLOPS warm with 256.
- `test-backend-ops perf` on small matrices is inflated by the cache; decide by model-level runs.
- The B70's own timers: one kernel's start/end from profiling events; the GPU starts dependent kernels about
  0.3 us apart, so token generation of small models is GPU-bound, not launch-bound.

Kernels on Xe2
- XMX through `cl_intel_subgroup_matrix_multiply_accumulate` and 2D block reads (`cl_intel_subgroup_2d_block_io`)
  reach 60-90 TFLOPS f16; the DPAS accumulator (lane = column, component = row) is also the A-operand layout, so a
  softmax or a dequantisation can feed the next DPAS without local memory.
- Dequantising inside the GEMM beats dequantise-then-GEMM: the separate pass's memory round trip disappears.
- 2-byte aligned data: read 4-byte aligned words and shift; two 2-byte loads are slower, and a 4-byte load
  declared 2-aligned is split into bytes by the driver (3x slower).
- Launch tables tuned for NVIDIA want fewer warps per block on Intel (mat-vec: 1-2 warps, 1-2 rows).
- One-instruction NVIDIA intrinsics emulated with 64-bit or per-byte loops cost dearly; write them in 32-bit SWAR.
- Once the main kernels are fast, small preparation kernels (sorts, counts, single-thread scans) become the
  bottleneck.
- Load balance MoE experts: tokens concentrate on a few experts; split each expert's rows over work-groups.
- IGC 2.41 miscompiles some K-quant kernels when one kernel has several native half->float conversions.

Safety on the xe driver
- One GPU page fault can leave the whole GPU unusable until a driver reset: stop at the first fault
  (`/sys/class/devcoredump`), never retry automatically; OpenGPU's fault guard refuses the GPU while a dump exists.
- Never run the GPU out of memory: a few MiB free plus asynchronous copies faulted the copy engine.

## Attempts that did not help (kept for the record)

Software-pipelining the gated delta-net token loop (slower, register pressure); a grouped Q6_K kernel (2x slower
than MMQ, 2-byte aligned blocks); IQ4 lookups by selects; a 2-aligned 4-byte load; the vector FlashAttention
kernel for decoding; re-reading Q per key block for head size 256; dropping per-launch events; Level Zero direct
submission keys (no effect on the upstream xe driver). Details and numbers: experiments README.

## Open items

- Gated delta-net (Qwen3.6's linear attention) is about 30% slower than SYCL; llama.cpp's chunked kernel needs
  Ampere MMA, an XMX chunked kernel would close it.
- Small-model generation (Qwen3-0.6B 0.77x, Llama-3.2-1B 0.94x): mat-vec efficiency on small matrices.
- Exit-time hangs with background kernel prebuilding (`OCU_PREBUILD_THREADS=0` avoids them).
- Upstreaming: the llama.cpp patch would need a CUDA-backend hook for vendor libraries.
- Follow-up with Qwen4-35B-A3B (2026-12-05): [qwen4-arc-pro-b70.md](qwen4-arc-pro-b70.md). Correct on every operator, but SYCL
  (built with `GGML_SYCL_F16=ON`) is ahead; quantized-KV and decode FlashAttention, gated delta-net and batched decode are #30-#34.

## B70 platform notes (outside OpenGPU)

Measured on the same GPU, for anyone choosing a stack: PyTorch XPU bf16 GEMM 158.6 TFLOPS peak (125.8 sustained
at 230 W), int8 291.5 TOPS, device copy 1,147 GB/s, pinned host copies 8x pageable; Qwen3.6-35B-A3B QLoRA fits
one 32 GB card with per-expert NF4 (20 GiB) and trains at 400+ tok/s at 16k; llama.cpp SYCL keeps 77% generation
speed at 32k context; Vulkan is faster for prompts, SYCL for generation; llama.cpp scales concurrent MoE requests
poorly (1.45x at 4), vLLM XPU better from 8 users; long runs were stable (2.6 h training, 0 errors, 79 C max).
