# Experiment scripts and results, 2026-12-03 (exp 10: closing the gap to SYCL)

One night of llama.cpp work on the Intel Arc Pro B70 (Linux 7.0 xe, compute-runtime
26.35, oneAPI 2026.2), comparing llama.cpp's CUDA back end through OpenCuda with
llama.cpp's SYCL back end on the same machine. The scripts were run by hand and
assume that machine's layout (`~/llama-ocu-src` llama.cpp 559afe3, `~/llama-scale`
the SYCL build, models under `~/night`, `~/exp1`, `~/exp8`); they are kept as a
record of what was measured, not as tools. One GPU job ran at a time, and every
script stops at the first device fault record (none appeared).

Models: Qwen3-0.6B Q8_0 ("q06"), Qwen3.6-35B-A3B UD-IQ3_S and UD-Q4_K_XL (MoE),
Inkling-2-Mini Q4_K_M (MoE). OpenCuda builds use `OCU_COMPUTE_CAPABILITY=7.0`,
`CMAKE_CUDA_ARCHITECTURES=61`.

## Main result: llama.cpp's matrix-vector launch shape

Token generation spends 25-60 % of its GPU time in `mul_mat_vec_q` (mmvq). llama.cpp
picks the number of warps per block and rows per block from a per-architecture
table; through OpenCuda both the host and the device side pick GENERIC (4 warps
for one column). Forcing each table, then custom shapes (`exp10_mv.sh`,
`exp10_mv2.sh`, `exp10_mvb.sh`), tg128 t/s, FA on, `-r 3`:

| mmvq shape | q06 | Qwen3.6 IQ3_S | Inkling Q4_K_M | Qwen3.6 Q4_K_XL |
|---|---|---|---|---|
| GENERIC (today) | 269.9 | 80.4 | 44.9 | 82.8 |
| ORIN | 273.1 | 85.2 | 45.3 | 85.0 |
| RDNA4 | 220.0 | 75.2 | 38.6 | 66.6 |
| TURING | 270.1 | 85.9 | 47.6 | 89.8 |
| GCN | 291.7 | 96.0 | 48.3 | 94.0 |
| c2122 (chosen) | 287.2 | **99.6** | **50.0** | **98.3** |
| c1111 | 281.7 | 99.7 | 46.4 ± 4.4 | 97.0 |
| c1121 | 272.5 | 99.2 | 50.7 | 98.1 |
| c2211 | 292.1 | 96.3 | 48.3 | 94.0 |
| SYCL back end (`exp10_fa.sh`, FA off) | 399.5 | 98.3 | 47.1 | — |

`cABCDE`: A, B, C warps per block for 1, 2-4 and 5-8 columns; D, E rows per block
for 1 and 2-8 columns. Fewer warps per block (fewer cross-warp reductions through
shared memory) is what helps on this GPU; two rows per block for one column
helps the MoE models further. `llama-mmvq-intel-ocu.patch` (made by
`mk_mmvq_patch.py`) adds this shape to llama.cpp as its own table, chosen when the
code is compiled by OpenCuda (`OCU_SPIRV_PATH` in the device pass,
`OCU_OPENCL_HOST_PASS` in the host pass). The confirming run (`exp10_confirm.sh`)
is in the next section.

## Confirming run

(`exp10_confirm.sh` and `exp10_confirm2.sh`: pristine 559afe3 + the patch only, FA
on; `test-backend-ops` MUL_MAT and MUL_MAT_ID; then pp512 and tg128 with `-r 5`,
OpenCuda and SYCL alternating for two rounds, SYCL with FA off, its faster setting
here.)

Correctness with the patch: MUL_MAT 2815/2815, MUL_MAT_ID 1097/1097.

| model | OpenCuda pp512 | SYCL pp512 | OpenCuda tg128 | SYCL tg128 | tg, OpenCuda / SYCL |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 1,848 / 1,850 | 2,402 / 2,386 | 99.4 / 99.5 | 97.8 / 96.8 | **1.02** |
| Inkling-2-Mini Q4_K_M | 551 / 552 | 414 / 415 | 49.9 / 49.9 | 46.6 / 47.2 | **1.06** |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 1,318 / 1,324 | 3,194 / 3,184 | 98.3 / 98.3 | 105.9 / 106.1 | 0.93 |
| Qwen3-0.6B Q8_0 | 14,245 / 14,253 | 17,907 / 18,932 | 286.8 / 284.4 | 398.7 / 399.3 | 0.72 |

Before the night (FA off, GENERIC mmvq, same toolkit apart from this branch's
fixes): tg 80.6 / 46.1 / 82.8 (FA on) / 288 and pp 1,894 / 486 / — / 14,959 for the
same rows.
Generation is now at or above SYCL on the two larger MoE models in IQ3_S and
Q4_K_M; prompt processing is ahead on Inkling (FlashAttention) and behind on the
Qwen models, most of all with Q4_K_XL (41 %), where the q4_K MoE matrix product
(MMQ, MUL_MAT_ID) is the slow part (5-10 times SYCL's time per op at 256-512
tokens). Qwen3-0.6B is bound by the host's launch cost (below).

## Other things tried

- **FlashAttention** (`exp10_fa.sh`; Clang with llvm/llvm-project#246644 and the
  cu2spv `entry:` label fix): FLASH_ATTN_EXT with head size 128, 881 cases OK, 0
  failed. pp512/tg128 against FA off: Inkling 484 → 561 (SYCL 414) and tg 45.7 →
  44.4; Qwen3.6 IQ3_S 1875 → 1824; q06 11,616 → 12,851 and tg 292 → 271. FA helps
  long prompts on Inkling only. After the 128 cases finished, the process did not
  exit (below).
- **GGML_CUDA_FORCE_CUBLAS** (dequantize, then OpenCuda's XMX GEMM instead of
  MMQ): Inkling pp512 561 → 707, q06 12,851 → 14,205, but Qwen3.6 IQ3_S 1824 → 667
  (its dequantize-to-f16 path is slow). Not used.
- **Register file** (`exp10_grf.sh`): default, 128, 256 and no per-kernel split:
  q4_K / q6_K / iq4_xs matrix-vector times within noise, except 256 registers,
  slower for q4_K and q6_K at one column.
- **Multiprocessor count** reported to llama.cpp (`exp10_mp.sh`, 64-256): pp512
  unchanged.
- **Queue profiling off** (an `OCU_OPENCL_PROFILING=0` experiment, not kept): tg
  unchanged (q06 285 vs 280-283, Qwen3.6 99.4-99.7 both ways).
- **One driver event per 64 launches instead of one per launch** (an
  `OCU_OPENCL_EVENT_EVERY` experiment, not kept): tg unchanged (q06 283.5 / 278.1
  vs 281.6 / 282.3, Qwen3.6 99.7 / 99.6 vs 99.6 / 99.2).
- **Host side** (`exp10_host.sh`): a kernel launch costs 3.6 us on the host (2.5 us
  of it in `clEnqueueNDRangeKernel`); q06 generation makes about 560 launches per
  token, about 2 ms of a 3.5 ms token. This, not the kernels, is what keeps q06 at
  about 70 % of SYCL; CUDA graphs (not implemented in OpenCuda) or a lighter
  submission path would be the way to it.
- **f16 GEMM** (`gbench.cu`): 512 x 4096 x 14336 runs in 0.55 ms (about 110
  TFLOPS) including the split-K reduction. The trace had listed only the
  reduction under the GEMM's name and shown the GEMM as an idle gap; fixed in this
  branch.
- **Per-op comparison** (`test-backend-ops perf`): single-matrix timings for small
  shapes are dominated by the GPU's cache (SYCL's 4096 x 4096 q4_0 at 7 us is 1.3
  TB/s), so they overstate the gaps that show in full models.

## Seen and not resolved

- **Exit-time hang or segfault**: some llama-bench / test-backend-ops runs printed
  their results and then crashed (SIGSEGV) or stopped with every thread waiting
  on a futex, 9 of about 100 runs, all with binaries built that night. Under gdb, with
  a signal handler preloaded, and with an empty driver compiler cache (three cold
  runs) it did not happen again. The working hypothesis is OpenCuda's background
  module builds (`OCU_PREBUILD_THREADS`) still compiling while the process exits;
  not shown yet.
- **`InvalidModule: ... unknown extension 'SPV_KHR_integer_dot_product'`**: printed
  by the driver for one module of the FlashAttention build (Clang/LLVM main), right
  before the hang above. The modules that use `__dp4a` and were built with LLVM 23
  load fine.

## Exp 11 (same day, after the rename to OpenGPU): a dense model, Qwen3.8-27B

Qwen3.8-27B UD-Q4_K_M (dense, 16.6 GB; mostly IQ4_XS, Q5_K, Q4_K, Q6_K weights,
`gguf_tensors.py`), llama-bench tg128, SYCL with FA off:

| step | change | tg128 t/s | of SYCL (24.6) |
|---|---|---|---|
| start | the launch-shape patch above | 14.6 | 0.59 |
| 1 | IQ4 table lookups as plain loads, not `__byte_perm` (llama.cpp) | 21.3 | 0.87 |
| 2 | q4_K / q5_K lanes read 8 contiguous bytes (`mk_q4k_contig.py`, `mk_q5k_contig.py`) | 21.6 | 0.88 |
| 3 | the device's half -> float instruction in the dot products (`__ocu_half2float_native`, `mk_vecdot_native.py` without q6_K's block scale) | 23.4 | 0.95 |

Qwen3.6-35B-A3B IQ3_S with the same patch: tg128 106.5 t/s (SYCL 97.3). Prompt
speed unchanged. MUL_MAT 2815/2815 and MUL_MAT_ID 1097/1097 with each step.
`llama-opengpu-intel.patch` is the whole llama.cpp change (two files, `patch -p0`
in a llama.cpp 559afe3 tree).

How it was found:
- Pure streaming from an OpenGPU kernel reaches 581 GB/s of the card's 608 and a
  hand-written q4_K-like mat-vec 569 GB/s (`bwbench.cu`; random data: constant data
  reads faster than DRAM allows because of Xe2's memory compression). SYCL's
  reordered weight layout gained 1 % in the same kernel, so it was not pursued.
- On the 27B's own shapes (`exp11_shapes.sh`, 30-130 MB, past the cache) llama.cpp's
  q4_K/q5_K/q6_K mat-vec ran at 420-470 GB/s against SYCL's 550-580.
- The ISA of llama.cpp's q4_K kernel had 788 instructions against 370 for the
  hand-written one; the difference was mostly the integer half -> float code with
  branches. The device's own conversion takes q4_K from 107.8 to 92.3 us.
- IGC 2.41 still compiles some kernels wrongly when that conversion is used
  everywhere (q2_K/q3_K/q5_K/q6_K; MUL_MAT 56 failures). In q6_K's mat-vec either of
  its two conversions alone is right, both together are not.

Tried and dropped: weight prefetch in mmvq (per-op 7-9 % faster, model tg unchanged,
Qwen3.6 4 % slower); more rows per block (slower on every model); one 12-byte read
for the K-quant scales (7 % slower); IQ4 lookups by sub-group shuffle (113 GB/s) or a
256-entry pair table (`iq4bench.cu`); a branch-free integer half -> float (right,
no faster).
## Exp 12 (same day): prompt processing of the MoE models

Qwen3.6-35B-A3B UD-Q4_K_XL, pp512 (llama-bench, FA on unless noted; SYCL 3189):

| step | change | pp512 t/s |
|---|---|---|
| start (end of exp 10) | | 1321 |
| exp 11's mat-vec work (FA builds, same patch) | | 1998 |
| 1 | OpenGPU: square f32 GEMM tiles (the MoE router GEMM 893 -> 69 us; `sgbench.cu`) | 2133 |
| 2 | OpenGPU `ocublasGemmGroupedQ4K` for Q4_K experts (XMX, `q4k_moe_proto.c` then the backend) | 2376 |
| 3 | `ocublasGemmGroupedQ5K` for the Q5_K down experts | 2709 |
| 3, FA off | | 2823 (0.89 of SYCL) |

Inkling-2-Mini Q4_K_M: 985 -> 1182 t/s (SYCL 414).

Qwen3.6-35B-A3B UD-IQ3_S (IQ2_S gate/up experts, IQ3_S down): with `ocublasGemmGroupedIQ2S` /
`IQ3S` (the same kernel taking values from GGML's codebooks, passed after idx) pp512 2035 -> 2543
t/s FA off, 1976 -> 2447 FA on: **1.06x SYCL (2394)**. Per call (test-backend-ops shapes above):
IQ3_S gate/up 1378 -> 1197 us, down 1384 -> 901; IQ2_S gate/up 876, down 621 (`exp12_iq.sh`).
MUL_MAT_ID 1097/1097 with the grouped products. `llama-opengpu-intel.patch` now
holds every llama.cpp change (mmvq.cu, vecdotq.cuh, mmq.cu; `mk_q4k_moe_llama.py`
the MoE part).

The grouped product per call, the same shapes in llama.cpp's test-backend-ops (256
experts, 8 used, 512 tokens):

| | llama.cpp MMQ via OpenGPU | grouped XMX | SYCL |
|---|---|---|---|
| Q4_K gate/up (2048 -> 512) | 1067 us | 663 | 828 |
| Q4_K down (512 -> 2048) | 1003 | 569 | 643 |
| Q5_K gate/up | 1334 | 768 | 1164 |
| Q5_K down | 1251 | 682 | 686 |

How the kernel got there (`q4k_moe_proto.c`, standalone OpenCL; the same shapes):
first form 586 us; 2D block reads of A and half2 dequantisation 523; sharing A
through local memory or two column blocks per sub-group did not help (spills);
in llama.cpp the expert sizes vary (some experts get many tokens), and spreading
each expert's rows over eight work-groups took the in-model call from 878 to 464 us.
Left in a pass of 512 tokens: gated delta-net 22.5 ms (SYCL about 17.5), q8_0
weights dequantised to f16 before each GEMM 20.7 ms, FlashAttention 17 ms.
## Exp 13 (same day): q8_0 weights without the f16 copy

llama.cpp's batch product for q8_0 weights dequantised the whole matrix to f16 first
(`dequantize_block_q8_0_f16`, 494 calls in a pp512 pass of Qwen3.6-35B-A3B
UD-Q4_K_XL, 40-150 us each). `ocublasGemmQ8` dequantises inside the XMX GEMM
(`q8_kernel.cl` / `q8_proto.c` the prototype; the 256-register mode and warm clocks
matter: without them the same kernel measured 6-10 TFLOPS). `mk_q8_llama.py` routes
q8_0 x batch through it when the product has at least 32 work-groups.

| | pp512 t/s |
|---|---|
| Qwen3.6 UD-Q4_K_XL, before (FA off) | 2830 |
| with `ocublasGemmQ8` | **3034** (SYCL 3189) |
| Qwen3.6 UD-IQ3_S | 2540 -> 2545 (no q8_0 matrices of that size) |
| Qwen3.8-27B UD-Q4_K_M | 689 -> 689 (its only q8_0 matrix, N 48, stays on the f16 GEMM) |

The 27B trace points at the next step: its batch products dequantise IQ4_XS, Q5_K and
Q4_K weights to f16 first (1174 / 512 / 510 us per call, about as long as the GEMMs
themselves).
## Exp 14 (same day): the same for Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL

`qx_kernel.cl`: one loader per format (16 consecutive values of a weight row to
binary16), the rest of the q8 kernel unchanged; `ocublasGemmQuant`;
`mk_q8_llama.py` now routes all six formats (`exp14_qx.sh`).

| pp512 (FA off) | before | in-GEMM dequantisation | SYCL |
|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M | 691 | **890** | 773 (1.15x) |
| Qwen3.6-35B-A3B UD-IQ3_S | 2545 | **2666** | 2394 (1.11x) |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 3034 | 3054 | 3189 (0.96x) |
| Inkling-2-Mini Q4_K_M | 958 | 986 | 414 |

Still slower than the f16 GEMM alone on the large 27B shapes (IQ4_XS N 17408 K 5120
1447 us vs 989; N 5120 K 17408 1955 vs 1046 with split-K): 80 or 272 work-groups of
64 x 512 leave the last wave mostly empty. Next: split-K and smaller tiles there.
Split-K for the quantised GEMM (`exp15_sk.sh`): with 80 work-groups and K 17408 (the 27B's down
projection) the last wave was mostly empty; four K slices plus a reduction: 1955 -> 1434 + 145 us.
Only for K >= 8192 (Qwen3.6's K 4096 products got 3% slower split). Qwen3.8-27B pp512 890 -> **917**
(SYCL 773: 1.19x); Qwen3.6 UD-Q4_K_XL 3057, UD-IQ3_S 2637 (unchanged within noise).

## Exp 17-18 (same day): every llama.cpp operator, and training

`exp17_full.sh`: test-backend-ops (eval mode) for each of llama.cpp's operators on the
OpenGPU build: **all 119 operators that have tests pass**. The one failure is SLEEP
(a debugging operator): its kernel reads PTX `%globaltimer` by inline assembly, which
the SPIR-V path cannot compile (and SPIR-V device code has no `clock64()` either; the
B70's driver advertises no kernel clock extension). Known gap.

Training (`exp18_train.sh`, `exp18b_train.sh`): llama.cpp's `llama-finetune` (full
fine-tuning, AdamW) of Qwen3-0.6B in F32 (converted from the published HF weights),
context 512, one epoch over 400 KB of llama.cpp's own documentation:

| | OpenGPU | SYCL |
|---|---|---|
| train loss / accuracy | 3.987 / 37.30% | 3.994 / 37.19% (second run 3.934 / 38.15%) |
| epoch time | 2:49 | 2:48 - 3:06 |
| runs repeat bit for bit | yes | no |

Forward results of the untrained F32 model agree (perplexity 14.6850 vs 14.6825 over 40
chunks), and a fine-tuned model evaluates the same on both backends (130.645 vs
130.648). The validation loss of the trained models differs (6.35 vs 5.77-5.85), but this
recipe is unstable on both backends (both fine-tuned models score far worse on the
training text than the original, 99-131 vs 14.7, and SYCL's two runs differ), so it is
not a correctness signal. The check that is: `test-backend-ops grad` (backward passes
against numerical gradients) passes everything on OpenGPU except EXPM1 and SOFTPLUS
(negative inputs), which fail the same way on the CPU and SYCL backends (ggml's
gradients, not the device); the run stops at REGLU, which ggml has no backward pass for.

Two things that did not help (kept for the record): software-pipelining the gated
delta-net's token loop (`mk_gdn_llama.py`: 755 -> 1233 us, register pressure; 2 or 8
columns per warp instead of 4: 1099 / 912 us), and, for small-model generation, dropping
the per-launch event (`OCU_OPENCL_LAZY_EVENTS`; `launch_lat.c`: the GPU itself starts
dependent kernels 0.3 us apart; generation is GPU-bound, 271 kernels a token on
Qwen3-0.6B).

## Exp 19 (same day): clock64() on the SPIR-V path; SLEEP

`clk_probe.cu`: the B70's driver runs SPIR-V OpReadClockKHR (SPV_KHR_shader_clock, not advertised as an
OpenCL extension); device and sub-group scope read the same counter, about 2.6 G ticks/s (core cycles). OpenGPU
now declares `clock64()` (SPIR-V: OpReadClockKHR; CPU path: the host's steady clock in ns) and cu2spv
enables the extension (`tests/runtime/rt_clock.cu`). With llama.cpp's SLEEP kernel reading it in place of PTX
`%globaltimer` (cycles / 4 as nanoseconds: at least the requested time for clocks up to 4 GHz; in
`llama-opengpu-intel.patch`, now the full diff: mmvq.cu, vecdotq.cuh, mmq.cu, ggml-cuda.cu, sleep.cu), SLEEP passes
3/3: every llama.cpp operator with tests runs on OpenGPU.

## Exp 20-21 (same day): the MoE row sort; Q6_K experts

Before each grouped product llama.cpp's `mm_ids_helper` sorted the (token, expert)
pairs (63 us a call, 114 calls in a pp512 pass of Qwen3.6-35B-A3B) and a global-atomic
count gave the per-expert bounds (25 us). `mk_q4k_moe_llama.py` now does it with three
small kernels: a per-block histogram in local memory, a scan in one 1024-thread
work-group (a single-thread scan took 33 us), and a scatter by atomic cursors (21 us).
Rows of one expert may come in any order: each output row is computed on its own, so the
results do not change (MUL_MAT_ID 1097/1097).

| pp512 (FA off) | before | now | SYCL |
|---|---|---|---|
| Qwen3.6 UD-Q4_K_XL | 3052 | **3187** | 3189 (1.00x) |
| Qwen3.6 UD-IQ3_S | 2652 | **2685-2730** | 2394 (1.12-1.14x) |
| Inkling-2-Mini | 987 | 985 | 414 |

A grouped kernel for the few Q6_K expert matrices (`q6k_grouped_rejected.patch`, the
byte-load IQ kernel with a Q6_K branch) was correct but twice as slow as llama.cpp's MMQ
(2742 vs 1317 us; 210-byte blocks are only 2-byte aligned): not used.
## Exp 22-24 (same day): token generation, attempts that lost

All kept as scripts, none used (27B tg128 stays 23.4 t/s, 95% of SYCL; per matrix-vector
product the gap to SYCL is Q4_K +7%, Q5_K +6-9%, IQ4_XS +7-14%, Q6_K +23%):

- `mk_iq4sel_llama.py`: IQ4_NL / IQ4_XS table lookups by selects on four constants instead
  of byte loads: no change per product, 27B tg 23.4 -> 23.0.
- `mk_b2_llama.py`: `get_int_b2` (2-byte aligned blocks: q6_K, q8_0, q4_0, ...) as one
  4-byte load: the driver splits it into bytes, 3x slower (q6_K 157 -> 474 us).
- `mk_favec_llama.py`: the vector FlashAttention kernel for one or two query rows: 45.7 ->
  136.8 us a call on the 27B, slower everywhere.

## Exp 25 (same day): three more architectures

Gemma-3-1B, Llama-3.2-1B, LFM2-1.2B (hybrid convolution), Q4_K_M from Hugging Face
(`exp25_compat.sh`): all run, perplexity over 20 chunks of the docs text equal to SYCL's
to four digits (20.7050 / 20.7065, 17.0593 / 17.0598, 13.4648 / 13.4643). Speed against
SYCL (pp512 / tg128): Gemma 68% / 1.65x, Llama 72% / 89%, LFM2 82% / 92%. With FA on and
long prompts the gap was large (Llama pp4096 8218 vs 18999 t/s): llama.cpp's tile
FlashAttention ran at 2.4 TFLOPS (890 us of 33 ms per pp512 pass).

## Exp 26 (same day): FlashAttention on XMX

`OCU_OP_ATTENTION` / `ocublasAttentionF16` (OpenGPU), prototype `fa_kernel.cl` /
`fa_proto.c`; llama.cpp routes FLASH_ATTN_EXT with 16 or more query rows to it
(`mk_fa_llama.py`). FLASH_ATTN_EXT 4465/4465, perplexity unchanged.

| prompt t/s, FA on | before | XMX attention | SYCL |
|---|---|---|---|
| Llama-3.2-1B pp512 / pp4096 | 14212 / 8218 | **18496 / 16554** | 20977 / 18999 |
| Gemma-3-1B pp512 / pp4096 | 10794 / - | 11322 / 11642 | 15982 / - |
| Qwen3.6 UD-Q4_K_XL pp512 / pp4096 | 3037 / 2472 | **3263 / 3089** | 3236 / 3224 |
| Qwen3.8-27B pp512 / pp4096 | - | 930 / 883 | - |

Standalone (causal, 512 queries): D 64 x 512 keys 114 us (tile kernel 890); D 128 x 4096
keys 26.7 TFLOPS; D 256 runs short of registers (2.3-4.4 ms at 4096 keys): next.
Register file by head size (`fa_proto.c`, `GRF128=1`): D 64 runs faster with the default 128 registers (more threads:
942 -> 690 us at 512 x 4096 keys), D 128 needs 256 (619 vs 1104 us), D 256 the same either way; four sub-groups
per work-group slightly better than eight. Re-reading Q from L1 per key block instead of holding it (`QRELOAD`)
halved D 256's speed. In llama.cpp: Llama-3.2-1B pp512 / pp4096 with FA **19456 / 17908** t/s (SYCL 20977 / 18999).

Head size 256 (`DSPLIT`): two work-groups share the head dimension of O for the same rows (each recomputes
S, so a thread holds half of O): 512 x 4096 keys, 16 heads 2311 -> 1762 us, 24 heads 4405 -> 2714 us (D 128 is
faster unsplit). With FA on: Qwen3.8-27B pp512 / pp4096 **930 / 900** t/s (SYCL 778 / 780), Qwen3.6 UD-Q4_K_XL
3275 / 3104 (SYCL 3236 / 3224), Gemma-3-1B 12065 / 12462 (SYCL 15363 / 16619).

## Exp 27 (same day): q4_0, q4_1, q5_0, q5_1 inside the GEMM

Gemma-3-1B's gate / up projections are q5_0, which llama.cpp dequantised to f16 before each batch GEMM. The
quantised GEMM now has loaders for the four legacy 32-value formats (`qx_kernel.cl`, `mk_q8_llama.py`). Gemma-3-1B
with FA on: pp512 / pp4096 12065 / 12462 -> **14831 / 15329** t/s (SYCL 15363 / 16619); MUL_MAT 2815/2815.

## Exp 28 (same day): long-context generation; q8_0 matrix-vector loads

Generation with 8192 tokens of context (tg64, FA on; OpenGPU / SYCL): Qwen3.8-27B 19.7 / 20.7, Qwen3.6 UD-Q4_K_XL
89.6 / 91.6, Llama-3.2-1B 272.4 / 249.2 -- the gap does not grow with the context (decode attention is not it).

In Qwen3.6 UD-Q4_K_XL's token generation the q8_0 matrix-vector products (attention, shared experts) ran at about
320 GB/s: q8_0's 34-byte blocks are 2-byte aligned, so `get_int_b2` read each word as two 2-byte loads.
`mk_q8dw_llama.py`: q8_0's two words per call from three 4-byte aligned loads and a shift. q8_0 17408 x 5120
mat-vec 189.6 -> 171.4 us; tg128: Qwen3.6 UD-Q4_K_XL 101.5 -> **105.8** (SYCL 106.0), Qwen3-0.6B (q8_0) 282 ->
**307**, Gemma-3-1B 245 -> 252, Qwen3.8-27B unchanged (23.4). MUL_MAT 2815/2815, MUL_MAT_ID 1097/1097.
The same for every 2-byte aligned format (`mk_b2dw_llama.py`): `get_int_b2` as one 4-byte aligned load, or two and a
shift when the word sits at 2 mod 4. Q6_K 17408 x 5120 mat-vec 157 -> 145 us; tg128 Qwen3.6 UD-IQ3_S 106.6 -> **109.1**
(SYCL 97.3), Llama-3.2-1B 394.8 -> **408.1** (SYCL 435.9), Qwen3.8-27B 23.3 -> 23.5. MUL_MAT 2815/2815, MUL_MAT_ID 1097/1097.

## Exp 30 (same day): the mat-vec launch shape again

With everything above in place, warps per block (NW) x rows per block (RPB) for one column (`exp30_mv.sh`; tg64 t/s,
Qwen3.8-27B / Llama-3.2-1B / Qwen3.6 UD-IQ3_S): 2x2 (the shape since exp 10) 23.5 / 408 / 109.1; 1x2 22.3 / 400.5 / 108.5;
4x2 22.4 / 377.8 / 95.1; 2x1 24.0 / 394.0 / 105.8; 2x4 21.6 / 386.3 / 101.6; 4x4 21.8 / 386.7 / 91.6; **1x1 24.5 / 410.5 /
108.1**. `llama-opengpu-intel.patch` now has 1x1 (27B at SYCL's 24.6). This was the last experiment on the B70; the
summary is [arc-pro-b70-final.md](../../arc-pro-b70-final.md).
