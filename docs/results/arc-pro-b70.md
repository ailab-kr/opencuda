# Results on an Intel Arc Pro B70

**English** · [한국어](arc-pro-b70.ko.md) · day log: [2026-11-28](arc-pro-b70-log-2026-11-28.md) · **[final report, 2026-12-03](arc-pro-b70-final.md)**

What unmodified CUDA programs do on an Intel Arc Pro B70 with OpenGPU's
SPIR-V path (`ocu-nvcc --ocu-target=spirv`), measured 2026-11-27/28. Every
number here was measured on the machine below; where a result is partial
or a run is still going, it says so.

## Machine and software

| | |
|---|---|
| GPU | Intel Arc Pro B70, 32 GB (OpenCL reports 256 compute units, 30.3 GiB) |
| Driver | Intel compute-runtime (NEO) 26.35.39758.21, IGC 2.41.16 (IGC 2.42 where noted) |
| Host | Intel Xeon Silver 4510, 61 GB, Ubuntu 26.04.1, Linux 7.0.0-30 |
| OpenGPU | `main` (the HeCBench run: commit 4f9930a); Clang/LLVM 23.1.6 for the device code |
| Compared with | chipStar 1.3.0 (`cucc`), the other open CUDA-on-Intel toolchain |

The GPU is shared with other work, so each measurement ran with nothing else on it.

## HeCBench: every CUDA program, OpenGPU against chipStar

[HeCBench](https://github.com/zjin-lcf/HeCBench) (commit 4426c9f) has 570
`*-cuda` programs. Each one is built and run **unmodified** by both
toolchains under the same rules (`tools/bench/hecbench_compare.sh`, summary
by `tools/bench/hecbench_summary.py`):

- `make` with the toolchain's compiler (300 s limit), then `make run` twice
  (180 s limit each); the second run is the one timed.
- Status: `build_fail`, `timeout`, `crash` (non-zero exit), `fail` (the
  program printed FAIL), `pass` (it printed PASS), `ran` (it finished and
  printed neither: many HeCBench programs only print timings or a checksum).
- `no_data`: the program stopped because its input files are not in the
  repository (HeCBench keeps large inputs elsewhere). This says nothing about
  either toolchain and is counted apart.

The run used the OpenGPU toolkit as it was at its start (commit 4f9930a)
for every program, so that all of them are measured with one toolkit.

**All 570 programs (run finished 2026-11-28 04:29 UTC):**

| status | OpenGPU | chipStar 1.3.0 |
|---|---|---|
| pass | **205** | 161 |
| ran | 118 | 111 |
| fail | 18 | 9 |
| crash | 25 | 18 |
| timeout | 16 | 15 |
| build_fail | **153** | 228 |
| no_data | 35 | 28 |

- Programs that run to the end (pass or ran): **OpenGPU 323, chipStar 272**.
  Both: 251; only OpenGPU: 72; only chipStar: 21.
- Speed where both run to the end (246 programs above 0.05 s): the geometric
  mean of chipStar time / OpenGPU time is 0.98 (above 1: OpenGPU faster).
  OpenGPU is more than 10% faster on 71, more than 10% slower on 89, within
  10% on 86. This is the toolkit at the start of the run; see the next two
  sections for what changed since.
### Output cross-check

Status words are what each program prints about itself; 118 OpenGPU
programs print neither PASS nor FAIL. `tools/bench/hecbench_xcheck.py`
compares the numbers two runs printed, timings left out. Over the 252
programs both toolchains ran to the end, OpenGPU's output and chipStar's
agree on 221 and 10 print no numbers to compare; of the 21 others most
differ in timings the filter did not catch, random results or rounding.
Two are OpenGPU errors:

- segsort-cuda: OpenGPU's run printed `[NOT PASSED] checking keys: #err =
  11360688 (33.86% #nnz)`; the status rule read the `PASSED` in it as a pass.
  It is counted as `fail` above (it was `pass` before this check), and the
  rule now takes `NOT PASS` for a failure.
- lrn-cuda: the checksums differ (forward 0.0025 against 0.005, backward 0
  against 0.500008).

Both were compiler problems, now worked around (`main`, same GPU):

- segsort-cuda: LLVM 23's SPIR-V back end gives a constant
  `getelementptr (i8, @shared_array, byte offset)` used directly by an
  instruction as an access chain over the use's element type with the byte
  offset as index, so the bin kernel's histogram atomics landed four times
  too far. cu2spv now turns those operands into instructions; segsort-cuda
  passes all three checks.
- lrn-cuda: IGC 2.41 compiled the 64-bit division shortcut wrongly in the
  form `lshr` then `== 0`; with one unsigned compare instead, both checksums
  match the CPU path's and chipStar's (0.005000, 0.500008).
### Performance work after the run

Measured on the same GPU as same-session A/B runs (the setting on and off),
`make run` timed as in the run. Both changes are on `main`.

**Device memory as Intel USM device allocations** (`cudaMalloc`; before:
coarse-grained SVM buffers; `OCU_OPENCL_DEVICE_USM=0` gives the old
behaviour). The B70 reaches about twice the bandwidth with them:

| | before | now | chipStar |
|---|---|---|---|
| BabelStream Copy (GB/s) | 547 | 906 | 891 |
| BabelStream Triad (GB/s) | 535 | 1101 | 1114 |
| divergence-cuda (s) | 38.4 | **1.2** | 1.34 |
| collision-cuda (s) | 33.9 | 2.4 | build_fail |
| nonzero-cuda (s) | 65.8 | 39.6 | |
| memtest-cuda (s) | 53.9 | 25.3 | |
| perlin-cuda (s) | 18.2 | 12.5 | |
| streamOrderedAllocation-cuda (s) | 41.4 | 28.2 | |

divergence-cuda was the program with the largest gap in the run (28.8x
slower than chipStar): it allocates and frees five buffers per iteration.

**`-use_fast_math`** now does on the SPIR-V path what nvcc documents (single-precision
`expf`, `sinf`, `powf` ... become their intrinsics); before, the flag did
not reach the device compiler. 17 HeCBench programs that use it and ran all
still pass; aidw-cuda 50.7 -> 8.9 s, minkowski-cuda 27.4 -> 20.6 s (chipStar
23.2 s), aobench-cuda 0.08 -> 0.05 s, the others unchanged.

**binary16 on the device**: float -> half and `__hfma` now use the device's
own binary16 operations instead of double and 64-bit integer emulation (same
bits; half -> float stays integer code, see the runtime card for why).
llama.cpp pp512 11,339 / 11,474 -> 14,726 / 14,247 t/s, tg128 245 / 241 ->
258 / 256 t/s (alternating rounds); nlll-cuda 1.47 -> 0.62 s, fma-cuda 10.05 ->
8.20 s, gelu-cuda 7.71 -> 6.52 s; test-backend-ops all pass.
Measured and not taken: IGC's built-in math functions exceed the CUDA Math
API error bounds (expf 2.54 ulp, sin 3.38 ulp, tanhf 4.84 ulp against 2, 2,
2) and are mostly slower than OpenGPU's own.
### Programs fixed by later commits

The run measures every program with the toolkit as it was at its start.
Later commits on this branch, checked on the same GPU with the same
`make run` (one timed run), change these results:

| program | in the run (OpenGPU / chipStar) | toolkit now | what was missing |
|---|---|---|---|
| axpby-cuda | fail / pass | **pass** (39.6 s; chipStar 33.8 s) | kernel arguments over the driver's 2 KB limit |
| cmembench-cuda | fail / pass | **pass** | `cudaMemcpyToSymbol` on the SPIR-V path |
| collision-cuda | crash / build_fail | runs | device variables from the host |
| intrinsics-cast-cuda | build_fail / ran | runs | conversion intrinsics |
| mcmd-cuda | build_fail / ran | runs | double `erf` / `erfc` |
| asyncAllocation-cuda | build_fail / build_fail | **pass** (cudaMallocAsync 215 ms vs cudaMalloc 1592 ms) | stream-ordered allocator |
| ccsd-trpdrv-cuda | build_fail / build_fail | **pass** | `std::chrono` without its header |
| relu-cuda, mlp-cuda, streamOrderedAllocation-cuda, streamUM-cuda, moe-cuda | not run yet (build checks failed with the old toolkit) | **pass** | `__half2` compares, cuBLASLt, memory pools, `cublasDgemv`, `cub::KeyValuePair` |
| qkv-cuda, rayleighBenardConvection-cuda | not run yet | runs | cuBLASLt epilogues, `cublasScopy` |

Correction to the run: 16 HeCBench Makefiles do not pass `EXTRA_CFLAGS` on to the compiler, so their OpenGPU builds were CPU-target builds without GPU kernels (colorwheel-cuda failed that way; built for SPIR-V it passes). The run now also sets `OCU_TARGET=spirv` (ocu-nvcc's default-target variable; chipStar needs no flag) and measures the OpenGPU side of those 16 programs again with the same toolkit.

Where OpenGPU does not build, the main causes are libraries it does not
have yet (Thrust, cuSPARSE, cuSOLVER, cuRAND, cuFFT, NCCL/MPI) and inline
PTX assembly; the per-program first errors are in the run's logs.

## llama.cpp

Unmodified llama.cpp, CUDA backend, qwen3-0.6B Q4_K, `-fa 1`,
`OCU_COMPUTE_CAPABILITY=7.0`, `llama-bench -p 512 -n 128 -r 3`, two
alternating rounds:

| | pp512 (t/s) | tg128 (t/s) |
|---|---|---|
| OpenGPU, this branch | 11,521 / 11,555 | 245.4 / 244.6 |
| OpenGPU, toolkit before the night's changes (same session) | 11,512 / 11,221 | 246.7 / 251.8 |
| llama.cpp's SYCL backend (reference, measured 2026-11-27 on this machine) | 25,964 | 403 |

`test-backend-ops -b CUDA0` with the same build: SOFT_MAX 215/215, RMS_NORM
121/121, MUL_MAT 2724/2724, GET_ROWS 228/228, CPY 286/286, ROPE 514/514,
ADD 173/173, MUL 143/143, SUM_ROWS 11/11, SUM 10/10, ARGMAX 7/7, ARGSORT
98/98, FLASH_ATTN_EXT with head size 128 859/859. FlashAttention builds with a Clang carrying the fix
proposed upstream (llvm/llvm-project#246644, `compiler/spirv/clang-hipspv-kernel-address.patch`).
Over all FLASH_ATTN_EXT cases, 4178/4370 pass with IGC 2.41; the 192 others
were traced to IGC 2.41's automatic large-register-file mode (the cases
checked with IGC 2.42 compile correctly; forcing 256 registers per thread
still fails some, nondeterministically).

### Against the SYCL back end, 2026-12-03

llama.cpp 559afe3 with one llama.cpp change, a matrix-vector launch shape for
code compiled by OpenGPU (two warps and two rows per block instead of four
warps; `experiments/2026-12-03/llama-mmvq-intel-ocu.patch`), FA on,
`OCU_COMPUTE_CAPABILITY=7.0`; SYCL with FA off (its faster setting here);
`llama-bench -p 512 -n 128 -r 5`, two alternating rounds:

| model | OpenGPU pp512 | SYCL pp512 | OpenGPU tg128 | SYCL tg128 |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 1,848 / 1,850 | 2,402 / 2,386 | 99.4 / 99.5 | 97.8 / 96.8 |
| Inkling-2-Mini Q4_K_M | 551 / 552 | 414 / 415 | 49.9 / 49.9 | 46.6 / 47.2 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 1,318 / 1,324 | 3,194 / 3,184 | 98.3 / 98.3 | 105.9 / 106.1 |
| Qwen3-0.6B Q8_0 | 14,245 / 14,253 | 17,907 / 18,932 | 286.8 / 284.4 | 398.7 / 399.3 |

The launch shape alone takes Qwen3.6 IQ3_S generation from 80.4 to 99.6 t/s
and Inkling from 44.9 to 50.0; MUL_MAT 2815/2815 and MUL_MAT_ID 1097/1097 pass
with it. What is left: the q4_K MoE product for long prompts (MMQ), and the
host's cost per kernel launch (3.6 us, about 560 launches per token), which
bounds the small model. Details, the other things tried and the scripts:
[experiments/2026-12-03](experiments/2026-12-03/README.md).

## Runtime and library tests on the GPU

Written for OpenGPU, run on the B70 (SPIR-V path): symbol copies
(`rt_symbols` 32/32), managed memory (`rt_managed` 45/45), page-locked host
memory used by kernels (`rt_pinned_mapped` 21/21), memory API (`rt_mem`
49/49), warp shuffles and votes with short last warps (`rt_warp_lang`
346/346), `__half2` comparisons (`rt_half2_cmp` 7073/7073), conversion and
math intrinsics (`rt_math_ext_gpu` 71/71), double erf / erfc (`rt_erf_gpu`:
at most 0.58 / 3.25 ulp, documented bounds 2 / 5), large kernel arguments
(`rt_big_args` 8/8), memory pools (`rt_mempool` 275/275), CUB pairs and
iterators (`rt_cub_kvp` 120/120, `rt_cub_iter` 13/13), cuBLAS accuracy
(`cublas_accuracy` 1959/1959, int8 GEMM exact), cuBLASLt
(`cublaslt_matmul` 101/101), cuBLAS level 1 / 2 (`cublas_level1` 301/301).
The CPU path suite (`ctest`) passes 209/209.

## Known limits

GPU incidents on this machine (two Intel driver defects), their evidence and the rules we follow: [arc-pro-b70-incidents.md](arc-pro-b70-incidents.md).

- A kernel waiting on a flag the host sets in page-locked memory may not see
  the write (it did once per process in our tests, not reliably). Programs
  that hand off work between host and a running kernel through host memory
  can hang on this path.
- Relocatable device code (`-dc` / `-rdc`: device functions and variables
  shared between files) is not linked on this path (HeCBench egs-cuda,
  fresnel-cuda; 11 HeCBench programs build this way).
- No Thrust, cuSPARSE, cuSOLVER, cuRAND, cuFFT, CUDA graphs, inline PTX.
- Token generation in llama.cpp is ~60% of the SYCL backend's speed; SYCL
  uses Intel-specific weight layouts that a CUDA compatibility layer does
  not reproduce.
- The tests were written by the same people (and AI sessions) as the code.
  Independent review is welcome.
