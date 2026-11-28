# Files from the Arc Pro B70 server, 2026-11-28

Kept here before the server's working folders were cleaned up: what existed
only on that machine and is needed to see how the published B70 numbers
were produced. Account paths are written `~`, and the machine's host name
`<host>`.

| folder | what |
|---|---|
| `toolchain-builds/` | how the comparison toolchains were built there: chipStar 1.3.0 with LLVM 20.1.8 or with LLVM 23.1.6 (`build_chipstar*.sh`, `build_llvm_chipstar.sh`), the SPIRV-LLVM-Translator for LLVM 22 (`build_tr22.sh`), a CMake shim for zstd, and the logs of those builds |
| `hecbench-scripts/` | the scripts the HeCBench runs used on the machine: `hec_full.sh` (the full run; `.before-ocu-target` the version before `OCU_TARGET=spirv`), `hec_rerun.sh`, `hec_run.sh` / `hec_some.sh` (earlier partial runs), `sweep*.sh` (build-only sweeps of all programs), `classify.py`, `hec_summary.py` (the server copy of `tools/bench/hecbench_summary.py`), `va.cu`. `tools/bench/hecbench_compare.sh` on main is the maintained version, with the GPU-fault guards these lack |
| `hecbench-extra-results/` | earlier partial result tables (`results.csv`, `blas.csv`, `gmm.csv`, `omp.csv`, `seg.csv`), the rerun's program list, and the full run's table before each of its two corrections |
| `logs/hecbench-b70-logs-2026-11-28.tar.gz` | per-program build and run logs of the full run (OpenCuda `ocu`, chipStar `chip`) and of the incomplete rerun (`ocu_new`) |

The final tables are in [../hecbench-b70-2026-11-28](../hecbench-b70-2026-11-28/).
Do not run the HeCBench scripts on a shared GPU as they are: see the day
log's section 8.
