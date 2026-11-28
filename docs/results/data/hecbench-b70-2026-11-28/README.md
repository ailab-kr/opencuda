# HeCBench raw results, Arc Pro B70, 2026-11-27/28

The data behind the HeCBench tables in [arc-pro-b70.md](../../arc-pro-b70.md).

| file | what |
|---|---|
| `results_full.csv` | the full run: every `*-cuda` program, OpenCuda (`ocu`, toolkit 4f9930a) and chipStar 1.3.0 (`chip`); `bench,tool,status,seconds` (seconds: the second, timed `make run`). segsort-cuda's OpenCuda row reads `fail`: its log says `[NOT PASSED]`, which the status rule of the time took for a pass (corrected 2026-11-28; see the notes) |
| `RUN_NOTES.txt` | the full run's notes: pauses for GPU checks, the `OCU_TARGET=spirv` correction for 16 programs, the segsort correction |
| `results_rerun.csv` | the OpenCuda side again with the toolkit of 2026-11-28 (tool `ocu_new`); **incomplete**: 79 of 417 programs, those that failed in the full run first, stopped after the GPU incident of 2026-11-28 (see the [day log](../../arc-pro-b70-log-2026-11-28.md), section 8). Not comparable with the full run |
| `RERUN_NOTES.txt` | the rerun's notes |

Status values: `pass`, `ran` (finished, printed neither PASS nor FAIL), `fail`,
`crash`, `timeout`, `build_fail`. Rules: `tools/bench/hecbench_compare.sh`;
summary: `tools/bench/hecbench_summary.py`; output comparison:
`tools/bench/hecbench_xcheck.py`. Per-program logs are not kept in the
repository.
