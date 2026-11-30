# GPU incidents on the Intel Arc Pro B70 and what they taught us
[한국어](arc-pro-b70-incidents.ko.md)

The B70 used for the [results](arc-pro-b70.md) is a shared machine: other work runs on the same GPU. Between 2026-11-28 and 2026-12-01 our experiments ran into two Intel driver defects. This page records what happened, the evidence, what OpenCuda changed, and the rules we now follow. Times are UTC.

| | |
|---|---|
| GPU | Intel Arc Pro B70 (Battlemage G31), 32 GB, PCIe 5.0 x16 |
| Kernel driver | Linux 7.0.0-30, `xe`, GuC 70.58.0, `wedged_mode` 1 (default) |
| User-mode driver | compute-runtime 26.35.39758.21 (Level Zero 1.34.0, OpenCL), IGC 2.41.16 |

## The incidents

| When (UTC) | Trigger | What the GPU did | Recovery |
|---|---|---|---|
| 2026-11-28 | HeCBench batch run through OpenCuda; failing programs were re-run every 2-3 minutes | Page faults from translated kernels, 5,497 GPU resets in about two hours; other work on the GPU failed | Driver reset by the machine's administrator |
| 2026-11-30 04:43 | One run of btree-cuda (OpenCuda) | 62 page faults, then the driver's own copy jobs timed out 657 times and the GT was reset 438 times without recovering ([#10](https://github.com/ailab-kr/opencuda/issues/10)) | Driver reload, about two hours later |
| 2026-11-30 13:20, 13:52, 14:00 | PyTorch XPU training (Qwen3.6-35B-A3B QLoRA, 32k tokens, `save_on_cpu`), no OpenCuda | Copy engine jumped into an unmapped command-buffer page; the process lost the device ([#11](https://github.com/ailab-kr/opencuda/issues/11)) | Engine reset, automatic |
| 2026-11-30 20:06 | Minimal reproducer, `tools/repro/xpu_vram_exhaustion_copy.py` | Same copy-engine fault within 11 s at ~5 MiB free | Engine reset, automatic |

## Two driver defects

**1. One fault can take the whole GPU down ([#10](https://github.com/ailab-kr/opencuda/issues/10)).** After a page fault in one process, every later process (OpenCuda or PyTorch alike) could allocate a little memory but failed to fill or copy 256 MiB with `UR_RESULT_ERROR_OUT_OF_RESOURCES`. The kernel log shows `Kernel-submitted job timed out` over and over, GT resets that never recover, and `WARNING ... xe_guc_submit.c:1580 at guc_exec_queue_timedout_job`. Only a driver reload (root) helped. Expected: the faulting process is killed and the GPU stays usable.

**2. Copy engine runs into an unmapped command buffer when memory is nearly gone ([#11](https://github.com/ailab-kr/opencuda/issues/11)).** All three device coredumps show the copy engine's last instruction `MI_BATCH_BUFFER_START` (`IPEHR 0x18800101`) with `RING_BBADDR` in a page that is not mapped, read access, PTE level. Command buffers belong to the user-mode driver, so no application address can cause it. The reproducer settles the condition:

| Condition | Result |
|---|---|
| ~37 MiB device memory free, 64 MiB allocations + async copies for 150 s | 26,880 copies, 8,959 clean out-of-memory errors, no fault |
| ~5 MiB free, same loop | Copy-engine fault within 11 s |
| QLoRA training at 32k (pinned or pageable host memory) | Fault 3/3 |
| QLoRA training at 24k (peak 29.35 GiB) | No fault |

The GPU hardware showed no sign of trouble: after each recovery it passed health checks, and long loads ran clean (2 h 39 min of training at 422 tok/s, 30 min of serving with 856 requests; at most 79 °C).

## Why btree-cuda faulted

btree-cuda (HeCBench) reads tree nodes that other warps are modifying with plain loads and no lock (its `volatileRead` is not volatile), and trusts NVIDIA's forward progress between warps for its spin locks. On the B70 it read half-written child indices and faulted at addresses spread over ~12 GB, outside its 4 GB node pool; chipStar failed on it as well. Programs of this kind are listed in [#12](https://github.com/ailab-kr/opencuda/issues/12): `tools/bench/hecbench_hang_risk.py` finds 15 by source scan, and `tools/bench/hecbench_skip_b70.txt` combines them with the 27 that faulted or timed out on 2026-11-28 (39 programs).

## What changed in OpenCuda

- The OpenCL backend stops sending work to a GPU after the first device-side failure in a process, records a marker file, and refuses the GPU in later processes while the marker or an Intel GPU fault dump exists, before the driver is touched (7d05cfb, f834e28; tests 3dd67fe, b9810cc). Verified on the B70: with a fault dump present the backend refused the GPU; after clearing it, 22 of 22 GPU tests passed.
- `tools/bench/hecbench_compare.sh` refuses to start, and stops after the current program, on the same evidence (2c8b273), and runs each program once.

## Rules we follow on a shared GPU

1. One GPU job at a time, small inputs first.
2. Stop at the first GPU fault; no automatic retries or resume loops; never kill a GPU process mid-work (`timeout -s INT`).
3. Leave device memory free: a few hundred MiB at least (defect 2).
4. Skip the programs in `hecbench_skip_b70.txt` unless the run is agreed and watched.
5. After a fault, read the kernel log before sending any more work; a degraded GPU fails every program, OpenCuda or not.
