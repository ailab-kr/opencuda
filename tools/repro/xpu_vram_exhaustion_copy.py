#!/usr/bin/env python3
"""Reproducer for an Intel compute-runtime defect (opencuda issue #11): with device memory nearly
exhausted, the copy engine executes MI_BATCH_BUFFER_START into an unmapped command-buffer page and the
process loses the device, instead of getting an out-of-memory error.

WARNING: on affected drivers this faults the GPU (the kernel driver resets the copy engine). Do not run
it on a GPU other people are using without their agreement. Seen on an Arc Pro B70, compute-runtime
26.35.39758.21, Linux 7.0.0-30 xe, PyTorch 2.15.0+xpu.

  python3 xpu_vram_exhaustion_copy.py --leave 256   # ~37 MiB free in practice: clean OOMs, no fault
  python3 xpu_vram_exhaustion_copy.py --leave 32    # ~5 MiB free: copy-engine fault within seconds

It fills device memory up to --leave MiB free, then keeps allocating 64 MiB device buffers and copying
into them from host memory with non_blocking=True, syncing every 50 copies; on out-of-memory it drops
half of the buffers and goes on. It stops at the first new entry in /sys/class/devcoredump.
"""
import argparse, glob, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--leave", type=int, default=256, help="MiB to leave free after the filler")
ap.add_argument("--host", choices=["pinned", "pageable"], default="pinned")
ap.add_argument("--seconds", type=int, default=150)
a = ap.parse_args()

dev, MB = "xpu", 1 << 20
dumps = lambda: len(glob.glob("/sys/class/devcoredump/devcd*"))
d0 = dumps()
free, _ = torch.xpu.mem_get_info()
filler = torch.empty(free - a.leave * MB, dtype=torch.uint8, device=dev)
filler.fill_(1)
print(f"host={a.host}: {torch.xpu.mem_get_info()[0] / MB:.0f} MiB free after the filler", flush=True)
host = [torch.full((64 * MB,), i, dtype=torch.uint8, pin_memory=(a.host == "pinned")) for i in range(8)]
bufs, copies, ooms, t0 = [], 0, 0, time.time()
while time.time() - t0 < a.seconds:
    try:
        d = torch.empty(64 * MB, dtype=torch.uint8, device=dev)
        d.copy_(host[copies % 8], non_blocking=True)
        bufs.append(d)
        copies += 1
        if copies % 50 == 0:
            torch.xpu.synchronize()
    except (torch.OutOfMemoryError, RuntimeError) as e:
        ooms += 1
        if ooms <= 3:
            print(f"  out of memory #{ooms} after {copies} copies: {str(e).splitlines()[0][:120]}", flush=True)
        bufs = bufs[len(bufs) // 2:]
        try:
            torch.xpu.synchronize()
        except RuntimeError as e2:
            print("  sync failed:", str(e2).splitlines()[0][:160], flush=True)
            break
    if dumps() > d0:
        print("new GPU fault dump: stopping", flush=True)
        break
print(f"{copies} copies, {ooms} out-of-memory errors, new fault dumps {dumps() - d0}")
