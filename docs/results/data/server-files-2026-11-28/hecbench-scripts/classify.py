#!/usr/bin/env python3
"""Split OpenCuda OpenCL kernel time (OCU_OPENCL_TRACE=1 report lines) into
classes: matrix (GEMM-like: what a library call or an NPU could take),
attention, and the rest (hand-written elementwise / reduction / quantize ...).
Usage: classify.py trace.log [more.log ...]"""
import re, sys
LINE = re.compile(r"^\s+([\d.]+)%\s+([\d.]+) us\s+(\d+) x\s+([\d.]+) us/launch\s+(\S.*)$")
CLASSES = [
    ("matrix", re.compile(r"gemm|matmul|mul_mat|mmq|mmvq|mmf|dpas|xmx|qmatmul|nf4.*(gemm|mm)|ocu_op_|split_?k|linear", re.I)),
    ("attention", re.compile(r"flash|attn|attention|softmax", re.I)),
]
for path in sys.argv[1:]:
    tot = {}; allus = 0.0; top = []
    for l in open(path, errors="replace"):
        m = LINE.match(l)
        if not m: continue
        us, name = float(m.group(2)), m.group(5)
        cls = next((c for c, rx in CLASSES if rx.search(name)), "other")
        tot[cls] = tot.get(cls, 0) + us; allus += us; top.append((us, cls, name))
    print(f"== {path}: {allus/1e3:.1f} ms of kernel time")
    for c in ("matrix", "attention", "other"):
        print(f"  {c:10s} {100*tot.get(c,0)/allus if allus else 0:5.1f}%")
    for us, c, n in sorted(top, reverse=True)[:12]:
        print(f"    {100*us/allus:5.1f}%  {c:9s} {n[:90]}")
