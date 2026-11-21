#!/usr/bin/env python3
"""The plan step of the Rebellions backend: compile one operator-table
descriptor for the NPU.

    ocu_rbln_compile.py --desc desc.json -o plan.rbln [--npu RBLN-CA25]
    ocu_rbln_compile.py --desc desc.json --check      # no NPU, no compiler: CPU check only

Writes plan.rbln and plan.rbln.json ({"inputs": [slots], "buckets": [rows]}).
Exit codes: 0 compiled; 2 the descriptor is not one the NPU path compiles
(the backend answers NOT_SUPPORTED); 3 rebel-compiler is not installed
(NOT_IMPLEMENTED on this machine); 1 the compiler failed.

--npu names the target (RBLN-CA25 = ATOM-Max, RBLN-CA22 = ATOM+; see the
RBLN support matrix); without it the compiler targets the NPU in the host.
OCU_RBLN_NPU sets the default.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocu_rbln_ops as ops  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", required=True)
    ap.add_argument("-o", "--output")
    ap.add_argument("--npu", default=os.environ.get("OCU_RBLN_NPU") or None)
    ap.add_argument("--check", action="store_true", help="build the module and run it on the CPU only")
    a = ap.parse_args(argv)
    desc = json.loads(Path(a.desc).read_text(encoding="utf-8"))
    try:
        ops.check(desc)
    except ops.DescError as e:
        print(f"ocu_rbln_compile: {e}", file=sys.stderr)
        return 2
    if a.check:
        import torch
        y = ops.build(desc)(*ops.example_inputs(desc))
        print(f"ok: {desc['op']} -> {tuple(y.shape)} {y.dtype}; buckets {ops.buckets(desc)}")
        return 0
    if not a.output:
        ap.error("-o is required unless --check")
    try:
        import rebel  # noqa: F401
    except ImportError:
        print("ocu_rbln_compile: rebel-compiler is not installed (pip index https://pypi.rbln.ai/simple)",
              file=sys.stderr)
        return 3
    try:
        meta = ops.compile_desc(desc, Path(a.output), a.npu)
    except Exception as e:  # the compiler's own errors
        print(f"ocu_rbln_compile: compile failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
