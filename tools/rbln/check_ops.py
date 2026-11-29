#!/usr/bin/env python3
"""Check the operator modules of tools/rbln/ocu_rbln_ops.py before any NPU
is involved:

  1. each module, run by PyTorch on the CPU, meets the operator table's
     tolerance class (docs/spec/op-table.md section 6) against a reference
     computed independently in binary64 with numpy from the spec's formulas;
  2. each module exports with torch.export (the RBLN compiler traces with
     non-strict torch.export first), at every bucket shape;
  3. under VAR_ROWS, padding rows to a bucket never changes the real rows.

    check_ops.py [--quick]

Exit 0 when every case passes. The same descriptors and checks run on the
NPU later (tools/rbln/run_on_npu.py, needs the RBLN SDK and a device).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError as e:  # ctest: skipped where PyTorch is not installed
    print(f"check_ops: SKIP ({e})")
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocu_rbln_ops as ops  # noqa: E402

U = {"f32": 2.0 ** -24, "f16": 2.0 ** -11, "bf16": 2.0 ** -8}
TINY = {"f32": 2.0 ** -126, "f16": 2.0 ** -14, "bf16": 2.0 ** -126}
fails = checks = 0


def report(ok, what):
    global fails, checks
    checks += 1
    fails += not ok
    if not ok:
        print(f"FAIL {what}")


def f64(t):
    return t.to(torch.float64).numpy()


def round_to(x: np.ndarray, dt: str) -> np.ndarray:
    tdt = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dt]
    return torch.from_numpy(np.ascontiguousarray(x)).to(tdt).to(torch.float64).numpy()


# ---- binary64 references, written from the spec text (not from the modules) -------------
def ref(desc, xs):
    op, p = desc["op"], desc.get("params", {})
    slots = ops.model_inputs(desc)
    v = {s: f64(x) for s, x in zip(slots, xs)}
    if op == "gemm":
        alpha, beta = float(p.get("alpha", 1.0)), float(p.get("beta", 0.0))
        out_shape = ops.shape_at(desc, 2, xs[0].shape[-2 if not p.get("trans_a") else -1] if 0 in v else
                                 (xs[-1].shape[-2]))
        r = np.zeros(out_shape)
        s = np.zeros(out_shape)
        if alpha != 0.0:
            a, b = v[0], v[1]
            if p.get("trans_a"):
                a = np.swapaxes(a, -1, -2)
            if p.get("trans_b"):
                b = np.swapaxes(b, -1, -2)
            r = alpha * np.matmul(a, b)
            s = abs(alpha) * np.matmul(np.abs(a), np.abs(b))
        if beta != 0.0:
            r = r + beta * v[2]
            s = s + abs(beta) * np.abs(v[2])
        return r, s
    if op in ("add", "mul"):
        return (v[0] * v[1] if op == "mul" else v[0] + v[1]), None
    if op == "rms_norm":
        x = v[0]
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + float(p.get("eps", 0.0)))
        if 1 in v:
            y = y * v[1]
        return y, None
    t = float(p.get("scale", 1.0)) * v[0]
    e = np.exp(t - t.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True), t


def within(desc, y, r, aux, xs) -> tuple[bool, str]:
    """The tolerance class of the operator (spec 6.1); accumulation f32."""
    out = desc["tensors"][-1]["dtype"]
    y = f64(y)
    uo, ua, tiny = U[out], U["f32"], TINY[out]
    op = desc["op"]
    if op in ("add", "mul"):
        want = round_to(r, out)
        ok = np.array_equal(y, want) or np.all((y == want) | ((np.abs(want) < tiny) & (y == 0)))
        return bool(ok), f"max diff {np.max(np.abs(y - want)):.3g}"
    if op == "gemm":
        k = xs[0].shape[-1 if not desc["params"].get("trans_a") else -2] if xs and ops.model_inputs(desc)[:1] == [0] else 0
        bound = (k + 4) * ua * aux + uo * np.abs(r) + tiny
    elif op == "rms_norm":
        n = desc["tensors"][0]["shape"][-1]
        bound = ((n + 8) * ua + 2 * uo) * np.abs(r) + tiny
    else:
        n = desc["tensors"][0]["shape"][-1]
        t = aux
        ti = np.abs(t) + np.max(np.abs(t), axis=-1, keepdims=True)
        bound = ((2 * n + 2 * ti + 16) * ua + 2 * uo) * np.abs(r) + tiny
    err = np.abs(y - r)
    worst = float(np.max(err / bound))
    return worst <= 1.0, f"worst error / bound = {worst:.3f}"


# ---- the cases --------------------------------------------------------------------------
def T(dt, *shape):
    return {"dtype": dt, "shape": list(shape)}


def cases(quick: bool):
    dts = ["f32", "f16"] if quick else ["f32", "f16", "bf16"]
    for dt in dts:
        mixed = [dt, "f32"] if dt != "f32" else [dt]
        for cdt, (ta, tb), (alpha, beta) in itertools.product(mixed, [(0, 0), (1, 0), (0, 1), (1, 1)],
                                                              [(1.0, 0.0), (0.5, 2.0), (0.0, 1.5)]):
            m, n, k = 37, 29, 64
            a = T(dt, k, m) if ta else T(dt, m, k)
            b = T(dt, n, k) if tb else T(dt, k, n)
            yield {"op": "gemm", "flags": 0, "tensors": [a, b, T(cdt, m, n)],
                   "params": {"trans_a": ta, "trans_b": tb, "alpha": alpha, "beta": beta}}
        yield {"op": "gemm", "flags": 0, "tensors": [T(dt, 3, 16, 48), T(dt, 1, 48, 24), T(dt, 3, 16, 24)],
               "params": {"alpha": 1.0, "beta": 0.0}}                        # batch broadcast of B
        yield {"op": "gemm", "flags": 1, "tensors": [T(dt, 40, 96), T(dt, 96, 64), T(mixed[-1], 40, 64)],
               "params": {"alpha": 1.0, "beta": 0.0}}                        # VAR_ROWS
        for op in ("add", "mul"):
            yield {"op": op, "flags": 0, "tensors": [T(dt, 8, 33), T(dt, 8, 33), T(dt, 8, 33)]}
            yield {"op": op, "flags": 0, "tensors": [T(dt, 4, 6, 33), T(dt, 1, 6, 1), T(dt, 4, 6, 33)]}
            yield {"op": op, "flags": 1, "tensors": [T(dt, 20, 64), T(dt, 1, 64), T(dt, 20, 64)]}
        yield {"op": "rms_norm", "flags": 0, "tensors": [T(dt, 9, 257), T(dt, 9, 257)], "params": {"eps": 1e-6}}
        # eps of the size of mean(x^2): a module that drops eps must fail (mutation check)
        yield {"op": "rms_norm", "flags": 0, "tensors": [T(dt, 5, 64), T(dt, 64), T(dt, 5, 64)], "params": {"eps": 2.0}}
        yield {"op": "rms_norm", "flags": 1, "tensors": [T(dt, 12, 128), T(dt, 128), T(dt, 12, 128)],
               "params": {"eps": 1e-5}}
        yield {"op": "softmax", "flags": 0, "tensors": [T(dt, 7, 300), T(dt, 7, 300)], "params": {"scale": 0.125}}
        yield {"op": "softmax", "flags": 1, "tensors": [T(dt, 33, 64), T(dt, 33, 64)], "params": {"scale": 2.0}}


def run_case(desc, seed):
    mod = ops.build(desc).eval()
    name = f"{desc['op']} {[t['dtype'] for t in desc['tensors']]} {desc['tensors'][-1]['shape']} " \
           f"{desc.get('params', {})} flags={desc['flags']}"
    xs = ops.example_inputs(desc, seed=seed)
    with torch.no_grad():
        y = mod(*xs)
    report(list(y.shape) == desc["tensors"][-1]["shape"] and
           y.dtype == {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[desc["tensors"][-1]["dtype"]],
           f"{name}: output shape/dtype {tuple(y.shape)} {y.dtype}")
    r, aux = ref(desc, xs)
    ok, msg = within(desc, y, r, aux, xs)
    report(ok, f"{name}: tolerance ({msg})")
    # 2. exports at every bucket
    for rows in ops.buckets(desc):
        bx = ops.example_inputs(desc, rows=rows, seed=seed)
        try:
            torch.export.export(mod, tuple(bx), strict=False)
            report(True, "")
        except Exception as e:
            report(False, f"{name}: torch.export at rows={rows}: {type(e).__name__}: {str(e)[:200]}")
    # 3. padding to a bucket keeps the real rows
    if desc["flags"] & 1:
        m = ops.planned_rows(desc)
        real = max(1, m // 3)
        bucket = min(b for b in ops.buckets(desc) if b >= real)
        small = ops.example_inputs(desc, rows=real, seed=seed + 1)
        padded = []
        for slot, x in zip(ops.model_inputs(desc), small):
            vd = ops.var_dim(desc, slot)
            if vd is None:
                padded.append(x)
            else:
                pad_shape = list(x.shape)
                pad_shape[vd] = bucket - real
                padded.append(torch.cat([x, torch.full(pad_shape, 7.0, dtype=x.dtype)], dim=vd))
        with torch.no_grad():
            y1, y2 = mod(*small), mod(*padded)
        vd_out = ops.var_dim(desc, len(desc["tensors"]) - 1)
        y2 = y2.narrow(vd_out, 0, real)
        report(torch.equal(y1, y2), f"{name}: padded rows ({real} in bucket {bucket}) changed real rows")
    return name


def main(argv):
    quick = "--quick" in argv
    n = 0
    for i, desc in enumerate(cases(quick)):
        run_case(desc, seed=i)
        n += 1
    print(f"check_ops: {'FAIL' if fails else 'ok'} ({n} descriptors, {checks} checks, {fails} failed)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
