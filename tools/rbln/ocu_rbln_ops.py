"""ocu_rbln_ops: operator-table descriptors (docs/spec/op-table.md) as small
PyTorch modules, and their compilation for a Rebellions NPU with the RBLN
compiler (rebel-compiler). The plan step of backends/rebellions runs
`ocu_rbln_compile.py`, which uses this module.

Written from the public RBLN SDK documentation (docs.rbln.ai): the compiler
takes a torch.nn.Module and `input_info`, a list of (name, shape, dtype)
per input, or a list of such lists ("bucketing": one compiled model, one
runtime per bucket, chosen by index in the C API's rbln_create_runtime).

Descriptor (JSON, what the C backend writes):

    {"op": "gemm" | "add" | "mul" | "rms_norm" | "softmax",
     "flags": 0 | 1,                       # 1 = OCU_OP_FLAG_VAR_ROWS
     "tensors": [{"dtype": "f32"|"f16"|"bf16", "shape": [...]}, ...],   # output last
     "params": {"trans_a": 0, "trans_b": 0, "alpha": 1.0, "beta": 0.0,
                "eps": 1e-6, "scale": 1.0}}

Only dense (packed row-major) tensors: the backend packs strided ones.

Which slots the compiled model takes as inputs (`model_inputs`):
  GEMM: A and B unless alpha == 0; C when beta != 0 (C is not read when
  beta == 0, spec 4.1). ADD/MUL: a, b. RMS_NORM: x [, w]. SOFTMAX: x.
The model's one output is the output slot.

Arithmetic follows the spec: GEMM products are accumulated in binary32 and
`alpha * acc + beta * C` is rounded once to C's dtype; RMS_NORM and SOFTMAX
reduce in binary32 and round once. Whether the NPU keeps binary32 where the
graph asks for it is the first thing to measure on hardware (the SDK casts
FP32 models to FP16 by default; backends/rebellions/README.md section 4).
"""
from __future__ import annotations

import json
from pathlib import Path

OPS = ("gemm", "add", "mul", "rms_norm", "softmax")
DTYPES = {"f32": "float32", "f16": "float16", "bf16": "bfloat16"}


class DescError(ValueError):
    pass


# ---- descriptor helpers (no torch needed) -------------------------------------------
def check(desc: dict) -> None:
    op = desc.get("op")
    if op not in OPS:
        raise DescError(f"op {op!r} is not compiled for the NPU (supported: {', '.join(OPS)})")
    ts = desc.get("tensors", [])
    want = {"gemm": (3,), "add": (3,), "mul": (3,), "rms_norm": (2, 3), "softmax": (2,)}[op]
    if len(ts) not in want:
        raise DescError(f"{op}: {len(ts)} tensors")
    for t in ts:
        if t.get("dtype") not in DTYPES or not t.get("shape") or any(int(s) < 1 for s in t["shape"]):
            raise DescError(f"bad tensor {t}")


def model_inputs(desc: dict) -> list[int]:
    """Slots the compiled model reads, in the model's input order."""
    op, p = desc["op"], desc.get("params", {})
    if op == "gemm":
        slots = [] if float(p.get("alpha", 1.0)) == 0.0 else [0, 1]
        if float(p.get("beta", 0.0)) != 0.0:
            slots.append(2)
        return slots
    return list(range(len(desc["tensors"]) - 1))


def var_dim(desc: dict, slot: int) -> int | None:
    """The dimension of `slot` that varies under VAR_ROWS (spec 4.7), or None."""
    if not desc.get("flags", 0) & 1:
        return None
    ts = desc["tensors"]
    t = ts[slot]
    r = len(t["shape"])
    if desc["op"] == "gemm":
        if slot == 1:
            return None
        if slot == 0:
            return r - 1 if desc.get("params", {}).get("trans_a", 0) else r - 2
        return r - 2
    out = ts[-1]
    if slot == len(ts) - 1:
        return 0
    if r == len(out["shape"]) and t["shape"][0] == out["shape"][0]:
        return 0
    return None


def planned_rows(desc: dict) -> int:
    out = desc["tensors"][-1]["shape"]
    return out[-2] if desc["op"] == "gemm" else out[0]


def buckets(desc: dict) -> list[int]:
    """Row counts compiled: the planned count, and with VAR_ROWS also the
    powers of two below it (the backend pads a call up to the next bucket;
    rows are independent in every operator, so padding rows never change
    the real ones)."""
    m = planned_rows(desc)
    if not desc.get("flags", 0) & 1:
        return [m]
    out, b = [], 1
    while b < m:
        out.append(b)
        b *= 2
    return out + [m]


def shape_at(desc: dict, slot: int, rows: int) -> list[int]:
    s = list(desc["tensors"][slot]["shape"])
    v = var_dim(desc, slot)
    if v is not None:
        s[v] = rows
    return s


def input_info(desc: dict) -> list:
    """`input_info` for rebel.compile_from_torch: one config per bucket."""
    names = {0: "a", 1: "b", 2: "c"} if desc["op"] == "gemm" else {0: "x0", 1: "x1"}
    cfgs = []
    for rows in buckets(desc):
        cfgs.append([(names[i], shape_at(desc, i, rows), DTYPES[desc["tensors"][i]["dtype"]])
                     for i in model_inputs(desc)])
    return cfgs if len(cfgs) > 1 else cfgs[0]


# ---- the modules ------------------------------------------------------------------------
def build(desc: dict):
    """A torch.nn.Module computing the operator on the model inputs."""
    import torch

    check(desc)
    op, p = desc["op"], desc.get("params", {})
    tdt = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
    out_dt = tdt[desc["tensors"][-1]["dtype"]]
    f32 = torch.float32

    if op == "gemm":
        ta, tb = int(p.get("trans_a", 0)), int(p.get("trans_b", 0))
        alpha, beta = float(p.get("alpha", 1.0)), float(p.get("beta", 0.0))
        uses_ab, uses_c = alpha != 0.0, beta != 0.0

        class Gemm(torch.nn.Module):
            def forward(self, *xs):
                i = 0
                acc = None
                if uses_ab:
                    a, b = xs[0], xs[1]
                    i = 2
                    if ta:
                        a = a.transpose(-1, -2)
                    if tb:
                        b = b.transpose(-1, -2)
                    # binary32 accumulation: products of f16/bf16 values are exact in f32
                    acc = torch.matmul(a.to(f32), b.to(f32)) * alpha
                if uses_c:
                    cterm = xs[i].to(f32) * beta
                    acc = cterm if acc is None else acc + cterm
                return acc.to(out_dt)

        return Gemm()

    if op in ("add", "mul"):
        mul = op == "mul"

        class Elementwise(torch.nn.Module):
            def forward(self, a, b):
                return (a * b if mul else a + b).to(out_dt)

        return Elementwise()

    if op == "rms_norm":
        eps = float(p.get("eps", 0.0))
        weighted = len(desc["tensors"]) == 3

        class RmsNorm(torch.nn.Module):
            def forward(self, x, *w):
                xf = x.to(f32)
                inv = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
                y = xf * inv
                if weighted:
                    y = y * w[0].to(f32)
                return y.to(out_dt)

        return RmsNorm()

    scale = float(p.get("scale", 1.0))

    class Softmax(torch.nn.Module):
        def forward(self, x):
            return torch.softmax(x.to(f32) * scale, dim=-1).to(out_dt)

    return Softmax()


def example_inputs(desc: dict, rows: int | None = None, seed: int = 0):
    """Random inputs of the model at `rows` (default: the planned count)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    tdt = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
    rows = planned_rows(desc) if rows is None else rows
    xs = []
    for i in model_inputs(desc):
        t = desc["tensors"][i]
        xs.append((torch.rand(shape_at(desc, i, rows), generator=g) * 4 - 2).to(tdt[t["dtype"]]))
    return xs


# ---- compilation for the NPU ------------------------------------------------------------
def compile_desc(desc: dict, out: Path, npu: str | None = None) -> dict:
    """Compile with rebel-compiler and write `out` (.rbln) and `out`.json
    (what the backend needs to run it: input slots and buckets)."""
    import rebel  # rebel-compiler, from the RBLN package index (needs an RBLN Portal account)

    mod = build(desc).eval()
    compiled = rebel.compile_from_torch(mod, input_info=input_info(desc), npu=npu)
    compiled.save(str(out))
    meta = {"inputs": model_inputs(desc), "buckets": buckets(desc), "npu": npu,
            "rebel_compiler": getattr(rebel, "__version__", "unknown")}
    Path(str(out) + ".json").write_text(json.dumps(meta), encoding="utf-8")
    return meta
