#!/usr/bin/env python3
"""Find HeCBench programs whose device code may never finish on a GPU that
does not give CUDA's forward-progress guarantees (on an Arc Pro B70, one
kernel that did not finish left the GPU unusable until its driver was
reset). Source only: nothing is built or run.

  hecbench_hang_risk.py HECBENCH/src [--list] [--results results_full.csv]

A loop is counted when it can wait for another thread, block or the host:
  lock_spin    it keeps trying to take a lock: a lock-like atomic (atomicCAS
               with constant compare and new values, atomicExch or atomicOr /
               atomicAnd with a constant) in its condition, or in its body
               setting a variable its condition reads, or in the body of an
               endless loop (while (1), for (;;));
               e.g. while (atomicCAS(&lock, 0, 1) != 0);
                    while (locked) { locked = atomicOr(p, BIT) & BIT; ... }
  atomic_poll  it re-reads a value with a no-op atomic (atomicAdd(x, 0),
               atomicOr(x, 0), atomicCAS(x, v, v)) or an atomic load
               (.load(), __ldcv / __ldcg, ld.acquire): a wait between blocks;
  flag_wait    it re-reads something volatile;
  lock_call    it loops around a helper with acquire / lock / spin / mutex in
               its name;
flag_wait and lock_call skip loops bounded by a counter (a for loop with a
step, a body that moves a variable the condition reads), and headers other
than .cu / .cuh are read only when they hold device code;
and, outside loops,
  grid_sync    cooperative groups grid sync or a cooperative launch: every
               block must be resident at once.

The lock-free update loop `do { assumed = old; old = atomicCAS(p, assumed,
f(assumed)); } while (assumed != old)` waits for no one and is not counted.
A hit is a reason to look, not proof of a hang.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

SOURCES = ("*.cu", "*.cuh", "*.h", "*.hpp", "*.inl")
ORDER = ("lock_spin", "atomic_poll", "flag_wait", "lock_call", "grid_sync")

CONST = r"(?:-?(?:0[xX][0-9a-fA-F]+|\d+)[uUlL]*|true|false|[A-Z_][A-Z0-9_]*)"
SFX = r"(?:_system|_block)?"
CALL = re.compile(r"\b(atomic(?:CAS|Exch|Or|And|Add|Sub|Xor)" + SFX + r")\s*\(")
POLL_LOAD = re.compile(r"\.load\s*\(|\b__ldc[vg]\s*\(|\bld\.(?:acquire|volatile|relaxed)|\batomicLoad\w*\s*\(")
GRID = re.compile(r"\bgrid\.sync\s*\(|this_grid\s*\(\)\s*\.\s*sync|this_multi_grid\s*\(\)|cudaLaunchCooperativeKernel\w*")
# acquire_lock(, lockNode(, mutex_lock(, tryLock(; not BlockReduce( or blockIdx
LOCK_NAME = re.compile(r"\b(?:\w*_)?(?:acquire|lock|spin|mutex)\w*\s*\(|\b\w*(?:Acquire|Lock|Spin|Mutex)\w*\s*\(")
VOLATILE_DECL = re.compile(r"\bvolatile\b[^;(){}]*?\b(\w+)\s*(?:\[|=|;|,|\))")
ENDLESS = re.compile(r"^\s*(?:1|true|!0)\s*$")
TYPE_WORDS = {"int", "unsigned", "bool", "float", "double", "char", "long", "short", "const", "uint32_t", "int32_t", "uint64_t"}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def matching(text: str, start: int, open_c: str, close_c: str) -> int:
    """Index of the bracket closing text[start] (== open_c), or len(text)."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_c:
            depth += 1
        elif text[i] == close_c:
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def split_args(s: str) -> list[str]:
    args, depth, cur = [], 0, ""
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            args.append(cur)
            cur = ""
        else:
            cur += c
    args.append(cur)
    return [a.strip() for a in args]


def atomic_calls(s: str):
    """(kind, args) for each atomic call in s, kind 'lock', 'noop' or 'other'."""
    for m in CALL.finditer(s):
        name = m.group(1).split("_")[0]
        end = matching(s, m.end() - 1, "(", ")")
        args = split_args(s[m.end():end])
        kind = "other"
        if name == "atomicCAS" and len(args) == 3:
            if args[1] == args[2]:
                kind = "noop"
            elif re.fullmatch(CONST, args[1]) and re.fullmatch(CONST, args[2]):
                kind = "lock"
        elif name in ("atomicAdd", "atomicSub", "atomicOr", "atomicXor") and len(args) == 2 and re.fullmatch(r"0[uUlL]*|0\.0f?", args[1]):
            kind = "noop"
        elif name in ("atomicExch", "atomicOr", "atomicAnd") and len(args) == 2 and re.fullmatch(CONST, args[1]):
            kind = "lock"
        yield kind, s[m.start():end + 1]


def assigned_from(body: str, pred) -> set[str]:
    """Variables assigned, in body, from an expression for which pred is true."""
    out = set()
    for st in re.split(r"[;{}]", body):
        m = re.match(r"\s*(?:[\w:<>]+\s+)*(\w+)\s*(?:\[[^\]]*\])?\s*(?:[|&+-]?=)(?!=)(.*)", st, re.S)
        if m and pred(m.group(2)):
            out.add(m.group(1))
    return out


def loops(text: str):
    """(line, condition, body, counted) for each while / do-while / for loop;
    counted: a for loop with a step (for (i = 0; ...; i++))."""
    do_whiles = set()
    for m in re.finditer(r"\bdo\s*\{", text):
        b_end = matching(text, m.end() - 1, "{", "}")
        w = re.compile(r"\s*while\s*\(").match(text, b_end + 1)
        if w:
            c_end = matching(text, w.end() - 1, "(", ")")
            do_whiles.add(w.end() - 1)
            yield m.start(), text[w.end():c_end], text[m.end():b_end], False
    for m in re.finditer(r"\b(while|for)\s*\(", text):
        if m.end() - 1 in do_whiles:
            continue
        c_end = matching(text, m.end() - 1, "(", ")")
        cond, counted = text[m.end():c_end], False
        if m.group(1) == "for":
            parts = cond.split(";")
            if re.fullmatch(r"\s*;\s*;\s*", cond):
                cond = "1"
            elif len(parts) == 3:
                cond, counted = parts[1], bool(parts[2].strip())
        i = c_end + 1
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text) and text[i] == "{":
            body = text[i + 1:matching(text, i, "{", "}")]
        else:
            body = text[i:text.find(";", i) + 1 if text.find(";", i) >= 0 else len(text)]
        yield m.start(), cond, body, counted


def steps(cond_vars: set[str], body: str) -> bool:
    """The body moves a variable the condition reads (j++, --n, i += s)."""
    return any(re.search(r"\b%s\s*(?:\+\+|--|[+-]=)|(?:\+\+|--)\s*%s\b" % (v, v), body) for v in cond_vars)


def classify(cond: str, body: str, volatiles: set[str], counted: bool = False) -> str | None:
    def has(kind):
        return lambda s: any(k == kind for k, _ in atomic_calls(s))
    endless = bool(ENDLESS.match(cond))
    cond_vars = set(re.findall(r"\b[A-Za-z_]\w*\b", cond))
    lock_vars = assigned_from(body, has("lock"))
    poll_vars = assigned_from(body, lambda s: has("noop")(s) or bool(POLL_LOAD.search(s)))
    vol_vars = assigned_from(body, lambda s: "volatile" in s or any(re.search(r"\b%s\b" % re.escape(v), s) for v in volatiles))
    if has("lock")(cond) or cond_vars & lock_vars or (endless and has("lock")(body)):
        return "lock_spin"
    if has("noop")(cond) or POLL_LOAD.search(cond) or cond_vars & poll_vars:
        return "atomic_poll"
    if counted or steps(cond_vars, body):  # bounded by a counter: walks data, waits for no one
        return None
    if "volatile" in cond or cond_vars & volatiles or cond_vars & vol_vars:
        return "flag_wait"
    if LOCK_NAME.search(cond) or (endless and LOCK_NAME.search(body)):
        return "lock_call"
    return None


def scan_text(text: str) -> list[tuple[str, int, str]]:
    text = strip_comments(text)
    volatiles = {m.group(1) for m in VOLATILE_DECL.finditer(text)} - TYPE_WORDS
    hits = []
    for pos, cond, body, counted in loops(text):
        kind = classify(cond, body, volatiles, counted)
        if kind:
            hits.append((kind, text.count("\n", 0, pos) + 1, " ".join(cond.split())[:90]))
    for m in GRID.finditer(text):
        hits.append(("grid_sync", text.count("\n", 0, m.start()) + 1, m.group(0)))
    return hits


def scan_program(folder: Path) -> dict[str, list[tuple[str, int, str]]]:
    found = defaultdict(list)
    for pat in SOURCES:
        for f in sorted(folder.rglob(pat)):
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            if f.suffix not in (".cu", ".cuh") and not re.search(r"__(?:device|global)__", text):
                continue  # a host-only header (CImg.h, clipp.h, ...)
            for kind, line, snip in scan_text(text):
                found[kind].append((str(f.relative_to(folder)), line, snip))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="HeCBench's src folder")
    ap.add_argument("--list", action="store_true", help="every hit with file and line")
    ap.add_argument("--results", help="a results CSV (bench,tool,status,...): show OpenCuda's status next to each")
    a = ap.parse_args()
    status = {}
    if a.results:
        with open(a.results) as f:
            status = {r["bench"]: r["status"] for r in csv.DictReader(f) if r.get("tool") == "ocu"}
    progs = sorted(p for p in Path(a.src).iterdir() if p.is_dir() and p.name.endswith("-cuda"))
    flagged = {p.name: h for p in progs if (h := scan_program(p))}
    print(f"{len(flagged)} of {len(progs)} programs have a loop that can wait for another thread\n")
    print("| program | " + " | ".join(ORDER) + (" | OpenCuda 11/28 |" if status else " |"))
    print("|---|" + "---|" * len(ORDER) + ("---|" if status else ""))
    for name, hits in sorted(flagged.items()):
        cells = [str(len(hits[k])) if hits.get(k) else "" for k in ORDER]
        print(f"| {name} | " + " | ".join(cells) + (f" | {status.get(name, '-')} |" if status else " |"))
    if a.list:
        for name, hits in sorted(flagged.items()):
            print(f"\n## {name}")
            for k in ORDER:
                for f, line, snip in hits.get(k, []):
                    print(f"- {k} {f}:{line}: {snip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
