#!/usr/bin/env python3
"""Summary of ~/cmp/hec/results_full.csv (HeCBench, OpenCuda vs chipStar), as markdown.
A run that stopped because the benchmark's input data is not in the checkout
(HeCBench keeps large inputs outside the repository) is counted as 'no_data'
for that tool: it says nothing about either toolkit."""
import csv, math, re, sys
from pathlib import Path

H = Path.home() / "cmp" / "hec"
rows = {}
for r in csv.DictReader(open(H / "results_full.csv")):
    if not r.get("tool"):
        continue
    rows[(r["bench"], r["tool"])] = r
NODATA = re.compile(r"no such file|cannot open|could not open|failed to open|unable to open|error opening|"
                    r"could not find|could not stat|not opened|failed to import|cannot find|file not found|"
                    r"invalid infile|data file|fopen|safe_fopen|could not read", re.I)


def status(b, t):
    r = rows.get((b, t))
    if r is None:
        return None
    s = r["status"]
    if s in ("crash", "fail", "timeout"):
        log = H / "full_logs" / t / f"{b}.run.log"
        try:
            text = log.read_text(errors="replace")[-20000:]
        except OSError:
            text = ""
        if s == "crash" and NODATA.search(text):
            return "no_data"
    return s


benches = sorted({b for b, _ in rows})
done = [b for b in benches if (b, "ocu") in rows and (b, "chip") in rows]
OK = ("pass", "ran")
order = ["pass", "ran", "fail", "crash", "timeout", "build_fail", "no_data"]
cnt = {t: {k: 0 for k in order} for t in ("ocu", "chip")}
for b in done:
    for t in ("ocu", "chip"):
        cnt[t][status(b, t)] += 1
out = []
out.append(f"Programs with both results: {len(done)} (of {len([b for b in Path.home().joinpath('cmp/HeCBench/src').iterdir() if b.name.endswith('-cuda')])} *-cuda programs)\n")
out.append("| status | OpenCuda | chipStar 1.3.0 |\n|---|---|---|")
for k in order:
    out.append(f"| {k} | {cnt['ocu'][k]} | {cnt['chip'][k]} |")
ok_o = sum(1 for b in done if status(b, "ocu") in OK)
ok_c = sum(1 for b in done if status(b, "chip") in OK)
both = [b for b in done if status(b, "ocu") in OK and status(b, "chip") in OK]
only_o = [b for b in done if status(b, "ocu") in OK and status(b, "chip") not in OK]
only_c = [b for b in done if status(b, "chip") in OK and status(b, "ocu") not in OK]
out.append(f"\nRuns to the end (pass or ran): OpenCuda {ok_o}, chipStar {ok_c}; both {len(both)}, only OpenCuda {len(only_o)}, only chipStar {len(only_c)}.")
pass_o = sum(1 for b in done if status(b, "ocu") == "pass")
pass_c = sum(1 for b in done if status(b, "chip") == "pass")
out.append(f"Self-checked PASS: OpenCuda {pass_o}, chipStar {pass_c}.")
# speed where both run to the end
ratios = []
for b in both:
    to, tc = float(rows[(b, "ocu")]["seconds"] or 0), float(rows[(b, "chip")]["seconds"] or 0)
    if to > 0.05 and tc > 0.05:
        ratios.append((tc / to, b, to, tc))
if ratios:
    g = math.exp(sum(math.log(r) for r, *_ in ratios) / len(ratios))
    faster = sum(1 for r, *_ in ratios if r > 1.1)
    slower = sum(1 for r, *_ in ratios if r < 1 / 1.1)
    out.append(f"\nWall time of `make run` where both run to the end ({len(ratios)} programs, > 0.05 s): "
               f"geometric mean chipStar/OpenCuda = {g:.2f} (> 1: OpenCuda faster); "
               f"OpenCuda >10% faster in {faster}, >10% slower in {slower}, within 10% in {len(ratios) - faster - slower}.")
if "--lists" in sys.argv:
    out.append("\nOnly chipStar runs to the end:\n" + ", ".join(f"{b} (ocu {status(b, 'ocu')})" for b in only_c))
    out.append("\nOnly OpenCuda runs to the end:\n" + ", ".join(f"{b} (chip {status(b, 'chip')})" for b in only_o))
print("\n".join(out))
