"""Minimal GGUF tensor-info reader (no numpy): type, shape and bytes per tensor, grouped by role."""
import struct, sys, re
from collections import defaultdict

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
         8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 20: ("IQ4_NL", 32, 18),
         21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2)}

f = open(sys.argv[1], "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
def rstr(): n, = rd("Q"); return f.read(n).decode("utf-8", "replace")
def rval(t):
    if t in (0, 1): return rd("b" if t == 1 else "B")[0]
    if t in (2, 3): return rd("h" if t == 3 else "H")[0]
    if t in (4, 5): return rd("i" if t == 5 else "I")[0]
    if t == 6: return rd("f")[0]
    if t == 7: return rd("?")[0]
    if t == 8: return rstr()
    if t == 9:
        at, n = rd("IQ"); return [rval(at) for _ in range(n)]
    if t in (10, 11): return rd("q" if t == 11 else "Q")[0]
    if t == 12: return rd("d")[0]
    raise ValueError(t)

magic, ver, nt, nkv = f.read(4), *rd("I"), *rd("Q"), *rd("Q")
kv = {}
for _ in range(nkv):
    k = rstr(); t, = rd("I"); v = rval(t)
    if not isinstance(v, list) or len(v) < 8: kv[k] = v
groups = defaultdict(lambda: [0, 0, set()])
for _ in range(nt):
    name = rstr(); nd, = rd("I"); dims = rd("Q" * nd); t, = rd("I"); rd("Q")
    tn, bs, bb = TYPES.get(t, (str(t), 1, 0)); n = 1
    for d in dims: n *= d
    nbytes = n // bs * bb
    role = re.sub(r"blk\.\d+\.", "", name)
    g = groups[(role, tn)]; g[0] += 1; g[1] += nbytes; g[2].add(dims)
for k in sorted(kv):
    if any(s in k for s in ("block_count", "embedding_length", "feed_forward", "head_count", "full_attention", "ssm", "linear")): print(k, kv[k])
tot = 0
for (role, tn), (cnt, nb, dims) in sorted(groups.items(), key=lambda x: -x[1][1]):
    tot += nb
    if nb > 50e6: print(f"{role:28s} {tn:8s} x{cnt:3d} {nb/2**20:9.1f} MiB  {sorted(dims)[:2]}")
print(f"total {tot/2**30:.2f} GiB")
