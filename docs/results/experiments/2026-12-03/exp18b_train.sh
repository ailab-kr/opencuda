#!/bin/bash
cd ~/exp11/train; source ~/.opencuda/env-fa.sh; export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
F32=~/exp11/models/qwen3-0.6b-f32.gguf
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
timeout -s INT 1800 ~/llama-ocu-qx/bin/llama-finetune --file docs.txt -ngl 999 --model $F32 -c 512 -b 512 -ub 512 -epochs 1 -o ft_ocu.gguf > ft_ocu2.log 2>&1; echo "ocu rc=$?"
ok || exit 2
( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 1800 ~/llama-scale/build/bin/llama-finetune --file docs.txt -ngl 999 --model $F32 -c 512 -b 512 -ub 512 -epochs 1 -o ft_sycl.gguf > ft_sycl2.log 2>&1; echo "sycl rc=$?" )
for f in ft_ocu2.log ft_sycl2.log; do echo "== $f"; tr '\r' '\n' < $f | grep -E '^val:' | sed -E 's/.*data=0*([0-9]+)\/[0-9]+ loss=([0-9.]+).*/\1 \2/' | uniq | tr '\n' ' '; echo; tr '\r' '\n' < $f | grep -E '^train:' | tail -1 | cut -c1-120; done
ls -la ft_ocu.gguf ft_sycl.gguf
ok || exit 2
for m in ocu sycl; do
  timeout -s INT 900 ~/llama-ocu-qx/bin/llama-perplexity -m ft_$m.gguf -f docs.txt -c 512 -b 512 -ngl 999 > pplft_${m}_on_ocu.log 2>&1
  ( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 900 ~/llama-scale/build/bin/llama-perplexity -m ft_$m.gguf -f docs.txt -c 512 -b 512 -ngl 999 > pplft_${m}_on_sycl.log 2>&1 )
done
for f in pplft_*; do echo "$f $(grep -E 'Final estimate' $f | cut -c1-80) | last chunks: $(grep -oE '\[[0-9]+\][0-9.]+' $f | tail -4 | tr '\n' ' ')"; done
# weight difference between the two finetuned models
PYTHONPATH=~/llama-ocu-src-q8/gguf-py ~/qlora/.venv/bin/python - <<'EOF'
import numpy as np
from gguf import GGUFReader
a = GGUFReader('ft_ocu.gguf'); b = GGUFReader('ft_sycl.gguf'); o = GGUFReader('/home/quantum/exp11/models/qwen3-0.6b-f32.gguf')
tb = {t.name: t for t in b.tensors}; to = {t.name: t for t in o.tensors}
rows = []
for t in a.tensors:
    x = np.asarray(t.data, dtype=np.float32); y = np.asarray(tb[t.name].data, dtype=np.float32); z = np.asarray(to[t.name].data, dtype=np.float32)
    dx, dy = x - z, y - z
    rel = np.linalg.norm(dx - dy) / (np.linalg.norm(dy) + 1e-30)
    rows.append((rel, t.name, float(np.abs(dx).max()), float(np.abs(dy).max()), bool(np.isfinite(x).all())))
rows.sort(reverse=True)
for r in rows[:8]: print("update diff %.3f  %-40s max|upd| ocu %.3g sycl %.3g finite %s" % r)
print("median update diff", np.median([r[0] for r in rows]))
EOF
echo "=== done $(TZ=Asia/Seoul date +%T)"