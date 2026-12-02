#!/bin/bash
# Exp 10 step 7: is generation host-bound? Host-side profile (OCU_OPENCL_HOSTPROF) and GPU trace for Qwen3.6 tg64 and q06 tg64.
cd ~/exp10; source ~/.opencuda/env-perf.sh
while pgrep -f exp10_fa_bench.sh >/dev/null; do sleep 10; done
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
for spec in "qwen36:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  OCU_COMPUTE_CAPABILITY=7.0 OCU_OPENCL_HOSTPROF=1 timeout -s INT 900 ~/llama-ocu2/bin/llama-bench -m $M -p 0 -n 64 -fa 0 -r 1 -o csv > hp_$tag.csv 2> hp_$tag.err
  echo "== $tag hostprof"; grep -iE 'hostprof|ocu opencl host|HP_|launch|args|svm|enq|fin|copy' hp_$tag.err | head -16 | cut -c1-200
  ok || { echo STOP; exit 2; }
done
echo "=== done $(TZ=Asia/Seoul date +%T)"
