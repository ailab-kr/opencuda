#!/bin/bash
# Exp 10 step 9b: tg128 for each forced mmvq table (FA on, cc 7.0).
cd ~/exp10/mv; source ~/.opencuda/env-fa.sh; export OCU_COMPUTE_CAPABILITY=7.0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
md5sum */llama-bench | awk '{print substr($1,1,8), $2}'
for spec in "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf" "qwen36:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf" "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for v in ${MV_BENCH:-generic orin rdna4 turing gcn}; do
    timeout -s INT 900 ./$v/llama-bench -m $M -p 0 -n 128 -fa 1 -r 3 -o csv > tg_${tag}_$v.csv 2>/dev/null
    echo "$tag $v tg128 $(python3 -c "
import csv
for r in csv.DictReader(open('tg_${tag}_$v.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"
