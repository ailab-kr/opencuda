#!/bin/bash
# Exp 10 step 8: llama.cpp sizes MMQ stream-k / FA splits by multiProcessorCount. Sweep OCU_MULTIPROCESSOR_COUNT (pp512).
cd ~/exp10; source ~/.opencuda/env-perf.sh
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
for spec in "qwen36:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf" "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for mp in default 64 128 256; do
    if [ $mp = default ]; then unset OCU_MULTIPROCESSOR_COUNT; else export OCU_MULTIPROCESSOR_COUNT=$mp; fi
    OCU_COMPUTE_CAPABILITY=7.0 timeout -s INT 900 ~/llama-ocu2/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 3 -o csv > mp_${tag}_$mp.csv 2>/dev/null
    echo "$tag mp=$mp pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('mp_${tag}_$mp.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done
done
unset OCU_MULTIPROCESSOR_COUNT
echo "=== done $(TZ=Asia/Seoul date +%T)"
