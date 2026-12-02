#!/bin/bash
# Exp 10 step 6: FlashAttention through OpenCuda (clang with the HIPSPV kernel-CC fix). Correctness first, then speed.
cd ~/exp10; source ~/.opencuda/env-fa.sh
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
B=~/llama-ocu3/bin
# FA cases close to the three models (head sizes 64/128/256), then the full op
for p in 'hsk=128,hsv=128' 'hsk=64,hsv=64' 'hsk=256,hsv=256' ''; do
  OCU_COMPUTE_CAPABILITY=7.0 timeout -s INT 3000 $B/test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT ${p:+-p "$p"} > fa_tbo_${p:-all}.log 2>&1; rc=$?
  echo "FA ${p:-all} rc=$rc $(grep -oE '[0-9]+/[0-9]+ tests passed' fa_tbo_${p:-all}.log | tail -1) fail=$(grep -c FAIL fa_tbo_${p:-all}.log) unsupported=$(grep -c 'not supported' fa_tbo_${p:-all}.log)"
  ok || { echo "STOP: fault dump"; exit 2; }
done
for spec in "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf" "qwen36:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for run in "ocu3_fa1:$B/llama-bench:1:ocu" "ocu2_fa0:$HOME/llama-ocu2/bin/llama-bench:0:ocu" "sycl_fa1:$HOME/llama-scale/build/bin/llama-bench:1:sycl" "sycl_fa0:$HOME/llama-scale/build/bin/llama-bench:0:sycl"; do
    IFS=: read name bin fa kind <<< "$run"
    if [ $kind = ocu ]; then ENV="source ~/.opencuda/env-fa.sh; export OCU_COMPUTE_CAPABILITY=7.0"; else ENV="source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1"; fi
    ( eval "$ENV"; timeout -s INT 1800 $bin -m $M -p 512 -n 128 -fa $fa -r 2 -o csv > fb_${tag}_$name.csv 2>/dev/null )
    echo "$tag $name $(python3 -c "
import csv
for r in csv.DictReader(open('fb_${tag}_$name.csv')): print(('pp' if r['n_prompt']!='0' else 'tg'), round(float(r['avg_ts']),1), end='  ')
" 2>/dev/null)"
    ok || { echo "STOP: fault dump"; exit 2; }
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T), devcd $(ls /sys/class/devcoredump 2>/dev/null | grep -c devcd)"
