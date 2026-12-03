#!/bin/bash
cd ~/exp11/compat; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
B=~/llama-ocu-ids
nice cmake --build $B -j 24 --target llama-perplexity llama-bench -- -k 0 > build_cp.log 2>&1; echo "build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
for M in gemma-3-1b-it-Q4_K_M.gguf Llama-3.2-1B-Instruct-Q4_K_M.gguf LFM2-1.2B-Q4_K_M.gguf; do
  ok || exit 1
  timeout -s INT 900 $B/bin/llama-perplexity -m $M -f ../train/docs.txt -c 512 -b 512 -ngl 999 --chunks 20 > ppl_ocu_$M.log 2>&1; rc=$?
  ( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 900 ~/llama-scale/build/bin/llama-perplexity -m $M -f ../train/docs.txt -c 512 -b 512 -ngl 999 --chunks 20 > ppl_sycl_$M.log 2>&1 )
  echo "$M ppl ocu(rc=$rc) $(grep -oE 'Final estimate: PPL = [0-9.]+' ppl_ocu_$M.log | grep -oE '[0-9.]+$') sycl $(grep -oE 'Final estimate: PPL = [0-9.]+' ppl_sycl_$M.log | grep -oE '[0-9.]+$')"
  ok || exit 2
  for fa in 1; do
    o=$(timeout -s INT 900 $B/bin/llama-bench -m $M -p 512 -n 128 -fa $fa -r 3 -o csv 2>/dev/null | python3 -c "
import csv,sys
for r in csv.DictReader(sys.stdin): print(('pp' if r['n_prompt']!='0' else 'tg'), round(float(r['avg_ts']),1), end='  ')")
    s=$( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 900 ~/llama-scale/build/bin/llama-bench -m $M -p 512 -n 128 -fa $fa -r 3 -o csv 2>/dev/null | python3 -c "
import csv,sys
for r in csv.DictReader(sys.stdin): print(('pp' if r['n_prompt']!='0' else 'tg'), round(float(r['avg_ts']),1), end='  ')")
    echo "$M fa=$fa ocu: $o | sycl: $s"
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"