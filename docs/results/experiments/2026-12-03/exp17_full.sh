#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ls /sys/class/devcoredump 2>/dev/null | grep -q devcd && { echo dump; exit 1; }
B=~/llama-ocu-qx
$B/bin/test-backend-ops -b CUDA0 list 2>/dev/null | head -2 > /dev/null
ops=$(timeout 60 $B/bin/test-backend-ops support -b CUDA0 2>/dev/null | grep -oE '^ *[A-Z_0-9]+\(' | tr -d ' (' | sort -u)
[ -z "$ops" ] && ops=$(grep -oE 'GGML_OP_[A-Z_0-9]+' ~/llama-ocu-src-q8/ggml/include/ggml.h | sed 's/GGML_OP_//' | sort -u)
echo "ops: $(echo $ops | wc -w)"
for op in $ops; do
  ls /sys/class/devcoredump 2>/dev/null | grep -q devcd && { echo "DUMP before $op"; exit 1; }
  timeout -s INT 900 $B/bin/test-backend-ops -b CUDA0 -o $op > full_$op.log 2>&1; rc=$?
  pass=$(grep -oE '[0-9]+/[0-9]+ tests passed' full_$op.log | tail -1)
  nf=$(grep -c '\[FAIL\]\|FAIL$' full_$op.log)
  echo "$op rc=$rc $pass fail=$nf"
done
echo "=== done $(TZ=Asia/Seoul date +%T)"