#!/bin/bash
# Exp 10 step 12: confirming run. llama.cpp 559afe3 + llama-mmvq-intel-ocu.patch only (pristine copy), FA on, through OpenCuda;
# correctness (MUL_MAT, MUL_MAT_ID) and then pp512/tg128 -r 5 against SYCL, alternating, for four models.
set -u
SRC=~/llama-ocu-src-intel; B=~/llama-ocu6; OUT=~/exp10/cf
mkdir -p $OUT
if [ ! -d $SRC ]; then
  rsync -a --exclude .git ~/llama-ocu-src/ $SRC/
  (cd $SRC && patch -p1 < ~/exp10/llama-mmvq-intel-ocu.patch) > $OUT/patch.log 2>&1 || { echo "patch failed"; cat $OUT/patch.log; exit 1; }
fi
source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
if [ ! -x $B/bin/llama-bench ]; then
  cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > $OUT/cfg.log 2>&1 || { echo cfg failed; exit 1; }
  t0=$(date +%s)
  nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > $OUT/build.log 2>&1; echo "build rc=$? $(( $(date +%s) - t0 ))s left_out=$(grep -c 'device code left out' $OUT/build.log)"
fi
[ "${CF_BUILD_ONLY:-0}" = 1 ] && exit 0
while pgrep -f 'bench -m .*neo_cold|NEO_CACHE_DIR' >/dev/null; do sleep 5; done
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
cd $OUT; export OCU_COMPUTE_CAPABILITY=7.0
for op in MUL_MAT MUL_MAT_ID; do
  timeout -s INT 2400 $B/bin/test-backend-ops -b CUDA0 -o $op > tbo_$op.log 2>&1; rc=$?
  echo "$op rc=$rc $(grep -oE '[0-9]+/[0-9]+ tests passed' tbo_$op.log | tail -1) fail=$(grep -c FAIL tbo_$op.log)"
  ok || { echo "STOP: fault dump"; exit 2; }
done
unset OCU_COMPUTE_CAPABILITY
for spec in "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf" "qwen36:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for round in 1 2; do
    for run in "ocu:$B/bin/llama-bench:1" "sycl:$HOME/llama-scale/build/bin/llama-bench:0"; do
      IFS=: read name bin fa <<< "$run"
      if [ $name = ocu ]; then ENV="source ~/.opencuda/env-fa.sh; export OCU_COMPUTE_CAPABILITY=7.0"; else ENV="source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1"; fi
      ( eval "$ENV"; timeout -s INT 1800 $bin -m $M -p 512 -n 128 -fa $fa -r 5 -o csv > cb_${tag}_${name}_$round.csv 2>/dev/null )
      echo "$tag $name r$round fa$fa $(python3 -c "
import csv
for r in csv.DictReader(open('cb_${tag}_${name}_$round.csv')): print(('pp' if r['n_prompt']!='0' else 'tg'), round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1), end='  ')
" 2>/dev/null)"
      ok || { echo "STOP: fault dump"; exit 2; }
    done
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T), devcd $(ls /sys/class/devcoredump 2>/dev/null | grep -c devcd)"
