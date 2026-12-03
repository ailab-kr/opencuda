#!/bin/bash
# Exp 12 P4: llama.cpp MUL_MAT_ID (Q4_K, prompt processing) by OpenGPU's grouped XMX product. ~/llama-ocu-moe vs ~/llama-ocu-vdn2.
cd ~/exp11
source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
SRC=~/llama-ocu-src-moe; B=~/llama-ocu-moe
if [ ! -d $SRC ]; then rsync -a ~/llama-ocu-src-vdn2/ $SRC/ && python3 mk_q4k_moe_llama.py $SRC/ggml/src/ggml-cuda/mmq.cu || exit 1; fi
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_moe.log 2>&1
t0=$(date +%s); nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_moe.log 2>&1
echo "build rc=$? $(( $(date +%s) - t0 ))s"; grep -E ' error|left out' build_moe.log | grep -v sleep.cu | head -5 | cut -c1-200
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 2400 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > moe_tbo.log 2>&1
echo "MUL_MAT_ID: $(grep -oE '[0-9]+/[0-9]+ tests passed' moe_tbo.log | tail -1) fail=$(grep -c FAIL moe_tbo.log)"
grep FAIL moe_tbo.log | head -3 | cut -c1-220
ok || { echo STOP; exit 2; }
P='n_mats=256,n_used=8,b=0,m=(512|2048),n=512,k=(2048|512),'
timeout -s INT 900 $B/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT_ID -p "type_a=q4_K,.*$P" > moe_perf.log 2>&1
echo "== MoE q4_K perf (grouped XMX)"; grep -oE 'type_a=\w+,type_b=f32,n_mats=256,n_used=8,b=0,m=[0-9]+,n=512,k=[0-9]+|[0-9.]+ us/run' moe_perf.log | paste - - | sed -E 's/type_b=f32,n_mats=256,n_used=8,b=0,//'
for spec in "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for r in 1 2; do for b in ocu-vdn2 ocu-moe; do
    timeout -s INT 1200 ~/llama-$b/bin/llama-bench -m $M -p 512 -n 128 -fa 1 -r 3 -o csv > moe_${tag}_${b}_$r.csv 2>/dev/null
    echo "$tag $b r$r $(python3 -c "
import csv
for r in csv.DictReader(open('moe_${tag}_${b}_$r.csv')): print(('pp' if r['n_prompt']!='0' else 'tg'), round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1), end='  ')
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done; done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"
