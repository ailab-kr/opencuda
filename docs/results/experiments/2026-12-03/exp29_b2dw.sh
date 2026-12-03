#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1; sed -i 's/\r$//' mk_b2dw_llama.py
SRC=~/llama-ocu-src-b2dw; B=~/llama-ocu-b2dw
rm -rf $SRC; rsync -a ~/llama-ocu-src-q8dw/ $SRC/ && python3 mk_b2dw_llama.py $SRC/ggml/src/ggml-cuda/vecdotq.cuh
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_b2dw.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_b2dw.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT > b2dw_tbo.log 2>&1; echo "MUL_MAT $(grep -oE '[0-9]+/[0-9]+ tests passed' b2dw_tbo.log | tail -1) fail=$(grep -c FAIL b2dw_tbo.log)"
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > b2dw_tbo2.log 2>&1; echo "MUL_MAT_ID $(grep -oE '[0-9]+/[0-9]+ tests passed' b2dw_tbo2.log | tail -1)"
ok || exit 2
P='m=17408,n=1,k=5120'
for b in q8dw b2dw; do
  timeout -s INT 900 ~/llama-ocu-$b/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "type_a=(q6_K|q4_0|q5_0|iq4_nl|q3_K|iq3_s|q8_0),type_b=f32,$P" > mvb2dw_$b.log 2>&1
  echo "== $b $(grep -oE 'type_a=\w+|[0-9.]+ us/run' mvb2dw_$b.log | paste - - | tr '\n' ' ')"
done
for spec in "q27:$HOME/exp11/models/Qwen3.8-27B-UD-Q4_K_M.gguf" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "llama1b:$HOME/exp11/compat/Llama-3.2-1B-Instruct-Q4_K_M.gguf" "gemma:$HOME/exp11/compat/gemma-3-1b-it-Q4_K_M.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for b in q8dw b2dw; do
    ok || exit 2
    timeout -s INT 1200 ~/llama-ocu-$b/bin/llama-bench -m $MM -p 0 -n 128 -fa 1 -r 3 -o csv > b2dw_${tag}_$b.csv 2>/dev/null
    echo "$tag $b tg128 $(python3 -c "
import csv
for r in csv.DictReader(open('b2dw_${tag}_$b.csv')): print(round(float(r['avg_ts']),2), '+-', round(float(r['stddev_ts']),2))
" 2>/dev/null)"
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"