#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1; sed -i 's/\r$//' mk_q8dw_llama.py
SRC=~/llama-ocu-src-q8dw; B=~/llama-ocu-q8dw
rm -rf $SRC; rsync -a ~/llama-ocu-src-fa/ $SRC/ && python3 mk_q8dw_llama.py $SRC/ggml/src/ggml-cuda/vecdotq.cuh
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_q8dw.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_q8dw.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT > q8dw_tbo.log 2>&1; echo "MUL_MAT $(grep -oE '[0-9]+/[0-9]+ tests passed' q8dw_tbo.log | tail -1) fail=$(grep -c FAIL q8dw_tbo.log)"
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > q8dw_tbo2.log 2>&1; echo "MUL_MAT_ID $(grep -oE '[0-9]+/[0-9]+ tests passed' q8dw_tbo2.log | tail -1)"
ok || exit 2
P='m=(17408|5120|4096|2048),n=1,k=(5120|2048|4096)'
for b in fa q8dw; do
  timeout -s INT 900 ~/llama-ocu-$b/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "type_a=q8_0,type_b=f32,$P" > mvq8_$b.log 2>&1
  echo "== $b $(grep -oE 'm=[0-9]+,n=1,k=[0-9]+|[0-9.]+ us/run' mvq8_$b.log | paste - - | tr '\n' ' ')"
done
for spec in "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "q06:$HOME/night/m/Qwen3-0.6B-Q8_0.gguf" "gemma:$HOME/exp11/compat/gemma-3-1b-it-Q4_K_M.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for b in fa q8dw; do
    ok || exit 2
    timeout -s INT 1200 ~/llama-ocu-$b/bin/llama-bench -m $MM -p 0 -n 128 -fa 1 -r 3 -o csv > q8dw_${tag}_$b.csv 2>/dev/null
    echo "$tag $b tg128 $(python3 -c "
import csv
for r in csv.DictReader(open('q8dw_${tag}_$b.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"