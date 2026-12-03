#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
sed -i 's/\r$//' mk_q4k_moe_llama.py
SRC=~/llama-ocu-src-ids; B=~/llama-ocu-ids
rm -rf $SRC; rsync -a ~/llama-ocu-src-vdn2/ $SRC/ && python3 mk_q4k_moe_llama.py $SRC/ggml/src/ggml-cuda/mmq.cu
cp ~/llama-ocu-src-q8/ggml/src/ggml-cuda/ggml-cuda.cu ~/llama-ocu-src-q8/ggml/src/ggml-cuda/sleep.cu $SRC/ggml/src/ggml-cuda/
cp ~/llama-ocu-src-q8/tests/test-backend-ops.cpp $SRC/tests/
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_ids.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_ids.log 2>&1; echo "llama build rc=$?"; grep 'error:' build_ids.log | grep -v sleep.cu | head -3 | cut -c1-200
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
timeout -s INT 2400 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > ids_tbo.log 2>&1; echo "MUL_MAT_ID $(grep -oE '[0-9]+/[0-9]+ tests passed' ids_tbo.log | tail -1) fail=$(grep -c FAIL ids_tbo.log)"
ok || exit 2
M=~/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
OCU_OPENCL_TRACE=1 timeout -s INT 900 $B/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 1 -o csv > trids.csv 2> trids.err
grep -A60 'kernel time' trids.err | grep -E 'ocu_moe|mm_ids' | cut -c1-110
for spec in "q36q4:$M" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for b in ocu-qx ocu-ids; do
    ok || exit 2
    timeout -s INT 1200 ~/llama-$b/bin/llama-bench -m $MM -p 512 -n 0 -fa 0 -r 3 -o csv > ids_${tag}_$b.csv 2>/dev/null
    echo "$tag $b pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('ids_${tag}_$b.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"