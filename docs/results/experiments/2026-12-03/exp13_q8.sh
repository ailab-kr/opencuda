#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
T=~/opencuda-perf
for p in backends/interface/ocu_ops.h backends/opencl/ocl_backend.c libs/cublas/cublas.cu libs/cublas/include/ocu_cublas_ext.h tests/libs/cublas_q8_gemm.cu tests/CMakeLists.txt; do
  sed 's/\r$//' q8sync/$(basename $p) > $T/$p; done
sed 's/\r$//' q8sync/mk_q8_llama.py > mk_q8_llama.py
nice cmake --build $T/build -- -k 0 > tk_q8.log 2>&1; echo "toolkit rc=$? errors=$(grep -c 'error:' tk_q8.log)"; grep 'error:' tk_q8.log | grep -v -e collect2 -e bench_cublas | head -3 | cut -c1-200
(cd $T/build && timeout 300 ctest -R 'cublas_grouped|cublas_q8|ops' 2>&1 | grep -E 'tests passed|Failed' | tail -2)
OCU_TARGET=spirv ocu-nvcc -O2 -I $T/libs/cublas/include $T/tests/libs/cublas_q8_gemm.cu -lcublas -o q8_test 2>&1 | grep -i error | head -3
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo dump; exit 1; }
OCU_PREBUILD_THREADS=0 timeout -s INT 300 ./q8_test; echo "q8 rc=$?"
ok || { echo STOP; exit 2; }
SRC=~/llama-ocu-src-q8; B=~/llama-ocu-q8
rm -rf $SRC; rsync -a ~/llama-ocu-src-moe6/ $SRC/ && python3 mk_q8_llama.py $SRC/ggml/src/ggml-cuda/ggml-cuda.cu
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$T/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_q8.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_q8.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT > q8_tbo.log 2>&1
echo "MUL_MAT: $(grep -oE '[0-9]+/[0-9]+ tests passed' q8_tbo.log | tail -1) fail=$(grep -c FAIL q8_tbo.log)"; grep FAIL q8_tbo.log | head -3 | cut -c1-200
ok || { echo STOP; exit 2; }
OCU_OPENCL_TRACE=1 timeout -s INT 900 $B/bin/llama-bench -m ~/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -p 512 -n 0 -fa 0 -r 1 -o csv > trq8.csv 2> trq8.err
grep -A30 'kernel time' trq8.err | grep '%' | grep -v memcpy | head -10 | sed -E 's/(_Z[A-Za-z0-9_]{0,70}).*/\1/' | cut -c1-150
ok || { echo STOP; exit 2; }
for spec in "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf" "q27:$HOME/exp11/models/Qwen3.8-27B-UD-Q4_K_M.gguf"; do
  tag=${spec%%:*}; M=${spec#*:}
  for r in 1 2; do for b in ocu-moe6 ocu-q8; do
    timeout -s INT 1200 ~/llama-$b/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 3 -o csv > q8_${tag}_${b}_$r.csv 2>/dev/null
    echo "$tag $b r$r pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('q8_${tag}_${b}_$r.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done; done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"