#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
T=~/opencuda-perf
for p in backends/interface/ocu_ops.h backends/opencl/ocl_backend.c backends/ops_ref/ocu_ops_ref.c libs/cublas/cublas.cu libs/cublas/include/ocu_cublas_ext.h tests/libs/cublas_q8_gemm.cu; do
  sed 's/\r$//' qxsync/$(basename $p) > $T/$p; done
sed 's/\r$//' qxsync/mk_q8_llama.py > mk_q8_llama.py
nice cmake --build $T/build -- -k 0 > tk_qx.log 2>&1; echo "toolkit rc=$? errors=$(grep -c 'error:' tk_qx.log)"; grep 'error:' tk_qx.log | grep -v -e collect2 -e bench_cublas | head -3 | cut -c1-200
(cd $T/build && timeout 300 ctest -R 'cublas_grouped|cublas_q8|ops' 2>&1 | grep -E 'tests passed|Failed' | tail -2)
OCU_TARGET=spirv ocu-nvcc -O2 -I $T/libs/cublas/include $T/tests/libs/cublas_q8_gemm.cu -lcublas -o qx_test 2>&1 | grep -i error | head -3
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo dump; exit 1; }
OCU_PREBUILD_THREADS=0 OCU_OPENCL_VERBOSE=1 timeout -s INT 600 ./qx_test 2>&1 | grep -v '^ocu opencl: [a-z]* *[0-9]' | tail -26; echo "qx rc=${PIPESTATUS[0]}"
ok || { echo STOP; exit 2; }
SRC=~/llama-ocu-src-q8; B=~/llama-ocu-qx
cp ~/llama-ocu-src-moe6/ggml/src/ggml-cuda/ggml-cuda.cu $SRC/ggml/src/ggml-cuda/ggml-cuda.cu && python3 mk_q8_llama.py $SRC/ggml/src/ggml-cuda/ggml-cuda.cu
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$T/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_qx.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_qx.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT > qx_tbo.log 2>&1
echo "MUL_MAT: $(grep -oE '[0-9]+/[0-9]+ tests passed' qx_tbo.log | tail -1) fail=$(grep -c FAIL qx_tbo.log)"; grep FAIL qx_tbo.log | head -3 | cut -c1-200
ok || { echo STOP; exit 2; }
M=~/exp11/models/Qwen3.8-27B-UD-Q4_K_M.gguf
OCU_OPENCL_TRACE=1 timeout -s INT 900 $B/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 1 -o csv > trqx.csv 2> trqx.err
grep -A40 'kernel time' trqx.err | grep '%' | grep -v memcpy | head -12 | sed -E 's/(_Z[A-Za-z0-9_]{0,60}).*/\1/' | cut -c1-140
ok || { echo STOP; exit 2; }
for spec in "q27:$M" "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" "inkling:$HOME/exp8/models/Inkling-2-Mini-Q4_K_M.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for b in ocu-q8 ocu-qx; do
    timeout -s INT 1200 ~/llama-$b/bin/llama-bench -m $MM -p 512 -n 0 -fa 0 -r 3 -o csv > qx_${tag}_${b}.csv 2>/dev/null
    echo "$tag $b pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('qx_${tag}_${b}.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done
done
( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; timeout -s INT 1200 ~/llama-scale/build/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 3 -o csv > qx_q27_sycl.csv 2>/dev/null )
echo "q27 sycl pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('qx_q27_sycl.csv')): print(round(float(r['avg_ts']),1))
" 2>/dev/null)"
echo "=== done $(TZ=Asia/Seoul date +%T)"