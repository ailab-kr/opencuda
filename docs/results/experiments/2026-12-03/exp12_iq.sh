#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
T=~/opencuda-perf
for p in backends/interface/ocu_ops.h backends/opencl/ocl_backend.c backends/ops_ref/ocu_ops_ref.c libs/cublas/cublas.cu libs/cublas/include/ocu_cublas_ext.h tests/libs/cublas_grouped_q4k.cu; do
  sed 's/\r$//' iqsync/$(basename $p) > $T/$p; done
sed -i 's/\r$//' iqsync/mk_q4k_moe_llama.py; cp iqsync/mk_q4k_moe_llama.py mk_q4k_moe_llama.py
nice cmake --build $T/build -- -k 0 > tk_iq.log 2>&1; echo "toolkit rc=$? errors=$(grep -c 'error:' tk_iq.log)"; grep 'error:' tk_iq.log | grep -v -e collect2 -e bench_cublas | head -3 | cut -c1-200
(cd $T/build && timeout 300 ctest -R 'cublas_grouped|ops' 2>&1 | grep -E 'tests passed|Failed' | tail -2)
OCU_TARGET=spirv ocu-nvcc -O2 -I $T/libs/cublas/include $T/tests/libs/cublas_grouped_q4k.cu -lcublas -o gq_test 2>&1 | grep -i error | head -3
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo dump; exit 1; }
OCU_PREBUILD_THREADS=0 timeout -s INT 300 ./gq_test; echo "gq rc=$?"
ok || { echo STOP; exit 2; }
SRC=~/llama-ocu-src-moe6; B=~/llama-ocu-moe6
rm -rf $SRC; rsync -a ~/llama-ocu-src-vdn2/ $SRC/ && python3 mk_q4k_moe_llama.py $SRC/ggml/src/ggml-cuda/mmq.cu
sed -i 's/GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S}) {/GGML_TYPE_Q6_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S}) {/' $SRC/tests/test-backend-ops.cpp
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$T/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_moe6.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_moe6.log 2>&1; echo "llama build rc=$?"; grep -m3 'error' build_moe6.log | cut -c1-200
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 2400 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > moe6_tbo.log 2>&1
echo "MUL_MAT_ID: $(grep -oE '[0-9]+/[0-9]+ tests passed' moe6_tbo.log | tail -1) fail=$(grep -c FAIL moe6_tbo.log)"; grep FAIL moe6_tbo.log | head -3 | cut -c1-200
ok || { echo STOP; exit 2; }
P='n_mats=256,n_used=8,b=0,m=(512|2048),n=512,k=(2048|512),'
for b in moe5 moe6; do
timeout -s INT 900 ~/llama-ocu-$b/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT_ID -p "type_a=iq[23]_s,.*$P" > ${b}_iqperf.log 2>&1
echo "== $b"; grep -oE 'type_a=\w+,type_b=f32,n_mats=256,n_used=8,b=0,m=[0-9]+,n=512,k=[0-9]+|[0-9.]+ us/run' ${b}_iqperf.log | paste - - | sed -E 's/type_b=f32,n_mats=256,n_used=8,b=0,//'
done
M=~/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf
for r in 1 2; do for b in ocu-moe5 ocu-moe6; do for fa in 0 1; do
  timeout -s INT 1200 ~/llama-$b/bin/llama-bench -m $M -p 512 -n 0 -fa $fa -r 3 -o csv > iq_${b}_${fa}_$r.csv 2>/dev/null
  echo "q36iq3 $b fa$fa r$r pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('iq_${b}_${fa}_$r.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
  ok || { echo STOP; exit 2; }
done; done; done
echo "=== done $(TZ=Asia/Seoul date +%T)"