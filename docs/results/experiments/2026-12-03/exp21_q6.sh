#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1; T=~/opencuda-perf
for p in backends/interface/ocu_ops.h backends/opencl/ocl_backend.c libs/cublas/cublas.cu libs/cublas/include/ocu_cublas_ext.h tests/libs/cublas_grouped_q4k.cu; do sed 's/\r$//' q6sync/$(basename $p) > $T/$p; done
sed 's/\r$//' q6sync/mk_q4k_moe_llama.py > mk_q4k_moe_llama.py
nice cmake --build $T/build -- -k 0 > tk_q6.log 2>&1; echo "toolkit errors=$(grep -c 'error:' tk_q6.log)"; grep 'error:' tk_q6.log | grep -v -e collect2 -e bench_cublas | head -3
(cd $T/build && timeout 900 ctest -j4 2>&1 | grep -E 'tests passed|Failed|\*\*\*' | tail -3)
OCU_TARGET=spirv ocu-nvcc -O2 -I $T/libs/cublas/include $T/tests/libs/cublas_grouped_q4k.cu -lcublas -o gq_test 2>&1 | grep -i error | head -3
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
OCU_PREBUILD_THREADS=0 timeout 600 ./gq_test 2>&1 | grep -E 'Q6_K|FAIL|PASS|SKIP'
ok || exit 2
SRC=~/llama-ocu-src-ids; B=~/llama-ocu-ids
cp ~/llama-ocu-src-vdn2/ggml/src/ggml-cuda/mmq.cu $SRC/ggml/src/ggml-cuda/mmq.cu && python3 mk_q4k_moe_llama.py $SRC/ggml/src/ggml-cuda/mmq.cu
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_q6.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 2400 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID > q6_tbo.log 2>&1; echo "MUL_MAT_ID $(grep -oE '[0-9]+/[0-9]+ tests passed' q6_tbo.log | tail -1) fail=$(grep -c FAIL q6_tbo.log)"
ok || exit 2
P='n_mats=256,n_used=8,b=0,m=(512|2048),n=512,k=(2048|512),'
timeout -s INT 900 $B/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT_ID -p "type_a=q6_K,.*$P" > q6_perf.log 2>&1
grep -oE 'type_a=\w+,type_b=f32,n_mats=256,n_used=8,b=0,m=[0-9]+,n=512,k=[0-9]+|[0-9.]+ us/run' q6_perf.log | paste - - | sed -E 's/type_b=f32,n_mats=256,n_used=8,b=0,//'
M=~/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
OCU_OPENCL_TRACE=1 timeout -s INT 900 $B/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 1 -o csv > trq6.csv 2> trq6.err
grep -A60 'kernel time' trq6.err | grep -E 'ocu_moe|q6k|mul_mat_q' | cut -c1-110
for spec in "q36q4:$M" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for r in 1 2; do
    ok || exit 2
    timeout -s INT 1200 $B/bin/llama-bench -m $MM -p 512 -n 0 -fa 0 -r 3 -o csv > q6_${tag}_$r.csv 2>/dev/null
    echo "$tag r$r pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('q6_${tag}_$r.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
  done
done
echo "=== done $(TZ=Asia/Seoul date +%T)"