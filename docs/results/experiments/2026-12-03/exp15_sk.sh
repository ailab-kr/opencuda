#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
T=~/opencuda-perf
for p in backends/opencl/ocl_backend.c tests/libs/cublas_q8_gemm.cu; do sed 's/\r$//' qxsync/$(basename $p) > $T/$p; done
nice cmake --build $T/build -- -k 0 > tk_sk.log 2>&1; echo "toolkit rc=$? errors=$(grep -c 'error:' tk_sk.log)"; grep 'error:' tk_sk.log | grep -v -e collect2 -e bench_cublas | head -3 | cut -c1-200
OCU_TARGET=spirv ocu-nvcc -O2 -I $T/libs/cublas/include $T/tests/libs/cublas_q8_gemm.cu -lcublas -o qx_test 2>&1 | grep -i error | head -3
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo dump; exit 1; }
OCU_PREBUILD_THREADS=0 timeout -s INT 600 ./qx_test 2>&1 | grep -E 'K4352|FAIL|PASS|SKIP'; echo "qx rc=${PIPESTATUS[0]}"
ok || { echo STOP; exit 2; }
B=~/llama-ocu-qx
nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > build_sk.log 2>&1; echo "llama build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o MUL_MAT > sk_tbo.log 2>&1
echo "MUL_MAT: $(grep -oE '[0-9]+/[0-9]+ tests passed' sk_tbo.log | tail -1) fail=$(grep -c FAIL sk_tbo.log)"
ok || { echo STOP; exit 2; }
M=~/exp11/models/Qwen3.8-27B-UD-Q4_K_M.gguf
OCU_OPENCL_TRACE=1 timeout -s INT 900 $B/bin/llama-bench -m $M -p 512 -n 0 -fa 0 -r 1 -o csv > trsk.csv 2> trsk.err
grep -A40 'kernel time' trsk.err | grep '%' | grep -v memcpy | grep -E 'qx|reduce' | head -10 | cut -c1-140
for spec in "q27:$M" "q36q4:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" "q36iq3:$HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf"; do
  tag=${spec%%:*}; MM=${spec#*:}
  for sp in 1 auto; do
    if [ $sp = auto ]; then unset OCU_OPENCL_QX_SPLIT; else export OCU_OPENCL_QX_SPLIT=$sp; fi
    timeout -s INT 1200 $B/bin/llama-bench -m $MM -p 512 -n 0 -fa 0 -r 3 -o csv > sk_${tag}_$sp.csv 2>/dev/null
    echo "$tag split=$sp pp512 $(python3 -c "
import csv
for r in csv.DictReader(open('sk_${tag}_$sp.csv')): print(round(float(r['avg_ts']),1), '+-', round(float(r['stddev_ts']),1))
" 2>/dev/null)"
    ok || { echo STOP; exit 2; }
  done
done
unset OCU_OPENCL_QX_SPLIT
echo "=== done $(TZ=Asia/Seoul date +%T)"