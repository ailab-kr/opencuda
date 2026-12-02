#!/bin/bash
# Exp 10 step 5: does the register file / build option change the slow matrix-vector kernels? q4_K, q6_K, iq4_xs at n=1 and n=8.
cd ~/exp10; source ~/.opencuda/env-perf.sh
while pgrep -f exp10_perfops.sh >/dev/null; do sleep 10; done
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo "fault dump present"; exit 1; }
P='type_a=(q4_K|q6_K|iq4_xs),type_b=f32,m=4096,n=(1|8),k=14336,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\],k_v=0'
for v in "default:" "grf256:-cl-intel-256-GRF-per-thread" "grf128:-cl-intel-128-GRF-per-thread" "nolarge:OCU_NOLARGE"; do
  name=${v%%:*}; opt=${v#*:}
  if [ "$opt" = OCU_NOLARGE ]; then extra="OCU_OPENCL_GRF_SPLIT=0"; opt=""; else extra=""; fi
  env $extra OCU_OPENCL_BUILD_OPTIONS="$opt" OCU_COMPUTE_CAPABILITY=7.0 timeout -s INT 900 ~/llama-ocu2/bin/test-backend-ops perf -b CUDA0 -o MUL_MAT -p "$P" > grf_$name.log 2>&1
  echo "== $name rc=$?"; grep -oE 'type_a=\w+,type_b=f32,m=4096,n=[18],|[0-9.]+ us/run' grf_$name.log | paste - - | head -6
  ok || { echo STOP; exit 2; }
done
