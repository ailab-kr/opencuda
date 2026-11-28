#!/bin/bash
# Re-run chosen HeCBench programs with OpenCuda only (same rules as hec_run.sh). Usage: hec_some.sh out.csv bench...
H=$HOME/cmp/HeCBench/src; OUT=$HOME/cmp/hec; CSV=$1; shift
for b in "$@"; do
  d=$OUT/work2/ocu/$b; rm -rf $d; mkdir -p $(dirname $d); cp -r $H/$b $d
  ( cd $d
    source $HOME/.opencuda/env.sh >/dev/null; export OCU_BACKEND=opencl
    CCV="ocu-nvcc"; EX="--ocu-target=spirv"
    if ! timeout 300 make -j8 CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > build.log 2>&1; then echo "$b,ocu,build_fail,"; exit; fi
    timeout 180 make run CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > run1.log 2>&1
    t0=$(date +%s.%N); timeout 180 make run CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > run.log 2>&1; rc=$?; t1=$(date +%s.%N)
    s=$(echo "$t1 - $t0" | bc)
    if [ $rc = 124 ]; then st=timeout
    elif [ $rc != 0 ]; then st=crash
    elif grep -qiE "\bFAIL" run.log; then st=fail
    elif grep -qiE "\bPASS" run.log; then st=pass
    else st=ran; fi
    echo "$b,ocu,$st,$s" ) >> $CSV
done
