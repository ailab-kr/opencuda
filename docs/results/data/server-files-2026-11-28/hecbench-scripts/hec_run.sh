#!/bin/bash
# HeCBench coverage/speed: OpenCuda (ocu-nvcc --ocu-target=spirv, OpenCL backend) vs chipStar 1.3.0 (cucc).
# Sample: every 10th *-cuda program in alphabetical order. Unmodified sources; each tool builds in its own copy.
# Per tool: make (300 s limit), then `make run` twice (180 s limit each), the second one timed.
# Status: build_fail | timeout | crash (exit != 0) | fail (output has FAIL) | pass (has PASS) | ran (exit 0, no verdict)
H=$HOME/cmp/HeCBench/src; OUT=$HOME/cmp/hec; mkdir -p $OUT
LIST=$(ls $H | grep -- '-cuda$' | awk 'NR % 10 == 1')
echo "bench,tool,status,seconds" > $OUT/results.csv
for b in $LIST; do
  for tool in ocu chip; do
    d=$OUT/work/$tool/$b; rm -rf $d; mkdir -p $(dirname $d); cp -r $H/$b $d
    ( cd $d
      if [ $tool = ocu ]; then
        source $HOME/.opencuda/env.sh >/dev/null; export OCU_BACKEND=opencl
        CCV="ocu-nvcc"; EX="--ocu-target=spirv"
      else
        export PATH=$HOME/tools/chipstar/bin:$PATH LD_LIBRARY_PATH=$HOME/tools/chipstar/lib CHIP_LOGLEVEL=err
        CCV="cucc"; EX=""
      fi
      if ! timeout 300 make -j8 CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > build.log 2>&1; then echo "$b,$tool,build_fail,"; exit; fi
      timeout 180 make run CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > run1.log 2>&1
      t0=$(date +%s.%N); timeout 180 make run CC="$CCV" ARCH=sm_75 EXTRA_CFLAGS="$EX" > run.log 2>&1; rc=$?; t1=$(date +%s.%N)
      s=$(echo "$t1 - $t0" | bc)
      if [ $rc = 124 ]; then st=timeout
      elif [ $rc != 0 ]; then st=crash
      elif grep -qiE "\bFAIL" run.log; then st=fail
      elif grep -qiE "\bPASS" run.log; then st=pass
      else st=ran; fi
      echo "$b,$tool,$st,$s" ) >> $OUT/results.csv
  done
done
echo DONE >> $OUT/results.csv
