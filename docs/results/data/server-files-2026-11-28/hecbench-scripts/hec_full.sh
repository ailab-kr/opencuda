#!/bin/bash
# HeCBench full coverage: every *-cuda program, OpenCuda (ocu-nvcc --ocu-target=spirv) vs chipStar 1.3.0 (cucc).
# Same rules as hec_run.sh: unmodified sources, make (300 s), `make run` twice (180 s each), second timed.
# Keeps only logs (full_logs/<tool>/<bench>.{build,run}.log) and deletes each work copy (disk is ~95% full).
# Resumable: programs already in results_full.csv are skipped.
H=$HOME/cmp/HeCBench/src; OUT=$HOME/cmp/hec; CSV=$OUT/results_full.csv; LOG=$OUT/full_logs
mkdir -p $LOG/ocu $LOG/chip $OUT/wfull
[ -f $CSV ] || echo "bench,tool,status,seconds" > $CSV
for b in $(ls $H | grep -- '-cuda$'); do
  for tool in ocu chip; do
    grep -q "^$b,$tool," $CSV && continue
    avail=$(df --output=avail -k $HOME | tail -1)
    if [ "$avail" -lt 8000000 ]; then echo "STOP low disk ($avail KB)" >> $CSV; exit 1; fi
    d=$OUT/wfull/$tool/$b; rm -rf $d; mkdir -p $(dirname $d); cp -r $H/$b $d
    ( cd $d
      if [ $tool = ocu ]; then
        source $HOME/.opencuda/env.sh >/dev/null; export OCU_BACKEND=opencl OCU_TARGET=spirv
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
      echo "$b,$tool,$st,$s" ) >> $CSV
    tail -c 200000 $d/build.log > $LOG/$tool/$b.build.log 2>/dev/null
    tail -c 200000 $d/run.log > $LOG/$tool/$b.run.log 2>/dev/null
    rm -rf $d
  done
done
echo DONE >> $CSV
