#!/bin/bash
# Build and run every HeCBench *-cuda program, unmodified, with OpenCuda
# (ocu-nvcc --ocu-target=spirv, OpenCL backend) and with chipStar (cucc),
# under the same rules, and record one CSV row per program and toolchain.
#
#   HECBENCH=<HeCBench checkout> OUT=<results folder> \
#   OCU_ENV=<script that puts ocu-nvcc on PATH> CHIPSTAR=<chipStar prefix> \
#   tools/bench/hecbench_compare.sh
#
# Rules: `make` with the toolchain (300 s), then `make run` twice (180 s
# each); the second run is timed. Status: build_fail, timeout, crash
# (non-zero exit), fail (printed FAIL or NOT PASSED), pass (printed PASS), ran (finished,
# printed neither). The two toolchains alternate per program, so a change in
# the machine's state affects both. Only logs are kept (OUT/logs/<tool>/),
# each work copy is deleted. Resumable: programs already in the CSV are
# skipped. Summary: tools/bench/hecbench_summary.py OUT.
#
# Guarding the GPU (a shared machine took 5,500 GPU resets in two hours when
# failing kernels were submitted again and again):
#   - a program whose first `make run` times out or exits non-zero is not run
#     a second time; its status and time come from that one run;
#   - after every run, if the kernel recorded a new GPU fault (a new entry
#     under /sys/class/devcoredump, readable without root), the whole batch
#     stops ("STOP gpu fault after <bench> (<tool>)" in the CSV) and is not
#     resumed by itself: find the cause first;
#   - it does not start, and stops after the current program, while the
#     OpenCL backend's fault marker exists (OCU_OPENCL_FAULT_MARKER, else
#     ~/.cache/opencuda/gpu-fault), as the backend itself refuses the GPU then;
#   - SKIP=<file> lists programs (one per line) not to run at all;
#     tools/bench/hecbench_gpu_faults_b70.txt holds the 27 that ended in a
#     GPU-side failure (launch failure, abort, segfault) or a 180 s timeout
#     on an Arc Pro B70 on 2026-11-28: validate those one kernel at a time.
#   GPU_GUARD=0 turns the fault check off (not recommended).
set -u
H=${HECBENCH:?set HECBENCH to a HeCBench checkout}/src
OUT=${OUT:?set OUT to a results folder}
OCU_ENV=${OCU_ENV:-$HOME/.opencuda/env.sh}
CHIPSTAR=${CHIPSTAR:-$HOME/tools/chipstar}
ARCH=${ARCH:-sm_75}
CSV=$OUT/results_full.csv
SKIP=${SKIP:-}
GPU_GUARD=${GPU_GUARD:-1}
FAULT_DIR=${FAULT_DIR:-/sys/class/devcoredump}   # where the kernel lists GPU fault dumps
TOOLS=${TOOLS:-ocu chip}
mkdir -p $OUT/logs/ocu $OUT/logs/chip $OUT/work
[ -f $CSV ] || echo "bench,tool,status,seconds" > $CSV
if grep -q '^STOP gpu fault' $CSV; then
  echo "hecbench_compare: the CSV ends a batch stopped by a GPU fault; remove that line once the cause is understood" >&2
  exit 2
fi
# the OpenCL backend's fault marker (backends/opencl: a device-side failure was seen)
FAULT_MARKER=${OCU_OPENCL_FAULT_MARKER:-${XDG_CACHE_HOME:-$HOME/.cache}/opencuda/gpu-fault}
marker_stop() {
  if [ "$GPU_GUARD" != 0 ] && [ -e "$FAULT_MARKER" ]; then
    echo "hecbench_compare: a GPU fault is recorded in $FAULT_MARKER ($(tail -1 "$FAULT_MARKER")); not starting GPU work" >&2
    return 0
  fi
  return 1
}
marker_stop && exit 2
# newest GPU fault record (seconds since the epoch, 0 if none)
last_fault() {
  for f in "$FAULT_DIR"/devcd*; do
    [ -e "$f" ] && { stat -c %Y "$f" 2>/dev/null || stat -f %m "$f"; }   # GNU or BSD stat
  done | sort -n | tail -1 | grep . || echo 0
}
for b in $(ls $H | grep -- '-cuda$'); do
  [ -n "$SKIP" ] && grep -qx "$b" "$SKIP" && continue
  for tool in $TOOLS; do
    grep -q "^$b,$tool," $CSV && continue
    fault0=$(last_fault)
    avail=$(df --output=avail -k $OUT | tail -1)
    if [ "$avail" -lt 8000000 ]; then echo "STOP low disk ($avail KB)" >> $CSV; exit 1; fi
    d=$OUT/work/$tool/$b; rm -rf $d; mkdir -p $(dirname $d); cp -r $H/$b $d
    ( cd $d
      if [ $tool = ocu ]; then
        # OCU_TARGET too: 16 HeCBench Makefiles do not pass EXTRA_CFLAGS on
        # to the compiler (they would otherwise get CPU-target builds)
        source $OCU_ENV >/dev/null; export OCU_BACKEND=opencl OCU_TARGET=spirv
        CCV="ocu-nvcc"; EX="--ocu-target=spirv"
      else
        export PATH=$CHIPSTAR/bin:$PATH LD_LIBRARY_PATH=$CHIPSTAR/lib CHIP_LOGLEVEL=err
        CCV="cucc"; EX=""
      fi
      if ! timeout 300 make -j8 CC="$CCV" ARCH=$ARCH EXTRA_CFLAGS="$EX" > build.log 2>&1; then echo "$b,$tool,build_fail,"; exit; fi
      t0=$(date +%s.%N); timeout 180 make run CC="$CCV" ARCH=$ARCH EXTRA_CFLAGS="$EX" > run1.log 2>&1; rc=$?; t1=$(date +%s.%N)
      if [ $rc = 0 ] && { [ "$GPU_GUARD" = 0 ] || [ "$(last_fault)" -le "$fault0" ]; }; then
        # a second, timed run only after a first that finished without a GPU fault
        t0=$(date +%s.%N); timeout 180 make run CC="$CCV" ARCH=$ARCH EXTRA_CFLAGS="$EX" > run.log 2>&1; rc=$?; t1=$(date +%s.%N)
      else
        cp run1.log run.log
      fi
      s=$(echo "$t1 - $t0" | bc)
      if [ $rc = 124 ]; then st=timeout
      elif [ $rc != 0 ]; then st=crash
      elif grep -qiE "\bFAIL|NOT PASS" run.log; then st=fail
      elif grep -qiE "\bPASS" run.log; then st=pass
      else st=ran; fi
      echo "$b,$tool,$st,$s" ) >> $CSV
    tail -c 200000 $d/build.log > $OUT/logs/$tool/$b.build.log 2>/dev/null
    tail -c 200000 $d/run.log > $OUT/logs/$tool/$b.run.log 2>/dev/null
    rm -rf $d
    if [ "$GPU_GUARD" != 0 ] && [ "$(last_fault)" -gt "$fault0" ]; then
      echo "STOP gpu fault after $b ($tool)" >> $CSV
      echo "hecbench_compare: GPU fault recorded during $b ($tool); batch stopped" >&2
      exit 2
    fi
    if marker_stop; then
      echo "STOP gpu fault after $b ($tool)" >> $CSV
      exit 2
    fi
  done
done
echo DONE >> $CSV
