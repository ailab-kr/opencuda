#!/bin/bash
# Build-only sweep of every HeCBench *-cuda program with the DEV toolkit (~/opencuda-dev),
# same rules as cmp/hec_full.sh (unmodified sources, make, 300 s), no GPU use.
# Usage: sweep.sh <outdir>   (resumable: programs already in <outdir>/build.csv are skipped)
H=$HOME/cmp/HeCBench/src; OUT=${1:-$HOME/cmp/sweep}; mkdir -p $OUT/logs $OUT/work
CSV=$OUT/build.csv; [ -f $CSV ] || echo "bench,status,first_error" > $CSV
one() {
  b=$1; OUT=$2; H=$HOME/cmp/HeCBench/src
  grep -q "^$b," $OUT/build.csv && return
  avail=$(df --output=avail -k $HOME | tail -1); [ "$avail" -lt 15000000 ] && { echo "$b,skipped_low_disk," >> $OUT/build.csv; return; }
  # work/src mirrors src with symlinks (programs include ../<sibling>/...); the one being built is a real copy
  d=$OUT/work/src/$b; rm -rf $d; cp -r $H/$b $d
  ( cd $d; source $HOME/.opencuda/env-dev.sh >/dev/null; export OCU_BACKEND=opencl
    timeout 300 make -j2 CC=ocu-nvcc ARCH=sm_75 EXTRA_CFLAGS="--ocu-target=spirv -D__NVCC__" > build.log 2>&1; rc=$?
    if [ $rc = 0 ]; then st=ok; elif [ $rc = 124 ]; then st=timeout; else st=fail; fi
    e=$(grep -m1 -E 'error:|fatal error|undefined reference|cu2spv:|No rule to make' build.log | sed "s|$d/||g; s|$HOME|~|g; s/,/;/g" | cut -c1-200)
    tail -c 100000 build.log > $OUT/logs/$b.log
    echo "$b,$st,$e" >> $OUT/build.csv )
  rm -rf $d; ln -s $H/$b $d
}
export -f one
mkdir -p $OUT/work/src
for x in $H/*; do [ -e $OUT/work/src/$(basename $x) ] || ln -s $x $OUT/work/src/$(basename $x); done
[ -e $OUT/work/include ] || ln -s $H/../include $OUT/work/include 2>/dev/null
ls $H | grep -- '-cuda$' | nice -n 19 xargs -P 4 -I{} bash -c 'one {} '"$OUT"
echo SWEEP_DONE >> $OUT/status
