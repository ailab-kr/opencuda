#!/bin/bash
# Exp 10 step 9c: custom mmvq launch shapes. GGML_MMVQ_NW_<a>_<b>_<c> = nwarps for ncols 1 / 2-4 / 5-8, GGML_MMVQ_RPB1 = rows per block at ncols 1.
set -u
source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
SRC=~/llama-ocu-src-mv; B=~/llama-ocu5; OUT=~/exp10/mv
F=$SRC/ggml/src/ggml-cuda/mmvq.cu
if ! grep -q GGML_MMVQ_NW1 $F; then
  python3 - <<'EOF'
import os
p = os.path.expanduser('~/llama-ocu-src-mv/ggml/src/ggml-cuda/mmvq.cu')
s = open(p).read()
a = 'static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {\n'
assert a in s
s = s.replace(a, a + '#ifdef GGML_MMVQ_NW1\n    (void) type; (void) table_id; (void) small_k; (void) halve_iters;\n    return ncols_dst == 1 ? GGML_MMVQ_NW1 : ncols_dst <= 4 ? GGML_MMVQ_NW2 : ncols_dst <= 8 ? GGML_MMVQ_NW5 : 1;\n#endif\n', 1)
b = 'static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {\n'
assert b in s
s = s.replace(b, b + '#ifdef GGML_MMVQ_RPB1\n    (void) type; (void) table_id;\n    if (ncols_dst == 1) return small_k ? nwarps : GGML_MMVQ_RPB1;\n    return ncols_dst <= 8 ? GGML_MMVQ_RPB2 : 1;\n#endif\n', 1)
open(p, 'w').write(s)
EOF
  grep -c 'GGML_MMVQ_NW1\|GGML_MMVQ_RPB1' $F
fi
# name:nw1,nw2,nw5,rpb1,rpb2
for v in ${MV2:-c2122:2,1,1,2,2 c1111:1,1,1,1,1 c2112:2,1,1,1,2 c2222:2,2,2,1,2 c1121:1,1,1,2,1 c2211:2,2,1,1,1}; do
  name=${v%%:*}; IFS=, read n1 n2 n5 r1 r2 <<< "${v#*:}"
  [ -x $OUT/$name/llama-bench ] && continue
  printf '#define GGML_MMVQ_NW1 %s\n#define GGML_MMVQ_NW2 %s\n#define GGML_MMVQ_NW5 %s\n#define GGML_MMVQ_RPB1 %s\n#define GGML_MMVQ_RPB2 %s\n' $n1 $n2 $n5 $r1 $r2 > $SRC/ggml/src/ggml-cuda/mmvq_force.h
  t0=$(date +%s)
  nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > $OUT/build_$name.log 2>&1; rc=$?
  echo "build $name rc=$rc $(( $(date +%s) - t0 ))s"
  [ $rc = 0 ] || { grep -m3 error $OUT/build_$name.log; continue; }
  mkdir -p $OUT/$name; cp $B/bin/llama-bench $B/bin/test-backend-ops $OUT/$name/
done
echo "=== builds done $(TZ=Asia/Seoul date +%T)"
