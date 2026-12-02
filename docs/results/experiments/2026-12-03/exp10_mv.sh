#!/bin/bash
# Exp 10 step 9: llama.cpp's matrix-vector (mmvq) launch tables on the B70 through OpenCuda.
# Device and host both pick the GENERIC table today; force each table in turn (same source otherwise) and measure tg.
set -u
source ~/.opencuda/env-fa.sh
SRC=~/llama-ocu-src-mv; B=~/llama-ocu5; OUT=~/exp10/mv
mkdir -p $OUT
if [ ! -d $SRC ]; then
  rsync -a --exclude .git ~/llama-ocu-src/ $SRC/
  python3 - <<'EOF'
import re, os
p = os.path.expanduser('~/llama-ocu-src-mv/ggml/src/ggml-cuda/mmvq.cu')
s = open(p).read()
s = s.replace('static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {\n',
              'static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {\n#ifdef GGML_MMVQ_FORCE_TABLE\n    return (mmvq_parameter_table_id) GGML_MMVQ_FORCE_TABLE;\n#endif\n', 1)
s = s.replace('static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {\n',
              'static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {\n#ifdef GGML_MMVQ_FORCE_TABLE\n    (void) cc; return (mmvq_parameter_table_id) GGML_MMVQ_FORCE_TABLE;\n#endif\n', 1)
s = '#include "mmvq_force.h"\n' + s
open(p, 'w').write(s)
EOF
  echo "" > $SRC/ggml/src/ggml-cuda/mmvq_force.h
  grep -c GGML_MMVQ_FORCE_TABLE $SRC/ggml/src/ggml-cuda/mmvq.cu
fi
export OCU_SPV_KEEP_GOING=1
if [ ! -f $B/build.ninja ]; then
  cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > $OUT/cfg.log 2>&1 || { echo cfg failed; exit 1; }
fi
# table ids: 0 GENERIC, 1 TURING, 2 GCN, 3 RDNA1, 4 RDNA2, 5 RDNA3_0, 6 RDNA4, 7 GB10, 8 ORIN
for v in ${MV_VARIANTS:-generic: orin:8 rdna4:6 turing:1 gcn:2}; do
  name=${v%%:*}; id=${v#*:}
  [ -x $OUT/$name/llama-bench ] && continue
  if [ -z "$id" ]; then echo "" > $SRC/ggml/src/ggml-cuda/mmvq_force.h; else echo "#define GGML_MMVQ_FORCE_TABLE $id" > $SRC/ggml/src/ggml-cuda/mmvq_force.h; fi
  t0=$(date +%s)
  nice cmake --build $B -j 24 --target llama-bench test-backend-ops -- -k 0 > $OUT/build_$name.log 2>&1; rc=$?
  echo "build $name rc=$rc $(( $(date +%s) - t0 ))s left_out=$(grep -c 'device code left out' $OUT/build_$name.log)"
  [ $rc = 0 ] || continue
  mkdir -p $OUT/$name; cp $B/bin/llama-bench $B/bin/test-backend-ops $OUT/$name/
done
echo "=== builds done $(TZ=Asia/Seoul date +%T)"
