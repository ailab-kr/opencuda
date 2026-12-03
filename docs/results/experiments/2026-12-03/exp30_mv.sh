#!/bin/bash
# mmvq launch shape for one column on OpenGPU: warps per block (NW) x rows per block (RPB); NW 2 RPB 2 is the current
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1 OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
for cfg in "1 2" "4 2" "2 1" "2 4" "4 4" "1 1"; do
  set -- $cfg; NW=$1; RPB=$2
  SRC=~/llama-ocu-src-mv$NW$RPB; B=~/llama-ocu-mv
  rm -rf $SRC; rsync -a ~/llama-ocu-src-b2dw/ $SRC/
  python3 - "$SRC/ggml/src/ggml-cuda/mmvq.cu" $NW $RPB <<'EOF'
import sys
p, nw, rpb = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(p).read()
a = "        return ncols_dst == 1 ? 2 : 1;\n    }\n    return 1;\n}"
assert s.count(a) == 1
s = s.replace(a, "        return ncols_dst == 1 ? %s : 1;\n    }\n    return 1;\n}" % nw)
b = "        if (ncols_dst == 1) {\n            return small_k ? nwarps : 2;\n        }"
assert s.count(b) == 1
s = s.replace(b, "        if (ncols_dst == 1) {\n            return small_k ? nwarps : %s;\n        }" % rpb)
open(p, "w").write(s)
EOF
  rm -rf $B
  cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
    -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
    -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_mv.log 2>&1
  nice cmake --build $B -j 24 --target llama-bench -- -k 0 > build_mv.log 2>&1
  r=""
  for M in models/Qwen3.8-27B-UD-Q4_K_M.gguf compat/Llama-3.2-1B-Instruct-Q4_K_M.gguf $HOME/exp1/models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf; do
    ok || exit 1
    v=$(timeout -s INT 900 $B/bin/llama-bench -m $M -p 0 -n 64 -fa 1 -r 3 -o csv 2>/dev/null | python3 -c "
import csv,sys
for r in csv.DictReader(sys.stdin): print(round(float(r['avg_ts']),1))")
    r="$r $(basename $M | cut -c1-12):$v"
  done
  echo "NW$NW RPB$RPB $r"
  rm -rf $SRC
done
rm -rf ~/llama-ocu-mv
echo "=== done $(TZ=Asia/Seoul date +%T)"