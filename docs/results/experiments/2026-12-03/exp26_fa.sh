#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1; sed -i 's/\r$//' mk_fa_llama.py
SRC=~/llama-ocu-src-fa; B=~/llama-ocu-fa
rm -rf $SRC; rsync -a ~/llama-ocu-src-ids/ $SRC/ && python3 mk_fa_llama.py $SRC/ggml/src/ggml-cuda/fattn.cu
cmake -S $SRC -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/opencuda-perf/build/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv \
  -DGGML_CUDA=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DGGML_SYCL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > cfg_fa.log 2>&1
nice cmake --build $B -j 24 --target llama-bench test-backend-ops llama-perplexity -- -k 0 > build_fa.log 2>&1; echo "llama build rc=$?"; grep 'error:' build_fa.log | grep -v sleep.cu | head -3 | cut -c1-200
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || exit 1
timeout -s INT 3000 $B/bin/test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT > fa_tbo.log 2>&1; echo "FLASH_ATTN_EXT $(grep -oE '[0-9]+/[0-9]+ tests passed' fa_tbo.log | tail -1) fail=$(grep -c FAIL fa_tbo.log)"; grep FAIL fa_tbo.log | head -3 | cut -c1-200
ok || exit 2
cd compat
for M in Llama-3.2-1B-Instruct-Q4_K_M.gguf gemma-3-1b-it-Q4_K_M.gguf; do
  timeout -s INT 900 $B/bin/llama-perplexity -m $M -f ../train/docs.txt -c 512 -b 512 -ngl 999 --chunks 20 -fa on > pplfa_$M.log 2>&1
  echo "$M ppl fa-ocu $(grep -oE 'Final estimate: PPL = [0-9.]+' pplfa_$M.log | grep -oE '[0-9.]+$') (before: $(grep -oE 'Final estimate: PPL = [0-9.]+' ppl_ocu_$M.log | grep -oE '[0-9.]+$'))"
done
cd ..
csvp() { python3 -c "
import csv,sys
for r in csv.DictReader(sys.stdin): print(r['n_prompt']+':'+str(round(float(r['avg_ts']),0)), end=' ')"; }
for M in compat/Llama-3.2-1B-Instruct-Q4_K_M.gguf compat/gemma-3-1b-it-Q4_K_M.gguf $HOME/exp1/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf $HOME/exp11/models/Qwen3.8-27B-UD-Q4_K_M.gguf; do
  ok || exit 2
  o=$(timeout -s INT 1500 $B/bin/llama-bench -m $M -p 512,4096 -n 0 -fa 1 -r 2 -o csv 2>/dev/null | csvp)
  echo "$(basename $M) fa=1 ocu-fa: $o"
done
echo "=== done $(TZ=Asia/Seoul date +%T)"