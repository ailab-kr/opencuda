#!/bin/bash
cd ~/exp11; source ~/.opencuda/env-fa.sh; export OCU_SPV_KEEP_GOING=1
mkdir -p models train
F32=~/exp11/models/qwen3-0.6b-f32.gguf
if [ ! -f $F32 ]; then
  SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ | head -1)
  PYTHONPATH=~/llama-ocu-src-q8/gguf-py ~/qlora/.venv/bin/python ~/llama-ocu-src-q8/convert_hf_to_gguf.py $SNAP --outtype f32 --outfile $F32 > conv.log 2>&1; echo "convert rc=$?"; tail -2 conv.log
fi
ls -la $F32
# training text: llama.cpp's own docs (public, ~MBs)
cat ~/llama-ocu-src-q8/docs/*.md ~/llama-ocu-src-q8/docs/*/*.md ~/llama-ocu-src-q8/README.md 2>/dev/null | head -c 400000 > train/docs.txt; wc -c train/docs.txt
nice cmake --build ~/llama-ocu-qx -j 24 --target llama-finetune llama-perplexity -- -k 0 > build_ft.log 2>&1; echo "ocu build rc=$?"
export OCU_COMPUTE_CAPABILITY=7.0 OCU_PREBUILD_THREADS=0
ok() { ! ls /sys/class/devcoredump 2>/dev/null | grep -q devcd; }
ok || { echo dump; exit 1; }
cd train
/usr/bin/time -f "ocu wall %e s, maxrss %M KB" timeout -s INT 1800 ~/llama-ocu-qx/bin/llama-finetune --file docs.txt -ngl 999 --model $F32 -c 512 -b 512 -ub 512 -epochs 1 > ft_ocu.log 2>&1; echo "ocu finetune rc=$?"
tail -c 1500 ft_ocu.log | tr '\r' '\n' | grep -E 'train|val|wall|error|loss' | tail -6
ok || { echo STOP; exit 2; }
mv finetuned-model.gguf ft_ocu.gguf 2>/dev/null
( source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
  /usr/bin/time -f "sycl wall %e s, maxrss %M KB" timeout -s INT 1800 ~/llama-scale/build/bin/llama-finetune --file docs.txt -ngl 999 --model $F32 -c 512 -b 512 -ub 512 -epochs 1 > ft_sycl.log 2>&1; echo "sycl finetune rc=$?" )
tail -c 1500 ft_sycl.log | tr '\r' '\n' | grep -E 'train|val|wall|error|loss' | tail -6
mv finetuned-model.gguf ft_sycl.gguf 2>/dev/null
echo "=== done $(TZ=Asia/Seoul date +%T)"