#!/bin/bash
set -e
P=$HOME/tools/llvm-chipstar-22
cd $HOME/tools && rm -rf SPIRV-LLVM-Translator-22
git clone -q --depth 1 -b llvm_release_220 https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git SPIRV-LLVM-Translator-22
cmake -S SPIRV-LLVM-Translator-22 -B SPIRV-LLVM-Translator-22/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_DIR=$P/lib/cmake/llvm -DLLVM_INCLUDE_TESTS=OFF -DLLVM_SPIRV_BUILD_EXTERNAL=YES > /dev/null
ninja -C SPIRV-LLVM-Translator-22/build -j 32 llvm-spirv 2>&1 | grep -E "error|FAILED" | head
cp SPIRV-LLVM-Translator-22/build/tools/llvm-spirv/llvm-spirv $P/bin/
$P/bin/llvm-spirv --version
bash $HOME/tools/build_chipstar_only.sh
