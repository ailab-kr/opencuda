#!/bin/bash
set -e
cd $HOME/chipStar && rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_CONFIG_BIN=$HOME/tools/llvm-chipstar-22/bin/llvm-config -DCMAKE_INSTALL_PREFIX=$HOME/tools/chipstar \
   -DOpenCL_LIBRARY=$HOME/tools/oclstub/libOpenCL.so -DOpenCL_INCLUDE_DIR=$HOME/qlora/.venv/include 2>&1 | grep -iE "spir|error|backend" | head -20
ninja -C build -j 32 2>&1 | grep -E "error|FAILED" | head -10
ninja -C build install 2>&1 | tail -1
echo "STEP chipstar done"
