#!/bin/bash
# chipStar 1.3.0 on the B70 server with the official LLVM 23.1.6 binaries (in-tree SPIR-V backend, the same LLVM OpenCuda's SPIR-V path uses).
set -e
L=$HOME/tools/LLVM-23.1.6-Linux-X64
mkdir -p $HOME/tools/oclstub && ln -sf /usr/lib/x86_64-linux-gnu/libOpenCL.so.1 $HOME/tools/oclstub/libOpenCL.so
cd $HOME/chipStar
git submodule update -q --init --recursive
rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_CONFIG_BIN=$L/bin/llvm-config -DCMAKE_INSTALL_PREFIX=$HOME/tools/chipstar \
   -DCMAKE_PROJECT_INCLUDE_BEFORE=$HOME/tools/zstd_shim.cmake -DOpenCL_LIBRARY=$HOME/tools/oclstub/libOpenCL.so 2>&1 | grep -iE "opencl|level|spir|error|llvm" | head -30
ninja -C build -j 32 2>&1 | grep -E "error|FAILED|^\[[0-9]+/[0-9]+\] Linking" | tail -15
ninja -C build install 2>&1 | tail -1
echo "STEP chipstar ok"
