#!/bin/bash
# chipStar 1.3.0 on the B70 server: official LLVM 20.1.8 binaries + SPIRV-LLVM-Translator llvm_release_200 from source.
set -e
L=$HOME/tools/LLVM-20.1.8-Linux-X64
cd $HOME/tools
if [ ! -x $L/bin/clang ]; then
  curl -sL -o llvm20.tar.xz https://github.com/llvm/llvm-project/releases/download/llvmorg-20.1.8/LLVM-20.1.8-Linux-X64.tar.xz
  tar xf llvm20.tar.xz && rm llvm20.tar.xz
fi
echo "STEP llvm ok: $($L/bin/clang --version | head -1)"
if [ ! -x $L/bin/llvm-spirv ]; then
  [ -d SPIRV-LLVM-Translator ] || git clone -q --depth 1 -b llvm_release_200 https://github.com/KhronosGroup/SPIRV-LLVM-Translator.git
  cmake -S SPIRV-LLVM-Translator -B SPIRV-LLVM-Translator/build -G Ninja -DCMAKE_C_COMPILER=$L/bin/clang -DCMAKE_CXX_COMPILER=$L/bin/clang++ -DCMAKE_EXE_LINKER_FLAGS=--ld-path=$HOME/tools/LLVM-23.1.6-Linux-X64/bin/ld.lld -DCMAKE_SHARED_LINKER_FLAGS=--ld-path=$HOME/tools/LLVM-23.1.6-Linux-X64/bin/ld.lld -DCMAKE_BUILD_TYPE=Release -DLLVM_DIR=$L/lib/cmake/llvm \
     -DLLVM_INCLUDE_TESTS=OFF -DCMAKE_PROJECT_INCLUDE_BEFORE=$HOME/tools/zstd_shim.cmake -DCMAKE_INSTALL_PREFIX=$L >/dev/null
  ninja -C SPIRV-LLVM-Translator/build -j 32 llvm-spirv | tail -3
  cp SPIRV-LLVM-Translator/build/tools/llvm-spirv/llvm-spirv $L/bin/
fi
echo "STEP translator ok: $($L/bin/llvm-spirv --version | head -2 | tail -1)"
mkdir -p $HOME/tools/oclstub && ln -sf /usr/lib/x86_64-linux-gnu/libOpenCL.so.1 $HOME/tools/oclstub/libOpenCL.so
cd $HOME/chipStar
git submodule update -q --init --recursive
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=$L/bin/clang -DCMAKE_CXX_COMPILER=$L/bin/clang++ -DCMAKE_EXE_LINKER_FLAGS=--ld-path=$HOME/tools/LLVM-23.1.6-Linux-X64/bin/ld.lld -DCMAKE_SHARED_LINKER_FLAGS=--ld-path=$HOME/tools/LLVM-23.1.6-Linux-X64/bin/ld.lld -DCMAKE_MODULE_LINKER_FLAGS=--ld-path=$HOME/tools/LLVM-23.1.6-Linux-X64/bin/ld.lld -DCMAKE_BUILD_TYPE=Release -DLLVM_CONFIG_BIN=$L/bin/llvm-config -DCMAKE_INSTALL_PREFIX=$HOME/tools/chipstar \
   -DCMAKE_PROJECT_INCLUDE_BEFORE=$HOME/tools/zstd_shim.cmake -DOpenCL_LIBRARY=$HOME/tools/oclstub/libOpenCL.so 2>&1 | grep -iE "opencl|level|error|warn" | head -20
ninja -C build -j 32 2>&1 | tail -3
ninja -C build install 2>&1 | tail -1
echo "STEP chipstar ok"
