#!/bin/bash
# LLVM 22 with chipStar's patches (as chipStar/scripts/configure_llvm.sh --version 22 --variant native applies them),
# shallow clone, clang only, host + SPIR-V targets, shared libLLVM. Then chipStar 1.3.0 against it.
set -e
P=$HOME/tools/llvm-chipstar-22
cd $HOME/tools
if [ ! -d llvm-project-22 ]; then
  git clone -q --depth 1 -b release/22.x https://github.com/llvm/llvm-project.git llvm-project-22
  cd llvm-project-22
  for p in 0001-0004-spirv-version-and-extensions-llvm22.patch 0005-fix-archive-data-layout.patch 0006-macos-hip-spirv-llvm22.patch; do
    git apply $HOME/chipStar/llvm-patches/llvm/$p && echo "applied $p"
  done
  cd ..
fi
echo "STEP source ok: $(git -C llvm-project-22 log --oneline -1)"
if [ ! -x $P/bin/clang ]; then
  cmake -S llvm-project-22/llvm -B llvm-project-22/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$P \
    -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD="host;SPIRV" -DLLVM_ENABLE_ASSERTIONS=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DCLANG_DEFAULT_PIE_ON_LINUX=off -DCMAKE_INSTALL_RPATH=$P/lib -DLLVM_LINK_LLVM_DYLIB=ON -DLLVM_BUILD_LLVM_DYLIB=ON \
    -DLLVM_PARALLEL_LINK_JOBS=4 > /dev/null
  ninja -C llvm-project-22/build -j 40 install | tail -2
fi
echo "STEP llvm ok: $($P/bin/clang --version | head -1)"
cd $HOME/chipStar && rm -rf build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLVM_CONFIG_BIN=$P/bin/llvm-config -DCMAKE_INSTALL_PREFIX=$HOME/tools/chipstar \
   -DOpenCL_LIBRARY=$HOME/tools/oclstub/libOpenCL.so 2>&1 | grep -iE "spir|error|opencl_l|levelzero_l" | head -20
ninja -C build -j 40 2>&1 | grep -E "error|FAILED" | head -10
ninja -C build install 2>&1 | tail -1
echo "STEP chipstar ok"
