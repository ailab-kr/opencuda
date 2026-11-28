# LLVM 20 release binaries link LLVMSupport against zstd::libzstd_static; only libzstd.so.1 is on this system.
if(NOT TARGET zstd::libzstd_static)
  add_library(zstd::libzstd_static INTERFACE IMPORTED)
  set_target_properties(zstd::libzstd_static PROPERTIES INTERFACE_LINK_LIBRARIES /usr/lib/x86_64-linux-gnu/libzstd.so.1)
endif()
