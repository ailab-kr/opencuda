# Rebellions NPU backend: the operator table on the RBLN runtime
# (librbln_runtime.so, package rbln-sdk), found at run time, so building
# needs nothing from Rebellions. Plans are compiled by tools/rbln through
# the RBLN compiler (rebel-compiler, Python). Without the SDK the backend
# reports no devices.
add_library(ocu_backend_rebellions STATIC rbln_backend.c rbln_load.c)
target_include_directories(ocu_backend_rebellions PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<INSTALL_INTERFACE:${OCU_INSTALL_INCLUDEDIR}>)
target_compile_definitions(ocu_backend_rebellions PRIVATE
  OCU_RBLN_TOOLS_DIR="${PROJECT_SOURCE_DIR}/tools/rbln")
target_link_libraries(ocu_backend_rebellions PUBLIC ocu_backend_interface Threads::Threads ${CMAKE_DL_LIBS})
target_link_libraries(ocu_backend_rebellions PRIVATE ocu_ops_ref)
set_target_properties(ocu_backend_rebellions PROPERTIES EXPORT_NAME backend_rebellions)
install(TARGETS ocu_backend_rebellions EXPORT OcuTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ocu_backend_rebellions.h DESTINATION ${OCU_INSTALL_INCLUDEDIR})
