add_library(b70_l0 STATIC
  error.cc context.cc memory.cc queue.cc cmdlist.cc fence.cc module.cc kernel.cc event.cc
  gpu_trace.cc sync_event.cc virtual_memory.cc)
target_include_directories(b70_l0 PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_l0 PUBLIC PkgConfig::ZE)
add_dependencies(b70_l0 kernel_scratch_reserve)   # Context::reserve_scratch: every context's first launch
