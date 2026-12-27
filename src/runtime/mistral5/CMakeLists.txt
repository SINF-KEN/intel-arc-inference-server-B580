add_library(b70_mistral5_runtime STATIC
  mistral5_engine.cc
  mistral5_logits.cc
  mistral5_snapshot.cc)
target_include_directories(b70_mistral5_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mistral5_runtime PUBLIC b70_mistral5_loader b70_mistral5_model b70_cpu b70_l0)
b70_target_kernel_dir(b70_mistral5_runtime)
