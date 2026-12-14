add_library(b70_qwen3_plan STATIC qwen3_sizes.cc)
target_include_directories(b70_qwen3_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen3_plan PUBLIC b70_qwen3_model b70_plan)

add_library(b70_qwen3_runtime STATIC qwen3_buffers.cc qwen3_capture.cc qwen3_prefill.cc qwen3_engine.cc)
target_include_directories(b70_qwen3_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen3_runtime PUBLIC b70_qwen3_plan b70_qwen3_loader b70_l0 b70_runtime b70_prefill_host)
b70_target_kernel_dir(b70_qwen3_runtime)
