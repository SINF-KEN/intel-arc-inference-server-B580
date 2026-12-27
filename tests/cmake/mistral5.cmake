# ==== Mistral 5 (NemoChonk) host & GPU tests ====
add_executable(mistral5_test mistral5/mistral5_test.cc)
target_include_directories(mistral5_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mistral5_test PRIVATE b70_mistral5_loader b70_mistral5_model b70_cpu b70_common)
add_test(NAME mistral5_test COMMAND mistral5_test)

add_executable(mistral5_gpu_test mistral5/mistral5_gpu_test.cc)
target_include_directories(mistral5_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mistral5_gpu_test PRIVATE b70_cpu b70_l0 b70_common)
b70_target_kernel_dir(mistral5_gpu_test)
add_dependencies(mistral5_gpu_test kernel_m5_gdp kernel_m5_moe kernel_m5_linear)
add_test(NAME mistral5_gpu_test COMMAND mistral5_gpu_test)

if(TARGET b70_tokenizer)
  add_executable(mistral5_inference_test mistral5/mistral5_inference_test.cc)
  target_link_libraries(mistral5_inference_test PRIVATE b70_mistral5_runtime b70_tokenizer)
  b70_target_kernel_dir(mistral5_inference_test)
  add_dependencies(mistral5_inference_test kernel_m5_wide_res kernel_m5_gdp kernel_m5_dsa kernel_m5_moe kernel_m5_linear
                   kernel_m5_funnel_q2_M1 kernel_m5_funnel_q2_M2 kernel_m5_funnel_q2_M3 kernel_m5_funnel_q2_M4)
  add_test(NAME mistral5_inference_test COMMAND mistral5_inference_test)
  set_tests_properties(mistral5_inference_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
