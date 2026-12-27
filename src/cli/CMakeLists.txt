# Both full CLIs load model-specific kernels at runtime. BUILDSYSTEM_TARGETS
# is directory-local, so collect the prefill variants separately.
get_property(decode_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
get_property(prefill_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)

function(b70_inference_cli name source)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(${name} PRIVATE
    b70_runtime b70_prefill_host b70_server
    b70_dflash_runtime b70_inkling2_runtime b70_lfm3_runtime
    b70_qwen4exp_runtime b70_qwen3_runtime b70_mistral5_runtime)
  b70_target_kernel_dir(${name})
  add_dependencies(${name} ${decode_kernels} ${prefill_kernels})
endfunction()

b70_inference_cli(b70-decode b70_decode.cc)

if(B70_TOKENIZER_ENABLED)
  b70_inference_cli(b70-serve b70_serve.cc)
  target_link_libraries(b70-serve PRIVATE b70_tokenizer b70_vision b70_vision_tower)
  add_dependencies(b70-serve ${B70_VISION_KERNELS})

  # Session store maintenance runs without device kernels.
  add_executable(b70-lookup b70_lookup.cc)
  target_include_directories(b70-lookup PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-lookup PRIVATE b70_loader b70_tokenizer b70_server)

  # Keep the dedicated decoder independent of other models' kernel builds.
  add_executable(b70-mistral5 b70_mistral5.cc)
  target_include_directories(b70-mistral5 PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-mistral5 PRIVATE b70_mistral5_runtime b70_tokenizer)
  b70_target_kernel_dir(b70-mistral5)
  add_dependencies(b70-mistral5 m5_kernels)
endif()
