# one card, no checkpoint: every kernel that waits for the other card, alone, so its wait ends by its count - the
# microseconds a round against runtime::tp::round_us, the table the engines take their rounds from; --names, no card:
# every such kernel in the kernel directory is one the test launches
add_executable(wait_rounds_test kernels/wait_rounds_test.cc)
target_include_directories(wait_rounds_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(wait_rounds_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(wait_rounds_test)
set(_wait_kernels tp_cross_M16_K5120_G20_S4_F_R0_sum_MR32 tp_cross_M32_K5120_G20_S4_F_R0_sum_MR32 q4_rot_h_I320_TP_P
                  muse_df_embed_TP)
foreach(_m 1 8 16 32 64)
  list(APPEND _wait_kernels tp_cross_M${_m}_K5120_G20_S4_F_R0 tp_cross_M${_m}_K5120_G20_S4_F_R0_MR32_BF16
              q4_rot_h_M${_m}_I320_TP muse_prep_M${_m}_W2048_R8192_TP muse_post_row_M${_m}_TP
              tp_cross_M${_m}_K2304_G9_S1_X_R0_sum tp_cross_M${_m}_K2304_G9_S1_X_R0_sum_BF16_W16)
endforeach()
foreach(_k ${_wait_kernels})
  if(TARGET kernel_${_k})
    add_dependencies(wait_rounds_test kernel_${_k})
  endif()
endforeach()
if(TARGET qwen4exp_tp_mail_test)   # its MoE mailbox kernels
  add_dependencies(wait_rounds_test qwen4exp_tp_mail_test qwen4exp_tp_wire_test)
endif()
add_test(NAME wait_rounds_test COMMAND wait_rounds_test)
set_tests_properties(wait_rounds_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME wait_rounds_names_test COMMAND wait_rounds_test --names)
set_tests_properties(wait_rounds_names_test PROPERTIES LABELS "tp;host")
add_dependencies(host_tests wait_rounds_test)
