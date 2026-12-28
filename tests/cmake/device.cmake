b70_unit_test(spin_wait_test l0/spin_wait_test.cc)

# no card: a command list goes to a queue again only once its last submission was waited for (l0/in_flight.h).
b70_unit_test(in_flight_test l0/in_flight_test.cc)
b70_unit_test(copy_test l0/copy_test.cc b70_l0)
b70_unit_test(arrivals_test l0/arrivals_test.cc b70_l0)
set_tests_properties(arrivals_test PROPERTIES LABELS "tp" SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(launch_test l0/launch_test.cc)
target_include_directories(launch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(launch_test PRIVATE b70_l0)
b70_target_kernel_dir(launch_test)
add_dependencies(launch_test kernel_noop)
add_test(NAME launch_test COMMAND launch_test)

# The scratch buffer the driver keeps a card: brought to its final size by a context's first launch
# (l0::Context::reserve_scratch), and no kernel the engine launches needs more (read from the binaries, no card).
add_executable(scratch_reserve_test l0/scratch_reserve_test.cc)
target_include_directories(scratch_reserve_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(scratch_reserve_test PRIVATE b70_l0)
b70_target_kernel_dir(scratch_reserve_test)
add_dependencies(scratch_reserve_test kernel_noop kernel_pf_gemm_i8_G)
if(TARGET kernel_df_candidate_R7_N100032_U100032_K64)
  add_dependencies(scratch_reserve_test kernel_df_candidate_R7_N100032_U100032_K64)
  add_test(NAME scratch_reserve_test COMMAND scratch_reserve_test)
endif()
add_executable(scratch_size_test kernels/scratch_size_test.cc)
target_include_directories(scratch_size_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(scratch_size_test PRIVATE b70_l0)
b70_target_kernel_dir(scratch_size_test)
add_test(NAME scratch_size_test COMMAND scratch_size_test ${CMAKE_BINARY_DIR}/engine_kernels.txt)

add_executable(arg_capture_test l0/arg_capture_test.cc)
target_include_directories(arg_capture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(arg_capture_test PRIVATE b70_l0)
b70_target_kernel_dir(arg_capture_test)
add_dependencies(arg_capture_test kernel_noop)
add_test(NAME arg_capture_test COMMAND arg_capture_test)

# Kernel-timestamp events (profiler foundation): the device timer
# calibration and the signal parameter on launch, on a two-launch regular list.
# Same shape as launch_test - a GPU and the noop binary, no checkpoint - so it
# carries no label, like every other test in this l0 group.
add_executable(event_test l0/event_test.cc)
target_include_directories(event_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(event_test PRIVATE b70_l0)
b70_target_kernel_dir(event_test)
add_dependencies(event_test kernel_noop)
add_test(NAME event_test COMMAND event_test)

# l0::MemKind::HostLocked (host memory locked against swap): mlock on a driver allocation locks nothing, a HostLocked
# allocation under a covering limit is locked and read by a copy and an indirect kernel read on every card, and under a
# limit that does not cover it is plain Host memory. Two cards when visible.
add_executable(host_lock_test l0/host_lock_test.cc)
target_include_directories(host_lock_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(host_lock_test PRIVATE b70_l0)
b70_target_kernel_dir(host_lock_test)
add_dependencies(host_lock_test kernel_host_read)
add_test(NAME host_lock_test COMMAND host_lock_test)

# The prefill execution context: the Level Zero list, through
# b70_prefill_host.
add_executable(context_test prefill/context_test.cc)
target_include_directories(context_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(context_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(context_test)
add_dependencies(context_test kernel_noop kernel_pf_probe_chain)
add_test(NAME context_test COMMAND context_test)

add_executable(bf16_stream_test prefill/bf16_stream_test.cc)
target_include_directories(bf16_stream_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(bf16_stream_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(bf16_stream_test)
add_dependencies(bf16_stream_test kernel_pf_gemm_T1 kernel_pf_gemm_small_T1 kernel_pf_silu_mul
                 kernel_pf_silu_mul_separate kernel_pf_unpack_bf16_3bit)
add_test(NAME bf16_stream_test COMMAND bf16_stream_test)

# The buffers a group of launches may not share (Context::group's check; host only).
b70_unit_test(group_args_test prefill/group_args_test.cc)

# pf_gemm at every prefill shape against a host fp64 reference (a cosine and a max-ulp bound:
# tests/prefill/pf_gemm_test.cc).
add_executable(pf_gemm_test prefill/pf_gemm_test.cc)
target_include_directories(pf_gemm_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_gemm_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(pf_gemm_test)
add_dependencies(pf_gemm_test kernel_pf_gemm_T0 kernel_pf_gemm_T1 kernel_pf_gemm_T0_SILU
                 kernel_pf_silu_mul)
foreach(_t A2_B2_S4 A4_B2_S4)   # gemm_l0's short-chunk tiles
  add_dependencies(pf_gemm_test kernel_pf_gemm_small_${_t} kernel_pf_gemm_small_${_t}_SILU)
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1 A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU)   # the int4 short-chunk tiles
  add_dependencies(pf_gemm_test kernel_pf_gemm_q4_${_t})
endforeach()
add_dependencies(pf_gemm_test kernel_pf_dequant_slab_K5120_N34816_L0 kernel_pf_dequant_slab_K5120_N16384_L1
                 kernel_pf_dequant_slab_K17408_N5120_L0)
add_dependencies(pf_gemm_test kernel_pf_gemm_q4_A8_B1_S4_L0_SLM_SILU)
add_test(NAME pf_gemm_test COMMAND pf_gemm_test)
set_tests_properties(pf_gemm_test PROPERTIES TIMEOUT 1800)

# Unused setup, bitwise output and later slab fallback, without a checkpoint.
add_executable(linear_l0_lazy_test prefill/linear_l0_lazy_test.cc)
target_include_directories(linear_l0_lazy_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_l0_lazy_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_l0_lazy_test)
foreach(_layout 0 1)
  add_ocloc_kernel(pf_dequant_slab_K256_N2048_L${_layout}
    SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_dequant_slab.cl
    DEFINES K=256 N=2048 LAYOUT=${_layout})
  add_dependencies(linear_l0_lazy_test kernel_pf_dequant_slab_K256_N2048_L${_layout})
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1
           A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU A8_B1_S4_L0_SLM_SILU)
  add_dependencies(linear_l0_lazy_test kernel_pf_gemm_q4_${_t})
endforeach()
add_dependencies(linear_l0_lazy_test kernel_pf_gemm_small_A2_B2_S4
                 kernel_pf_gemm_small_A2_B2_S4_SILU)
add_test(NAME linear_l0_lazy_test COMMAND linear_l0_lazy_test)
set_tests_properties(linear_l0_lazy_test PROPERTIES TIMEOUT 120)

add_executable(pf_int8_test prefill/pf_int8_test.cc)
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_int8_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_int8_test)
add_dependencies(pf_int8_test kernel_pf_quant_had_K3072 kernel_pf_quant_had_K8704
                 kernel_pf_requant_rot_L0_PAD kernel_pf_requant_rot_L1_PAD
                 kernel_pf_quant_had_K5120 kernel_pf_quant_had_K6144
                 kernel_pf_quant_had_K17408 kernel_pf_requant_rot_L0 kernel_pf_requant_rot_L1
                 kernel_pf_gemm_i8 kernel_pf_gemm_i8_SILU kernel_pf_gemm_i8_RES kernel_pf_gemm_T0_SILU)
# the fp32 SwiGLU rows and down's quantiser over them (SILU_F32, QUANT_F32)
add_dependencies(pf_int8_test kernel_pf_gemm_i8_SILU_F32 kernel_pf_gemm_i8_M128_SILU_F32 kernel_pf_gemm_i8_M128_SILU
                 kernel_pf_quant_had_K17408_F32 kernel_pf_quant_had_K8704_F32)
foreach(_k pf_quant_had_K2048_F32 pf_quant_had_K2560_F32)
  if(TARGET kernel_${_k})
    add_dependencies(pf_int8_test kernel_${_k})
  endif()
endforeach()
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME pf_int8_test COMMAND pf_int8_test)

# the two cards' partial sums as int8 rows (pf_tp_i8.cl), every built width and form against a CPU reference
add_executable(pf_tp_i8_test kernels/pf_tp_i8_test.cc)
target_include_directories(pf_tp_i8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_tp_i8_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_tp_i8_test)
foreach(_k pf_tp_i8_K2048 pf_tp_i8_K2560 pf_tp_i8_K5120_OF32 pf_tp_i8_K2304_IF32_OF32 pf_moe_i8gu_K2048_N512
           pf_moe_i8gu_K2560_N640)
  if(TARGET kernel_${_k})
    add_dependencies(pf_tp_i8_test kernel_${_k})
  endif()
endforeach()
add_test(NAME pf_tp_i8_test COMMAND pf_tp_i8_test)

# pf_flash_attn against an fp64 reference.
add_executable(pf_flash_attn_test prefill/pf_flash_attn_test.cc)
target_include_directories(pf_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_flash_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_flash_attn_test)
add_dependencies(pf_flash_attn_test kernel_pf_flash_attn)
add_test(NAME pf_flash_attn_test COMMAND pf_flash_attn_test)
set_tests_properties(pf_flash_attn_test PROPERTIES TIMEOUT 1800)

add_executable(linear_i8_test prefill/linear_i8_test.cc)
target_include_directories(linear_i8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_i8_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_i8_test)
add_dependencies(linear_i8_test kernel_pf_quant_had_K5120 kernel_pf_quant_had_K6144
                 kernel_pf_quant_had_K17408 kernel_pf_requant_rot_L0 kernel_pf_requant_rot_L1
                 kernel_pf_gemm_i8 kernel_pf_gemm_i8_SILU kernel_pf_gemm_T0_SILU kernel_pf_gemm_i8_M128
                 kernel_pf_gemm_i8_M128_B16 kernel_pf_gemm_i8_M128_RES kernel_pf_gemm_i8_M128_SILU)
add_test(NAME linear_i8_test COMMAND linear_i8_test)
add_test(NAME linear_i8_cap4096_test COMMAND linear_i8_test --chunk-cap 4096)   # the 4096-row scratch
