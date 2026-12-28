# LFM3 (d1-Omni-2B's text model): the prompt pass's kernels against their host twins (GPU).
if(B70_LFM3)
  list(TRANSFORM B70_LFM3_KERNELS PREPEND kernel_ OUTPUT_VARIABLE LFM3_KERNEL_TARGETS)
  set(LFM3_GEMM_TARGETS kernel_pf_gemm_T0 kernel_pf_gemm_T1 kernel_pf_gemm_T0_SILU kernel_pf_gemm_small_A2_B2_S4
      kernel_pf_gemm_small_A4_B2_S4 kernel_pf_gemm_small_A2_B2_S4_SILU kernel_pf_gemm_small_A4_B2_S4_SILU)
  add_executable(lfm3_kernels_test kernels/lfm3_kernels_test.cc)
  target_include_directories(lfm3_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(lfm3_kernels_test PRIVATE b70_prefill_host b70_lfm3_model b70_l0)
  b70_target_kernel_dir(lfm3_kernels_test)
  add_dependencies(lfm3_kernels_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias_silu)
  add_test(NAME lfm3_kernels_test COMMAND lfm3_kernels_test)
  set_tests_properties(lfm3_kernels_test PROPERTIES LABELS "lfm3;prefill" TIMEOUT 1800)
endif()
if(B70_LFM3)
  # host only: d1-Omni-2B's descriptor, layouts, spans and device bytes
  b70_unit_test(lfm3_plan_test runtime/lfm3_plan_test.cc b70_lfm3_runtime)
  set_tests_properties(lfm3_plan_test PROPERTIES LABELS "lfm3;host")
  # host only: the decision routes' prompts, packing and answers against d1's own host code, per model (the fixture
  # from tools/oracle/d1_decide_fixture.py; the snapshot's tokenizer and calibration files, skipped when absent)
  add_executable(d1_decide_test runtime/d1_decide_test.cc)
  target_include_directories(d1_decide_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_decide_test PRIVATE b70_lfm3_runtime)
  b70_hf_snapshot(B70_D1_2B_SNAPSHOT models--LiquidAI--d1-2B 8d1a2371d74692795ed438fef5c425f2978c80f0 "" PATH
    "d1-2B's snapshot (d1_decide_test)")
  b70_hf_snapshot(B70_D1_OMNI_SNAPSHOT models--LiquidAI--d1-Omni-2B a0b7ef8eb06a45718a171cf08ac774a5d34432b8 "" PATH
    "d1-Omni-2B's snapshot (d1_decide_test)")
  foreach(_d1 "d1-2B;${B70_D1_2B_SNAPSHOT}" "d1-Omni-2B;${B70_D1_OMNI_SNAPSHOT}")
    list(GET _d1 0 _name)
    list(GET _d1 1 _snapshot)
    add_test(NAME d1_decide_test_${_name}
             COMMAND d1_decide_test ${CMAKE_CURRENT_SOURCE_DIR}/runtime/d1_decide_${_name}.json ${_snapshot})
    set_tests_properties(d1_decide_test_${_name} PROPERTIES LABELS "lfm3;host" SKIP_RETURN_CODE 77)
  endforeach()
  # card: d1-Omni-2B's audio encoder - its chunks, a clip's rows whatever came before, and the CPU reference's taps
  # (tools/oracle/d1_ref.py audio) under oracle-out/d1-omni-2b/audio when present; SKIP 77 without the snapshot
  add_executable(d1_audio_encoder_test runtime/d1_audio_encoder_test.cc)
  target_include_directories(d1_audio_encoder_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_encoder_test PRIVATE b70_lfm3_runtime)
  add_dependencies(d1_audio_encoder_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias
                   kernel_vis_epi_gelu_erf kernel_vis_epi_bias_silu)
  add_test(NAME d1_audio_encoder_test
           COMMAND d1_audio_encoder_test ${B70_D1_OMNI_SNAPSHOT} ${B70_ORACLE}/d1-omni-2b/audio)
  set_tests_properties(d1_audio_encoder_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  # card: several sequences in one pass, each bitwise its own pass, at the bf16 and the W8A8 pass; SKIP 77 without the
  # snapshot (w8a8: without the export)
  add_executable(d1_pass_packed_test runtime/d1_pass_packed_test.cc)
  target_include_directories(d1_pass_packed_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_pass_packed_test PRIVATE b70_lfm3_runtime)
  add_dependencies(d1_pass_packed_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias_silu)
  foreach(_m bf16 w8a8)
    add_test(NAME d1_pass_packed_${_m}_test COMMAND d1_pass_packed_test ${B70_D1_OMNI_SNAPSHOT} ${_m})
    set_tests_properties(d1_pass_packed_${_m}_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  endforeach()
  # card: b70-serve's d1 routes with audio over HTTP (cli/d1_serve.h) - the clip forms, the slots route's runs, the
  # refusals, the body limit, the live audio budget, the metrics; d1-2B refusing audio; SKIP 77 without the snapshot
  add_executable(d1_audio_server_test server/d1_audio_server_test.cc)
  target_include_directories(d1_audio_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_server_test PRIVATE b70_lfm3_runtime b70_server)
  add_dependencies(d1_audio_server_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias
                   kernel_vis_epi_gelu_erf kernel_vis_epi_bias_silu)
  add_test(NAME d1_audio_server_test COMMAND d1_audio_server_test ${B70_D1_OMNI_SNAPSHOT} ${B70_D1_2B_SNAPSHOT}
           ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(d1_audio_server_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
