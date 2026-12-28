# --- the int8 KV cache (`--kv-cache int8`, src/kernels/kv8.cl) ----------------
# `kv8` labels all of them: `ctest -L kv8`.
if(B70_KV8)
  set(B70_KV8_KERNELS
    kernel_attn_prep_M1_KV8 kernel_attn_prep_M2_KV8 kernel_attn_prep_M3_KV8 kernel_attn_prep_M4_KV8
    kernel_attn_v2_M1_T${ATTN_V2_TGT}_KV8 kernel_attn_v2_M2_T${ATTN_V2_TGT}_KV8
    kernel_attn_v2_M3_T${ATTN_V2_TGT}_KV8 kernel_attn_v2_M4_T${ATTN_V2_TGT}_KV8
    kernel_pf_attn_prep_kv8 kernel_pf_flash_attn_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_pair
    kernel_pf_attn_gate_kv8 kernel_pf_flash_attn_kv8_split kernel_pf_flash_attn_kv8_raw_split
    kernel_pf_attn_prep_kv8_I8S kernel_pf_flash_attn_kv8_raw_pair_I8S)   # (the int8 pass's scores)
  if(B70_MTP)
    list(APPEND B70_KV8_KERNELS kernel_attn_prep_M1_S1_KV8 kernel_attn_prep_M2_S1_KV8
      kernel_attn_prep_M3_S1_KV8 kernel_attn_prep_M4_S1_KV8)
  endif()

  # The kernels against tests/kernels/kv8_ref.h, no checkpoint: the writers BITWISE (decode
  # M = 1..4, the MTP head's S1, prefill), decode v2 over int8 against the fp64 attention
  # (cosine >= 0.99999 per head) with verify rows bitwise the M = 1 steps, the flash + gate
  # (pf_o >= 0.99999; gated >= 0.9999, PROVISIONAL).
  add_executable(kv8_kernels_test kernels/kv8_kernels_test.cc)
  target_include_directories(kv8_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(kv8_kernels_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_kernels_test)
  add_dependencies(kv8_kernels_test ${B70_KV8_KERNELS})
  if(B70_VERIFY_M8)
    target_compile_definitions(kv8_kernels_test PRIVATE B70_TEST_VERIFY_M8=1)
    foreach(MM 5 6 7 8)
      add_dependencies(kv8_kernels_test kernel_attn_prep_M${MM}_KV8 kernel_attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8)
    endforeach()
  endif()
  add_test(NAME kv8_kernels_test COMMAND kv8_kernels_test)
  set_tests_properties(kv8_kernels_test PROPERTIES LABELS kv8 TIMEOUT 1800)

  add_ocloc_kernel(kv8_flash_control SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_flash_control.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_executable(kv8_flash_bitwise_test kernels/kv8_flash_bitwise_test.cc)
  target_include_directories(kv8_flash_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_flash_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_flash_bitwise_test)
  add_dependencies(kv8_flash_bitwise_test kernel_kv8_flash_control
    kernel_pf_flash_attn_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_pair kernel_pf_attn_gate_kv8)
  # The split-K short-chunk attention (both KV forms) against the single-pass kernels and fp64.
  add_executable(flash_split_test prefill/flash_split_test.cc)
  target_include_directories(flash_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/prefill)
  target_link_libraries(flash_split_test PRIVATE b70_l0)
  b70_target_kernel_dir(flash_split_test)
  add_dependencies(flash_split_test kernel_pf_flash_attn kernel_pf_flash_attn_split kernel_pf_flash_merge
    kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_split kernel_pf_flash_attn_kv8_split)
  add_test(NAME flash_split_test COMMAND flash_split_test)
  set_tests_properties(flash_split_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # The span-fold builds: a row's pf_o words bitwise the same in a 2048-row chunk's walk and in a short chunk's split
  # (bf16 and int8 cache, bf16 and int8 scores, one card's and a tp card's heads, contiguous and paged).
  set(_fold pf_flash_attn_pair pf_flash_attn_split pf_flash_merge pf_flash_attn_kv8_raw_pair pf_flash_attn_kv8_split
      pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
      pf_flash_attn_kv8_raw_split_I8S)
  set(_fold_today pf_flash_attn_pair pf_flash_attn_kv8_raw_pair pf_flash_attn_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(n pf_flash_attn pf_flash_attn_split pf_flash_attn_kv8_raw pf_flash_attn_kv8_split
            pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
            pf_flash_attn_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_PG${KV_PAGE})
    endforeach()
    list(APPEND _fold_today pf_flash_attn_PG${KV_PAGE} pf_flash_attn_kv8_raw_PG${KV_PAGE}
         pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    foreach(n pf_flash_attn pf_flash_attn_split pf_flash_merge pf_flash_attn_kv8_raw pf_flash_attn_kv8_split
            pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
            pf_flash_attn_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_Q12KV2)
      if(B70_MTP AND B70_VERIFY_M8 AND NOT n STREQUAL "pf_flash_merge")
        list(APPEND _fold ${n}_Q12KV2_PG${KV_PAGE})
      endif()
    endforeach()
    list(APPEND _fold_today pf_flash_attn_Q12KV2 pf_flash_attn_kv8_raw_Q12KV2 pf_flash_attn_kv8_raw_pair_I8S_Q12KV2)
    if(B70_MTP AND B70_VERIFY_M8)
      list(APPEND _fold_today pf_flash_attn_Q12KV2_PG${KV_PAGE} pf_flash_attn_kv8_raw_Q12KV2_PG${KV_PAGE}
           pf_flash_attn_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE})
    endif()
  endif()
  foreach(n ${_fold})
    add_dependencies(flash_split_test kernel_${n}_FOLD)
  endforeach()
  foreach(n ${_fold_today})
    add_dependencies(flash_split_test kernel_${n})
  endforeach()
  add_test(NAME flash_fold_test COMMAND flash_split_test --fold)
  set_tests_properties(flash_fold_test PROPERTIES LABELS kv8 SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME kv8_flash_bitwise_test COMMAND kv8_flash_bitwise_test)
  set_tests_properties(kv8_flash_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  add_test(NAME kv8_flash_raw_bitwise_test COMMAND kv8_flash_bitwise_test
    ${B70_KERNEL_DIR}/pf_flash_attn_kv8_raw.bin --raw)
  set_tests_properties(kv8_flash_raw_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  add_test(NAME kv8_flash_raw_pair_bitwise_test COMMAND kv8_flash_bitwise_test
    ${B70_KERNEL_DIR}/pf_flash_attn_kv8_raw_pair.bin --raw --pair)
  set_tests_properties(kv8_flash_raw_pair_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # the int8 prompt pass: the int8-score writer and pair (kv8.cl KV8_I8S) - the writer bitwise its host twin, the pair
  # bitwise the bf16 pair on power-of-two q scales (and paged bitwise contiguous), real scales against the CPU twin.
  add_executable(kv8_i8s_test kernels/kv8_i8s_test.cc)
  target_include_directories(kv8_i8s_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(kv8_i8s_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_i8s_test)
  add_dependencies(kv8_i8s_test kernel_pf_attn_prep_kv8_I8S kernel_pf_flash_attn_kv8_raw_pair
    kernel_pf_flash_attn_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    add_dependencies(kv8_i8s_test kernel_pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    add_dependencies(kv8_i8s_test kernel_pf_flash_attn_kv8_raw_Q12KV2 kernel_pf_flash_attn_kv8_raw_pair_I8S_Q12KV2)
  endif()
  add_test(NAME kv8_i8s_test COMMAND kv8_i8s_test)
  set_tests_properties(kv8_i8s_test PROPERTIES LABELS kv8 SKIP_RETURN_CODE 77 TIMEOUT 1800)

  add_ocloc_kernel(kv8_scale_test SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_scale_test.cl
    DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
    DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl OPTIONS -cl-intel-256-GRF-per-thread)
  add_executable(kv8_scale_test kernels/kv8_scale_test.cc)
  target_include_directories(kv8_scale_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_scale_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_scale_test)
  add_dependencies(kv8_scale_test kernel_kv8_scale_test)
  add_test(NAME kv8_scale_test COMMAND kv8_scale_test)
  set_tests_properties(kv8_scale_test PROPERTIES LABELS kv8 TIMEOUT 60)

  # Production and probe loads versus the frozen reader.
  foreach(_m 1 2 3 4 8)
    set(_rows "")
    if(_m EQUAL 8)
      set(_rows BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4)
    endif()
    foreach(_kind 0 1 2)
      set(_name kv8_decode_probe${_kind}_M${_m})
      add_ocloc_kernel(${_name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${_m} TGT=32 KV8_PROBE_KIND=${_kind} ${_rows}
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/probe/kv8_decode_loads.cl)
      list(APPEND KV8_DECODE_PROBE_KERNELS kernel_${_name})
    endforeach()
  endforeach()
  add_ocloc_kernel(kv8_decode_scale_prod SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_scale_prod.cl
    DEFINES CTRL_POS=0 CTRL_NACT=1 KV8_DEC=1 M=1 TGT=32 DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl)
  add_executable(kv8_decode_bitwise_test kernels/kv8_decode_bitwise_test.cc)
  target_include_directories(kv8_decode_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_decode_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_decode_bitwise_test)
  add_dependencies(kv8_decode_bitwise_test ${KV8_DECODE_PROBE_KERNELS} kernel_kv8_decode_scale_prod
    kernel_attn_v2_M1_T32_KV8 kernel_attn_v2_M2_T32_KV8 kernel_attn_v2_M3_T32_KV8
    kernel_attn_v2_M4_T32_KV8)
  if(TARGET kernel_attn_v2_M8_T32_KV8_ROWS)
    target_compile_definitions(kv8_decode_bitwise_test PRIVATE B70_KV8_TEST_ROWS=1)
    add_dependencies(kv8_decode_bitwise_test kernel_attn_v2_M8_T32_KV8_ROWS)
    # The production row reader at M = 2..7 too, each against the frozen reader's BATCH_ROWS build.
    foreach(_m 2 3 4 5 6 7)
      add_ocloc_kernel(kv8_decode_probe0_M${_m}_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${_m} TGT=32 KV8_PROBE_KIND=0
                BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/probe/kv8_decode_loads.cl)
      add_dependencies(kv8_decode_bitwise_test kernel_kv8_decode_probe0_M${_m}_ROWS kernel_attn_v2_M${_m}_T32_KV8_ROWS)
    endforeach()
  endif()
  add_test(NAME kv8_decode_bitwise_test COMMAND kv8_decode_bitwise_test)
  set_tests_properties(kv8_decode_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 600)

  # The gates over the int8 cache: the SAME binaries and command lines as the
  # bf16 registrations they twin, with B70_KV_CACHE=int8 (runtime::default_kv_cache - the
  # Engine's, the planner's and b70-decode's default). Bars unchanged unless named:
  #   Q2   golden_gate_kv8 / _i8head_kv8 (decode), prefill_gate_{int8,l0}_kv8 - the tie
  #        rule's allowance unchanged; kv8_vs_oracle_test - mean logit cos vs the oracle
  #        within 1e-4 of bf16 KV's (tools/probe/kv8_vs_oracle.sh; the Qwen3.8 repeat of the KV int8 probe).
  #   Q3   flash_long_kv8_test - 1 - cos(int8 KV, bf16 KV) <= 2e-3 at each of 4k..32k and
  #        <= 5e-4 averaged over them (the Qwen3.8 repeat of the KV int8 probe);
  #        passkey 3/3 at 120k (and at 250k, which only int8 fits) is run by hand:
  #        B70_KV_CACHE=int8 tools/probe/passkey.sh l0-int8.
  #   Q4   A4 by hand: B70_KV_CACHE=int8 tools/toolcall/engine_generate.sh into its own dir.
  #   Q5   replay / prefill determinism and replay bitwise; snapshot_kv8 (int8 rows +
  #        scales); mtp_verify_kv8 (verify rows bitwise the plain steps) and
  #        mtp_gpu_kv8 (greedy MTP identical to plain); prefix_gpu_*_kv8; the planner against
  #        the allocations (memory_plan_box_kv8).
  set(_kv8_env "B70_KV_CACHE=int8")
  macro(b70_kv8_twin name)
    if(TEST ${name}_kv8_test)
      set_tests_properties(${name}_kv8_test PROPERTIES ENVIRONMENT "${_kv8_env}")
      get_test_property(${name}_test LABELS _kv8_labels)
      if(NOT _kv8_labels)
        set(_kv8_labels "")
      endif()
      list(APPEND _kv8_labels kv8)
      set_tests_properties(${name}_kv8_test PROPERTIES LABELS "${_kv8_labels}")
      get_test_property(${name}_test TIMEOUT _kv8_timeout)
      if(_kv8_timeout)
        set_tests_properties(${name}_kv8_test PROPERTIES TIMEOUT ${_kv8_timeout})
      endif()
      get_test_property(${name}_test SKIP_RETURN_CODE _kv8_skip)
      if(_kv8_skip)
        set_tests_properties(${name}_kv8_test PROPERTIES SKIP_RETURN_CODE ${_kv8_skip})
      endif()
      get_test_property(${name}_test WORKING_DIRECTORY _kv8_wd)
      if(_kv8_wd)
        set_tests_properties(${name}_kv8_test PROPERTIES WORKING_DIRECTORY ${_kv8_wd})
      endif()
    endif()
  endmacro()

  foreach(exe replay_determinism_test engine_smoke_test golden_gate_test prefill_gate_test prefill_lazy_setup_test
              prefill_determinism_test prefill_consistency_test snapshot_test
              flash_long_test memory_plan_box_test mtp_verify_test mtp_gpu_test prefix_gpu_test)
    if(TARGET ${exe})
      add_dependencies(${exe} ${B70_KV8_KERNELS})
    endif()
  endforeach()

  add_test(NAME replay_determinism_kv8_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(replay_determinism)
  add_test(NAME engine_smoke_kv8_test COMMAND engine_smoke_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(engine_smoke)
  add_test(NAME golden_gate_kv8_test COMMAND golden_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(golden_gate)
  add_test(NAME golden_gate_i8head_kv8_test COMMAND golden_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} int8)
  b70_kv8_twin(golden_gate_i8head)
  add_test(NAME prefill_gate_int8_kv8_test COMMAND prefill_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
    prose,code,cjk 0 l0-int8 1)
  b70_kv8_twin(prefill_gate_int8)
  add_test(NAME prefill_gate_l0_kv8_test COMMAND prefill_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
    prose,code,cjk 0 l0)
  b70_kv8_twin(prefill_gate_l0)
  add_test(NAME kv8_vs_oracle_test COMMAND ${CMAKE_SOURCE_DIR}/tools/probe/kv8_vs_oracle.sh
    ${B70_TEST_ORACLE_DIR} ${B70_TEST_SNAPSHOT})
  set_tests_properties(kv8_vs_oracle_test PROPERTIES LABELS "checkpoint;golden;prefill;kv8"
    SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  add_test(NAME flash_long_kv8_test COMMAND flash_long_test ${B70_TEST_SNAPSHOT} --kv8
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/long32k.ids)
  set_tests_properties(flash_long_kv8_test PROPERTIES LABELS "checkpoint;prefill;kv8"
    SKIP_RETURN_CODE 77 TIMEOUT 5400)
  add_test(NAME prefill_determinism_l0_kv8_test COMMAND prefill_determinism_test
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
  b70_kv8_twin(prefill_determinism_l0)
  add_test(NAME prefill_consistency_l0_kv8_test COMMAND prefill_consistency_test
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
  b70_kv8_twin(prefill_consistency_l0)
  add_test(NAME snapshot_kv8_test COMMAND snapshot_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(snapshot)
  add_test(NAME memory_plan_box_kv8_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(memory_plan_box)
  if(TEST mtp_verify_test)
    add_test(NAME mtp_verify_kv8_test COMMAND mtp_verify_test ${B70_TEST_SNAPSHOT})
    b70_kv8_twin(mtp_verify)
    set_property(TEST mtp_verify_kv8_test APPEND PROPERTY ENVIRONMENT
      "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE}")
    add_test(NAME memory_plan_box_mtp_kv8_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT} mtp)
    b70_kv8_twin(memory_plan_box_mtp)
  endif()
  if(TEST mtp_gpu_test)
    add_test(NAME mtp_gpu_kv8_test COMMAND mtp_gpu_test ${B70_TEST_SNAPSHOT} l0-int8)
    b70_kv8_twin(mtp_gpu)
    set_property(TEST mtp_gpu_kv8_test APPEND PROPERTY ENVIRONMENT
      "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_PFI8ALL_KV8}" "B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
  endif()
  if(TEST prefix_gpu_int8_test)
    add_test(NAME prefix_gpu_int8_kv8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8)
    b70_kv8_twin(prefix_gpu_int8)
  endif()
  if(TEST prefix_gpu_mtp_test)
    add_test(NAME prefix_gpu_mtp_kv8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8 1 0 3)
    b70_kv8_twin(prefix_gpu_mtp)
  endif()
endif()

# The MoE prompt pass's host reference (tests/kernels/pf_moe_ref.h): the sort's invariants and tile bound, row
# independence, the combine == decode's, the whole chunk against decode's chain. Host only.
b70_unit_test(pf_moe_ref_test kernels/pf_moe_ref_test.cc)

# pf_gdn_front (the GDN front's conv1d + SiLU and l2norm in one launch) against the two launches it replaces.
add_executable(gdn_front_test prefill/gdn_front_test.cc)
target_include_directories(gdn_front_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_front_test PRIVATE b70_l0)
b70_target_kernel_dir(gdn_front_test)
add_dependencies(gdn_front_test kernel_pf_gdn_conv kernel_pf_gdn_front_PL)
add_test(NAME gdn_front_test COMMAND gdn_front_test)
set_tests_properties(gdn_front_test PROPERTIES LABELS "prefill")
# the q4m heads' (16 / 2) prompt-pass attention prep with the MTP head's KV out.
if(B70_MTP AND TARGET pf_attn_prep_kvo_test AND B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  add_dependencies(pf_attn_prep_kvo_test kernel_pf_attn_prep_q16_Q16KV2 kernel_pf_attn_prep_q16_Q16KV2_KVO)
  add_test(NAME pf_attn_prep_kvo_q16kv2_test COMMAND pf_attn_prep_kvo_test 16 2)
  set_tests_properties(pf_attn_prep_kvo_q16kv2_test PROPERTIES LABELS "prefill;mtp")
endif()
