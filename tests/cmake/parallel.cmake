# ==== the --parallel flag and the two-card hardware checks ================================
# Host, no device: b70-decode's and b70-serve's --parallel parsing (cli/pipeline_args.h), the pair check, the link.
find_package(Threads REQUIRED)
# the TP all-reduce's crossing protocol (tools/probe/tp_protocol.h, the host mirror of
# probe_tp.cl's tp_send / tp_wait and probe_tp's CPU-sum thread) on host threads - every route, stamps, the two-slot
# landing, the fixed-order sum bitwise on both "cards", a skipped data write caught, a dropped write timed out.
add_executable(tp_crossing_protocol_test runtime/tp_crossing_protocol_test.cc)
target_include_directories(tp_crossing_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tools/probe)
target_link_libraries(tp_crossing_protocol_test PRIVATE Threads::Threads)
add_test(NAME tp_crossing_protocol_test COMMAND tp_crossing_protocol_test)
b70_unit_test(pipeline_args_test cli/pipeline_args_test.cc b70_plan)

b70_unit_test(hardware_pair_test cli/hardware_pair_test.cc b70_l0)
b70_unit_test(pcie_link_test cli/pcie_link_test.cc)
b70_unit_test(ids_before_bench_test cli/ids_before_bench_test.cc)

# b70-decode's --parallel refusals, before any device (cli/pipeline_args.h); the model path does not exist.
b70_cli_reject(cli_reject_pipeline_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel 3
  EXPECT "--parallel expects auto, 1, tp, replica or replica-tp")
# two requests at once is b70-serve's.
b70_cli_reject(cli_reject_pipeline_replica_decode ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel replica
  EXPECT "--parallel replica is b70-serve's")
# ==== the --parallel flag and the two-card hardware checks ==== (end) ====

# ==== tensor parallel decode across two B70s (`--parallel tp`) ================================
# Host, no device: the per-card descriptor, plan and kernel names
# (tp_desc_test); the per-card slicing rules, card tiles = one-card tiles, the one-card gather of state and KV
# (tp_slice_test); the crossing's protocol on two host threads, both forms, a stale and a dropped send
# (tp_protocol_test); the bf16 wire's packing and fixed sum order as a host twin on random data (tp_wire_bf16_test).
# The --parallel tp pool planner across --prefill-backend x --kv-cache x the proposer x N 1..8 x --max-len (host).
add_executable(tp_plan_test runtime/tp_plan_test.cc)
target_include_directories(tp_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_plan_test PRIVATE b70_plan b70_dflash_plan b70_dflash_loader b70_model)
set_target_properties(tp_plan_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the drafter configs: ccache 4.12 does not hash an #embed file
add_test(NAME tp_plan_test COMMAND tp_plan_test)

add_executable(tp_desc_test model/tp_desc_test.cc)
target_include_directories(tp_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_desc_test PRIVATE b70_plan b70_model)
b70_target_kernel_dir(tp_desc_test)
add_test(NAME tp_desc_test COMMAND tp_desc_test)
b70_unit_test(tp_slice_test loader/tp_slice_test.cc b70_loader b70_plan b70_model)
b70_unit_test(tp_protocol_test runtime/tp_protocol_test.cc b70_model Threads::Threads)
set_tests_properties(tp_protocol_test PROPERTIES TIMEOUT 300)
b70_unit_test(tp_wire_bf16_test runtime/tp_wire_bf16_test.cc b70_model Threads::Threads)
set_tests_properties(tp_wire_bf16_test PROPERTIES TIMEOUT 300)

# Every binary Qwen3.8's tp lists bind (runtime::tp_decode_names, tp_prefill_names) is compiled, and every tp build is
# bound or a named exception. Host only (names, no device).
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8 AND B70_VERIFY_DPAS)
  add_executable(qwen38_tp_names_test kernels/qwen38_tp_names_test.cc)
  target_include_directories(qwen38_tp_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen38_tp_names_test PRIVATE b70_runtime)
  b70_target_kernel_dir(qwen38_tp_names_test)
  add_test(NAME qwen38_tp_names_test COMMAND qwen38_tp_names_test)
  set_tests_properties(qwen38_tp_names_test PROPERTIES LABELS tp)
endif()

# Which binary the prompt pass's intra-chunk GDN launch takes, by model, pass and mode. Host only (names, no device).
if(B70_TP AND B70_Q4EXP)
  add_executable(gdn_intra_names_test prefill/gdn_intra_names_test.cc)
  target_include_directories(gdn_intra_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(gdn_intra_names_test PRIVATE b70_prefill_host b70_runtime b70_qwen4exp_model b70_model)
  b70_target_kernel_dir(gdn_intra_names_test)
  set_target_properties(gdn_intra_names_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the shape configs: ccache 4.12 does not hash an #embed file
  add_test(NAME gdn_intra_names_test COMMAND gdn_intra_names_test)
endif()

# Both cards; SKIP (77) with fewer than two GPUs or without peer access both ways.
# tp_kernels_test (no checkpoint): the crossing against prep_res_fold, bitwise (slices) / the host's sum (folded),
# 300 replays. tp_decode_test (T1 / T2): the prose prompt + 64 greedy ids against one card on card 0 - both crossings
# judged by the golden tie rule (slices since in-work-group K split of a card's qkv||z), both T1 bitwise
# between the cards and replayed after reset bitwise; its `bench` mode times one crossing (row 79's speed stage). tp_fail_test (T4): a card's list
# dropped, the step throws within its bounds, reset() recovers.
list(TRANSFORM B70_TP_KERNELS PREPEND kernel_ OUTPUT_VARIABLE TP_TARGETS)   # the tp kernel table's builds
add_dependencies(gdn_chunk_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})   # --slices: one card's and a tp card's walk
add_executable(tp_kernels_test kernels/tp_kernels_test.cc)
target_include_directories(tp_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_kernels_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(tp_kernels_test)
add_dependencies(tp_kernels_test ${TP_TARGETS} kernel_prep_res_fold_M1_K5120_SP4_G20)
# its draft case and bench-draft: the drafter's crossing at 16 and 32 rows (a flag a chunk, tp.cl TP_CHUNK_FLAG)
# against its twin with a flag a row (_RF, test-only: the same sums, the send's grid (FOLD_G, M))
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(MM 16 32)
    foreach(R 0 1)
      add_ocloc_kernel(tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/tp.cl
                       DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4 TP_MROWS=32)
      add_dependencies(tp_kernels_test kernel_tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF
                       kernel_tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32)
    endforeach()
  endforeach()
endif()
add_test(NAME tp_kernels_test COMMAND tp_kernels_test)
# the folded crossing's tp_send as the linear's tail against the plain linear + tp_send, both sides on ONE card
# (no checkpoint; ctest -R tp_fold_send_test): bitwise at M 1 and the verify rows built (gemm_sm, the capture's rows).
add_executable(tp_fold_send_test kernels/tp_fold_send_test.cc)
target_include_directories(tp_fold_send_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_fold_send_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(tp_fold_send_test)
add_dependencies(tp_fold_send_test ${TP_TARGETS})
set(_tfs_m 1)
if(B70_MTP)
  set(_tfs_m 1 2 3 4)
  if(B70_VERIFY_M8)
    set(_tfs_m 1 2 3 4 5 6 7 8)
  endif()
  foreach(MM ${_tfs_m})
    if(NOT MM EQUAL 1)
      add_dependencies(tp_fold_send_test kernel_tp_cross_M${MM}_K5120_G20_S4_F_R0 kernel_tp_cross_M${MM}_K5120_G20_S4_F_R1)
    endif()
  endforeach()
endif()
foreach(MM ${_tfs_m})
  add_dependencies(tp_fold_send_test kernel_gemm_sm_M${MM}_K3072_N5120_S4_L0_mg_b2d
                   kernel_gemm_sm_M${MM}_K8704_N5120_S4_L0_mg_b2d)
endforeach()
add_test(NAME tp_fold_send_test COMMAND tp_fold_send_test ${_tfs_m})
set_tests_properties(tp_fold_send_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(tp_decode_test runtime/tp_decode_test.cc)
target_include_directories(tp_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_decode_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_decode_test ${B70_DECODE_LIST_KERNELS} ${TP_TARGETS})
add_test(NAME tp_decode_test COMMAND tp_decode_test ${B70_TEST_SNAPSHOT} both)
add_executable(tp_fail_test runtime/tp_fail_test.cc)
target_include_directories(tp_fail_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(tp_fail_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_fail_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME tp_fail_test COMMAND tp_fail_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_kernels_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
set_tests_properties(tp_decode_test tp_fail_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
if(B70_KV8 AND COMMAND b70_kv8_twin)
  add_test(NAME tp_decode_kv8_test COMMAND tp_decode_test ${B70_TEST_SNAPSHOT} both)
  b70_kv8_twin(tp_decode)
endif()

# Qwen3.8-27B's images in runtime::Engine, one card / tp: M-RoPE positions and injected rows through the prompt pass
# (cut inside, before and after the image) and the decode lists. SKIP 77 without a card (or two for tp).
# Run: ctest -R qwen_media, or the binary with `<checkpoint> one tp [--mtp]`.
add_executable(qwen_media_test runtime/qwen_media_test.cc)
target_include_directories(qwen_media_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(qwen_media_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(qwen_media_test ${B70_DECODE_LIST_KERNELS} ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME qwen_media_test COMMAND qwen_media_test ${B70_TEST_SNAPSHOT})
set_tests_properties(qwen_media_test PROPERTIES LABELS "checkpoint;vision" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME qwen_media_mtp_test COMMAND qwen_media_test ${B70_TEST_SNAPSHOT} one tp --mtp)
set_tests_properties(qwen_media_mtp_test PROPERTIES LABELS "checkpoint;vision;mtp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600)
# tensor-parallel prefill on both cards (both cards visible) - tp_prefill_test against one card's Engine::prefill
# on card 0: T1 (Controls, the following decode steps' residual taps) bitwise between the cards, T2 judged by the
# golden tie rule (ids), chunk invariance (1024 vs 2048) and replay bitwise; bf16 and (the _kv8 twin) int8 KV.
add_executable(tp_prefill_test runtime/tp_prefill_test.cc)
target_include_directories(tp_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_prefill_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_prefill_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
# A divergence that is not a near-tie goes to the int8 head's f32 judge of its context (forced_judge.h; the judges:
# tools/oracle/qwen_forced.py forced-qwen with QWEN_KEYS_RE='^tp_prefill_'), and awaits it as SKIP (77).
set(_tp_pf_judge "${B70_ORACLE}/qwen38/f32-i8head-forced")
add_test(NAME tp_prefill_test COMMAND tp_prefill_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_prefill_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge}")
add_executable(tp_prefill_int8_test runtime/tp_prefill_int8_test.cc)
target_include_directories(tp_prefill_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(tp_prefill_int8_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_prefill_int8_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME tp_prefill_int8_test COMMAND tp_prefill_int8_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_prefill_int8_test PROPERTIES
  LABELS "checkpoint;tp;prefill" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600 ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge}")
if(B70_KV8)
  # the int8 pass on the int8 cache (its served form), a follow-up turn's tail as split chunks; the same
  # contexts and f32 judges as tp_prefill_int8_test.
  add_test(NAME tp_prefill_int8_kv8_test COMMAND tp_prefill_int8_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_prefill_int8_kv8_test PROPERTIES
    LABELS "checkpoint;tp;prefill;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${_tp_pf_judge}")
  add_test(NAME tp_prefill_kv8_test COMMAND tp_prefill_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_prefill_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8}")
endif()

# MTP, the snapshots' restore and the server's calls under tensor parallel (both cards visible) - tp_mtp_test:
# speculative greedy ids at K = 1..3 against plain TP decode (the golden tie rule, then the f32 judge of a non-tie's
# context: tools/oracle/qwen_forced.py forced-qwen with QWEN_KEYS_RE='^tp_mtp_'), T1 of the head between the cards,
# the logits gathers, the block hook and a restore bitwise the cold run, one card's snapshot into TP and back
# (judged), a dropped verify step bounded; bf16 and (the _kv8 twin) int8 KV. `cost <depth>` measures the TP cost table.
add_executable(tp_mtp_test runtime/tp_mtp_test.cc)
target_include_directories(tp_mtp_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_mtp_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_mtp_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME tp_mtp_test COMMAND tp_mtp_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_mtp_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
if(B70_KV8)
  add_test(NAME tp_mtp_kv8_test COMMAND tp_mtp_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_mtp_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
endif()

# Several requests on --parallel tp (both cards): TpEngine's sequence slots over one KV page pool - a slot alone is the
# one-sequence engine bitwise, both cards' page tables equal the host's, the row lists bitwise each run alone, the
# lists' widths in alternation, the batched drafts, the prompt pass into a slot's pages (tests/runtime/tp_slots_test.cc).
# tp_slots_kv8_test: int8 KV; tp_slots_int8_test: the prompt pass on l0-int8.
add_executable(tp_slots_test runtime/tp_slots_test.cc)
target_include_directories(tp_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_slots_test PRIVATE b70_server b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_slots_test ${TP_TARGETS})
add_test(NAME tp_slots_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_slots_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME tp_slots_far_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} far)
set_tests_properties(tp_slots_far_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 1800)
if(B70_KV8)
  add_test(NAME tp_slots_kv8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_slots_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8")
  add_test(NAME tp_slots_far_kv8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} far)
  set_tests_properties(tp_slots_far_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 1800
    ENVIRONMENT "B70_KV_CACHE=int8")
endif()
# Two tp pairs behind the replica engine and the scheduler, both on cards 0 and 1 (four cards' stand-in): every request's
# ids bitwise one pair's alone, both pairs serving, one request leaving the second idle.
add_executable(same_cards_replica_tp_test server/same_cards_replica_tp_test.cc)
target_include_directories(same_cards_replica_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(same_cards_replica_tp_test PRIVATE b70_server b70_prefill_host b70_runtime b70_loader b70_l0 b70_model b70_dflash_runtime)
b70_target_kernel_dir(same_cards_replica_tp_test)
add_dependencies(same_cards_replica_tp_test ${TP_TARGETS} ${B70_PREFILL_KERNELS})
add_test(NAME same_cards_replica_tp_test COMMAND same_cards_replica_tp_test ${B70_TEST_SNAPSHOT})
set_tests_properties(same_cards_replica_tp_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# several slots' prompt rows in one call of two passes (TpEngine::prefill_runs): P-R1..P-R3 (the runs mode).
add_test(NAME tp_slots_runs_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs)
add_test(NAME tp_slots_runs_int8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs int8)
set_tests_properties(tp_slots_runs_test tp_slots_runs_int8_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}")
add_test(NAME tp_slots_int8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} int8)
set_tests_properties(tp_slots_int8_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)   # the drafter's tp kernels (tp_dflash_test's)
  target_link_libraries(tp_slots_test PRIVATE b70_dflash_runtime)
  add_test(NAME tp_slots_dflash_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} dflash)
  add_test(NAME tp_slots_pause_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} pause)
  add_test(NAME tp_slots_late_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} late)
  set_tests_properties(tp_slots_pause_test tp_slots_late_test PROPERTIES LABELS "checkpoint;tp;dflash"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 900)
  add_test(NAME tp_slots_runs_dflash_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs dflash)
  # the next round's draft submitted behind the running row step: four slots one batched list a card, eight two groups
  foreach(_n 4 8)
    add_test(NAME tp_slots_behind${_n}_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} behind
      urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound ${_n})
    set_tests_properties(tp_slots_behind${_n}_test PROPERTIES LABELS "checkpoint;tp;dflash"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  endforeach()
  # eight requests' draft in one pass on the lists over every request against a pass a group (SKIP: no such lists)
  add_test(NAME tp_slots_pass_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} pass
    urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound)
  # sixteen requests at once: their rows' bits, their rounds against each alone, a pause
  add_test(NAME tp_slots_many_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} many
    urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound)
  set_tests_properties(tp_slots_pass_test tp_slots_many_test PROPERTIES LABELS "checkpoint;tp;dflash"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 900)
  set_tests_properties(tp_slots_runs_dflash_test PROPERTIES LABELS "checkpoint;tp;dflash"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}")
  set_tests_properties(tp_slots_dflash_test PROPERTIES
    LABELS "checkpoint;tp;dflash" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# DFlash under tensor parallel (both cards visible) - tp_dflash_test: speculative greedy ids at K = 7, 3, 1
# with the drafter split over both cards against plain TP decode (the golden tie rule, then the f32 judge:
# QWEN_KEYS_RE='^tp_dflash_'), T1 of the drafter halves between the cards, a restore bitwise, a dropped draft list
# bounded. `<ckpt> <drafter> cost <depth>` measures verify table and round. Built where the drafter's TP
# kernels are (B70_TP, B70_DFLASH, B70_VERIFY_M8, B70_MTP).
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(tp_dflash_test runtime/tp_dflash_test.cc)
  target_include_directories(tp_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
  target_link_libraries(tp_dflash_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader b70_l0
    b70_model)
  add_test(NAME tp_dflash_test COMMAND tp_dflash_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_dflash_test PROPERTIES
    LABELS "checkpoint;tp;dflash" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
endif()

# b70-decode --parallel tp's refusals, before any device (cli/pipeline_args.h check_tp), and the missing card.
b70_cli_reject(cli_reject_tp_spec ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel tp --spec dflash
  --draft-model ${B70_NO_MODEL} EXPECT "b70-decode --parallel tp drafts with the MTP head only")
b70_cli_reject(cli_reject_tp_profile ${B70_NO_MODEL} --profile --parallel tp
  EXPECT "it has no --parallel tp")
# ==== tensor parallel decode across two B70s (`--parallel tp`) ==== (end) ====

# ==== b70-serve's --parallel refusals ====
# Before the device: the model's with tests/model/kolibri1 (config.json only), the rest before the snapshot is
# resolved (the model path does not exist).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_pp_value ${B70_NO_MODEL} --parallel 4096
    EXPECT "--parallel expects auto, 1, tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pp_removed ${B70_NO_MODEL} --parallel replica-pp
    EXPECT "--parallel replica-pp is not supported - use tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pipeline_split_removed ${B70_NO_MODEL} --pipeline-split 20
    EXPECT "unknown option '--pipeline-split'")
  # Models the engine does not run, by name or config.json; Kolibri-1 (its layers split over two cards only).
  b70_serve_reject(cli_reject_serve_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe
    EXPECT "${B70_DROPPED_REFUSAL}")
  b70_serve_reject(cli_reject_serve_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ
    EXPECT "${B70_DROPPED_REFUSAL}")
  b70_serve_reject(cli_reject_serve_kolibri ${CMAKE_CURRENT_SOURCE_DIR}/model/kolibri1
    EXPECT "Kolibri-1 is not supported")
  b70_serve_reject(cli_reject_serve_replica_no_model ${B70_NO_MODEL} --parallel replica
    EXPECT "no readable config.json")
  # A config.json that reads but names no architecture is not "no readable config.json".
  b70_serve_reject(cli_reject_serve_replica_no_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_no_architecture
    --parallel replica EXPECT "its config.json names no architecture or model_type")
endif()
b70_cli_reject(cli_reject_decode_kolibri ${CMAKE_CURRENT_SOURCE_DIR}/model/kolibri1 --ids ${B70_OK_IDS} --n 4
  EXPECT "Kolibri-1 is not supported")
# ==== b70-serve's --parallel refusals ==== (end) ====
