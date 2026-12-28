# ==== the DFlash drafter (label dflash) ==== (begin) ====
# the descriptor (the published config vendored at tests/model/dflash/) and the loader's host half on tiny
# synthetic checkpoints the test writes itself (tests/loader/dflash_fixture.h). Host only.
add_executable(dflash_loader_test loader/dflash_loader_test.cc)
target_include_directories(dflash_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_loader_test PRIVATE b70_dflash_loader)
add_test(NAME dflash_loader_test COMMAND dflash_loader_test
  ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
set_tests_properties(dflash_loader_test PROPERTIES LABELS dflash)
# the drafter's halves for --parallel tp (loader/dflash_tp_split.h) in every device form, and a TP
# card's plan with its half at 262,144 positions. Host only.
b70_unit_test(dflash_tp_split_test loader/dflash_tp_split_test.cc b70_dflash_loader b70_dflash_plan b70_plan b70_model)
set_tests_properties(dflash_tp_split_test PROPERTIES LABELS "dflash;tp")
b70_unit_test(dflash_head_test loader/dflash_head_test.cc b70_dflash_loader)
set_tests_properties(dflash_head_test PROPERTIES LABELS dflash)
# device half: load_drafter beside the int4 gate checkpoint (int8 head), both formats - the bytes against
# the layout formula, linears / norms / codebook rows / the mask row read back from the card. SKIP 77 without either
# snapshot. B70_DFLASH_SNAPSHOT: a repo id (resolved in the HF cache) or a directory.
set(B70_DFLASH_SNAPSHOT "z-lab/Qwen3.8-27B-DFlash2" CACHE STRING
  "The DFlash drafter the dflash-labelled checkpoint tests load")
add_executable(dflash_load_checkpoint_test loader/dflash_load_checkpoint_test.cc)
target_include_directories(dflash_load_checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_load_checkpoint_test PRIVATE b70_dflash_loader b70_l0)
add_test(NAME dflash_load_checkpoint_test COMMAND dflash_load_checkpoint_test ${B70_TEST_SNAPSHOT}
  ${B70_DFLASH_SNAPSHOT})
set_tests_properties(dflash_load_checkpoint_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
  TIMEOUT 1800)
# The AutoRound int4 drafter (B70_DFLASH_PACKED_SNAPSHOT): its packed linears on the card, every one unpacked bitwise
# the CPU dequant of the shard.
set(B70_DFLASH_PACKED_SNAPSHOT "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound" CACHE STRING
  "The AutoRound int4 DFlash drafter the packed checkpoint tests load")
add_test(NAME dflash_load_packed_test COMMAND dflash_load_checkpoint_test ${B70_TEST_SNAPSHOT}
  ${B70_DFLASH_PACKED_SNAPSHOT})
set_tests_properties(dflash_load_packed_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# The int4 DSpine drafter (an export of tencent/Qwen3.8-27B-DSpine-b16 with its serial tables, B70_DSPINE_PACKED_SNAPSHOT)
set(_dspine_hf "urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound")
set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_hf}" CACHE STRING
  "The AutoRound int4 DSpine drafter the packed checkpoint tests load")
# a cached local path that is gone (stored by an earlier configure) goes back to the
# HF id, so the tests do not skip on a stale path
if(IS_ABSOLUTE "${B70_DSPINE_PACKED_SNAPSHOT}" AND NOT EXISTS "${B70_DSPINE_PACKED_SNAPSHOT}/config.json")
  set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_hf}" CACHE STRING
    "The AutoRound int4 DSpine drafter the packed checkpoint tests load" FORCE)
endif()
# the local export under B70_DATA stands in while it exists, this configure only (the cache keeps the HF id)
set(_dspine_local "$ENV{B70_DATA}/quant/Qwen3.8-27B-DSpine-b16-W4A16-g64-2026-12-11")
if(B70_DSPINE_PACKED_SNAPSHOT STREQUAL _dspine_hf AND DEFINED ENV{B70_DATA} AND EXISTS "${_dspine_local}/config.json")
  set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_local}")
endif()
# the host twin (tests/kernels/dflash_ref.h) against tools/oracle/dflash_ref.py's own outputs
# (tests/loader/dflash_ref_fixture.safetensors, tools/oracle/dflash_fixture.py). Host only.
add_executable(dflash_ref_test kernels/dflash_ref_test.cc)
target_include_directories(dflash_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_ref_test PRIVATE b70_loader b70_dflash_model)
add_test(NAME dflash_ref_test COMMAND dflash_ref_test ${CMAKE_CURRENT_SOURCE_DIR}/loader/dflash_ref_fixture.safetensors)
set_tests_properties(dflash_ref_test PROPERTIES LABELS dflash)
# every binary the draft / projection lists bind (kernels::dflash::draft_variants) is built - by the DFlash drafter
# block (B70_DFLASH_KERNELS) or reused (B70_VERIFY_M8's drafter GEMVs and int8 heads) - and the block builds nothing
# unbound. Host only (names, no device).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  list(TRANSFORM B70_DFLASH_KERNELS PREPEND kernel_ OUTPUT_VARIABLE DFLASH_TARGETS)
  set(_v19b_reused kernel_gemv_i8w_M7_K5120_N248320)
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048)
    list(APPEND _v19b_reused kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN})
  endforeach()
  foreach(KN K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN}_C16_S16)
  endforeach()
  # the int8 linears and heads on gemm_sm_i8w (block builds them; gemv_i8w above stays bound
  # under the tests' override, CaptureOptions::force_linear).
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048 K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_gemm_sm_i8w_M8_${KN}_wg)
    list(APPEND _v19b_reused kernel_gemm_sm_M8_${KN}_S1_L1_mg kernel_gemv_M8_${KN}_S1_L1)
  endforeach()
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N6144_S4_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K5120_N6144_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K4096_N5120_S4_L1_mg_c2_pf_xa kernel_gemv_M8_K4096_N5120_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N34816_S8_L1_mg_c2_pf_xa kernel_gemv_M8_K5120_N34816_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K17408_N5120_S4_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K17408_N5120_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K25600_N5120_S8_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K25600_N5120_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N2048_S8_L1_mg_xa kernel_gemv_M8_K5120_N2048_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N1280_S16_L1_mg_xa kernel_gemv_M8_K5120_N1280_S16_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N256_S16_L1_mg_xa kernel_gemv_M8_K5120_N256_S16_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_i8w_M7_K5120_N248320_wg)
  list(APPEND _v19b_reused kernel_gemm_sm_M7_K5120_N248320_S1_L1_mg kernel_gemv_M7_K5120_N248320_S1_L1
       kernel_gemm_sm_M7_K5120_N248320_S1_L3_mg_xa)   # the 2-bit candidate head
  foreach(t ${DFLASH_TARGETS} ${_v19b_reused})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
  add_executable(dflash_variant_names_test kernels/dflash_variant_names_test.cc)
  target_include_directories(dflash_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_variant_names_test PRIVATE b70_dflash_model)
  b70_target_kernel_dir(dflash_variant_names_test)
  add_test(NAME dflash_variant_names_test COMMAND dflash_variant_names_test
    ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
  set_tests_properties(dflash_variant_names_test PROPERTIES LABELS dflash)
  # on the card: every df_* kernel at the drafter's real shapes against the host twin, random data (no
  # checkpoint): bitwise where no transcendental is involved, within 1 bf16 ulp through exp, the window / wrap / K
  # cases, top-16 with planted ties / NaN / the mask, both head forms of the walk.
  add_executable(dflash_kernels_test kernels/dflash_kernels_test.cc)
  target_include_directories(dflash_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_kernels_test PRIVATE b70_l0)
  b70_target_kernel_dir(dflash_kernels_test)
  add_dependencies(dflash_kernels_test ${DFLASH_TARGETS} kernel_gemv_M8_K5120_N2048_S8_L1)
  add_executable(dflash_head_kernels_test kernels/dflash_head_kernels_test.cc)
  target_include_directories(dflash_head_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_head_kernels_test PRIVATE b70_l0 b70_dflash_plan)
  b70_target_kernel_dir(dflash_head_kernels_test)
  add_dependencies(dflash_head_kernels_test kernel_df_candidate_R7_N248320_U248077_K64
                   kernel_df_candidate_R7_N248320_U248077_K80
                   kernel_df_rerank_R7_K5120_U248077_C64_Q4 kernel_df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H1_B4_C
                   kernel_df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H4_B4_C)
  # its candidate readback check on a tp card's half and on Kolibri-1's head
  foreach(_k df_candidate_R7_N124160_U123917_K64 df_candidate_R7_N128000_U127998_K128)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # the rerank in the n-major order, test-only twins - its output must be the production build's
  foreach(CC 64 80)
    add_ocloc_kernel(df_rerank_R7_K5120_U248077_C${CC}_Q4_NM SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_rerank.cl
                     DEFINES K=5120 USED=248077 C=${CC} N=248320 GEMV_KMAJOR=0)
    add_dependencies(dflash_head_kernels_test kernel_df_rerank_R7_K5120_U248077_C${CC}_Q4_NM)
  endforeach()
  # its RB2 check and --bench-spine-rb2: DSpine's DPAS part, grid z and RB2, with its reduce - one card and a tp card
  foreach(_k df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk
             df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             df_attn_M16_Q32KV8_D128_R8192_W8192_P128_H1_B4_C
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # its draft attention check and --bench-draft-attn: the drafters' batched draft attention at every list
  foreach(_k df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  foreach(_m 8 16 32 64)
    foreach(_h Q16KV2 Q32KV8 Q16KV4)
      foreach(_k df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_SEQS16
                 df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_C_SEQS df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_SEQS)
        if(TARGET kernel_${_k})
          add_dependencies(dflash_head_kernels_test kernel_${_k})
        endif()
      endforeach()
    endforeach()
  endforeach()
  # its selector walk over sixteen Controls against the eight-Control one
  foreach(_k df_select_M64_K16_Q16_RK256_V248320_SEQS16 df_select_M32_K16_Q16_RK256_V248320_SEQS8)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME dflash_head_kernels_test COMMAND dflash_head_kernels_test)
  set_tests_properties(dflash_head_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
  add_test(NAME dflash_kernels_test COMMAND dflash_kernels_test)
  set_tests_properties(dflash_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
endif()
# the drafter's buffers through the planner (sizes, DrafterPlan, the memory line, max_len auto), the RoPE
# table against the twin, the launch formulas. Host only.
b70_unit_test(dflash_rows_test runtime/dflash_rows_test.cc b70_dflash_plan)
set_tests_properties(dflash_rows_test PROPERTIES LABELS dflash)
# the draft pass of several requests (runtime/draft_pass.h) and every model's table of lists. Host only.
b70_unit_test(draft_pass_test runtime/draft_pass_test.cc b70_dflash_plan b70_inkling2_plan b70_muse_model)
set_tests_properties(draft_pass_test PROPERTIES LABELS dflash)
add_executable(dflash_plan_test runtime/dflash_plan_test.cc)
target_include_directories(dflash_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_plan_test PRIVATE b70_dflash_plan b70_dflash_loader)
set_target_properties(dflash_plan_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the drafter configs: ccache 4.12 does not hash an #embed file
add_test(NAME dflash_plan_test COMMAND dflash_plan_test)
set_tests_properties(dflash_plan_test PROPERTIES LABELS dflash)
# on the card: the draft and projection lists end to end - the real drafter (B70_DFLASH_SNAPSHOT, both formats)
# beside a synthetic target (random embedding, random int8 / bf16 heads at Qwen3.8's shapes) against the host twin:
# the projection across the ring's wrap, a draft at p 2053, determinism, K by the control block, a sampled walk, a
# SKIP 77 without the drafter.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dflash_buffers_test runtime/dflash_buffers_test.cc)
  target_include_directories(dflash_buffers_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_buffers_test PRIVATE b70_dflash_runtime)
  add_test(NAME dflash_buffers_test COMMAND dflash_buffers_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
  set_tests_properties(dflash_buffers_test PROPERTIES LABELS dflash TIMEOUT 60)
  add_executable(dflash_draft_test runtime/dflash_draft_test.cc)
  b70_target_kernel_dir(dflash_draft_test)
  target_include_directories(dflash_draft_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_draft_test PRIVATE b70_dflash_runtime)
  add_dependencies(dflash_draft_test ${DFLASH_TARGETS} ${_v19b_reused})
  add_test(NAME dflash_draft_test COMMAND dflash_draft_test ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_draft_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME dflash_draft_packed_test COMMAND dflash_draft_test ${B70_DFLASH_PACKED_SNAPSHOT})
  set_tests_properties(dflash_draft_packed_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME dspine_draft_test COMMAND dflash_draft_test ${B70_DSPINE_PACKED_SNAPSHOT})
  set_tests_properties(dspine_draft_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_executable(dflash_profile_test runtime/dflash_profile_test.cc)
  target_include_directories(dflash_profile_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_profile_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime)
  add_dependencies(dflash_profile_test ${DFLASH_TARGETS} ${_v19b_reused})
  add_test(NAME dflash_profile_test COMMAND dflash_profile_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_profile_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
# ==== the DFlash drafter (label dflash) ==== (end) ====

# ==== DFlash in the decode loop ==== (begin) ====
# The binaries the Engine's tap verify lists add (src/kernels/CMakeLists.txt's block): checked to exist as
# targets, as DFlash's block does.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(B70_DFLASH_VERIFY_KERNELS)
  foreach(MM 1 2 3 4)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_gdn_step_slots_M${MM}_N8)
  endforeach()
  foreach(MM 5 6 8)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_gemv_bf16_M${MM}_K5120_N248320)
  endforeach()
  foreach(t ${B70_DFLASH_VERIFY_KERNELS})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
endif()
# Host: the arithmetic the loop rests on
# (the tap sites, the verify slots, the planner's terms, the cost table, the sparse-q acceptance). On the card: the engine
# with the real drafter beside the gate checkpoint (dflash_engine_test).
# lossless sampling with the drafter's sparse q (server::accept_sparse), 10^6 seeded draws. Host only.
b70_unit_test(dflash_accept_test server/dflash_accept_test.cc b70_server)
set_tests_properties(dflash_accept_test PROPERTIES LABELS dflash TIMEOUT 600)
# the GDN visiting order of a draft tree (host only)
b70_unit_test(tree_schedule_test runtime/tree_schedule_test.cc)
set_tests_properties(tree_schedule_test PROPERTIES LABELS dflash)
# a draft tree from DSpine's pairwise table, its list description and the acceptance along it (host only)
b70_unit_test(draft_tree_test runtime/draft_tree_test.cc)
set_tests_properties(draft_tree_test PROPERTIES LABELS dflash)
b70_unit_test(dflash_engine_host_test runtime/dflash_engine_host_test.cc b70_plan b70_server PkgConfig::ZE)
set_tests_properties(dflash_engine_host_test PROPERTIES LABELS dflash)
add_test(NAME dflash_engine_accept_oracle_test COMMAND python3
  ${CMAKE_SOURCE_DIR}/tools/oracle/test_dflash_engine_accept.py)
set_tests_properties(dflash_engine_accept_oracle_test PROPERTIES LABELS dflash)
# The engine with the real drafter beside the gate checkpoint (int8 head, bf16 KV): the lists' counts, the taps and
# the commit projection, wide verify at M = 1..8, partial acceptance (the GDN state at the last accepted row, the
# ring), greedy on the card at K 7 / 3 / 1, the last positions of max_len. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dflash_engine_test runtime/dflash_engine_test.cc)
  target_include_directories(dflash_engine_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_engine_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(dflash_engine_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_engine_test COMMAND dflash_engine_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_engine_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 5400)
  # a draft tree in the 16-row tap list against the chain list (the target and the DSpine export, given as args)
  add_executable(tree_verify_test runtime/tree_verify_test.cc)
  target_include_directories(tree_verify_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(tree_verify_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(tree_verify_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  # one card: a verified row is bitwise the plain step's at every list width (2..8, 16 and the tree list), so greedy
  # speculative text is plain greedy text - the int4 DFlash 2 drafter (8-row lists) and DSpine (its 16-row lists)
  add_executable(verify_rows_bitwise_test runtime/verify_rows_bitwise_test.cc)
  target_include_directories(verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(verify_rows_bitwise_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(verify_rows_bitwise_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  foreach(_vr dflash2 dspine)
    if(_vr STREQUAL "dflash2")
      set(_vr_snap ${B70_DFLASH_PACKED_SNAPSHOT})
    else()
      set(_vr_snap ${B70_DSPINE_PACKED_SNAPSHOT})
    endif()
    add_test(NAME verify_rows_bitwise_${_vr}_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT} ${_vr_snap})
    set_tests_properties(verify_rows_bitwise_${_vr}_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    # after two images (the _MR builds, every list at the media's rope shift); DSpine's also on the int8 KV cache and
    # the int8 prompt pass
    add_test(NAME verify_rows_bitwise_${_vr}_images_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${_vr_snap} --prompts images)
    set_tests_properties(verify_rows_bitwise_${_vr}_images_test PROPERTIES LABELS "checkpoint;dflash;vision"
      SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endforeach()
  add_test(NAME verify_rows_bitwise_dspine_images_int8_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
    ${B70_DSPINE_PACKED_SNAPSHOT} --prompts images kv8 l0-int8)
  set_tests_properties(verify_rows_bitwise_dspine_images_int8_test PROPERTIES LABELS "checkpoint;dflash;vision"
    SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # several requests on one card's KV page pool: slot 0's own lists and the row lists across 2, 4 and 8 slots (2..8,
  # 16 and 32 rows) against slot 0's plain steps - the DFlash 2 drafter, DSpine and the MTP head
  foreach(_vs dflash2 dspine mtp)
    if(_vs STREQUAL "dflash2")
      set(_vs_snap ${B70_DFLASH_PACKED_SNAPSHOT})
    elseif(_vs STREQUAL "dspine")
      set(_vs_snap ${B70_DSPINE_PACKED_SNAPSHOT})
    else()
      set(_vs_snap mtp)
    endif()
    foreach(_vn 2 4 8)
      add_test(NAME verify_rows_bitwise_${_vs}_seqs${_vn}_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
        ${_vs_snap} --seqs ${_vn} --prompts code,long4k)
      set_tests_properties(verify_rows_bitwise_${_vs}_seqs${_vn}_test PROPERTIES LABELS "checkpoint;dflash;pool"
        SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    endforeach()
  endforeach()
  # tp: a verified row is bitwise the plain step's (a pair without a proposer) at every list width -
  # one sequence's 1..8 and 16 (DSpine's block; tp serves DSpine to one sequence only), a slot's own lists and the row
  # lists across slots at 2..8, 16 and 32 - with the DFlash 2 drafter, DSpine and the MTP head (its 32-row lists over
  # eight requests)
  if(B70_TP)
    add_executable(tp_verify_rows_bitwise_test runtime/tp_verify_rows_bitwise_test.cc)
    target_include_directories(tp_verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/golden)
    target_link_libraries(tp_verify_rows_bitwise_test PRIVATE b70_server b70_dflash_runtime b70_prefill_host
      b70_runtime b70_loader b70_l0 b70_model)
    b70_target_kernel_dir(tp_verify_rows_bitwise_test)
    add_dependencies(tp_verify_rows_bitwise_test ${TP_TARGETS} ${B70_PREFILL_KERNELS} ${DFLASH_TARGETS})
    add_test(NAME tp_verify_rows_bitwise_dflash2_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${B70_DFLASH_PACKED_SNAPSHOT} --seqs 8)
    add_test(NAME tp_verify_rows_bitwise_dspine_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${B70_DSPINE_PACKED_SNAPSHOT})
    add_test(NAME tp_verify_rows_bitwise_dspine_seqs8_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${B70_DSPINE_PACKED_SNAPSHOT} --seqs 8)
    add_test(NAME tp_verify_rows_bitwise_mtp_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT} mtp
      --seqs 8)
    set_tests_properties(tp_verify_rows_bitwise_dflash2_test tp_verify_rows_bitwise_dspine_test
      tp_verify_rows_bitwise_dspine_seqs8_test tp_verify_rows_bitwise_mtp_test PROPERTIES LABELS "checkpoint;tp;dflash" SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endif()
  # the drafter beside sequence slots - a session per slot, bitwise the one-slot engine, isolated.
  add_executable(dflash_pool_test runtime/dflash_pool_test.cc)
  target_include_directories(dflash_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_pool_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model b70_server)
  add_dependencies(dflash_pool_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_pool_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_pool_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # the drafter beside the KV page pool - pages in any order, reset, a longer prompt: bitwise the
  # one-slot engine.
  add_test(NAME dflash_pool_pages_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT} --pool)
  set_tests_properties(dflash_pool_pages_test PROPERTIES LABELS "checkpoint;dflash;pool" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  add_test(NAME dflash_pool_pause_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT} --pause)
  set_tests_properties(dflash_pool_pause_test PROPERTIES LABELS "checkpoint;dflash;pool" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 900)
  # the next round's draft submitted behind the running row step
  add_test(NAME dflash_pool_behind8_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_PACKED_SNAPSHOT}
    --behind 8)
  set_tests_properties(dflash_pool_behind8_test PROPERTIES LABELS "checkpoint;dflash;pool" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # the served row step over 2, 4 and 8 requests (one batched draft, the row verify, deferred projections): each
  # request's ids bitwise its slot's own session - the packed DFlash 2 drafter and DSpine
  foreach(_ps dflash2 dspine)
    if(_ps STREQUAL "dflash2")
      set(_ps_snap ${B70_DFLASH_PACKED_SNAPSHOT})
    else()
      set(_ps_snap ${B70_DSPINE_PACKED_SNAPSHOT})
    endif()
    foreach(_pn 2 4 8)
      add_test(NAME dflash_pool_${_ps}_seqs${_pn}_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${_ps_snap}
        --seqs ${_pn})
      set_tests_properties(dflash_pool_${_ps}_seqs${_pn}_test PROPERTIES LABELS "checkpoint;dflash;pool"
        SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    endforeach()
  endforeach()
  # prefill_runs_test (above) beside the drafter: each run's taps and ring on its own slot.
  if(TARGET prefill_runs_test)
    add_dependencies(prefill_runs_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
    foreach(_pr_kv bf16 int8)
      add_test(NAME prefill_runs_${_pr_kv}_dflash_test COMMAND prefill_runs_test ${B70_TEST_SNAPSHOT} --dflash
        ${B70_DFLASH_SNAPSHOT})
      set_tests_properties(prefill_runs_${_pr_kv}_dflash_test PROPERTIES LABELS "checkpoint;dflash;pool"
        SKIP_RETURN_CODE 77 ENVIRONMENT "B70_KV_CACHE=${_pr_kv};B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    endforeach()
  endif()
  # The DFlash verify at M = 2..8 on the int8 KV cache against the plain loop: v2 + gemv lists bitwise (ids and the
  # KV rows they wrote) at every K, the production / gemm_sm / DPAS arms' first difference recorded.
  add_executable(dflash_verify_kv8_test runtime/dflash_verify_kv8_test.cc)
  target_include_directories(dflash_verify_kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_verify_kv8_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(dflash_verify_kv8_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_verify_kv8_test COMMAND dflash_verify_kv8_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_verify_kv8_test PROPERTIES LABELS "checkpoint;dflash;kv8" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 5400)
endif()
# Through EngineAdapter (what b70-serve's loop calls): greedy at K 7 / 3 / auto against the plain loop on the golden and A4
# prompts, truncate_to inside a burst, seeded sampling reproducible. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP AND B70_TOKENIZER_ENABLED)
  add_executable(dflash_gpu_test server/dflash_gpu_test.cc)
  target_include_directories(dflash_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_gpu_test COMMAND dflash_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
  # prompt lookup inside DFlash through EngineAdapter - greedy against the plain loop on golden, A4
  # and the edit / copy set's 8k / 32k prompts, the warm ring (bitwise the plain loop's after lookup runs), a seeded
  # sampled lookup run reproducible.
  add_executable(dflash_lookup_gpu_test server/dflash_lookup_gpu_test.cc)
  target_include_directories(dflash_lookup_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_lookup_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_lookup_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_lookup_gpu_test COMMAND dflash_lookup_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_lookup_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
endif()
# b70-decode --spec dflash's refusals before the device.
b70_cli_reject(cli_reject_dflash_bench ${B70_NO_MODEL} --bench --spec dflash EXPECT "--spec belongs to --ids")
b70_cli_reject(cli_reject_dflash_spec_max ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec dflash --spec-max 16
  EXPECT "expects 1..15")
# Qwen3.8's --spec dflash has no default drafter: the refusal names the two choices.
b70_cli_reject(cli_reject_dflash_no_draft_model ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec dflash
  EXPECT "needs --draft-model")
set_tests_properties(cli_reject_dflash_bench cli_reject_dflash_spec_max
  cli_reject_dflash_no_draft_model PROPERTIES LABELS dflash)
# b70-serve --spec dflash's refusals before the device (cli/dflash_args.h).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_dflash_model_alone ${B70_NO_MODEL} --draft-model x EXPECT "needs --spec dflash")
  b70_serve_reject(cli_reject_serve_dflash_spec_max ${B70_NO_MODEL} --spec dflash --spec-max 16 EXPECT "expects 1..15")
  set_tests_properties(cli_reject_serve_dflash_model_alone cli_reject_serve_dflash_spec_max
    PROPERTIES LABELS dflash)
  b70_serve_reject(cli_reject_serve_dflash_no_draft_model ${B70_NO_MODEL} --spec dflash
    EXPECT "needs --draft-model")
  b70_serve_reject(cli_reject_serve_dflash_no_draft_model_hint ${B70_NO_MODEL} --spec dflash
    EXPECT "--draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound (our packed int4 drafter")
  b70_serve_reject(cli_reject_serve_spec_value ${B70_NO_MODEL} --spec lookup
    EXPECT "--spec expects auto, off, mtp or dflash, got 'lookup'")
  set_tests_properties(cli_reject_serve_spec_value cli_reject_serve_dflash_no_draft_model
    cli_reject_serve_dflash_no_draft_model_hint
    PROPERTIES LABELS dflash)
endif()
# ==== DFlash in the decode loop ==== (end) ====
# ==== DFlash in the server ==== (begin) ====
# Host: the drafter's ring across a prefix-cache
# restore through the scheduler and PrefixSlots, the store keyed by the drafter. On the card: the same.
b70_unit_test(dflash_prefix_test server/dflash_prefix_test.cc b70_server)
set_tests_properties(dflash_prefix_test PROPERTIES LABELS dflash)
# speculative decoding under the batching scheduler (one drafter ring per slot) against the mock batched
# engine's speculative mode. Host only.
b70_unit_test(dflash_scheduler_test server/dflash_scheduler_test.cc b70_server)
set_tests_properties(dflash_scheduler_test PROPERTIES LABELS dflash)
# The engine adapter without a device: cli::pp::PipelineEngineAdapterT over a fake engine with two "devices" - one
# device and two equal, snapshots moving between them, MTP, the request path, the server (engine_adapter_test); its
# DFlash path over a fake engine with a tap drafter - lossless greedy, seeded sampling, a restored turn drafting as
# the uninterrupted one, the refusals (engine_adapter_dflash_test).
b70_unit_test(engine_adapter_test server/engine_adapter_test.cc b70_server b70_plan)
set_tests_properties(engine_adapter_test PROPERTIES TIMEOUT 300)
b70_unit_test(engine_adapter_dflash_test server/engine_adapter_dflash_test.cc b70_server b70_plan)
set_tests_properties(engine_adapter_dflash_test PROPERTIES LABELS dflash)
# The same on the card, through the scheduler over EngineAdapter (--spec dflash): the ring after a restore bitwise the
# uninterrupted session's (and a cold run's after a block-end restore with a long tail), the continuation's ids and
# per-iteration acceptance identical; a cold-ring control printed. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP AND B70_TOKENIZER_ENABLED)
  add_executable(dflash_prefix_gpu_test server/dflash_prefix_gpu_test.cc)
  target_include_directories(dflash_prefix_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_prefix_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_prefix_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_prefix_gpu_test COMMAND dflash_prefix_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_prefix_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
endif()
# same checkpoint tests over the int8 cache. Keep the original environment and timeouts; the judge is the
# int8 KV cache's (B70_QWEN_FORCED_JUDGE_I8HEAD_KV8 in place of _I8HEAD).
if(B70_KV8 AND B70_VERIFY_DPAS)
  foreach(t dflash_engine_test dflash_gpu_test dflash_prefix_gpu_test)
    if(TARGET ${t})
      string(REPLACE "_test" "_kv8_test" twin ${t})
      add_test(NAME ${twin} COMMAND ${t} ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
      get_test_property(${t} TIMEOUT _df_timeout)
      get_test_property(${t} LABELS _df_labels)
      get_test_property(${t} ENVIRONMENT _df_env)
      set_tests_properties(${twin} PROPERTIES LABELS "${_df_labels};kv8" SKIP_RETURN_CODE 77
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT ${_df_timeout} ENVIRONMENT "B70_KV_CACHE=int8")
      if(_df_env)
        string(REPLACE "${B70_QWEN_FORCED_JUDGE_I8HEAD}" "${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8}" _df_env "${_df_env}")
        set_property(TEST ${twin} APPEND PROPERTY ENVIRONMENT ${_df_env})
      endif()
      foreach(MM 5 6 7 8)
        add_dependencies(${t} kernel_attn_prep_M${MM}_KV8 kernel_attn_v2_M${MM}_T32_KV8
          kernel_attn_verify_dpas_M${MM}_T32_KV8)
      endforeach()
    endif()
  endforeach()
endif()
# ==== DFlash in the server ==== (end) ====

# probe_tp's tensor-parallel shapes (tools/probe/tp_shapes.h) from ModelDesc through a
# tp_rank / tp_size view - the per-card linears, 128 / 144 all-reduces of 20 KiB. Host only.
add_executable(tp_shapes_test kernels/tp_shapes_test.cc)
target_include_directories(tp_shapes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tools/probe)
target_link_libraries(tp_shapes_test PRIVATE b70_model)
add_test(NAME tp_shapes_test COMMAND tp_shapes_test)
