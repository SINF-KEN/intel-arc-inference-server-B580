# ==== Qwen3.8-Flash-Next descriptor and loader (label qwen4exp) ==== (begin) ====
# One delimited block for every descriptor and loader registration. Host tests first (they need no card:
# the host checks), then the card's (GPU only): the loads SKIP (77)
# until the synthetic checkpoints (the quantizer repo's tools/quantize/qwen4exp/make_synth.py + ple_int8.py) or
# our export and its PLE file are on the GPU machine.
# the model table (the configs are built in code: the original's config.json is not vendored).
add_executable(qwen4exp_test model/qwen4exp_test.cc)
target_include_directories(qwen4exp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_test PRIVATE b70_qwen4exp_model)
set_target_properties(qwen4exp_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the Qwen4 shape configs: ccache 4.12 does not hash an #embed file
add_test(NAME qwen4exp_test COMMAND qwen4exp_test)
set_tests_properties(qwen4exp_test PROPERTIES LABELS qwen4exp)
# the loader's host half on synthetic real-width checkpoints (written by the test).
b70_unit_test(qwen4exp_repack_test loader/qwen4exp_repack_test.cc b70_qwen4exp_loader)
set_tests_properties(qwen4exp_repack_test PROPERTIES LABELS qwen4exp TIMEOUT 900)
# the PLE table's host half - the hash against transformers' (tests/loader/qwen4exp_ple_fixture.h,
# tools/oracle/qwen4exp_ple_fixture.py), the int8 file per head, the refusals by name.
add_executable(qwen4exp_ple_test loader/qwen4exp_ple_test.cc)
target_include_directories(qwen4exp_ple_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/loader)
target_link_libraries(qwen4exp_ple_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_ple_test COMMAND qwen4exp_ple_test)
set_tests_properties(qwen4exp_ple_test PROPERTIES LABELS qwen4exp)
# the memory plan - N per card, the split by bytes, the full model refused. Host only.
add_executable(qwen4exp_plan_test runtime/qwen4exp_plan_test.cc)
target_include_directories(qwen4exp_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
# b70_qwen4exp_runtime: cli::qwen4exp::settle, b70-serve's planner (sections 17 and 18)
target_link_libraries(qwen4exp_plan_test PRIVATE b70_qwen4exp_plan b70_vision_tower b70_qwen4exp_runtime
                      b70_third_party_json)   # cli/qwen4exp_serve.h: this family's request limits
add_test(NAME qwen4exp_plan_test COMMAND qwen4exp_plan_test)
# every model's staging for the rows its drafter reads of a prompt (runtime/tap_staging.h) against the calls its prompt
# pass makes: one request and several, one card and two, up to the largest context. Host only.
b70_unit_test(tap_staging_test runtime/tap_staging_test.cc b70_qwen4exp_plan b70_plan b70_inkling2_plan b70_muse_model b70_dflash_model)
set_tests_properties(qwen4exp_plan_test PROPERTIES LABELS qwen4exp)
# the loader on the card - the synthetic checkpoint (with the MTP head) and its PLE int8 file beside it
# (<ckpt>-ple-int8/); our int3-experts export's tests are its tp ones below. SKIP 77 without the data.
set(B70_Q4EXP_SYNTH_DIR "${B70_ORACLE}/flash-next/synth" CACHE PATH
  "The synthetic checkpoint: <dir>/ours/ckpt and ckpt-ple-int8 (validation: r31.synth)")
set(B70_FLASH_NEXT_SNAPSHOT "urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ" CACHE STRING
  "Our Qwen3.8-Flash-Next int3-experts export, the one the engine runs (its PLE file in <snapshot>/ple-int8/); it loads under tp only")
# the PLE table read from the drive on demand (--n-gram-location ssd): rows byte-equal to the file, synthetic and real.
add_executable(qwen4exp_ple_reader_test loader/qwen4exp_ple_reader_test.cc)
target_include_directories(qwen4exp_ple_reader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/loader)
target_link_libraries(qwen4exp_ple_reader_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_ple_reader_test COMMAND qwen4exp_ple_reader_test ${B70_FLASH_NEXT_SNAPSHOT})
set_tests_properties(qwen4exp_ple_reader_test PROPERTIES LABELS qwen4exp TIMEOUT 600)
# a verify step's rows in the staging: the step does not wait for a read before its lists are submitted. Host only.
add_executable(qwen4exp_ple_stage_test runtime/qwen4exp_ple_stage_test.cc)
target_include_directories(qwen4exp_ple_stage_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/loader)
target_link_libraries(qwen4exp_ple_stage_test PRIVATE b70_qwen4exp_runtime)
add_test(NAME qwen4exp_ple_stage_test COMMAND qwen4exp_ple_stage_test)
set_tests_properties(qwen4exp_ple_stage_test PROPERTIES LABELS qwen4exp)
# The host half over the synthetic files themselves (make_synth.py's writer against the C++ reader; no device,
# minutes: the MTP head's RTN dominates) - label checkpoint, so the host checks leave it out.
add_executable(qwen4exp_synth_host_test loader/qwen4exp_synth_host_test.cc)
target_include_directories(qwen4exp_synth_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_synth_host_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_synth_host_test COMMAND qwen4exp_synth_host_test ${B70_Q4EXP_SYNTH_DIR})
set_tests_properties(qwen4exp_synth_host_test PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_executable(qwen4exp_load_checkpoint_test loader/qwen4exp_load_checkpoint_test.cc)
target_include_directories(qwen4exp_load_checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_load_checkpoint_test PRIVATE b70_qwen4exp_loader b70_l0)
add_test(NAME qwen4exp_load_synth_ours_test COMMAND qwen4exp_load_checkpoint_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt 0 mtp)
set_tests_properties(qwen4exp_load_synth_ours_test
  PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# ==== Qwen3.8-Flash-Next descriptor and loader ==== (end) ====

# ==== Qwen3.8-Flash-Next decode (label qwen4exp) ==== (begin) ====
# One delimited block for every decode registration, after the descriptor and loader block's. Host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets (tools/oracle/qwen4exp_ref.py synth) exist.
# the kernels' host twin (tests/kernels/qwen4exp_ref.h) against qwen4exp_ref.py's restated ops and
# transformers' modules (tests/kernels/qwen4exp_fixture.h) and the semantics' properties. Host only; the loader's
# host half for the RoPE table (q4_rope_table) and the PLE hash.
b70_unit_test(qwen4exp_ref_test kernels/qwen4exp_ref_test.cc b70_qwen4exp_loader)
set_tests_properties(qwen4exp_ref_test PROPERTIES LABELS qwen4exp TIMEOUT 600)
add_executable(qwen4exp_f32_judge_test runtime/qwen4exp_f32_judge_test.cc)
target_include_directories(qwen4exp_f32_judge_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME qwen4exp_f32_judge_test COMMAND qwen4exp_f32_judge_test)
set_tests_properties(qwen4exp_f32_judge_test PROPERTIES LABELS qwen4exp)
if(B70_Q4EXP)
  # every binary a Qwen3.8-Flash-Next decode list binds, any head / attention / PLE scale form
  # (src/kernels/CMakeLists.txt's block; the reused binaries other blocks build - Qwen3.8's gdn_step_M1 and
  # argmax - are bound by name and listed too). The MTP head's M = 1 bf16 binaries are B70_Q4EXP_MTP_KERNELS'.
  set(B70_Q4EXP_DECODE_KERNELS
    kernel_embed_gather_M1_D2560 kernel_q4_hc_combine_norm_M1_E
    kernel_q4_hc_combine_norm_M1_S8 kernel_q4_hc_combine_norm_M1_Y kernel_q4_hc_combine_norm_M1_Y_NN
    kernel_q4_hc_combine_norm_M1_X
    kernel_q4_hc_up_mix_M1_I_Q8_B_A kernel_q4_hc_up_mix_M1_Q8_B kernel_q4_hc_down_i8_M1_N336_KS32_A
    kernel_q4_hc_down_i8_M1_N320_KS32
    kernel_gemv_M1_K2560_N16384_S1_L0 kernel_gemv_bf16_M1_K2560_N128_C16_S16
    kernel_gdn_step_M1 kernel_prep_gated_head_M1_SIG kernel_gemv_M1_K6144_N2560_S8_L0
    kernel_gemv_M1_K2560_N13312_S2_L0 kernel_gemv_bf16_M1_K2560_N640_C16_S16
    kernel_attn_prep_M1_Q24KV2 kernel_q4_qsa_M1_T512_W1024_I4H kernel_q4_qsa_attn_M1_T32
    kernel_gemv_bf16_M1_K2560_N528_C16_S16 kernel_q4_route_M1_E512_T10_N528_L256
    kernel_q4_moe_M1_E512_T10_D2560_I640_SH4
    kernel_q4_moe_M1_E512_T10_D2560_I640_SH4_TBL kernel_q4_expert_check
    kernel_q4_ple_gather_M1_BF16
    kernel_q4_ple_gather_M1_BF16_ST
    kernel_q4_ple_gather_M1_F32 kernel_q4_ple_block_M1 kernel_gemv_bf16_M1_K2560_N12800
    kernel_gemv_bf16_M1_K2560_N248320 kernel_gemv_i8w_M1_K2560_N248320 kernel_argmax_stage1_M1 kernel_argmax_stage2)
  # Host: the names the capture binds (kernels::qwen4exp::decode_variants) are exactly this list.
  add_executable(qwen4exp_variant_names_test kernels/qwen4exp_variant_names_test.cc)
  target_include_directories(qwen4exp_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_variant_names_test PRIVATE b70_qwen4exp_model)
  b70_target_kernel_dir(qwen4exp_variant_names_test)
  set_target_properties(qwen4exp_variant_names_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the shape configs: ccache 4.12 does not hash an #embed file
  # Flash-Next's M-RoPE twins (src/kernels/CMakeLists.txt: every `_MR` binary at its heads, the one card's 24 / 2 and a
  # tp card's 12 / 1, and the q4_qsa twins the q4m set shares; the pool block's paged ones are in
  # qwen4exp_pool_names_test)
  get_property(_q4_kernel_targets DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  set(_q4_mr "")
  foreach(_t IN LISTS _q4_kernel_targets)
    if(_t MATCHES "^kernel_(attn_prep_M[0-9]+_Q(24KV2|12KV1)|pf_attn_prep_(q16|kv8)_Q(24KV2|12KV1)|\
q4_qsa_M[0-9]+_T512_W(1024|256))_MR"
       AND NOT _t MATCHES "_PG[0-9]+$")
      list(APPEND _q4_mr ${_t})
    endif()
  endforeach()
  # The shape sets' binaries (src/kernels/CMakeLists.txt's B70_Q4_SET_<set>: missing_<name> where no target builds
  # one) and the small-M block's (the sets' gemm_sm rows).
  set(_q4_set_args "")
  foreach(_s IN LISTS B70_Q4_SHAPES)
    get_property(_n GLOBAL PROPERTY B70_Q4_SET_${_s})
    list(REMOVE_DUPLICATES _n)
    list(APPEND _q4_set_args --set ${_s})
    foreach(_k IN LISTS _n)
      if(TARGET kernel_${_k})
        list(APPEND _q4_set_args kernel_${_k})
      else()
        list(APPEND _q4_set_args missing_${_k})
      endif()
    endforeach()
  endforeach()
  # the MoE sets' tensor-parallel cards (B70_Q4_SET_TP_<set>)
  foreach(_s IN LISTS B70_Q4_SHAPES)
    get_property(_n GLOBAL PROPERTY B70_Q4_SET_TP_${_s})
    if(NOT _n)
      continue()
    endif()
    list(REMOVE_DUPLICATES _n)
    list(APPEND _q4_set_args --tp-set ${_s})
    foreach(_k IN LISTS _n)
      if(TARGET kernel_${_k})
        list(APPEND _q4_set_args kernel_${_k})
      else()
        list(APPEND _q4_set_args missing_${_k})
      endif()
    endforeach()
  endforeach()
  add_test(NAME qwen4exp_variant_names_test COMMAND qwen4exp_variant_names_test ${B70_Q4EXP_DECODE_KERNELS}
    --mr ${_q4_mr} ${_q4_set_args} --gemm-sm ${B70_GEMM_SM_KERNELS})
  set_tests_properties(qwen4exp_variant_names_test PROPERTIES LABELS qwen4exp)
  # Host: the paged binaries the pool-form lists bind (kernels::qwen4exp::pool_variants) are exactly the pool block's.
  add_executable(qwen4exp_pool_names_test kernels/qwen4exp_pool_names_test.cc)
  target_include_directories(qwen4exp_pool_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pool_names_test PRIVATE b70_qwen4exp_model)
  get_property(_q4pool GLOBAL PROPERTY B70_Q4EXP_POOL_KERNELS)
  set(_q4pool_sw "")
  foreach(_sw KV8 TP MTP VERIFY_M8)
    if(B70_${_sw})
      list(APPEND _q4pool_sw 1)
    else()
      list(APPEND _q4pool_sw 0)
    endif()
  endforeach()
  list(GET _q4pool_sw 0 _sw_kv8)
  list(GET _q4pool_sw 1 _sw_tp)
  list(GET _q4pool_sw 2 _sw_mtp)
  list(GET _q4pool_sw 3 _sw_m8)
  foreach(_s IN LISTS B70_Q4_SHAPES)   # the shape sets' own twins (src/kernels/CMakeLists.txt's set pool block)
    get_property(_n GLOBAL PROPERTY B70_Q4EXP_POOL_KERNELS_${_s})
    list(REMOVE_DUPLICATES _n)
    get_property(_tpn GLOBAL PROPERTY B70_Q4_SET_TP_${_s})
    if(_tpn)
      list(APPEND _q4pool --tp-set ${_s})
    else()
      list(APPEND _q4pool --set ${_s})
    endif()
    list(APPEND _q4pool ${_n})
  endforeach()
  add_test(NAME qwen4exp_pool_names_test COMMAND qwen4exp_pool_names_test
    --kv8 ${_sw_kv8} --tp ${_sw_tp} --mtp ${_sw_mtp} --m8 ${_sw_m8} ${_q4pool})
  set_tests_properties(qwen4exp_pool_names_test PROPERTIES LABELS qwen4exp)
  # F2 on the card: every binary of the block at the real shapes against qwen4exp_ref.h (no checkpoint);
  # --bench-attn (evidence: attn_v2 at 24 / 2 against the sparse kernel) and --ple-rate opt-in.
  add_executable(qwen4exp_kernels_test kernels/qwen4exp_kernels_test.cc)
  target_include_directories(qwen4exp_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_kernels_test PRIVATE b70_l0 b70_qwen4exp_loader)
  b70_target_kernel_dir(qwen4exp_kernels_test)
  get_property(_moe_ks GLOBAL PROPERTY B70_Q4_MOE_KS_KERNELS)   # --bench-moe's K splits
  if(_moe_ks)
    add_dependencies(qwen4exp_kernels_test ${_moe_ks})
  endif()
  add_dependencies(qwen4exp_kernels_test kernel_q4_moe_M1_E512_T10_D2560_I640_SH4_X3 kernel_q4_rot_x_D2560
                   kernel_q4_rot_h_M1_I640)
  if(B70_TP AND B70_MTP AND "q4m" IN_LIST B70_Q4_SHAPES)   # the W8A16 forms (int8_tests, --shapes q4m)
    add_dependencies(qwen4exp_kernels_test kernel_q4_moe_M1_E256_T8_D2048_I512_SHB_X8 kernel_gemv_M1_K2048_N6144_S1_L4
                     kernel_gemv_M4_K2048_N6144_S1_L4)
  endif()
  add_dependencies(qwen4exp_kernels_test ${B70_Q4EXP_DECODE_KERNELS} kernel_q4_hc_up_mix_M1_I_Q8_B
    kernel_q4_hc_down_i8_M1_N336_KS32 kernel_q4_ple_gather_M4_BF16 kernel_q4_ple_gather_M4_BF16_ST kernel_attn_v2_M1_T${ATTN_V2_TGT}_Q24KV2
    kernel_q4_moe_M1_E512_T10_D2560_I640_SHB kernel_q4_hc_combine_norm_M1_S1   # the MTP head's bf16 shared expert, S 1
    kernel_q4_hc_up_mix_M2048_I_D512_R4C64_Q8 kernel_q4_hc_slab_i8_N336    # prefill forms (test 8)
    kernel_q4_qsa_M1_T512_W1024 kernel_q4_qsa_M2048_T512_W256_PF)   # test 9, --bench-qsa-i4: the bf16 reference forms
  foreach(MM 1 2 3 4)   # --bench-hc8: lead 4's pair (the down _A, the up-mix _A; _R<M>C16 at M >= 2)
    # the bf16 mixer form no list binds: test 8's and the bench's comparison for the int8 one, test 7 / 8 (e)'s twins
    add_dependencies(qwen4exp_kernels_test kernel_q4_hc_up_mix_M${MM}_I_B kernel_q4_hc_up_mix_M${MM}_B
      kernel_gemv_bf16_M${MM}_K10240_N336_C16_S16 kernel_gemv_bf16_M${MM}_K10240_N320_C16_S16)
    if(MM GREATER 1)
      add_dependencies(qwen4exp_kernels_test kernel_q4_hc_up_mix_M${MM}_I_R${MM}C16_Q8_B_A)
    else()
      add_dependencies(qwen4exp_kernels_test kernel_q4_hc_up_mix_M1_I_Q8_B_A)
    endif()
    add_dependencies(qwen4exp_kernels_test kernel_q4_hc_down_i8_M${MM}_N336_KS32_A)
  endforeach()
  add_dependencies(qwen4exp_kernels_test kernel_q4_pf_moe_E512_T10_D2560_I640_L256)
  foreach(_w 2048 4096 8192 16384)
    add_dependencies(qwen4exp_kernels_test kernel_q4_hc_combine_norm_M${_w}_Y kernel_q4_hc_combine_norm_M${_w}_Y_MOE)
  endforeach()
  add_test(NAME qwen4exp_kernels_test COMMAND qwen4exp_kernels_test)
  set_tests_properties(qwen4exp_kernels_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # each shape set's family kernels (--shapes <set>): its binaries and the bf16 comparison forms (the up-mix over bf16
  # tiles; q4d's indexer's)
  foreach(_s IN LISTS B70_Q4_SHAPES)
    get_property(_n GLOBAL PROPERTY B70_Q4_SET_${_s})
    list(REMOVE_DUPLICATES _n)
    foreach(_k IN LISTS _n)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_kernels_test kernel_${_k})
      endif()
    endforeach()
    add_test(NAME qwen4exp_kernels_${_s}_test COMMAND qwen4exp_kernels_test --shapes ${_s})
    set_tests_properties(qwen4exp_kernels_${_s}_test PROPERTIES LABELS "qwen4exp;shapes" SKIP_RETURN_CODE 77 TIMEOUT 900)
  endforeach()
  if("q4d" IN_LIST B70_Q4_SHAPES)
    add_dependencies(qwen4exp_kernels_test kernel_q4_qsa_M1_T512_W1024_H16D256 kernel_q4_qsa_M2048_T512_W256_H16D256_PF
      kernel_q4_hc_up_mix_M1_I_B_D5120L640 kernel_q4_hc_up_mix_M1_B_D5120L640)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_dependencies(qwen4exp_kernels_test kernel_q4_hc_up_mix_M1_I_B_D2048L256 kernel_q4_hc_up_mix_M1_B_D2048L256)
    # q4m's indexer scores and selection past 64k positions (--long-pos): the one-row step, the 4-, 8- and 16-row
    # verify lists and the prompt pass's 2048- and 4096-row builds (one the build leaves out is reported missing)
    foreach(_k q4_qsa_M1_T512_W1024_I4H q4_qsa_M4_T512_W1024_I4H q4_qsa_M8_T512_W1024_PF_I4H_LD640
               q4_qsa_M16_T512_W1024_PF_I4H_LD640 q4_qsa_M2048_T512_W256_PF_I4H q4_qsa_M4096_T512_W256_PF_I4H)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_kernels_test kernel_${_k})
      endif()
    endforeach()
    add_test(NAME qwen4exp_qsa_long_pos_test COMMAND qwen4exp_kernels_test --long-pos)
    set_tests_properties(qwen4exp_qsa_long_pos_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
  get_property(_qsa_dp GLOBAL PROPERTY B70_QSA_DP_KERNELS)   # --bench-qsa-dpas's arms
  if(_qsa_dp)
    add_dependencies(qwen4exp_kernels_test ${_qsa_dp})
  endif()
  get_property(_row1_t0 GLOBAL PROPERTY B70_GDN_ROW1_T0_KERNELS)   # --bench-gdn-row1's arms
  if(_row1_t0)
    add_dependencies(qwen4exp_kernels_test ${_row1_t0})
  endif()
  get_property(_hc_t0 GLOBAL PROPERTY B70_Q4_HC_T0_KERNELS)   # --bench-hc-norm-tree's arms
  if(_hc_t0)
    add_dependencies(qwen4exp_kernels_test ${_hc_t0})
  endif()
  # the runtime on the card - decode (plan == allocation, two runs bitwise, the injected capture fed
  # the free run's lists = the free run) on the synthetic checkpoint past the selection's first cut (2200 ids of
  # q4exp_4k); the golden comparison (tokens tie-aware, routing, gate S, PLE ids; free, int8 head, eager, injected) on
  # the synthetic
  # golden set (qwen4exp_oracle.sh synth); the development mode on our export at --layers 18 against its full and
  # truncated golden sets (qwen4exp_oracle.sh ours / layers 18). SKIP 77 without the data.
  set(B70_Q4EXP_ORACLE_DIR "${B70_ORACLE}/flash-next/golden-ours"
    CACHE PATH "The golden sets on our export (qwen4exp_oracle.sh ours): <prompt>.ids + .golden.safetensors")
  foreach(t qwen4exp_decode_test qwen4exp_decode_ref_probe qwen4exp_golden_test qwen4exp_partial_test)
    if(t STREQUAL "qwen4exp_decode_ref_probe")
      add_executable(${t} ${CMAKE_SOURCE_DIR}/tools/probe/qwen4exp_decode_ref.cc)
    elseif(t STREQUAL "qwen4exp_decode_test")
      add_executable(${t} runtime/${t}.cc)
    else()
      add_executable(${t} golden/${t}.cc)
    endif()
    target_include_directories(${t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(${t} PRIVATE b70_qwen4exp_runtime b70_l0)
    b70_target_kernel_dir(${t})
    add_dependencies(${t} ${B70_Q4EXP_DECODE_KERNELS})
  endforeach()
  set(_q4s ${B70_Q4EXP_SYNTH_DIR})
  set(_q4tests "")
  foreach(f ours)
    add_test(NAME qwen4exp_decode_synth_${f}_test COMMAND qwen4exp_decode_test ${_q4s}/${f}/ckpt
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids 2200)
    add_test(NAME qwen4exp_golden_synth_${f}_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f})
    add_test(NAME qwen4exp_golden_synth_${f}_i8head_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f} int8)
    add_test(NAME qwen4exp_golden_synth_${f}_inject_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f} inject)
    list(APPEND _q4tests qwen4exp_decode_synth_${f}_test qwen4exp_golden_synth_${f}_test qwen4exp_golden_synth_${f}_i8head_test
      qwen4exp_golden_synth_${f}_inject_test)
  endforeach()
  set_tests_properties(${_q4tests}
    PROPERTIES LABELS "checkpoint;golden;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # tp against the engine's two-device layer split (the reference rows) at --layers 18 on our export, every expert
  # resident.
  if(B70_TP)
    add_executable(qwen4exp_tp_test runtime/qwen4exp_tp_test.cc)
    target_include_directories(qwen4exp_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(qwen4exp_tp_test PRIVATE b70_qwen4exp_prefill b70_l0)   # forcepf: prefills
    add_dependencies(qwen4exp_tp_test ${B70_Q4EXP_DECODE_KERNELS} kernel_gemm_sm_M1_K2560_N8192_S1_L0_ko_mg_b2d
      kernel_gemm_sm_M1_K2560_N6656_S2_L0_mg_g256 kernel_gemm_sm_M1_K3072_N2560_S1_L0_wg_mg_tp
      kernel_gemm_sm_i8w_M1_K2560_N124160_wg kernel_gemv_i8w_M1_K2560_N124160
      kernel_prep_gated_head_M1_GK8V24_SIG kernel_gdn_step_M1_GK8V24 kernel_attn_prep_M1_Q12KV1
      kernel_q4_qsa_attn_M1_T32_Q12KV1 kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TP_L
      kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L
      kernel_tp_cross_M1_K2560_G20_S1_X_R0_sum_W32 kernel_tp_cross_M1_K2560_G20_S1_X_R1_sum_W32
      kernel_tp_argmax_M1_N124160_U124160_B0 kernel_tp_argmax_M1_N124160_U123917_B124160)
    add_executable(qwen4exp_shared_host_test runtime/qwen4exp_shared_host_test.cc)
    target_include_directories(qwen4exp_shared_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(qwen4exp_shared_host_test PRIVATE b70_qwen4exp_prefill b70_l0)
    add_dependencies(qwen4exp_shared_host_test qwen4exp_tp_test)
    # (no test on Flash-Next: its int3 experts have no CPU route, and the host share is the CPU experts' pool)
  endif()
endif()
# b70-decode's model_type dispatch and this family's refusals, before the device: tests/model/qwen4exp/ holds only a
# model_type stub config.json (the checkpoint's own config is not vendored), which is all the
# dispatch and the refusals read.
set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
b70_cli_reject(cli_reject_qwen4exp_mtp ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --spec mtp EXPECT "its MTP head is served by b70-serve")
# Qwen3.8-Flash-Next runs on two cards only: one card, and the flags that run only there, refused before any device
b70_cli_reject(cli_reject_flash_next_one ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --parallel 1
  EXPECT "--parallel 1 puts the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
b70_cli_reject(cli_reject_flash_next_dump_taps ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --dump-taps out.taps.safetensors
  EXPECT "--dump-taps needs a model on one card - Qwen3.8-Flash-Next runs on two cards")
b70_cli_reject(cli_reject_flash_next_layers_auto ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --layers auto
  EXPECT "--layers auto plans one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp --layers N")
# ==== Qwen3.8-Flash-Next decode ==== (end) ====
