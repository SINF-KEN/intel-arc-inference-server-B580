# ==== Qwen3.8-Flash-Next served (label qwen4exp) ==== (begin) ====
# host: the tokens and the template. The original's tokenizer.json is NOT Qwen3.8's (the split regex
# adds \p{M}), so qwen4exp_tokenizer_test holds the engine's tokenizer to
# tools/tokenizer/dump_qwen4exp.py's fixture (tests/tokenizer/qwen4exp_tokenizer.json: 24 texts, the added tokens
# both ways, corpus.txt's digests, three renders' ids) and the template to its hash (c3cf9e34... = Qwen3.8's)
# and the agnes_template_* renders (Qwen3.8's template). Nothing of the release is vendored: the original's small
# files are the synthetic checkpoint's (make_synth.py copies them), or
# -DB70_Q4EXP_TOKENIZER_JSON / the environment variable of the same name (a directory holding the original's
# tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json). Absent: disabled in a
# host-only build, SKIP (77) elsewhere.
if(B70_TOKENIZER_ENABLED)
  set(B70_Q4EXP_TOKENIZER_JSON "${B70_Q4EXP_SYNTH_DIR}/ours/ckpt/tokenizer.json"
    CACHE FILEPATH "Qwen3.8-Flash-Next's (the original's) tokenizer.json for qwen4exp_tokenizer_test, its small files beside it")
  get_filename_component(_q4_tok_dir "${B70_Q4EXP_TOKENIZER_JSON}" DIRECTORY)
  add_executable(qwen4exp_tokenizer_test tokenizer/qwen4exp_tokenizer_test.cc)
  target_include_directories(qwen4exp_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME qwen4exp_tokenizer_test COMMAND qwen4exp_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${B70_Q4EXP_TOKENIZER_JSON})
  # ... and the server over that template (mock engine and tokenizer, cli::qwen4exp::chat_options - b70-serve's
  # dispatch's options): ChatFormat Qwen, the prompt = transformers' render, two parallel Qwen XML calls back as
  # OpenAI tool calls (buffered and streamed), reasoning on / off, both EOS ids stop, generation_config.json's
  # sampling without sampling fields and greedy at temperature 0.
  add_executable(qwen4exp_server_test server/qwen4exp_server_test.cc)
  target_include_directories(qwen4exp_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_server_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME qwen4exp_server_test COMMAND qwen4exp_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer ${_q4_tok_dir})
  set_tests_properties(qwen4exp_tokenizer_test qwen4exp_server_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77
    TIMEOUT 300)
endif()
# host: the Qwen4 chat format (server/chat_qwen4.h: the release's encoder, encoding_qwen4.py, in C++) - every case of
# tests/tokenizer/qwen4_chat_cases.json (tools/tokenizer/dump_qwen4.py: each reasoning effort with and without tools,
# the conflicts refused, protocol tokens inside content as plain text, preserve_thinking, the golden and tool-call sets)
# through POST /tokenize equal to the encoder's ids, and the output parser after "<think>" / "<think></think>".
# tokenizer.json is not vendored: the release's tokenizer-compat/ copy in the HF cache (an export carries the same
# file at its top level), or -DB70_QWEN4_TOKENIZER_JSON. Absent: disabled on a host-only build, SKIP (77) elsewhere.
if(B70_TOKENIZER_ENABLED)
  b70_hf_snapshot(B70_QWEN4_TOKENIZER_JSON models--Qwen--Qwen4-35B-A3B c06f0c19d9411aba77f8d5948f69ae825c7161cb
    /tokenizer-compat/tokenizer.json FILEPATH "Qwen4's tokenizer.json for qwen4_chat_test (-D or the HF cache)")
  add_executable(qwen4_chat_test server/qwen4_chat_test.cc)
  target_include_directories(qwen4_chat_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4_chat_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME qwen4_chat_test COMMAND qwen4_chat_test ${CMAKE_SOURCE_DIR} ${B70_QWEN4_TOKENIZER_JSON})
  set_tests_properties(qwen4_chat_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77)
endif()
# the prefix cache's snapshots. Host: the layouts (state_runs / kv_runs) over simulated devices - the bytes,
# one host layout whatever the placement (every split of --layers 4 and 8), round trips across placements, the
# history before position 0 (EOS ids, zero conv rows), the open block's raw keys at 2049..2052 and the head's.
b70_unit_test(qwen4exp_snapshot_test runtime/qwen4exp_snapshot_test.cc b70_qwen4exp_plan)
set_tests_properties(qwen4exp_snapshot_test PROPERTIES LABELS qwen4exp TIMEOUT 300)
# runtime/gpu_state.h - the rules and walks on a fixture, Flash-Next's reflected sums against the
# hand-written ones. Host only. Then the two builds that must fail (excluded from all; each test builds its target and
# passes on the refusal's text): a sizes member without an annotation, a buffer without a sizes member.
b70_unit_test(gpu_state_test runtime/gpu_state_test.cc b70_qwen4exp_plan b70_muse_model)
set_tests_properties(gpu_state_test PROPERTIES LABELS qwen4exp)
foreach(_case unannotated unplanned)
  string(TOUPPER ${_case} _CASE)
  add_library(gpu_state_fail_${_case} OBJECT EXCLUDE_FROM_ALL runtime/gpu_state_fail.cc)
  target_include_directories(gpu_state_fail_${_case} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(gpu_state_fail_${_case} PRIVATE GPU_STATE_FAIL_${_CASE})
  add_test(NAME gpu_state_${_case}_test
           COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target gpu_state_fail_${_case})
endforeach()
set_tests_properties(gpu_state_unannotated_test PROPERTIES LABELS qwen4exp
                     PASS_REGULAR_EXPRESSION "Sizes::idx_q4 has no GPU state annotation")
set_tests_properties(gpu_state_unplanned_test PROPERTIES LABELS qwen4exp
                     PASS_REGULAR_EXPRESSION "Bufs::idx_q4 is a buffer without exactly one sizes member")
# On the card (GPU only; SKIP 77 without the synthetic checkpoint / our export): qwen4exp_snapshot_gpu_test - restores at
# the block ends 2048 / 4096 bitwise the cold run, at the request ends 2049..2052 (the QSA cut), 5000 and 1 bitwise the
# session that never left; one card; our export at --layers 18 when present.
if(B70_Q4EXP)
  add_executable(qwen4exp_snapshot_gpu_test runtime/qwen4exp_snapshot_gpu_test.cc)
  target_include_directories(qwen4exp_snapshot_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(qwen4exp_snapshot_gpu_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_snapshot_gpu_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS})
  set(_q4snap_ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
  add_test(NAME qwen4exp_snapshot_gpu_synth_test COMMAND qwen4exp_snapshot_gpu_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
    ${_q4snap_ids})
  # the same with the MTP head (its tail, R, K / V and keys ride the snapshots; continuations at K = 2)
  add_test(NAME qwen4exp_snapshot_gpu_synth_mtp_test COMMAND qwen4exp_snapshot_gpu_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
    ${_q4snap_ids} mtp)
  # the int8 KV cache - a prefix cache hit bitwise cold, one card with the head
  add_test(NAME qwen4exp_snapshot_gpu_synth_kv8_test COMMAND qwen4exp_snapshot_gpu_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
    ${_q4snap_ids} mtp kv8)
  # the PLE table on the drive, and a launch the driver refuses while the card's list waits for its rows
  add_test(NAME qwen4exp_snapshot_gpu_synth_ssd_test COMMAND qwen4exp_snapshot_gpu_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
    ${_q4snap_ids} ssd)
  # after a refused launch, a list whose work never ends: the process ends by itself, with an error's exit code
  add_test(NAME qwen4exp_snapshot_gpu_synth_stuck_test COMMAND qwen4exp_snapshot_gpu_test
    ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4snap_ids} ssd stuck)
  set_tests_properties(qwen4exp_snapshot_gpu_synth_test qwen4exp_snapshot_gpu_synth_ssd_test
    qwen4exp_snapshot_gpu_synth_stuck_test
    qwen4exp_snapshot_gpu_synth_mtp_test qwen4exp_snapshot_gpu_synth_kv8_test
    PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# the MTP head and lists. B70_Q4EXP_MTP_KERNELS is src/kernels/CMakeLists.txt's block (the
# verify lists' M = 2..4 binaries, gdn_step_defer_M<1..4>_G1, q4_pf_ple_C4, q4_mtp at M = 1..4 and _PF, the fc's);
# the lists also bind decode binaries, prefill binaries and Qwen3.8's argmax_stage1_M<2..4> by name,
# and the draft steps Qwen3.8's draft_prob over the whole row.
if(B70_Q4EXP AND B70_MTP)
  set(_q4moe_per_row "")
  set(B70_Q4EXP_MTP_KERNELS kernel_q4_pf_ple_C4 kernel_q4_mtp_M2048_SINGLE_PF
    kernel_q4_mtp_M4096_SINGLE_PF kernel_q4_pf_bf16_slab_K2560_N2560
    kernel_pf_attn_prep_q16_Q24KV2_KVO
    # the head's bf16 layer: its q||gate||k||v slab (the prefill pass); the draft step's M = 1 binaries
    kernel_q4_pf_bf16_slab_K2560_N13312 kernel_q4_hc_combine_norm_M1_S1 kernel_gemv_bf16_M1_K6144_N2560
    kernel_gemv_bf16_M1_K2560_N13312 kernel_attn_prep_M1_Q24KV2_S1 kernel_q4_moe_M1_E512_T10_D2560_I640_SHB)
  foreach(MM 1 2 3 4)
    list(APPEND B70_Q4EXP_MTP_KERNELS kernel_gdn_step_defer_M${MM}_G1 kernel_gemv_bf16_M${MM}_K2560_N2560
      kernel_q4_mtp_M${MM}_SINGLE)
    # the down GEMVs' rows split (kernels::qwen4exp::hc_down_i8_mr); a||b as row groups of two (ab_m_variant: the
    # 4-row build is only qwen4exp_kernels_test's reference)
    if(MM EQUAL 4)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_q4_hc_down_i8_M4_N336_KS32_R2 kernel_q4_hc_down_i8_M4_N320_KS32_R2
        kernel_gdn_step_defer_M4_G1_RUNS4 kernel_gemv_bf16_M2_K2560_N128_C16_S16_RGS)
    elseif(NOT MM EQUAL 1)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_q4_hc_down_i8_M${MM}_N336_KS32 kernel_q4_hc_down_i8_M${MM}_N320_KS32
        kernel_gemv_bf16_M${MM}_K2560_N128_C16_S16)
    endif()
    if(NOT MM EQUAL 1)   # one draft step over several requests: the head's MoE at a row each
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_q4_moe_M${MM}_E512_T10_D2560_I640_SHB)
    endif()
    if(NOT MM EQUAL 1)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_gemv_M${MM}_K2560_N16384_S1_L0 kernel_gemv_M${MM}_K2560_N13312_S2_L0
        kernel_gemv_M${MM}_K6144_N2560_S8_L0 kernel_gemv_bf16_M${MM}_K6144_N2560 kernel_gemv_bf16_M${MM}_K2560_N13312
        kernel_gemv_bf16_M${MM}_K2560_N640_C16_S16 kernel_gemv_bf16_M${MM}_K2560_N528_C16_S16
        kernel_gemv_bf16_M${MM}_K2560_N12800 kernel_gemv_bf16_M${MM}_K2560_N248320 kernel_gemv_i8w_M${MM}_K2560_N248320
        kernel_embed_gather_M${MM}_D2560 kernel_prep_gated_head_M${MM}_SIG kernel_attn_prep_M${MM}_Q24KV2
        kernel_attn_prep_M${MM}_Q24KV2_S1 kernel_q4_hc_combine_norm_M${MM}_E
        kernel_q4_hc_combine_norm_M${MM}_S8 kernel_q4_hc_combine_norm_M${MM}_Y kernel_q4_hc_combine_norm_M${MM}_Y_NN
        kernel_q4_hc_combine_norm_M${MM}_X kernel_q4_hc_up_mix_M${MM}_I_Q8_B kernel_q4_hc_up_mix_M${MM}_Q8_B
        kernel_q4_ple_gather_M${MM}_BF16 kernel_q4_ple_gather_M${MM}_BF16_ST kernel_q4_ple_gather_M${MM}_F32
        kernel_q4_qsa_M${MM}_T512_W1024_I4H
        kernel_q4_qsa_attn_M${MM}_T32 kernel_q4_route_M${MM}_E512_T10_N528_L256
        kernel_q4_moe_M${MM}_E512_T10_D2560_I640_SH4_U kernel_q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL_U)
      # the per-row MoE at M rows: the union's reference (qwen4exp_moe_union_test), no list binds it; the combine's S 1
      # at M rows: tp's verify fold (its own lists)
      list(APPEND _q4moe_per_row kernel_q4_moe_M${MM}_E512_T10_D2560_I640_SH4
        kernel_q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL kernel_q4_hc_combine_norm_M${MM}_S1)
    endif()
  endforeach()
  # the verify lists' dense int4 projections and int8 head at M 2..4 on gemm_sm (block builds
  # them, kSmallMTuning's Flash-Next rows) - in this list so every MTP test depends on them; the gemv / gemv_i8w ones
  # above stay bound under the tests' override (CaptureOptions::force_linear).
  foreach(MM 2 3 4)
    list(APPEND B70_Q4EXP_MTP_KERNELS kernel_gemm_sm_M${MM}_K2560_N16384_S1_L0_mg_g256 kernel_gemm_sm_M${MM}_K2560_N13312_S2_L0_mg
      kernel_gemm_sm_M${MM}_K6144_N2560_S8_L0_mg kernel_gemm_sm_i8w_M${MM}_K2560_N248320_wg)
  endforeach()
  set(_q4mtp_reused ${B70_Q4EXP_DECODE_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS} kernel_argmax_stage1_M2
    kernel_argmax_stage1_M3 kernel_argmax_stage1_M4 kernel_draft_prob_N248320_U248077 ${_q4moe_per_row}
    kernel_q4_hc_up_mix_M2048_I_D512_R4C64_Q8 kernel_q4_hc_up_mix_M4096_I_D512_R4C64_Q8)   # the head's pass up-mix
  if(TARGET qwen4exp_snapshot_gpu_test)   # its `mtp` mode binds the head's lists
    add_dependencies(qwen4exp_snapshot_gpu_test ${B70_Q4EXP_MTP_KERNELS})
  endif()
  # Host: the names the lists bind (kernels::qwen4exp verify / draft / mtp_prefill_variants) are built, the block's
  # binaries are all bound; the launch counts of every list (runtime::qwen4exp's).
  add_executable(qwen4exp_mtp_names_test kernels/qwen4exp_mtp_names_test.cc)
  target_include_directories(qwen4exp_mtp_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_mtp_names_test PRIVATE b70_qwen4exp_plan)
  b70_target_kernel_dir(qwen4exp_mtp_names_test)
  add_test(NAME qwen4exp_mtp_names_test COMMAND qwen4exp_mtp_names_test ${B70_Q4EXP_MTP_KERNELS} --reused ${_q4mtp_reused})
  set_tests_properties(qwen4exp_mtp_names_test PROPERTIES LABELS qwen4exp)
  # the head's attn_prep over the kv heads only, every K / V word against the full grid of the same source at
  # 24 / 2 (the executable is the MTP block's above when that builds it - Qwen3.8's and q4m's heads)
  if(NOT TARGET pf_attn_prep_kvo_test)
    add_executable(pf_attn_prep_kvo_test prefill/pf_attn_prep_kvo_test.cc)
    target_include_directories(pf_attn_prep_kvo_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                               ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/prefill)
    target_link_libraries(pf_attn_prep_kvo_test PRIVATE b70_l0)
    b70_target_kernel_dir(pf_attn_prep_kvo_test)
  endif()
  add_dependencies(pf_attn_prep_kvo_test kernel_pf_attn_prep_q16_Q24KV2 kernel_pf_attn_prep_q16_Q24KV2_KVO)
  add_test(NAME pf_attn_prep_kvo_fn_test COMMAND pf_attn_prep_kvo_test 24 2)
  set_tests_properties(pf_attn_prep_kvo_fn_test PROPERTIES LABELS "qwen4exp;prefill;mtp")
  # On the card (GPU only; SKIP 77 without the synthetic checkpoint): qwen4exp_mtp_test - M1 the head
  # against port on tools/oracle/qwen4exp_mtp_fixture.py's data (both norm forms; SKIPs without the fixture),
  # M2 verify rows bitwise the plain steps, M3 greedy lossless at K = 1..3 (and the head off), the verify's cost and
  # per-layer expert union; one card, on the synthetic checkpoint.
  add_executable(qwen4exp_mtp_test runtime/qwen4exp_mtp_test.cc)
  b70_target_kernel_dir(qwen4exp_mtp_test)
  target_include_directories(qwen4exp_mtp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(qwen4exp_mtp_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_mtp_test ${B70_Q4EXP_MTP_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS})
  foreach(_s IN LISTS B70_Q4_SHAPES)   # the shape sets' verify gemv forms (its gemv arm)
    get_property(_n GLOBAL PROPERTY B70_Q4_SET_GEMV_${_s})
    foreach(_k IN LISTS _n)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_mtp_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  if(B70_VERIFY_M8)   # the 16-row verify list (src/kernels/CMakeLists.txt's 16-row block, kernels::qwen4exp::wide_variants)
    set(B70_Q4EXP_WIDE_KERNELS kernel_embed_gather_M16_D2560 kernel_gdn_step_defer_M16_G1 kernel_prep_gated_head_M16_SIG
      kernel_attn_prep_M16_Q24KV2 kernel_attn_prep_M16_Q24KV2_S1 kernel_q4_qsa_M16_T512_W1024_PF_I4H_LD640
      kernel_q4_qsa_attn_M16_T32 kernel_q4_route_M16_E512_T10_N528_L256 kernel_q4_moe_M16_E512_T10_D2560_I640_SH4_U_PL
      kernel_q4_moe_M16_E512_T10_D2560_I640_SH4_TBL_U_PL kernel_q4_moe_M16_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU
      kernel_q4_moe_M16_E512_T10_D2560_I640_SH4_U_PLR kernel_q4_moe_M16_E512_T10_D2560_I640_SH4_TBL_U_PLR
      kernel_q4_ple_gather_M16_BF16_PF kernel_q4_ple_gather_M16_F32_PF
      kernel_q4_pf_ple_C16 kernel_q4_mtp_M16_SINGLE kernel_q4_hc_combine_norm_M16_E kernel_q4_hc_combine_norm_M16_S8
      kernel_q4_hc_combine_norm_M16_S1 kernel_q4_hc_combine_norm_M16_Y kernel_q4_hc_combine_norm_M16_Y_NN
      kernel_q4_hc_combine_norm_M16_X kernel_q4_hc_up_mix_M16_I_Q8_B kernel_q4_hc_up_mix_M16_Q8_B
      kernel_q4_hc_down_i8_M16_N336_KS32_R2 kernel_q4_hc_down_i8_M16_N320_KS32_R2 kernel_gemv_bf16_M16_K2560_N128_C16_S16
      kernel_gemv_bf16_M16_K2560_N640_C16_S16 kernel_gemv_bf16_M16_K2560_N528_C16_S16 kernel_gemv_bf16_M16_K2560_N12800
      kernel_gemv_bf16_M16_K2560_N2560 kernel_gemv_bf16_M16_K2560_N13312 kernel_gemv_bf16_M16_K2560_N248320 kernel_argmax_stage1_M16 kernel_argmax_stage2_W16
      kernel_gemm_sm_M16_K2560_N16384_S1_L0_mg_g256 kernel_gemm_sm_M16_K2560_N13312_S2_L0_mg
      kernel_gemm_sm_M16_K6144_N2560_S8_L0_mg kernel_gemm_sm_i8w_M16_K2560_N248320_wg)
    if(B70_KV8)
      list(APPEND B70_Q4EXP_WIDE_KERNELS kernel_attn_prep_M16_Q24KV2_KV8 kernel_attn_prep_M16_Q24KV2_S1_KV8
        kernel_q4_qsa_attn_M16_T32_KV8)
    endif()
    add_dependencies(qwen4exp_mtp_test ${B70_Q4EXP_WIDE_KERNELS})
    get_property(_q4e GLOBAL PROPERTY B70_Q4EXP_EIGHT_KERNELS)   # the 8-row lists (src/kernels/CMakeLists.txt)
    if(_q4e)
      add_dependencies(qwen4exp_mtp_test ${_q4e})
    endif()
  endif()
  set(B70_Q4EXP_MTP_FIXTURE_DIR "${B70_ORACLE}/flash-next/mtp-fixture" CACHE PATH
    "tools/oracle/qwen4exp_mtp_fixture.py's M1 data: <dir>/<ours|ours-L18>/mtp_{single,per_stream}.safetensors (validation: r34.fixture)")
  set(_q4m ${B70_Q4EXP_MTP_FIXTURE_DIR})
  set(_q4m_ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
  add_test(NAME qwen4exp_mtp_synth_test COMMAND qwen4exp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m}/ours ${_q4m_ids})
  # two requests' state in one engine, each bitwise itself alone
  add_test(NAME qwen4exp_mtp_seqs_test COMMAND qwen4exp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m}/ours
    ${_q4m_ids} seqs)
  set_tests_properties(qwen4exp_mtp_synth_test qwen4exp_mtp_seqs_test
    PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # The Qwen4 shape sets' synthetics (tools/box_validate/qwen4exp_oracle.sh synth-shape <set> makes <dir>/<set>/ckpt (+
  # ckpt-ple-int8 on q4m), its golden sets and <dir>/<set>/mtp): decode, the prompt pass (one chunk and the 4k walk),
  # MTP (verify rows and the head's draft step), a prefix-cache hit bitwise a cold run, and on two cards tp against
  # one card and tp's verify lists. SKIP 77 without the data.
  set(B70_Q4EXP_SHAPES_DIR "${B70_ORACLE}/qwen4" CACHE PATH "the Qwen4 shape sets' synthetics: <dir>/<q4d|q4m>/...")
  foreach(set IN LISTS B70_Q4_SHAPES)
    set(_q4x ${B70_Q4EXP_SHAPES_DIR}/${set})
    add_test(NAME qwen4exp_golden_shape_${set}_test COMMAND qwen4exp_golden_test ${_q4x}/ckpt ${_q4x})
    add_test(NAME qwen4exp_golden_prefill_shape_${set}_test COMMAND qwen4exp_golden_test ${_q4x}/ckpt ${_q4x} prefill)
    add_test(NAME qwen4exp_mtp_shape_${set}_test COMMAND qwen4exp_mtp_test ${_q4x}/ckpt ${_q4x}/mtp ${_q4m_ids})
    add_test(NAME qwen4exp_snapshot_gpu_shape_${set}_test COMMAND qwen4exp_snapshot_gpu_test ${_q4x}/ckpt ${_q4m_ids} mtp)
    set_tests_properties(qwen4exp_golden_shape_${set}_test qwen4exp_golden_prefill_shape_${set}_test
      qwen4exp_mtp_shape_${set}_test qwen4exp_snapshot_gpu_shape_${set}_test
      PROPERTIES LABELS "checkpoint;golden;qwen4exp;shapes" SKIP_RETURN_CODE 77 TIMEOUT 3600)
    if(B70_TP)
      # a dense set (q4d): none - tp refuses it (qwen4exp_tp_mtp_shape_q4d_refused_test below), and the one-card run
      # only writes the rows tp reads
      set(_tp_modes one tp)
      if(set STREQUAL "q4d")
        set(_tp_modes)
      endif()
      foreach(mode ${_tp_modes})   # one card writes the rows tp reads: in this order
        add_test(NAME qwen4exp_tp_shape_${set}_${mode}_test COMMAND qwen4exp_tp_test ${_q4x}/ckpt
          ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_${set}_rows.f32 4)
        set_tests_properties(qwen4exp_tp_shape_${set}_${mode}_test
          PROPERTIES LABELS "checkpoint;qwen4exp;shapes;tp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endforeach()
      # the MTP head under tp: plain writes the ids mtp reads (in this order); wide the 16-row verify list (none at
      # q4m's widths: the engine leaves it off there, qwen4exp_tp_engine.cc). A dense set (q4d): tp refuses it at
      # the build (a dense card down is split-K 2 where the crossing folds 4) - the refusal is the check, through
      # cmake -E env so the abort that ends it does not fail the test
      set(_tpm_modes plain mtp wide)
      if(set STREQUAL "q4m")
        set(_tpm_modes plain mtp)
      elseif(set STREQUAL "q4d")
        set(_tpm_modes)
        add_test(NAME qwen4exp_tp_mtp_shape_q4d_refused_test COMMAND ${CMAKE_COMMAND} -E env
          $<TARGET_FILE:qwen4exp_tp_mtp_test> ${_q4x}/ckpt ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids plain
          ${CMAKE_BINARY_DIR}/qwen4exp_tp_mtp_q4d_ids.u32 0)
        set_tests_properties(qwen4exp_tp_mtp_shape_q4d_refused_test PROPERTIES
          PASS_REGULAR_EXPRESSION "tensor parallel runs a MoE int4 export" LABELS "checkpoint;qwen4exp;shapes;tp"
          SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endif()
      foreach(mode ${_tpm_modes})
        add_test(NAME qwen4exp_tp_mtp_shape_${set}_${mode}_test COMMAND qwen4exp_tp_mtp_test ${_q4x}/ckpt
          ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_mtp_${set}_ids.u32 0)
        set_tests_properties(qwen4exp_tp_mtp_shape_${set}_${mode}_test
          PROPERTIES LABELS "checkpoint;qwen4exp;shapes;tp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endforeach()
      if(_tpm_modes)
        set_tests_properties(qwen4exp_tp_mtp_shape_${set}_plain_test PROPERTIES FIXTURES_SETUP qwen4exp_tp_mtp_${set}_ids)
        set_tests_properties(qwen4exp_tp_mtp_shape_${set}_mtp_test PROPERTIES FIXTURES_REQUIRED
          qwen4exp_tp_mtp_${set}_ids)
      endif()
    endif()
  endforeach()
  # several requests on the KV page pool (the ours synthetic, the MTP head): a lone request bitwise the one-request
  # engine, the page tables the host pool's on every device after every call, 4 requests interleaved each bitwise
  # alone, the pages given back, a snapshot moved between requests, memory_use the plan - one card, bf16 and
  # int8 KV (tp's arms in the tp block below)
  get_property(_q4pool GLOBAL PROPERTY B70_Q4EXP_POOL_KERNELS)
  add_executable(qwen4exp_pool_test runtime/qwen4exp_pool_test.cc)
  b70_target_kernel_dir(qwen4exp_pool_test)
  target_include_directories(qwen4exp_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(qwen4exp_pool_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_pool_test ${_q4pool} ${B70_Q4EXP_MTP_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS}
    ${B70_Q4EXP_DECODE_KERNELS})
  if(DEFINED B70_Q4EXP_WIDE_KERNELS)
    add_dependencies(qwen4exp_pool_test ${B70_Q4EXP_WIDE_KERNELS})
  endif()
  foreach(kv bf16 kv8)
    set(_kv_arg "")
    if(kv STREQUAL "kv8")
      set(_kv_arg kv8)
    endif()
    add_test(NAME qwen4exp_pool_one_${kv}_test COMMAND qwen4exp_pool_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
      ${_q4m_ids} one ${_kv_arg})
    set_tests_properties(qwen4exp_pool_one_${kv}_test PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endforeach()
  # several requests' prompt pieces in one pass (Qwen4ExpEngine::prefill_runs) and their verifies in one list
  # (Qwen4ExpEngine::verify_rows), one card
  foreach(kv bf16 kv8)
    set(_kv_arg "")
    if(kv STREQUAL "kv8")
      set(_kv_arg kv8)
    endif()
    foreach(form pass rows)
      add_test(NAME qwen4exp_pool_one_${kv}_${form}_test COMMAND qwen4exp_pool_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
        ${_q4m_ids} one ${_kv_arg} ${form})
      set_tests_properties(qwen4exp_pool_one_${kv}_${form}_test PROPERTIES LABELS "checkpoint;qwen4exp"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
  endforeach()
  # the same verifies on the q4m set's synthetic with its MTP head (the head's KV pass once over every request's rows):
  # each request bitwise itself alone
  if("q4m" IN_LIST B70_Q4_SHAPES)
    foreach(_p B70_Q4_SET_q4m B70_Q4EXP_POOL_KERNELS_q4m)
      get_property(_n GLOBAL PROPERTY ${_p})
      list(REMOVE_DUPLICATES _n)
      foreach(_k IN LISTS _n)
        string(REGEX REPLACE "^kernel_" "" _k ${_k})
        if(TARGET kernel_${_k})
          add_dependencies(qwen4exp_pool_test kernel_${_k})
        endif()
      endforeach()
    endforeach()
    foreach(kv bf16 kv8)
      set(_kv_arg "")
      if(kv STREQUAL "kv8")
        set(_kv_arg kv8)
      endif()
      add_test(NAME qwen4exp_pool_q4m_one_${kv}_rows_test COMMAND qwen4exp_pool_test ${B70_Q4EXP_SHAPES_DIR}/q4m/ckpt
        ${_q4m_ids} one ${_kv_arg} rows)
      set_tests_properties(qwen4exp_pool_q4m_one_${kv}_rows_test PROPERTIES LABELS "checkpoint;qwen4exp"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
  endif()
  # the expert tier on the ours synthetic (tests/runtime/qwen4exp_tier_test.cc): O0 / O1 - the
  # direct form against the table at all / none / random:0.5:7 / adversarial, prefill, decode and verify at M = 2..4,
  # one card (tp's arms in the tp block below); O3 - the load check refuses a corrupted mirror, arena or
  # table entry.
  add_executable(qwen4exp_tier_test runtime/qwen4exp_tier_test.cc)
  b70_target_kernel_dir(qwen4exp_tier_test)
  target_include_directories(qwen4exp_tier_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(qwen4exp_tier_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_tier_test ${B70_Q4EXP_MTP_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS})
  add_test(NAME qwen4exp_tier_synth_test COMMAND qwen4exp_tier_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m_ids} 1)
  add_test(NAME qwen4exp_tier_check_test COMMAND qwen4exp_tier_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m_ids} check)
  set_tests_properties(qwen4exp_tier_synth_test qwen4exp_tier_check_test
    PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # The union-read MoE (q4_moe_union.cl) bitwise the per-row q4_moe at M = 2..4, one card's I 640
  # (_SH4, direct / table with host-memory experts) and tp's I 320 halves; the counting builds (each chosen
  # expert read once a verify); --time opt-in. Needs a B70, no checkpoint.
  if(B70_TP)
    set(_q4u_kernels kernel_q4_moe_M4_E512_T10_D2560_I640_SH4_TBL_U_CNT kernel_q4_moe_M4_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CNT)
    foreach(MM 2 3 4)
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_q4_moe_M${MM}_E512_T10_D2560_I640_${F} kernel_q4_moe_M${MM}_E512_T10_D2560_I640_${F}_U)
      endforeach()
      foreach(F TP_L TBL_TP_L)
        list(APPEND _q4u_kernels kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F} kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F}_U
             kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F}_X3 kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F}_U_X3)
      endforeach()
    endforeach()
    # the int3 planned lists (_U_PL_X3) against the int4 ones, 16 and 8 rows (built with the 8-row lists)
    set(_q4u_pl "")
    if(B70_MTP AND B70_VERIFY_M8)
      set(_q4u_pl 8 16)
    endif()
    foreach(MM ${_q4u_pl})
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_q4_moe_M${MM}_E512_T10_D2560_I320_${F}_U_PL kernel_q4_moe_M${MM}_E512_T10_D2560_I320_${F}_U_PL_X3)
      endforeach()
    endforeach()
    if(B70_MTP AND B70_VERIFY_M8)   # the 32-row list's (two groups of requests) against the 16-row one's rows
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_q4_moe_M32_E512_T10_D2560_I320_${F}_U_PLR
                                 kernel_q4_moe_M32_E512_T10_D2560_I320_${F}_U_PLR_X3)
      endforeach()
    endif()
    add_executable(qwen4exp_moe_union_test kernels/qwen4exp_moe_union_test.cc)
    target_include_directories(qwen4exp_moe_union_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_moe_union_test PRIVATE b70_l0 b70_qwen4exp_loader)
    b70_target_kernel_dir(qwen4exp_moe_union_test)
    add_dependencies(qwen4exp_moe_union_test ${_q4u_kernels})
    add_test(NAME qwen4exp_moe_union_test COMMAND qwen4exp_moe_union_test)
    set_tests_properties(qwen4exp_moe_union_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endif()
  # The union MoE with its schedule (the 8- and 16-row lists' _U_PL, one card and a tp card, the several-request
  # list's _PLR): the 5..8-row lists' rows bitwise the 16-row list's; --ref <kernel dir> [--time] against another
  # build's binaries. Flash-Next's and, where built, q4m's. Needs a B70, no checkpoint.
  if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
    add_executable(qwen4exp_moe_plan_test kernels/qwen4exp_moe_plan_test.cc)
    target_include_directories(qwen4exp_moe_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_moe_plan_test PRIVATE b70_l0 b70_cpu)
    b70_target_kernel_dir(qwen4exp_moe_plan_test)
    foreach(_set flash-next q4m)
      if(_set STREQUAL "flash-next")
        set(_w E512_T10_D2560)
        set(_i 640)
        set(_ti 320)
        set(_m1u "")
      elseif("q4m" IN_LIST B70_Q4_SHAPES)
        set(_w E256_T8_D2048)
        set(_i 512)
        set(_ti 256)
        set(_m1u "_U")
      else()
        continue()
      endif()
      add_dependencies(qwen4exp_moe_plan_test
                       kernel_q4_moe_M1_${_w}_I${_i}_SH4_TBL${_m1u}
                       kernel_q4_moe_M1_${_w}_I${_i}_SH4_TBL${_m1u}_CPU)
      foreach(MM 2 3 4)
        add_dependencies(qwen4exp_moe_plan_test
                         kernel_q4_moe_M${MM}_${_w}_I${_i}_SH4_TBL_U
                         kernel_q4_moe_M${MM}_${_w}_I${_i}_SH4_TBL_U_CPU)
      endforeach()
      foreach(MM 5 6 7 8 16)
        foreach(F "" _TBL)
          add_dependencies(qwen4exp_moe_plan_test kernel_q4_moe_M${MM}_${_w}_I${_i}_SH4${F}_U_PL
                           kernel_q4_moe_M${MM}_${_w}_I${_ti}_SH4${F}_U_PL)
        endforeach()
        if(_set STREQUAL "flash-next")   # --ref's CPU-route plans
          add_dependencies(qwen4exp_moe_plan_test kernel_q4_moe_M${MM}_${_w}_I${_i}_SH4_TBL_U_PL_CPU
                           kernel_q4_moe_M${MM}_${_w}_I${_ti}_SH4_TBL_U_PL_CPU)
        endif()
      endforeach()
      add_dependencies(qwen4exp_moe_plan_test kernel_q4_moe_M16_${_w}_I${_i}_SH4_U_PLR
                       kernel_q4_moe_M16_${_w}_I${_i}_SH4_TBL_U_PLR)
      if(_set STREQUAL "q4m")   # the tp card's 32-row list
        add_dependencies(qwen4exp_moe_plan_test kernel_q4_moe_M32_${_w}_I${_ti}_SH4_U_PLR
                         kernel_q4_moe_M32_${_w}_I${_ti}_SH4_TBL_U_PLR kernel_q4_moe_M16_${_w}_I${_ti}_SH4_TBL_U_PLR)
      endif()
      add_test(NAME qwen4exp_moe_plan_${_set}_test COMMAND qwen4exp_moe_plan_test --set ${_set})
      set_tests_properties(qwen4exp_moe_plan_${_set}_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
  endif()
  # the MTP head under --parallel tp (GPU only; our export, 18 layers): the plain run's
  # greedy ids, then the head's plain steps, loop at K 1..3 and a restored snapshot against them.
  if(B70_TP AND TARGET qwen4exp_tp_prefill_test)
    set(B70_Q4EXP_TP_MTP_KERNELS kernel_draft_prob_N124160_U124160 kernel_draft_prob_N124160_U123917)
    foreach(MM 1 2 3 4)
      list(APPEND B70_Q4EXP_TP_MTP_KERNELS kernel_gdn_step_defer_M${MM}_GK8V24_G1)
      if(NOT MM EQUAL 1)
        list(APPEND B70_Q4EXP_TP_MTP_KERNELS kernel_gemv_M${MM}_K2560_N8192_S1_L0_KS4 kernel_gemv_M${MM}_K2560_N6656_S2_L0
          kernel_gemv_M${MM}_K3072_N2560_S4_L0_TP kernel_gemv_i8w_M${MM}_K2560_N124160 kernel_prep_gated_head_M${MM}_GK8V24_SIG
          kernel_attn_prep_M${MM}_Q12KV1 kernel_q4_qsa_attn_M${MM}_T32_Q12KV1
          kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L
          kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L_U kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U
          kernel_tp_cross_M${MM}_K2560_G20_S4_X_R0_sum_W64 kernel_tp_cross_M${MM}_K2560_G20_S4_X_R1_sum_W64
          kernel_tp_argmax_M${MM}_N124160_U124160_B0 kernel_tp_argmax_M${MM}_N124160_U123917_B124160)
      endif()
    endforeach()
    add_executable(qwen4exp_tp_mtp_test runtime/qwen4exp_tp_mtp_test.cc)
    b70_target_kernel_dir(qwen4exp_tp_mtp_test)
    target_include_directories(qwen4exp_tp_mtp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(qwen4exp_tp_mtp_test PRIVATE b70_qwen4exp_prefill b70_l0)
    add_dependencies(qwen4exp_tp_mtp_test ${B70_Q4EXP_TP_MTP_KERNELS} ${B70_Q4EXP_MTP_KERNELS} ${_q4mtp_reused}
      ${B70_Q4EXP_TP_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS})   # (4): the prompt prefilled
    # several requests on both cards' KV page pools (qwen4exp_pool_test, the ours synthetic): bf16 and int8 KV
    if(TARGET qwen4exp_pool_test)
      add_dependencies(qwen4exp_pool_test ${B70_Q4EXP_TP_MTP_KERNELS} ${B70_Q4EXP_TP_KERNELS}
        ${B70_Q4EXP_TP_PREFILL_KERNELS})
      foreach(kv bf16 kv8)
        set(_kv_arg "")
        if(kv STREQUAL "kv8")
          set(_kv_arg kv8)
        endif()
        add_test(NAME qwen4exp_pool_tp_${kv}_test COMMAND qwen4exp_pool_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
          ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_kv_arg})
        set_tests_properties(qwen4exp_pool_tp_${kv}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
          TIMEOUT 3600)
        # several requests' prompt pieces in one call of passes in flight (Qwen4ExpTpEngine::prefill_runs)
        add_test(NAME qwen4exp_pool_tp_${kv}_pass_test COMMAND qwen4exp_pool_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
          ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_kv_arg} pass)
        set_tests_properties(qwen4exp_pool_tp_${kv}_pass_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
          SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endforeach()
    endif()
    foreach(mode plain mtp)
      add_test(NAME qwen4exp_tp_mtp_${mode}_test COMMAND qwen4exp_tp_mtp_test ${B70_FLASH_NEXT_SNAPSHOT}
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_mtp_ids.u32)
      set_tests_properties(qwen4exp_tp_mtp_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
        TIMEOUT 3600)
    endforeach()
    set_tests_properties(qwen4exp_tp_mtp_plain_test PROPERTIES FIXTURES_SETUP qwen4exp_tp_mtp_ids)
    set_tests_properties(qwen4exp_tp_mtp_mtp_test PROPERTIES FIXTURES_REQUIRED qwen4exp_tp_mtp_ids)
    # the 16-row verify list under tp (the ours synthetic, every layer): W1-W4, bf16 and int8 KV
    if(B70_VERIFY_M8 AND DEFINED B70_Q4EXP_WIDE_KERNELS)
      set(_q4tpw kernel_gemm_sm_M16_K2560_N8192_S1_L0_mg_g256 kernel_gemm_sm_M16_K2560_N6656_S2_L0_mg_g256
        kernel_gemm_sm_M16_K3072_N2560_S1_L0_wg_mg_tp kernel_gemv_i8w_M16_K2560_N124160 kernel_gdn_step_defer_M16_GK8V24_G1
        kernel_prep_gated_head_M16_GK8V24_SIG kernel_attn_prep_M16_Q12KV1 kernel_q4_qsa_attn_M16_T32_Q12KV1
        kernel_q4_moe_M16_E512_T10_D2560_I320_SH4_U_PL kernel_q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL
        kernel_tp_argmax_M16_N124160_U124160_B0 kernel_tp_argmax_M16_N124160_U123917_B124160)
      foreach(R 0 1)
        list(APPEND _q4tpw kernel_tp_cross_M16_K2560_G20_S1_X_R${R}_sum_W32 kernel_tp_cross_M16_K5120_G40_S1_X_R${R}_sum)
      endforeach()
      if(B70_KV8)
        list(APPEND _q4tpw kernel_attn_prep_M16_Q12KV1_KV8 kernel_q4_qsa_attn_M16_T32_Q12KV1_KV8)
      endif()
      add_dependencies(qwen4exp_tp_mtp_test ${_q4tpw} ${B70_Q4EXP_WIDE_KERNELS})
      # one card's submit refused beside the other's running list
      add_test(NAME qwen4exp_tp_refused_synth_test COMMAND qwen4exp_tp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids refused unused 0)
      add_test(NAME qwen4exp_tp_crossing_int8_synth_test COMMAND qwen4exp_tp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids crossing-int8 unused 0)
      set_tests_properties(qwen4exp_tp_refused_synth_test qwen4exp_tp_crossing_int8_synth_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
        SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the 8-row verify lists under tp (the head's engine captures them): W1-W5, bf16 and int8 KV
      get_property(_q4tpe GLOBAL PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS)
      get_property(_q4e GLOBAL PROPERTY B70_Q4EXP_EIGHT_KERNELS)
      set(_q4tp_modes wide wide-kv8)
      if(_q4tpe AND _q4e)
        add_dependencies(qwen4exp_tp_mtp_test ${_q4tpe} ${_q4e})
        list(APPEND _q4tp_modes eight eight-kv8)
      endif()
      foreach(mode ${_q4tp_modes})
        add_test(NAME qwen4exp_tp_mtp_${mode}_synth_test COMMAND qwen4exp_tp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt
          ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} unused 0)
        set_tests_properties(qwen4exp_tp_mtp_${mode}_synth_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
          SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endforeach()
    endif()
    # under tp (qwen4exp_tier_test tp2, the ours synthetic): each card's half experts in host memory read over
    # PCIe, then (cpu) computed on the CPU; plain and with the head, bitwise tp's all-resident run, the ids one card's.
    set(_q4tp_cpu kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_CPU)
    foreach(MM 2 3 4)
      list(APPEND _q4tp_cpu kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CPU)
    endforeach()
    if(DEFINED _q4tpw)
      list(APPEND _q4tp_cpu ${_q4tpw} ${B70_Q4EXP_WIDE_KERNELS} kernel_q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_CPU)
    endif()
    add_dependencies(qwen4exp_tier_test ${B70_Q4EXP_TP_MTP_KERNELS} ${B70_Q4EXP_TP_KERNELS} ${_q4tp_cpu})
    add_test(NAME qwen4exp_tier_synth_tp_test COMMAND qwen4exp_tier_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m_ids} tp2)
    add_test(NAME qwen4exp_tier_synth_tp_cpu_test COMMAND qwen4exp_tier_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m_ids}
      tp2 cpu)
    set_tests_properties(qwen4exp_tier_synth_tp_test qwen4exp_tier_synth_tp_cpu_test PROPERTIES
      LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 3600)
    # the same flow on the int3 synthetic (make_synth.py --int3 0,1,3: those layers' routed experts int3 over rotated
    # inputs, layer 2's int4; its PLE file beside it): all / none / random:0.5:7 bitwise tp's all-resident run; no
    # one-card run and no `cpu` (an int3 export runs under tp only, without the CPU route)
    set(_q4tp_x3 kernel_q4_rot_x_D2560 kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TP_L_X3
      kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_X3 kernel_q4_rot_h_M1_I320_TP)
    foreach(MM 2 3 4)
      foreach(F TP_L TBL_TP_L)
        list(APPEND _q4tp_x3 kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F}_X3
             kernel_q4_moe_M${MM}_E512_T10_D2560_I320_SH4_${F}_U_X3)
      endforeach()
      list(APPEND _q4tp_x3 kernel_q4_rot_h_M${MM}_I320_TP)
    endforeach()
    if(DEFINED _q4tpw)
      list(APPEND _q4tp_x3 kernel_q4_moe_M16_E512_T10_D2560_I320_SH4_U_PL_X3
           kernel_q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_X3 kernel_q4_rot_h_M16_I320_TP)
    endif()
    add_dependencies(qwen4exp_tier_test ${_q4tp_x3})
    add_test(NAME qwen4exp_tier_synth_tp_int3_test COMMAND qwen4exp_tier_test ${B70_Q4EXP_SYNTH_DIR}/ours-int3/ckpt
      ${_q4m_ids} tp2)
    set_tests_properties(qwen4exp_tier_synth_tp_int3_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endif()
endif()
# b70-serve serves this family (src/cli/qwen4exp_serve.h). The
# adapter: cli::pp::PipelineEngineAdapterT instantiated over Qwen4ExpEngine (an object library: a compile check without
# a device; b70-serve links the same instantiation). The refusals before the device, each by
# name (tests/model/qwen4exp: the model_type stub; tests/model/qwen4exp-q38tok: the stub with Qwen3.8's split regex).
if(B70_Q4EXP)
  add_library(qwen4exp_adapter_compile OBJECT cli/qwen4exp_adapter_compile.cc)
  target_include_directories(qwen4exp_adapter_compile PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_adapter_compile PRIVATE b70_qwen4exp_runtime b70_server)
endif()
if(TARGET b70-serve)
  set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
  b70_serve_reject(cli_reject_serve_qwen4exp_tokenizer ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp-q38tok --layers 4
    EXPECT "Serve a snapshot that ships")
  b70_serve_reject(cli_reject_serve_layers_other ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_no_architecture --layers 4
    EXPECT "belongs to Qwen3.8-Flash-Next")
  b70_serve_reject(cli_reject_serve_qwen4exp_seqs_replica ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --max-num-seqs 17
    --parallel replica EXPECT "--parallel replica runs at most 16 Qwen4-35B-A3B requests (8 a card)")
  b70_serve_reject(cli_reject_serve_qwen4exp_seqs_five ${_q4_cfg} --max-num-seqs 17 --parallel tp
    EXPECT "runs at most 16 requests at once on two cards")
  b70_serve_reject(cli_reject_serve_qwen4exp_seqs_one ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --max-num-seqs 9
    --parallel 1
    EXPECT "runs at most 8 requests at once on one card")
  # Qwen3.8-Flash-Next runs on two cards only: one card and replica (the model on each card), and --layers auto (a
  # one-card plan), refused before any device
  b70_serve_reject(cli_reject_serve_flash_next_one ${_q4_cfg} --parallel 1
    EXPECT "--parallel 1 puts the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
  b70_serve_reject(cli_reject_serve_flash_next_replica ${_q4_cfg} --parallel replica
    EXPECT "--parallel replica puts the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
  b70_serve_reject(cli_reject_serve_flash_next_layers_auto ${_q4_cfg} --layers auto
    EXPECT "--layers auto plans one card - Qwen3.8-Flash-Next runs on two cards")
  # --vision: a named checkpoint that resolves (tests/model/qwen4-moe: Qwen4-35B-A3B's model_type stub)
  b70_serve_reject(cli_reject_serve_qwen4_moe_vision_missing ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision /nonexistent/vision EXPECT "--vision /nonexistent/vision: not a directory")
  # Flash-Next takes the same flags: a named checkpoint that does not resolve, and one without a tower (the stub)
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_missing ${_q4_cfg} --layers 4 --parallel tp
    --vision /nonexistent/vision EXPECT "--vision /nonexistent/vision: not a directory")
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_no_tower ${_q4_cfg} --layers 4 --parallel tp --vision ${_q4_cfg}
    EXPECT "holds no vision tower (model.visual.*)")
  # off by default: --vision on asks for the served checkpoint's own tower, and --vision-max-pixels needs a tower on
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_on_no_tower ${_q4_cfg} --layers 4 --parallel tp --vision on
    EXPECT "holds no vision tower (model.visual.*)")
  b70_serve_reject(cli_reject_serve_vision_max_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision-max-pixels 1000000 EXPECT "--vision-max-pixels sizes the vision tower, which is off")
  # --vision-min-pixels: the tower off, a value that is no size, above the largest image, and Inkling 2 Mini's processor
  # that never rescales (tests/model/inkling2: its model_type stub)
  b70_serve_reject(cli_reject_serve_vision_min_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision-min-pixels 524288
    EXPECT "--vision-min-pixels sets the vision tower's smallest image, and the tower is off: add --vision on")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_zero ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision on --vision-min-pixels 0 EXPECT "--vision-min-pixels 0 is no image size")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_above_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision on --vision-min-pixels 4194305
    EXPECT "--vision-min-pixels 4194305 is above --vision-max-pixels 4194304, the largest image")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_above_given_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe
    --spec off --parallel 1 --vision on --vision-max-pixels 1000000 --vision-min-pixels 2000000
    EXPECT "--vision-min-pixels 2000000 is above --vision-max-pixels 1000000")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_inkling ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2
    --vision-min-pixels 524288 EXPECT "--vision-min-pixels: Inkling 2 Mini's image processor cuts 40 x 40 pixel tiles")
  # Inkling 2 Mini's own: --vision on with no tower in the checkpoint (the stub), --vision-max-pixels with the tower off
  b70_serve_reject(cli_reject_serve_vision_no_tower_inkling ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --vision on
    EXPECT "holds no vision tower (model.visual.backbone.*)")
  # Inkling 2 Mini's replica-tp: each pair's pool holds two requests or more (one a pair was a contract abort)
  b70_serve_reject(cli_reject_serve_inkling_replica_tp_two ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2
    --parallel replica-tp --max-num-seqs 2 EXPECT "--parallel replica-tp serves each pair's requests on its KV page pool")
  b70_serve_reject(cli_reject_serve_vision_max_pixels_off_inkling ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2
    --vision-max-pixels 1000000 EXPECT "--vision-max-pixels sizes the vision tower, which is off: add --vision on")
  set_tests_properties(
    cli_reject_serve_vision_min_pixels_off cli_reject_serve_vision_min_pixels_zero cli_reject_serve_vision_min_pixels_above_max
    cli_reject_serve_vision_min_pixels_above_given_max cli_reject_serve_vision_min_pixels_inkling
    cli_reject_serve_vision_no_tower_inkling cli_reject_serve_vision_max_pixels_off_inkling
    PROPERTIES LABELS qwen4exp)
  set_tests_properties(
    cli_reject_serve_qwen4exp_vision_missing cli_reject_serve_qwen4exp_vision_no_tower
    cli_reject_serve_qwen4exp_vision_on_no_tower cli_reject_serve_vision_max_pixels_off
    cli_reject_serve_qwen4_moe_vision_missing
    cli_reject_serve_qwen4exp_seqs_replica cli_reject_serve_qwen4exp_seqs_five cli_reject_serve_qwen4exp_seqs_one
    cli_reject_serve_qwen4exp_tokenizer cli_reject_serve_flash_next_one cli_reject_serve_flash_next_replica
    cli_reject_serve_flash_next_layers_auto
    cli_reject_serve_layers_other PROPERTIES LABELS qwen4exp)
  # --vision P beside a text-only export (tests/model/qwen38-text: no text_config, no image_token_id), refused before
  # the load: no config names the image token (the tower's stub, qwen38-tower, names none either), and the served
  # model's own M-RoPE sections - not the tower checkpoint's - are the ones checked
  b70_serve_reject(cli_reject_serve_vision_text_image_token ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text
    --vision ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-tower EXPECT "config.json gives image_token_id, the token")
  b70_serve_reject(cli_reject_serve_vision_text_mrope ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text-mrope
    --vision ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-tower
    EXPECT "rope_parameters.mrope_section is not [11, 11, 10], the M-RoPE sections the kernels are built for")
  set_tests_properties(cli_reject_serve_vision_text_image_token cli_reject_serve_vision_text_mrope
    PROPERTIES LABELS vision)
endif()
# ==== Qwen3.8-Flash-Next served ==== (end) ====

# ==== the expert-offload probe ==== (begin) ====
# tools/probe/probe_offload_moe.cl is q4_moe.cl with its two expert-address lines as a pointer-table read
# (tools/probe/mk_offload_kernel.py); the drift test reruns the generator in --check mode. Host only.
add_executable(probe_offload_kernel_drift_test kernels/probe_offload_kernel_drift_test.cc)
add_test(NAME probe_offload_kernel_drift_test COMMAND probe_offload_kernel_drift_test ${CMAKE_SOURCE_DIR})
# ==== the expert-offload probe ==== (end) ====
