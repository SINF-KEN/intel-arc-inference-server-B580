# ==== Qwen3.8-Flash-Next prefill (labels qwen4exp;prefill) ==== (begin) ====
# One delimited block for every prefill registration, after the decode block's. Host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets (qwen4exp_oracle.sh synth) or our export and its fp32 judges exist.
# the prefill kernels' host twin (tests/kernels/qwen4exp_pf_ref.h) - the 512-expert sort and its adversaries,
# the combine == decode chain, dense / sparse rows, the sparse attention over row lists in fp64 and eager, the
# indexer and PLE over a chunk == decode's M = 1 chains with their rings. Headers only (+ the PLE hash header).
b70_unit_test(qwen4exp_pf_ref_test kernels/qwen4exp_pf_ref_test.cc b70_qwen4exp_loader)
set_tests_properties(qwen4exp_pf_ref_test PROPERTIES LABELS "qwen4exp;prefill" TIMEOUT 900)
if(B70_Q4EXP)
  # every binary a prefill chunk binds, both attention forms / PLE scale forms
  # (src/kernels/CMakeLists.txt's block; the reused binaries other blocks build - pf_gemm_T0, Qwen3.8's
  # pf_gdn_*, q4_route_M1, Kolibri's 6144 x 2560 int4 slab - are bound by name and listed too).
  set(B70_Q4EXP_PREFILL_KERNELS
    kernel_pf_embed_gather_D2560 kernel_q4_hc_combine_norm_M2048_E kernel_q4_hc_combine_norm_M2048_S1
    kernel_q4_hc_combine_norm_M2048_Y kernel_q4_hc_combine_norm_M2048_Y_MOE kernel_q4_hc_combine_norm_M2048_X kernel_q4_hc_combine_norm_M2048_Y_NN
    kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4 kernel_pf_gemm_small_A4_B2_S4 kernel_pf_ab_proj_D2560 kernel_q4_hc_up_gemm_M2048_D512
    kernel_pf_gemm_q4_A4_B1_S1_L0 kernel_pf_gemm_q4_A8_B1_S2_L0   # chunks of at most 192 rows
    kernel_pf_gemm_T0_R_M64
    kernel_q4_hc_slab_i8_N336 kernel_pf_gdn_conv kernel_pf_gdn_intra kernel_pf_gdn_scan_OB kernel_pf_gdn_front_PL
    kernel_pf_gdn_front_PL_PB
    kernel_pf_gemm_T0_B16 kernel_pf_gemm_T0_HCFIN kernel_pf_gated_head_SIG_OB_PB
    kernel_pf_route_slab_K2560_N528_P768 kernel_pf_route_slab_K2560_N128_P256
    kernel_q4_route_M1_E512_T10_N528_L256_P768 kernel_pf_gdn_conv_AB256
    kernel_pf_moe_sort_mw_E512_T10 kernel_pf_moe_q4gemm_K2560_N1280_SILU_SHX kernel_pf_moe_q4gemm_K640_N2560
    kernel_pf_gemm_T0_SILU
    kernel_pf_moe_q4gemm_K2560_N1280_SILU_TBL_SHX kernel_pf_moe_q4gemm_K640_N2560_TBL
    kernel_pf_moe_q4gemm_K2560_N1280_SILU_AIX kernel_pf_moe_q4gemm_K2560_N1280_SILU_TBL_AIX
    kernel_pf_gated_head_SIG_OB kernel_q4_pf_bf16_slab_K2560_N640
    kernel_pf_attn_prep_q16_Q24KV2 kernel_q4_qsa_M2048_T512_W256_PF_I4H kernel_pf_flash_attn_Q24KV2
    kernel_q4_pf_sparse_attn_Q24KV2 kernel_pf_attn_Q24KV2
    kernel_pf_moe_router_K2560_N528 kernel_q4_route_M1_E512_T10_N528_L256 kernel_q4_pf_moe_E512_T10_D2560_I640_L256
    kernel_q4_ple_gather_M2048_BF16_PF
    kernel_q4_ple_gather_M2048_F32_PF kernel_q4_pf_bf16_slab_K2560_N12800 kernel_q4_pf_ple_C2048
    kernel_pf_dequant_slab_K2560_N16384_L0 kernel_pf_dequant_slab_K2560_N13312_L0 kernel_pf_int4_slab_K6144_N2560
    # the 4096-row chunk's builds (M = 4096, the block-store slabs, pf_gemm_T0_R)
    kernel_q4_hc_combine_norm_M4096_E kernel_q4_hc_combine_norm_M4096_S1 kernel_q4_hc_combine_norm_M4096_Y
    kernel_q4_hc_combine_norm_M4096_Y_MOE
    kernel_q4_hc_combine_norm_M4096_X kernel_q4_hc_combine_norm_M4096_Y_NN kernel_q4_hc_up_gemm_M4096_D512
    kernel_q4_qsa_M4096_T512_W256_PF_I4H kernel_q4_ple_gather_M4096_BF16_PF kernel_q4_ple_gather_M4096_F32_PF
    kernel_q4_pf_ple_C4096 kernel_pf_dequant_slab_K2560_N16384_L0_BS kernel_pf_dequant_slab_K2560_N13312_L0_BS
    kernel_pf_gemm_T0_R kernel_pf_gemm_T0_B16_R kernel_pf_gemm_T0_HCFIN_R)
  # Host: the names the walk binds (kernels::qwen4exp::prefill_variants) are exactly this list.
  add_executable(qwen4exp_pf_variant_names_test kernels/qwen4exp_pf_variant_names_test.cc)
  target_include_directories(qwen4exp_pf_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_variant_names_test PRIVATE b70_qwen4exp_model)
  b70_target_kernel_dir(qwen4exp_pf_variant_names_test)
  add_test(NAME qwen4exp_pf_variant_names_test COMMAND qwen4exp_pf_variant_names_test ${B70_Q4EXP_PREFILL_KERNELS})
  set_tests_properties(qwen4exp_pf_variant_names_test PROPERTIES LABELS "qwen4exp;prefill")
  # F2 for the prefill on the card, no checkpoint: every prefill kernel at the real shapes against qwen4exp_pf_ref.h,
  # grouped == dense (pf_gemm_T0_SILU / pf_gemm_T0), the dense and the sparse flash against fp64, the eager chain.
  add_executable(qwen4exp_pf_kernels_test kernels/qwen4exp_pf_kernels_test.cc)
  target_include_directories(qwen4exp_pf_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_kernels_test PRIVATE b70_prefill_host b70_qwen4exp_loader b70_l0)
  b70_target_kernel_dir(qwen4exp_pf_kernels_test)
  add_dependencies(qwen4exp_pf_kernels_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS} kernel_pf_gemm_T0_SILU
    kernel_q4_qsa_M2048_T512_W256_PF   # the bf16 reference form
    kernel_q4_pf_bf16_slab_K10240_N336 kernel_q4_hc_up_mix_M2048_I_D512_R4C64   # the bf16 mixer form (tests 1, 2)
    kernel_pf_moe_gemm_K2560_N1280_SILU kernel_pf_moe_gemm_K640_N2560   # the batch walk (test 6's reference)
    kernel_pf_gemm_i8 kernel_pf_gemm_i8_G kernel_pf_gemm_i8_GN kernel_pf_gemm_T0_R_M128 kernel_pf_gemm_T0_R_M128_T2
    kernel_pf_gemm_T0_R_M64_T2)   # --bench-hc
  if(TARGET kernel_pf_gemm_T0_HCFIN_R_D2048L256)   # --bench-hc at q4m's widths
    add_dependencies(qwen4exp_pf_kernels_test kernel_pf_gemm_T0_HCFIN_R_D2048L256 kernel_q4_hc_slab_i8_N272_D2048L256
      kernel_q4_hc_up_gemm_M4096_D512_D2048L256 kernel_q4_hc_combine_norm_M4096_Y_D2048L256
      kernel_q4_hc_combine_norm_M4096_Y_D2048L256_MOE kernel_q4_hc_combine_norm_M4096_S1_D2048L256
      kernel_q4_hc_combine_norm_M4096_Y_D2048L256_RS kernel_q4_hc_combine_norm_M4096_Y_D2048L256_MOE_RS
      kernel_q4_hc_combine_norm_M4096_Y_RS kernel_q4_hc_combine_norm_M4096_Y_MOE_RS
      kernel_pf_gemm_T0_R_M128_T2_NA2048 kernel_pf_gemm_T0_R_M64_T2_NA2048 kernel_pf_gemm_T0_R_NA2560
      kernel_pf_gemm_T0_HCFIN_R_NA2048 kernel_pf_gemm_T0_HCFIN_R_NA2560
      kernel_q4_hc_combine_norm_M8192_Y_D2048L256 kernel_q4_hc_combine_norm_M8192_Y_D2048L256_MOE
      kernel_q4_hc_combine_norm_M8192_Y_D2048L256_RS kernel_q4_hc_combine_norm_M8192_Y_D2048L256_MOE_RS
      kernel_q4_hc_up_gemm_M8192_D512_D2048L256)   # --bench-hc-seq at 8192 rows
  endif()
  # --fp32-fin: the hyper-connection fin's fp32-operand forms against the plain ones
  foreach(_k pf_gemm_i8_HCFIN_D2048 pf_gemm_i8_HCFIN_D2560 pf_gemm_T0_HCFIN_R pf_gemm_T0_HCFIN_R_D2048L256
             pf_gemm_T0_HCFIN_R_NA2048 pf_gemm_T0_HCFIN_R_NA2560 q4_hc_up_gemm_M2048_D512 q4_hc_up_gemm_M2048_D512_D2048L256)
    foreach(_s "" _F32 _F32_Q64)
      if(TARGET kernel_${_k}${_s})
        add_dependencies(qwen4exp_pf_kernels_test kernel_${_k}${_s})
      endif()
    endforeach()
  endforeach()
  # the int4 slabs past out / o, the combines, tp's folds and the n-gram kernels at every chunk width, the 1..8-row
  # gathers, and the fin at every width (each where the build makes it)
  set(_pf_widths pf_int4_slab_K2560_N6656 pf_int4_slab_K3072_N2560 pf_int4_slab_K2048_N4608
      pf_gemm_i8_HCFIN_D5120 pf_gemm_i8_HCFIN_D5120_F32 pf_gemm_i8_HCFIN_D5120_F32_Q64
      pf_gemm_T0_HCFIN_R_D5120L640 pf_gemm_T0_HCFIN_R_D5120L640_F32 pf_gemm_T0_HCFIN_R_D5120L640_F32_Q64)
  foreach(_c 2048 4096 8192 16384)
    foreach(_h "" _D2048L256 _D5120L640)
      foreach(_f E S1 X Y S2 B2 Y_NN S2_NN B2_NN)
        list(APPEND _pf_widths q4_hc_combine_norm_M${_c}_${_f}${_h} q4_hc_combine_norm_M${_c}_${_f}${_h}_RS)
      endforeach()
      foreach(_f "" _F32 _F32_Q64)
        list(APPEND _pf_widths q4_hc_up_gemm_M${_c}_D512${_h}${_f} q4_hc_up_gemm_M${_c}_D768${_h}${_f})
      endforeach()
    endforeach()
    foreach(_p "" _D2048P16x128)
      list(APPEND _pf_widths q4_pf_ple_C${_c}${_p} q4_ple_gather_M${_c}_BF16_PF${_p} q4_ple_gather_M${_c}_BF16_PF_ST${_p})
    endforeach()
  endforeach()
  foreach(_p "" _D2048P16x128)
    foreach(_m 1 2 3 4)
      list(APPEND _pf_widths q4_ple_gather_M${_m}_BF16${_p} q4_ple_gather_M${_m}_BF16_ST${_p})
    endforeach()
    foreach(_m 5 6 7 8)
      list(APPEND _pf_widths q4_ple_gather_M${_m}_BF16_PF${_p} q4_ple_gather_M${_m}_BF16_PF_ST${_p})
    endforeach()
  endforeach()
  foreach(_k IN LISTS _pf_widths)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_pf_kernels_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME qwen4exp_pf_kernels_test COMMAND qwen4exp_pf_kernels_test)
  add_test(NAME qwen4exp_pf_fp32_fin_test COMMAND qwen4exp_pf_kernels_test --fp32-fin)
  set_tests_properties(qwen4exp_pf_fp32_fin_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  set_tests_properties(qwen4exp_pf_kernels_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the int8 KV cache's writers (bitwise kv8.h) and readers (against an fp64 twin on the same
  # codes) at 24 / 2 heads - tests/kernels/qwen4exp_kv8_test.cc (GPU only).
  if(B70_KV8)
    add_executable(qwen4exp_kv8_test kernels/qwen4exp_kv8_test.cc)
    target_include_directories(qwen4exp_kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_kv8_test PRIVATE b70_l0)
    b70_target_kernel_dir(qwen4exp_kv8_test)
    add_dependencies(qwen4exp_kv8_test kernel_attn_prep_M1_Q24KV2 kernel_attn_prep_M1_Q24KV2_KV8
      kernel_pf_attn_prep_q16_Q24KV2 kernel_pf_attn_prep_kv8_Q24KV2 kernel_pf_attn_prep_kv8_Q24KV2_KVO
      kernel_q4_qsa_attn_M1_T32_KV8 kernel_pf_flash_attn_kv8_Q24KV2 kernel_q4_pf_sparse_attn_Q24KV2_KV8
      kernel_pf_attn_gate_kv8_Q24KV2 kernel_q4_qsa_attn_M1_T32_Q16KV2_KV8_DP kernel_q4_qsa_attn_M8_T32_Q16KV2_KV8_DP
      kernel_q4_qsa_attn_M8_T32_Q8KV1_KV8_DP)
    # every M-RoPE KV writer (`_MR`) the build makes at the rows the test runs - decode (M 1..8, 16, 32; bf16,
    # int8, paged) and the prompt pass (bf16, int8, int8 q, paged) - and its plain twin, named to the test
    # (--mr): one of them not built, or not covered by a run, fails it
    get_property(_kv8_kernel_targets DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    set(_kv8_mr "")
    foreach(_t IN LISTS _kv8_kernel_targets)
      if(_t MATCHES "^kernel_attn_prep_M([1-8]|16|32)(_Q[0-9]+KV[0-9]+)?_MR(_KV8)?(_PG[0-9]+)?$" OR
         _t MATCHES "^kernel_pf_attn_prep_(q16|kv8)(_I8S)?(_Q[0-9]+KV[0-9]+)?_MR(_I8S)?(_PG[0-9]+)?$")
        string(REPLACE "_MR" "" _plain ${_t})
        add_dependencies(qwen4exp_kv8_test ${_t})
        if(TARGET ${_plain})
          add_dependencies(qwen4exp_kv8_test ${_plain})
        endif()
        string(REGEX REPLACE "^kernel_" "" _n ${_t})
        list(APPEND _kv8_mr ${_n})
      endif()
    endforeach()
    add_test(NAME qwen4exp_kv8_test COMMAND qwen4exp_kv8_test --mr ${_kv8_mr})
    set_tests_properties(qwen4exp_kv8_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # the sparse rows' int8 scores on q quantised in the kernel (q4_pf_attn.cl KV8_I8S_QIN) bitwise the writer's q8
    # form, its paged twin, cosine against the bf16 scores; --bench the three at one 4k launch - every head form built
    # (tests/kernels/qwen4exp_kv8_i8sq_test.cc, GPU only).
    add_executable(qwen4exp_kv8_i8sq_test kernels/qwen4exp_kv8_i8sq_test.cc)
    target_include_directories(qwen4exp_kv8_i8sq_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_kv8_i8sq_test PRIVATE b70_l0)
    b70_target_kernel_dir(qwen4exp_kv8_i8sq_test)
    add_dependencies(qwen4exp_kv8_i8sq_test kernel_q4_pf_sparse_attn_Q24KV2_KV8 kernel_q4_pf_sparse_attn_Q24KV2_KV8_I8S
      kernel_q4_pf_sparse_attn_Q24KV2_KV8_I8SQ)
    add_test(NAME qwen4exp_kv8_i8sq_test COMMAND qwen4exp_kv8_i8sq_test)
    set_tests_properties(qwen4exp_kv8_i8sq_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # the sparse flash's builds at every head form built: the bf16 one against fp64, the paged twins bitwise, and with
  # --against <kernel dir> each build bitwise another tree's; --bench times one 4k launch of each
  # (tests/kernels/qwen4exp_pf_sparse_test.cc, GPU only).
  add_executable(qwen4exp_pf_sparse_test kernels/qwen4exp_pf_sparse_test.cc)
  target_include_directories(qwen4exp_pf_sparse_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_sparse_test PRIVATE b70_l0)
  b70_target_kernel_dir(qwen4exp_pf_sparse_test)
  add_dependencies(qwen4exp_pf_sparse_test kernel_q4_pf_sparse_attn_Q24KV2)
  add_test(NAME qwen4exp_pf_sparse_test COMMAND qwen4exp_pf_sparse_test)
  set_tests_properties(qwen4exp_pf_sparse_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 600)
  # the prefill walk on the card (GPU only; SKIP 77 without the synthetic checkpoint / our export).
  #   qwen4exp_prefill_test: the walk's launches and the plan, F4 (two prefills, recorded == replayed, chunks of 64 ==
  #       2048 bitwise, 16 printed), (the state, routes and selections against decode's fill, tokens),
  #       the injected run chunked == whole; its `split` mode (multiples of 64 bitwise, the rest within bars), its `gdn` mode (gdn_chunk_q4 against decode's gdn_step, no
  #       checkpoint);
  #   qwen4exp_golden_test's `prefill` mode: F3 on prefill (the synthetic set).
  add_executable(qwen4exp_prefill_test runtime/qwen4exp_prefill_test.cc)
  b70_target_kernel_dir(qwen4exp_prefill_test)
  target_include_directories(qwen4exp_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(qwen4exp_prefill_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_prefill_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS})
  add_executable(qwen4exp_route_capture ${CMAKE_SOURCE_DIR}/tools/probe/qwen4exp_route_capture.cc)
  b70_target_kernel_dir(qwen4exp_route_capture)
  target_include_directories(qwen4exp_route_capture PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_route_capture PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_route_capture ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS})
  set(_q4s ${B70_Q4EXP_SYNTH_DIR})
  set(_q4ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
  set(_q4pf qwen4exp_prefill_synth_ours_test)
  add_test(NAME qwen4exp_prefill_synth_ours_test COMMAND qwen4exp_prefill_test ${_q4s}/ours/ckpt ${_q4ids} all)
  add_test(NAME prefill_split_qwen4exp_test COMMAND qwen4exp_prefill_test ${_q4s}/ours/ckpt ${_q4ids} split)
  # the 4096-row chunk against 2048-row chunks, bitwise
  add_test(NAME qwen4exp_prefill_wide_ours_test COMMAND qwen4exp_prefill_test ${_q4s}/ours/ckpt ${_q4ids} wide)
  list(APPEND _q4pf qwen4exp_prefill_wide_ours_test)
  add_test(NAME qwen4exp_prefill_gdn_test COMMAND qwen4exp_prefill_test - - gdn)
  add_test(NAME qwen4exp_prefill_gdn_pb_test COMMAND qwen4exp_prefill_test - - gdn-pb)
  set_tests_properties(${_q4pf} prefill_split_qwen4exp_test
    PROPERTIES LABELS "checkpoint;qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  set_tests_properties(qwen4exp_prefill_gdn_test qwen4exp_prefill_gdn_pb_test PROPERTIES LABELS "qwen4exp;prefill"
    SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the int8 KV cache - F4, chunking, prefill against decode (all), the wide chunk
  add_test(NAME qwen4exp_prefill_synth_kv8_test COMMAND qwen4exp_prefill_test ${_q4s}/ours/ckpt ${_q4ids} all kv8)
  add_test(NAME qwen4exp_prefill_wide_kv8_test COMMAND qwen4exp_prefill_test ${_q4s}/ours/ckpt ${_q4ids} wide kv8)
  set_tests_properties(qwen4exp_prefill_synth_kv8_test qwen4exp_prefill_wide_kv8_test
    PROPERTIES LABELS "checkpoint;qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # F3 on prefill: golden test in its prefill mode (one chunk, chunks of 16, the int8 head, injected, eager) on
  # the synthetic golden set.
  target_link_libraries(qwen4exp_golden_test PRIVATE b70_qwen4exp_prefill)
  add_dependencies(qwen4exp_golden_test ${B70_Q4EXP_PREFILL_KERNELS})
  set(_q4g "")
  foreach(f ours)
    add_test(NAME qwen4exp_golden_prefill_synth_${f}_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f} prefill)
    add_test(NAME qwen4exp_golden_prefill_synth_${f}_c16_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f}
      prefill:16)
    add_test(NAME qwen4exp_golden_prefill_synth_${f}_i8head_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f}
      int8 prefill)
    add_test(NAME qwen4exp_golden_prefill_synth_${f}_inject_test COMMAND qwen4exp_golden_test ${_q4s}/${f}/ckpt ${_q4s}/${f}
      inject prefill)
    list(APPEND _q4g qwen4exp_golden_prefill_synth_${f}_test qwen4exp_golden_prefill_synth_${f}_c16_test
      qwen4exp_golden_prefill_synth_${f}_i8head_test qwen4exp_golden_prefill_synth_${f}_inject_test)
  endforeach()
  set_tests_properties(${_q4g} PROPERTIES LABELS "checkpoint;golden;qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# b70-decode's Qwen3.8-Flash-Next prefill backends and chunk, before the device (tests/model/qwen4exp: the
# model_type stub).
set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
# ==== Qwen3.8-Flash-Next prefill ==== (end) ====
# the tensor-parallel prefill against one card at --layers 18 on our export, every expert resident: one card (`one`
# mode) writes its prefill's rows, tp reads them (ctest -R qwen4exp_tp_prefill_, in this order). An export with int3
# experts runs on two cards only: `one` skips, and tp runs without those rows.
if(B70_Q4EXP AND B70_TP)
  set(B70_Q4EXP_TP_KERNELS kernel_gemm_sm_M1_K2560_N8192_S1_L0_ko_mg_b2d kernel_gemm_sm_M1_K2560_N6656_S2_L0_mg_g256
    kernel_gemm_sm_M1_K3072_N2560_S1_L0_wg_mg_tp kernel_gemm_sm_i8w_M1_K2560_N124160_wg kernel_gemv_i8w_M1_K2560_N124160
    kernel_prep_gated_head_M1_GK8V24_SIG
    kernel_gdn_step_M1_GK8V24 kernel_attn_prep_M1_Q12KV1 kernel_q4_qsa_attn_M1_T32_Q12KV1
    kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TP_L kernel_q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L
    kernel_tp_cross_M1_K2560_G20_S1_X_R0_sum_W32 kernel_tp_cross_M1_K2560_G20_S1_X_R1_sum_W32
    kernel_tp_argmax_M1_N124160_U124160_B0 kernel_tp_argmax_M1_N124160_U123917_B124160)
  set(B70_Q4EXP_TP_PREFILL_KERNELS kernel_pf_dequant_slab_K2560_N8192_L0 kernel_pf_int4_slab_K2560_N6656
    kernel_pf_int4_slab_K3072_N2560 kernel_pf_gdn_front_GK8V24_PL kernel_pf_gdn_conv_GK8V24_AB256
    kernel_pf_gated_head_GK8V24_SIG_OB kernel_pf_gdn_conv_GK8V24 kernel_pf_gdn_intra_GK8V24 kernel_pf_gdn_scan_GK8V24_OB kernel_pf_gdn_scan_GK8V24_OB_V16
    kernel_pf_gdn_front_GK8V24_PL_PB kernel_pf_gated_head_GK8V24_SIG_OB_PB
    kernel_pf_attn_prep_q16_Q12KV1 kernel_pf_attn_Q12KV1 kernel_pf_flash_attn_Q12KV1 kernel_q4_pf_sparse_attn_Q12KV1
    kernel_pf_moe_q4gemm_K2560_N640_SILU_SHX kernel_pf_moe_q4gemm_K2560_N640_SILU_TBL_SHX kernel_pf_moe_q4gemm_K320_N2560
    kernel_pf_moe_q4gemm_K320_N2560_TBL kernel_q4_pf_moe_combine_tp_E512_T10_D2560
    kernel_q4_hc_combine_norm_M2048_S2 kernel_q4_hc_combine_norm_M2048_S2_NN kernel_q4_hc_combine_norm_M1_B2
    kernel_q4_hc_combine_norm_M2048_B2 kernel_q4_hc_combine_norm_M2048_B2_NN
    kernel_q4_hc_combine_norm_M4096_S2 kernel_q4_hc_combine_norm_M4096_S2_NN
    kernel_q4_hc_combine_norm_M4096_B2 kernel_q4_hc_combine_norm_M4096_B2_NN kernel_pf_dequant_slab_K2560_N8192_L0_BS)
  add_executable(qwen4exp_tp_prefill_test runtime/qwen4exp_tp_prefill_test.cc)
  b70_target_kernel_dir(qwen4exp_tp_prefill_test)
  target_include_directories(qwen4exp_tp_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(qwen4exp_tp_prefill_test PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_tp_prefill_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS}
    ${B70_Q4EXP_TP_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS}
    # the l0-int8 arm (kernels::qwen4exp::pf_int8_variants, one card's and a tp card's)
    kernel_pf_quant_had_K2560 kernel_pf_quant_had_K3072 kernel_pf_quant_had_K6144 kernel_pf_requant_rot_L0
    kernel_pf_requant_rot_L0_PAD kernel_pf_gemm_i8 kernel_pf_gemm_i8_B16 kernel_pf_gemm_i8_M128
    kernel_pf_gemm_i8_M128_B16)
  if(TARGET qwen4exp_tp_test)   # its forcepf: rows prefill
    add_dependencies(qwen4exp_tp_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS})
  endif()
  # Qwen4 as two tp pairs behind the replica engine and the scheduler, on cards 0 and 1 (four cards' stand-in), the
  # second pair over the first's host tables: ids bitwise one pair's alone, both pairs serving, one request leaving the
  # second idle.
  add_executable(same_cards_replica_q4_test server/same_cards_replica_q4_test.cc)
  target_include_directories(same_cards_replica_q4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(same_cards_replica_q4_test PRIVATE b70_server b70_qwen4exp_prefill b70_qwen4exp_runtime b70_l0)
  b70_target_kernel_dir(same_cards_replica_q4_test)
  add_dependencies(same_cards_replica_q4_test qwen4exp_tp_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS})
  add_test(NAME same_cards_replica_q4_tp_test COMMAND same_cards_replica_q4_test ${B70_QWEN4_MOE_SNAPSHOT} tp)
  set_tests_properties(same_cards_replica_q4_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  foreach(mode one tp)
    add_test(NAME qwen4exp_tp_prefill_${mode}_test COMMAND qwen4exp_tp_prefill_test ${B70_FLASH_NEXT_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_pf_rows.f32)
    set_tests_properties(qwen4exp_tp_prefill_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endforeach()
  set_tests_properties(qwen4exp_tp_prefill_one_test PROPERTIES FIXTURES_SETUP qwen4exp_tp_pf_rows)
  set_tests_properties(qwen4exp_tp_prefill_tp_test PROPERTIES FIXTURES_REQUIRED qwen4exp_tp_pf_rows)
  # the prefix cache's walk on tp, 18 layers: restores at the last block end and at the grid point bitwise the hooked
  # prefill, 4,500 and 6,000 ids
  add_test(NAME qwen4exp_tp_prefill_tphook_test COMMAND qwen4exp_tp_prefill_test ${B70_FLASH_NEXT_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tphook x 18 4500,6000)
  set_tests_properties(qwen4exp_tp_prefill_tphook_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
    TIMEOUT 3600)
  # the same on Qwen4-35B-A3B's export, the whole model (40 layers): one card's l0 rows, then tp on l0 and on l0-int8 against
  # them - the tp card's own prompt-pass binaries (the q4m set's half width), which no other test loads. SKIP 77 while
  # B70_QWEN4_MOE_SNAPSHOT (declared with the drafter's tests below) is empty.
  if("q4m" IN_LIST B70_Q4_SHAPES)
    foreach(_p B70_Q4_SET_q4m B70_Q4_SET_TP_q4m)
      get_property(_n GLOBAL PROPERTY ${_p})
      list(REMOVE_DUPLICATES _n)
      foreach(_k IN LISTS _n)
        if(TARGET kernel_${_k})
          add_dependencies(qwen4exp_tp_prefill_test kernel_${_k})
        endif()
      endforeach()
    endforeach()
    # the shared prompt-pass GEMMs the walk binds by name (pf_gemm_T0_R_M128_T2 and the like: src/kernels/prefill)
    get_property(_n DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
    add_dependencies(qwen4exp_tp_prefill_test ${_n})
    foreach(arm "one;one;l0" "tp;tp;l0" "tp_int8;tp;l0-int8")
      list(GET arm 0 name)
      list(GET arm 1 mode)
      list(GET arm 2 backend)
      add_test(NAME qwen4_moe_tp_prefill_${name}_test COMMAND qwen4exp_tp_prefill_test "${B70_QWEN4_MOE_SNAPSHOT}"
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4_moe_tp_pf_rows.f32 40
        4500 0 ${backend})
      set_tests_properties(qwen4_moe_tp_prefill_${name}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
    set_tests_properties(qwen4_moe_tp_prefill_one_test PROPERTIES FIXTURES_SETUP qwen4_moe_tp_pf_rows)
    set_tests_properties(qwen4_moe_tp_prefill_tp_test qwen4_moe_tp_prefill_tp_int8_test PROPERTIES FIXTURES_REQUIRED
      qwen4_moe_tp_pf_rows)
    # tp's prompt pass against one card's on four layers, past each row count where tp takes another form: 160 ids (the
    # short forms, up to 192 rows), 2048 (one chunk past 1024 rows: the gated residuals split by rows) and 40960 (chunks
    # past 4096 rows, positions past 32768: the indexer split by rows too, several chunks in flight). Qwen4-35B-A3B's
    # first layers, and the synthetic model at Qwen3.8-Flash-Next's widths (its int3 export does not run on one card).
    # The bar is the largest distance of three one-card runs with a quarter of the hyper-connection norms' weights moved
    # by one bf16 step (of twelve at 160 ids on the synthetic model's int8 pass: 0.0103-0.0126). a||b's rows taken from the card that holds the other heads' weights: 0.212 / 0.217 at 2048 / 40960
    # ids and 0.055 / 0.047 on the synthetic model; right: 0.052 / 0.021 and 0.015 / 0.012. 2048 ids on l0 (x's rows
    # cross) and with the int8 KV cache on both sides are held to the l0-int8 arm's bar
    foreach(arm "qwen4_moe;160;2048;l0-int8;0.0184" "qwen4_moe;160;2048;l0;0.0097"
                "qwen4_moe;2048;2048;l0-int8;0.0621" "qwen4_moe;40960;16384;l0-int8;0.0856"
                "flash_next_synth;160;2048;l0-int8;0.0126" "flash_next_synth;160;2048;l0;0.0099"
                "flash_next_synth;2048;2048;l0-int8;0.0169" "flash_next_synth;40960;8192;l0-int8;0.0150"
                "qwen4_moe;2048;2048;l0;0.0621" "flash_next_synth;2048;2048;l0;0.0169"
                "qwen4_moe;2048;2048;l0-int8;0.0621;kv8" "flash_next_synth;2048;2048;l0-int8;0.0169;kv8")
      list(GET arm 0 name)
      list(GET arm 1 n)
      list(GET arm 2 rows)
      list(GET arm 3 backend)
      list(GET arm 4 bar)
      set(kv "")   # the bf16 KV cache
      if(arm MATCHES ";kv8$")
        set(kv kv8)
      endif()
      set(ckpt "${B70_QWEN4_MOE_SNAPSHOT}")
      if(name STREQUAL "flash_next_synth")
        set(ckpt "${B70_Q4EXP_SYNTH_DIR}/ours/ckpt")
      endif()
      set(near ${name}_tp_prefill_near_${n}_${backend})
      if(kv)
        string(APPEND near _${kv})
      endif()
      add_test(NAME ${near}_one_test COMMAND qwen4exp_tp_prefill_test "${ckpt}"
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids onedump ${CMAKE_BINARY_DIR}/${near}.f32 4 ${n} 0 ${backend}
        ${rows} ${kv})
      add_test(NAME ${near}_test COMMAND qwen4exp_tp_prefill_test "${ckpt}"
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tpnear:${bar} ${CMAKE_BINARY_DIR}/${near}.f32 4 ${n} 0
        ${backend} ${rows} ${kv})
      set_tests_properties(${near}_one_test ${near}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
        TIMEOUT 3600)
      set_tests_properties(${near}_one_test PROPERTIES FIXTURES_SETUP ${near})
      set_tests_properties(${near}_test PROPERTIES FIXTURES_REQUIRED ${near})
    endforeach()
    # the prefix cache's walk under l0-int8, whose split chunks send a||b's rows for a GDN layer's x: restores bitwise
    add_test(NAME qwen4_moe_tp_prefill_tphook_int8_test COMMAND qwen4exp_tp_prefill_test "${B70_QWEN4_MOE_SNAPSHOT}"
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tphook x 4 4500,6000 0 l0-int8)
    set_tests_properties(qwen4_moe_tp_prefill_tphook_int8_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
      SKIP_RETURN_CODE 77 TIMEOUT 3600)
    # 3072 ids on the 2048-row scratch: a 2048-row chunk and a 1024-row one in flight together, the 1024-row one on the
    # small GEMM path without the gated residuals' row split (such a pair was refused in prefill_chunk when the split
    # reached 1024 rows); the walk's launches against its plan and two prefills bitwise, l0 and l0-int8
    foreach(backend l0 l0-int8)
      add_test(NAME qwen4_moe_tp_prefill_pair_${backend}_test COMMAND qwen4exp_tp_prefill_test "${B70_QWEN4_MOE_SNAPSHOT}"
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tpdump ${CMAKE_BINARY_DIR}/qwen4_moe_tp_pf_pair.f32 40
        3072 0 ${backend})
      set_tests_properties(qwen4_moe_tp_prefill_pair_${backend}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
  endif()
  # the MoE prompt-pass glue against the forms it replaced, no checkpoint - the prefill's one-sub-group
  # q4_route against decode's (every word, random and tied logits), q4_pf_gather_routed + the _SHX gate||up against
  # q4_pf_gather + the plain binary (one card's 2560 x 1280 and a tp card's 2560 x 640, direct and _TBL), the
  # 16-byte combines against the one-column ones (_C1); the four direct expert GEMMs against their _DB twins
  # (the register plan they replaced). `--time` adds the kernel times and the builds' spills.
  add_executable(qwen4exp_pf_glue_test kernels/qwen4exp_pf_glue_test.cc)
  target_include_directories(qwen4exp_pf_glue_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_glue_test PRIVATE b70_l0 b70_qwen4exp_loader)
  b70_target_kernel_dir(qwen4exp_pf_glue_test)
  add_dependencies(qwen4exp_pf_glue_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS}
    kernel_q4_route_M1_E512_T10_N528_L256 kernel_pf_moe_q4gemm_K2560_N1280_SILU kernel_pf_moe_q4gemm_K2560_N1280_SILU_TBL
    kernel_pf_moe_q4gemm_K2560_N640_SILU kernel_pf_moe_q4gemm_K2560_N640_SILU_TBL
    kernel_q4_pf_moe_E512_T10_D2560_I640_L256_C1 kernel_q4_pf_moe_combine_tp_E512_T10_D2560_C1
    kernel_pf_moe_q4gemm_K2560_N1280_SILU_AIX kernel_pf_moe_q4gemm_K2560_N1280_SILU_TBL_AIX
    kernel_pf_moe_q4gemm_K2560_N1280_SILU_SHX_DB kernel_pf_moe_q4gemm_K640_N2560_DB
    kernel_pf_moe_q4gemm_K2560_N640_SILU_SHX_DB kernel_pf_moe_q4gemm_K320_N2560_DB kernel_pf_gemm_T0_SILU
    kernel_pf_moe_q4gemm_K320_N2560_CMB)
  # --moe-i8: the int8 pass's experts on the int8 DPAS (pf_moe_i8.cl) against the bf16 pass's
  add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_i8gu_K2560_N1280_TBL kernel_pf_moe_i8dn_K640_N2560_TBL
                   kernel_pf_moe_i8gu_K2560_N640_TBL kernel_pf_moe_i8dn_K320_N2560_TBL)
  # --moe-i8-x3: an int3 layer's int8 experts (pf_moe_i8.cl EXP_BITS 3) against the int4 forms, bitwise
  add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_i8gu_K2560_N640 kernel_pf_moe_i8dn_K320_N2560
                   kernel_pf_moe_i8gu_K2560_N640_X3 kernel_pf_moe_i8dn_K320_N2560_X3
                   kernel_pf_moe_i8gu_K2560_N640_TBL_X3 kernel_pf_moe_i8dn_K320_N2560_TBL_X3)
  # --x3-against q4gemm: the l0 pass's _X3 expert GEMMs (with their extra forms where kernels-extra/ builds them)
  add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_q4gemm_K2560_N640_SILU_SHX_X3
                   kernel_pf_moe_q4gemm_K2560_N640_SILU_TBL_SHX_X3 kernel_pf_moe_q4gemm_K320_N2560_X3
                   kernel_pf_moe_q4gemm_K320_N2560_TBL_X3)
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_i8gu_K2048_N1024_TBL kernel_pf_moe_i8dn_K512_N2048_TBL
                     kernel_pf_moe_i8gu_K2048_N512_TBL kernel_pf_moe_i8dn_K256_N2048_TBL
                     kernel_pf_moe_q4gemm_K2048_N1024_SILU_TBL_AIX
                     kernel_pf_moe_q4gemm_K2048_N512_SILU_TBL_AIX kernel_pf_moe_q4gemm_K2048_N1024_SILU_TBL_SHX
                     kernel_pf_moe_q4gemm_K2048_N512_SILU_TBL_SHX kernel_pf_moe_q4gemm_K512_N2048_TBL
                     kernel_pf_moe_q4gemm_K256_N2048_TBL)
  endif()
  # --q4m: the one-card expert GEMMs (_AIX gate||up, down) at a 4096-row chunk against their _CVT0 builds (the int4
  # conversion they replaced, pf_moe_q4gemm.cl Q4_CVT 0) - Flash-Next's, and Qwen4-35B-A3B's where its set is built
  set(_cvt0 "K2560_N1280_SILU_AIX K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=8"
            "K640_N2560 K=640 N=2560 EXPERTS=512")
  if("q4m" IN_LIST B70_Q4_SHAPES)
    list(APPEND _cvt0 "K2048_N1024_SILU_AIX K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=32"
                      "K512_N2048 K=512 N=2048 EXPERTS=256")
    # --tp-aix: a tp card's _AIX gate||up against the gather + _SHX
    add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_q4gemm_K2048_N512_SILU_AIX kernel_pf_moe_q4gemm_K2048_N512_SILU_SHX
                     kernel_q4_pf_moe_E256_T8_D2048_I512_L128 kernel_pf_moe_q4gemm_K256_N2048_CMB)
  endif()
  foreach(row ${_cvt0})
    separate_arguments(f UNIX_COMMAND "${row}")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(pf_moe_q4gemm_${_tag}_CVT0 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_moe_q4gemm.cl
                     DEFINES ${f} NODB=1 PF_W=2 PF_A=1 AK16=1 Q4_CVT=0 OPTIONS -cl-intel-256-GRF-per-thread)
    add_dependencies(qwen4exp_pf_glue_test kernel_pf_moe_q4gemm_${_tag}_CVT0 kernel_pf_moe_q4gemm_${_tag})
  endforeach()
  add_test(NAME qwen4exp_pf_glue_test COMMAND qwen4exp_pf_glue_test)
  # Qwen3.8's head and gates in the fp32-operand forms (--had-f32): its bf16 binaries and their _F32 / _F32_DUMP twins
  add_dependencies(qwen4exp_pf_glue_test kernel_pf_gated_head_OB kernel_pf_gated_head_PB kernel_pf_gated_head_GK8V24_OB
                   kernel_pf_attn kernel_pf_attn_Q12KV2 kernel_pf_attn_gate_kv8 kernel_pf_attn_gate_kv8_Q12KV2
                   kernel_pf_quant_had_K6144 kernel_pf_quant_had_K3072
                   kernel_pf_gated_head_OB_F32 kernel_pf_gated_head_PB_F32 kernel_pf_gated_head_GK8V24_OB_F32
                   kernel_pf_gated_head_OB_F32_DUMP kernel_pf_gated_head_PB_F32_DUMP
                   kernel_pf_gated_head_GK8V24_OB_F32_DUMP kernel_pf_attn_F32 kernel_pf_attn_F32_DUMP
                   kernel_pf_attn_Q12KV2_F32 kernel_pf_attn_Q12KV2_F32_DUMP kernel_pf_attn_gate_kv8_F32
                   kernel_pf_attn_gate_kv8_F32_DUMP kernel_pf_attn_gate_kv8_Q12KV2_F32
                   kernel_pf_attn_gate_kv8_Q12KV2_F32_DUMP)
  add_test(NAME qwen4exp_pf_glue_had_f32_test COMMAND qwen4exp_pf_glue_test --had-f32)
  set_tests_properties(qwen4exp_pf_glue_had_f32_test PROPERTIES LABELS "prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  set_tests_properties(qwen4exp_pf_glue_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the experts', the GDN head's and the attention gate's operands from fp32 (--fp32-ops) at the Qwen4 sets' shapes
  foreach(_k pf_moe_i8gu_K2048_N1024 pf_moe_i8gu_K2048_N512 pf_moe_i8gu_K2560_N1280 pf_moe_i8gu_K2560_N640
             pf_moe_i8gu_K2560_N640_X3)
    foreach(_t "" _TBL)
      string(REPLACE "_X3" "${_t}_X3" _v "${_k}")
      if(NOT _k MATCHES "_X3$")
        set(_v "${_k}${_t}")
      endif()
      foreach(_s "" _F32 _F32_DUMP)
        if(TARGET kernel_${_v}${_s})
          add_dependencies(qwen4exp_pf_glue_test kernel_${_v}${_s})
        endif()
      endforeach()
    endforeach()
  endforeach()
  foreach(_k q4_rot_x_quant_D2048 q4_rot_x_quant_D2560
             pf_gated_head_GK16V32_SIG_OB pf_gated_head_SIG_OB pf_gated_head_GK8V16_SIG_OB pf_gated_head_GK8V24_SIG_OB
             pf_attn_Q16KV2 pf_attn_Q8KV1 pf_attn pf_attn_Q12KV1 pf_attn_gate_kv8_Q16KV2 pf_attn_gate_kv8_Q8KV1
             pf_attn_gate_kv8 pf_attn_gate_kv8_Q12KV1)
    foreach(_s "" _PB _F32 _F32_DUMP _PB_F32)
      if(TARGET kernel_${_k}${_s})
        add_dependencies(qwen4exp_pf_glue_test kernel_${_k}${_s})
      endif()
    endforeach()
  endforeach()
  add_test(NAME qwen4exp_pf_glue_fp32_ops_test COMMAND qwen4exp_pf_glue_test --fp32-ops)
  set_tests_properties(qwen4exp_pf_glue_fp32_ops_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77
                       TIMEOUT 1800)
  add_test(NAME qwen4exp_pf_glue_moe_i8_x3_test COMMAND qwen4exp_pf_glue_test --moe-i8-x3)
  set_tests_properties(qwen4exp_pf_glue_moe_i8_x3_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77
                       TIMEOUT 1800)
  # the extra forms of the _X3 experts against the plain ones, bitwise (SKIP where kernels-extra/ has none)
  foreach(_f i8 q4gemm)
    add_test(NAME qwen4exp_pf_glue_x3_${_f}_against_test COMMAND qwen4exp_pf_glue_test --x3-against ${_f})
    set_tests_properties(qwen4exp_pf_glue_x3_${_f}_against_test PROPERTIES LABELS "qwen4exp;prefill"
                         SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endforeach()
  # the extra forms of the MoE glue (the sort's scatter, the routed gather, a tp card's combine) against the plain
  # binaries, bitwise at a block's edges (SKIP where kernels-extra/ has none); without --rows also 2048 and 4096, timed
  foreach(_k pf_moe_sort_mw_E512_T10 q4_pf_moe_E512_T10_D2560_I640_L256 q4_pf_moe_combine_tp_E512_T10_D2560
             pf_moe_sort_mw_E256_T8 q4_pf_moe_E256_T8_D2048_I512_L128 q4_pf_moe_combine_tp_E256_T8_D2048)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_pf_glue_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME qwen4exp_pf_glue_form_against_test COMMAND qwen4exp_pf_glue_test --glue-form-against --rows 1,37,63,64,65)
  set_tests_properties(qwen4exp_pf_glue_form_against_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77
                       TIMEOUT 1800)
  # the GDN walk (gdn_chunk_q4: front _PL, scan _OB, head _SIG_OB) against the plain forms, no checkpoint - state,
  # ring and y bitwise at one card's 16 / 48 heads and a tp card's 8 / 24, and the
  # walk on bf16 partials (_PB) against fp32 ones; `--time`
  # adds both forms' times for the three kernels at C 2048 and the builds' spills.
  add_executable(qwen4exp_pf_gdn_bundle_test kernels/qwen4exp_pf_gdn_bundle_test.cc)
  target_include_directories(qwen4exp_pf_gdn_bundle_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_gdn_bundle_test PRIVATE b70_qwen4exp_prefill b70_l0)
  b70_target_kernel_dir(qwen4exp_pf_gdn_bundle_test)
  add_dependencies(qwen4exp_pf_gdn_bundle_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS}
    kernel_pf_gdn_front kernel_pf_gdn_scan kernel_pf_gated_head_SIG kernel_pf_gdn_front_GK8V24 kernel_pf_gdn_scan_GK8V24
    kernel_pf_gated_head_GK8V24_SIG)
  add_test(NAME qwen4exp_pf_gdn_bundle_test COMMAND qwen4exp_pf_gdn_bundle_test)
  set_tests_properties(qwen4exp_pf_gdn_bundle_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  add_dependencies(qwen4exp_route_capture ${B70_Q4EXP_TP_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS})   # its tp mode
  # host misses of a row step across requests under tp (several requests' experts per layer, read once a step)
  add_executable(qwen4exp_union_miss ${CMAKE_SOURCE_DIR}/tools/probe/qwen4exp_union_miss.cc)
  b70_target_kernel_dir(qwen4exp_union_miss)
  target_include_directories(qwen4exp_union_miss PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_union_miss PRIVATE b70_qwen4exp_prefill b70_l0)
  add_dependencies(qwen4exp_union_miss ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS} ${B70_Q4EXP_TP_KERNELS}
    ${B70_Q4EXP_TP_PREFILL_KERNELS})
  # a lone request's MTP rounds by part on the engine b70-serve --max-num-seqs N runs (one card or tp)
  add_executable(qwen4exp_mtp_rounds ${CMAKE_SOURCE_DIR}/tools/probe/qwen4exp_mtp_rounds.cc)
  b70_target_kernel_dir(qwen4exp_mtp_rounds)
  target_include_directories(qwen4exp_mtp_rounds PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_mtp_rounds PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_l0)
  target_compile_options(qwen4exp_mtp_rounds PRIVATE -freflection)
  add_dependencies(qwen4exp_prefill_test ${B70_Q4EXP_TP_PREFILL_KERNELS})   # its gdn-pb mode's tp heads
  # one card, no checkpoint: out_proj / o_proj's send-folded gemv + the wired tp_sum bitwise the plain gemv +
  # tp_send + tp_sum, two sides on one device each writing the other's landing; M 1, and 2..4 with the MTP builds.
  set(_tpw_m 1)
  if(B70_MTP)
    list(APPEND _tpw_m 2 3 4)
  endif()
  # at the S4 split, and the S2 split's plain gemv as the judged control (--bench: the S2 fused pair and one
  # card's S4 gemv against the new)
  set(_tpw_kernels kernel_gemv_M1_K3072_N2560_S2_L0_TP kernel_tp_cross_M1_K2560_G20_S2_X_R0_sum_W64
    kernel_tp_cross_M1_K2560_G20_S2_X_R1_sum_W64 kernel_gemv_M1_K6144_N2560_S8_L0)
  foreach(MM IN LISTS _tpw_m)
    list(APPEND _tpw_kernels kernel_gemv_M${MM}_K3072_N2560_S4_L0 kernel_gemv_M${MM}_K3072_N2560_S4_L0_TP
      kernel_gemv_M${MM}_K3072_N2560_S2_L0)
    foreach(R 0 1)
      list(APPEND _tpw_kernels kernel_tp_cross_M${MM}_K2560_G20_S4_X_R${R}_sum kernel_tp_cross_M${MM}_K2560_G20_S4_X_R${R}_sum_W64)
    endforeach()
  endforeach()
  add_executable(qwen4exp_tp_wire_test kernels/qwen4exp_tp_wire_test.cc)
  target_include_directories(qwen4exp_tp_wire_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tp_wire_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(qwen4exp_tp_wire_test)
  add_dependencies(qwen4exp_tp_wire_test ${_tpw_kernels})
  if(TARGET kernel_gemv_M1_K6144_N2560_S4_L0)   # Kolibri's o_proj: --bench's one-card S4 control
    add_dependencies(qwen4exp_tp_wire_test kernel_gemv_M1_K6144_N2560_S4_L0)
  endif()
  add_test(NAME qwen4exp_tp_wire_test COMMAND qwen4exp_tp_wire_test ${_tpw_m})
  set_tests_properties(qwen4exp_tp_wire_test PROPERTIES LABELS "qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 600)
  # two cards, no checkpoint: the wide-form lists' MoE crossing as one launch (q4_moe_finish_mail) bitwise the
  # finish_part + tp_send + tp_sum + finish_sum it replaces, at q4m's and Flash-Next's widths (--bench: their timing;
# --stress <s>: the mailbox lists replayed for s seconds beside copies)
  add_executable(qwen4exp_tp_mail_test kernels/qwen4exp_tp_mail_test.cc)
  target_include_directories(qwen4exp_tp_mail_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tp_mail_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(qwen4exp_tp_mail_test)
  foreach(_mm 5 8 16)
    foreach(_k q4_moe_M${_mm}_E256_T8_D2048_I256_SH4_U_PL q4_moe_M${_mm}_E512_T10_D2560_I320_SH4_U_PL
               tp_cross_M${_mm}_K4096_G32_S1_X_R0_sum tp_cross_M${_mm}_K4096_G32_S1_X_R1_sum
               tp_cross_M${_mm}_K5120_G40_S1_X_R0_sum tp_cross_M${_mm}_K5120_G40_S1_X_R1_sum)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  foreach(_mm 1 4)
    foreach(_k q4_moe_M${_mm}_E256_T8_D2048_I256_SH4_TP_L q4_moe_M${_mm}_E512_T10_D2560_I320_SH4_TP_L
               q4_moe_M${_mm}_E256_T8_D2048_I256_SH4_TBL_TP_L_U_CPU q4_moe_M${_mm}_E512_T10_D2560_I320_SH4_TBL_TP_L_CPU
               q4_moe_M${_mm}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CPU)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  # the int3 rotation across the cut against the one-card rotation
  foreach(_k q4_rot_h_M1_I640 q4_rot_h_M1_I320_TP q4_rot_h_M4_I320_TP q4_rot_h_M16_I320_TP q4_rot_h_I320_TP_P
             q4_rot_h_quant_I320_TP_P)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME qwen4exp_tp_mail_test COMMAND qwen4exp_tp_mail_test)
  set_tests_properties(qwen4exp_tp_mail_test PROPERTIES LABELS "qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
