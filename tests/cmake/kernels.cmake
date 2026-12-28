# P3 is raw Level Zero/OpenCL C only: it requires a B70 and its kernels.
add_executable(dequant_test prefill/dequant_test.cc)
target_include_directories(dequant_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dequant_test PRIVATE b70_l0)
b70_target_kernel_dir(dequant_test)
add_dependencies(dequant_test
  kernel_pf_dequant_tile_K256_N64_L0_T0
  kernel_pf_dequant_tile_K256_N64_L0_T1
  kernel_pf_dequant_tile_K256_N64_L1_T0
  kernel_pf_dequant_tile_K256_N64_L1_T1)
add_test(NAME dequant_test COMMAND dequant_test)

# the slab dequant against the full one, every slab, production layouts.
add_executable(pf_dequant_slab_test prefill/pf_dequant_slab_test.cc)
target_include_directories(pf_dequant_slab_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_dequant_slab_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_dequant_slab_test)
add_dependencies(pf_dequant_slab_test
  kernel_pf_dequant_slab_K5120_N16384_L1 kernel_pf_dequant_slab_K6144_N5120_L0
  kernel_pf_dequant_slab_K5120_N34816_L0 kernel_pf_dequant_slab_K17408_N5120_L0
  kernel_pf_dequant_slab_K5120_N14336_L0
  kernel_pf_dequant_tile_K5120_N16384_L1_T0 kernel_pf_dequant_tile_K6144_N5120_L0_T0
  kernel_pf_dequant_tile_K5120_N34816_L0_T0 kernel_pf_dequant_tile_K17408_N5120_L0_T0
  kernel_pf_dequant_tile_K5120_N14336_L0_T0)
if(B70_TP AND "q4m" IN_LIST B70_Q4_SHAPES)   # the W8A16 export's layout-4 slabs on the tp card
  add_dependencies(pf_dequant_slab_test kernel_pf_dequant_slab_K2048_N6144_L4 kernel_pf_dequant_slab_K2048_N6144_L4_BS
    kernel_pf_dequant_slab_K2048_N2048_L4 kernel_pf_dequant_slab_K2048_N2048_L4_BS kernel_pf_int4_slab_K2048_N4608_L4)
  target_compile_definitions(pf_dequant_slab_test PRIVATE B70_Q4M_TP=1)
endif()
add_test(NAME pf_dequant_slab_test COMMAND pf_dequant_slab_test)
set_tests_properties(pf_dequant_slab_test PROPERTIES TIMEOUT 900)

# The runtime-`M`, S = 1 small kernels. Like
# dequant_test these are raw Level Zero and OpenCL C: they need a B70 and their
# own binaries, and carry no label. Each also loads the DECODE binary it must be bit-identical to at M = 1,
# which is why the dependency lists below name both sides.
#
# `tests/kernels` is on the include path because the prefill references are
# mostly a redirection to the decode ones (tests/prefill/pf_ref.h says why).
add_executable(pf_prep_test prefill/pf_prep_test.cc)
target_include_directories(pf_prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_prep_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_prep_test)
add_dependencies(pf_prep_test
  kernel_pf_embed_gather kernel_pf_res_fold_K5120_SP0_G20 kernel_pf_res_fold_K5120_SP1_G20
  kernel_pf_norm_finish_K5120_G20_W20 kernel_pf_silu_mul
  kernel_embed_gather_M1 kernel_prep_res_fold_M1_K5120_SP0_G20
  kernel_prep_res_fold_M1_K5120_SP1_G20 kernel_prep_norm_finish_M1_K5120_G20_W20
  kernel_prep_silu_mul_M1 kernel_pf_gemm_T0_SILU)
add_test(NAME pf_prep_test COMMAND pf_prep_test)

# The tensor-parallel prompt pass's residual fold and bf16 packing against the CPU, every byte.
add_executable(pf_tp_test prefill/pf_tp_test.cc)
target_include_directories(pf_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_tp_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_tp_test)
add_dependencies(pf_tp_test kernel_pf_tp_res_fold_K5120_G20)
add_test(NAME pf_tp_test COMMAND pf_tp_test)

# The residual fold + RMSNorm in one launch against the pair, every byte (Qwen3.8's 5120).
add_executable(pf_norm_fused_test prefill/pf_norm_fused_test.cc)
target_include_directories(pf_norm_fused_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_norm_fused_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_norm_fused_test)
add_dependencies(pf_norm_fused_test kernel_pf_res_fold_K5120_SP0_G20 kernel_pf_res_fold_K5120_SP1_G20
                 kernel_pf_norm_finish_K5120_G20_W20 kernel_pf_res_norm_K5120_SP0_G20 kernel_pf_res_norm_K5120_SP1_G20
                 kernel_pf_quant_had_K5120 kernel_pf_res_norm_quant_K5120_SP0_G20 kernel_pf_res_norm_quant_K5120_SP1_G20
                 kernel_pf_norm_finish_quant_K5120_G20)
# the fp32 forms (NORM_F32), their _DUMP binaries the byte checks read
add_dependencies(pf_norm_fused_test kernel_pf_res_norm_quant_K5120_SP0_G20_F32 kernel_pf_res_norm_quant_K5120_SP1_G20_F32
                 kernel_pf_res_norm_quant_K5120_SP0_G20_F32_X kernel_pf_res_norm_quant_K5120_SP1_G20_F32_X
                 kernel_pf_res_norm_quant_K5120_SP0_G20_F32_X_DUMP kernel_pf_res_norm_quant_K5120_SP1_G20_F32_X_DUMP
                 kernel_pf_norm_finish_quant_K5120_G20_F32 kernel_pf_norm_finish_quant_K5120_G20_F32_X
                 kernel_pf_norm_finish_quant_K5120_G20_F32_X_DUMP)
add_test(NAME pf_norm_fused_qwen_test COMMAND pf_norm_fused_test 5120)
set_tests_properties(pf_norm_fused_qwen_test PROPERTIES LABELS "prefill")
if(B70_MTP)   # the MTP head's prompt-pass forms (_Z, pf_mtp_front) against the launches they replace
  add_dependencies(pf_norm_fused_test kernel_pf_res_fold_K5120_SP1_G20_Z kernel_pf_res_norm_K5120_SP1_G20_Z
                   kernel_pf_embed_gather kernel_pf_norm_finish_K5120_G20_W20_X10240 kernel_pf_mtp_front_K5120_G20)
  add_test(NAME pf_norm_fused_mtp_qwen_test COMMAND pf_norm_fused_test 5120 mtp)
  set_tests_properties(pf_norm_fused_mtp_qwen_test PROPERTIES LABELS "prefill;mtp")
endif()

add_executable(pf_gemv_test prefill/pf_gemv_test.cc)
target_include_directories(pf_gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_gemv_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_gemv_test)
add_dependencies(pf_gemv_test kernel_pf_ab_proj kernel_gemv_bf16_M1_K5120_N128_C16_S16)
add_test(NAME pf_gemv_test COMMAND pf_gemv_test)

add_executable(pf_attn_test prefill/pf_attn_test.cc)
target_include_directories(pf_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_attn_test)
add_dependencies(pf_attn_test kernel_pf_gated_head kernel_pf_attn_prep
  kernel_prep_gated_head_M1 kernel_attn_prep_M1)
add_test(NAME pf_attn_test COMMAND pf_attn_test)

# The prompt pass's K / V writers deep in the cache (chunks from 65,280 to 131,072): each named build, one sub-group a
# (head, row), against its work-group form - its own command line plus PREP_SG=0, built here as `<name>_SG0` - and both
# against the host chain, bitwise; a name no line builds (its option off) is left out. One test a head shape.
add_executable(pf_attn_prep_sg_test prefill/pf_attn_prep_sg_test.cc)
target_include_directories(pf_attn_prep_sg_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/prefill)
target_link_libraries(pf_attn_prep_sg_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_attn_prep_sg_test)
function(b70_prep_sg_test TEST Q KV)
  set(_v)
  foreach(n IN LISTS ARGN)
    get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${n})
    if(NOT _a)
      continue()
    endif()
    if(NOT TARGET kernel_${n}_SG0)
      cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
      add_ocloc_kernel(${n}_SG0 SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} PREP_SG=0 OPTIONS ${P_OPTIONS}
                       INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
    endif()
    add_dependencies(pf_attn_prep_sg_test kernel_${n} kernel_${n}_SG0)
    list(APPEND _v ${n})
  endforeach()
  if(_v)
    add_test(NAME ${TEST} COMMAND pf_attn_prep_sg_test ${Q} ${KV} ${_v})
    set_tests_properties(${TEST} PROPERTIES LABELS prefill TIMEOUT 1800)
  endif()
endfunction()
set(_pg _PG${KV_PAGE})
# Qwen3.8-27B (and Qwen4-27B's 24 / 4) one card, Qwen3.8's tp card. In every list the _MR builds are the three Qwen
# models' target writers (their M-RoPE rows); the plain ones the MTP head's and the other models'.
b70_prep_sg_test(pf_attn_prep_sg_qwen_test 24 4 pf_attn_prep pf_attn_prep_q16 pf_attn_prep_q16_KVO pf_attn_prep_q16${_pg}
                 pf_attn_prep_kv8 pf_attn_prep_kv8_I8S pf_attn_prep_kv8${_pg} pf_attn_prep_kv8_I8S${_pg}
                 pf_attn_prep_q16_MR pf_attn_prep_q16_MR${_pg} pf_attn_prep_kv8_MR pf_attn_prep_kv8_I8S_MR
                 pf_attn_prep_kv8_MR${_pg} pf_attn_prep_kv8_I8S_MR${_pg})
b70_prep_sg_test(pf_attn_prep_sg_q12kv2_test 12 2 pf_attn_prep_q16_Q12KV2 pf_attn_prep_kv8_Q12KV2
                 pf_attn_prep_q16_Q12KV2_MR pf_attn_prep_kv8_Q12KV2_MR)
# Qwen4-35B-A3B one card (every writer it binds) and its tp card
b70_prep_sg_test(pf_attn_prep_sg_q16kv2_test 16 2 pf_attn_prep_q16_Q16KV2 pf_attn_prep_q16_Q16KV2_KVO
                 pf_attn_prep_q16_Q16KV2${_pg} pf_attn_prep_q16_Q16KV2_KVO${_pg} pf_attn_prep_kv8_Q16KV2
                 pf_attn_prep_kv8_Q16KV2_I8S pf_attn_prep_kv8_Q16KV2_KVO pf_attn_prep_kv8_Q16KV2${_pg}
                 pf_attn_prep_kv8_Q16KV2_I8S${_pg} pf_attn_prep_kv8_Q16KV2_KVO${_pg} pf_attn_prep_q16_Q16KV2_MR
                 pf_attn_prep_q16_Q16KV2_MR${_pg} pf_attn_prep_kv8_Q16KV2_MR pf_attn_prep_kv8_Q16KV2_MR_I8S
                 pf_attn_prep_kv8_Q16KV2_MR${_pg} pf_attn_prep_kv8_Q16KV2_MR_I8S${_pg})
b70_prep_sg_test(pf_attn_prep_sg_q8kv1_test 8 1 pf_attn_prep_q16_Q8KV1 pf_attn_prep_kv8_Q8KV1 pf_attn_prep_q16_Q8KV1_MR
                 pf_attn_prep_kv8_Q8KV1_MR)
# Qwen3.8-Flash-Next two cards and its tp card
b70_prep_sg_test(pf_attn_prep_sg_q24kv2_test 24 2 pf_attn_prep_q16_Q24KV2 pf_attn_prep_kv8_Q24KV2
                 pf_attn_prep_q16_Q24KV2_MR pf_attn_prep_kv8_Q24KV2_MR)
b70_prep_sg_test(pf_attn_prep_sg_q12kv1_test 12 1 pf_attn_prep_q16_Q12KV1 pf_attn_prep_kv8_Q12KV1
                 pf_attn_prep_q16_Q12KV1_MR pf_attn_prep_kv8_Q12KV1_MR)

# gdn_chunk's kernels. These drive the prefill execution
# context. No checkpoint - one synthetic GDN layer.
add_executable(gdn_conv_test prefill/gdn_conv_test.cc)
target_include_directories(gdn_conv_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_conv_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_conv_test)
add_dependencies(gdn_conv_test kernel_pf_gdn_conv)
add_test(NAME gdn_conv_test COMMAND gdn_conv_test)
set_tests_properties(gdn_conv_test PROPERTIES TIMEOUT 1800)

add_executable(gdn_wy_test prefill/gdn_wy_test.cc)
target_include_directories(gdn_wy_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_wy_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_wy_test)
add_dependencies(gdn_wy_test kernel_pf_gdn_wy)
add_test(NAME gdn_wy_test COMMAND gdn_wy_test)
set_tests_properties(gdn_wy_test PROPERTIES TIMEOUT 1800)

# gdn_chunk end to end. It links b70_runtime for PrefillScratch (2.264 GB of
# device scratch, the production allocation) and drives decode's own
# gdn_step_M1 / prep_gated_head_M1 as the self-consistency oracle.
add_executable(gdn_chunk_test prefill/gdn_chunk_test.cc)
target_include_directories(gdn_chunk_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_chunk_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(gdn_chunk_test)
add_dependencies(gdn_chunk_test kernel_pf_gdn_conv kernel_pf_gdn_wy kernel_pf_gdn_scan kernel_pf_gdn_front_PL kernel_pf_gdn_scan_OB kernel_pf_gated_head_OB kernel_pf_gdn_wy_WB kernel_pf_gdn_intra
  kernel_pf_gdn_front_PB kernel_pf_gated_head_PB
  kernel_pf_gated_head kernel_gdn_step_M1 kernel_prep_gated_head_M1)
add_test(NAME gdn_chunk_test COMMAND gdn_chunk_test)
set_tests_properties(gdn_chunk_test PROPERTIES TIMEOUT 1800)
# The walk binds the SPLIT scan and the vector solve (gdn.cc). These rows fail if
# another entry is bound. The solve row observes
# `KernelCache::kernels()` rather than the output: the register entry (still compiled, graded
# by gdn_wy_test) is bit-identical by construction.
add_test(NAME gdn_scan_default_dispatch_test COMMAND gdn_chunk_test --dispatch-split)
add_test(NAME gdn_solve_default_dispatch_test COMMAND gdn_chunk_test --dispatch-solve-vector)
# the 4096-position bars as ONE call at chunk cap 4096 (--chunk-cap, tests/chunk_cap_arg.h).
add_test(NAME gdn_chunk_cap4096_test COMMAND gdn_chunk_test --chunk-cap 4096)
set_tests_properties(gdn_chunk_cap4096_test PROPERTIES TIMEOUT 1800)

# The composed attention, end to end against decode's own
# reference. No checkpoint -- one synthetic FA layer over a synthetic cache. The host
# reference is the expensive half (attn_ref::decode walks every block of a
# 4352-position cache twice, once per q dtype), hence the timeout.
add_executable(attn_chunk_test prefill/attn_chunk_test.cc)
target_include_directories(attn_chunk_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(attn_chunk_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(attn_chunk_test)
add_dependencies(attn_chunk_test kernel_pf_attn kernel_pf_attn_prep_q16 kernel_pf_flash_attn kernel_pf_flash_attn_pair_FOLD
                 kernel_pf_flash_attn_PG2048_FOLD kernel_pf_gemm_T0 kernel_pf_gemm_T1)
add_test(NAME attn_chunk_test COMMAND attn_chunk_test)
set_tests_properties(attn_chunk_test PROPERTIES TIMEOUT 3600)
if(B70_MTP)   # attn_prep over the kv heads only (the MTP head's prompt pass), bitwise the full grid's K / V
  add_executable(pf_attn_prep_kvo_test prefill/pf_attn_prep_kvo_test.cc)
  target_include_directories(pf_attn_prep_kvo_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                             ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/prefill)
  target_link_libraries(pf_attn_prep_kvo_test PRIVATE b70_l0)
  b70_target_kernel_dir(pf_attn_prep_kvo_test)
  add_dependencies(pf_attn_prep_kvo_test kernel_pf_attn_prep_q16 kernel_pf_attn_prep_q16_KVO)
  add_test(NAME pf_attn_prep_kvo_qwen_test COMMAND pf_attn_prep_kvo_test 24 4)
  set_tests_properties(pf_attn_prep_kvo_qwen_test PROPERTIES LABELS "prefill;mtp")
endif()

# The scan-only arithmetic discriminator is direct Level Zero/OpenCL C, so it
# must run in both configurations.  The fixtures make removal of either BF16
# low chain observable without re-implementing the scan.
add_executable(gdn_scan_split_test prefill/gdn_scan_split_test.cc)
target_include_directories(gdn_scan_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_scan_split_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_scan_split_test)
add_dependencies(gdn_scan_split_test kernel_pf_gdn_scan)
add_test(NAME gdn_scan_split_test COMMAND gdn_scan_split_test)
set_tests_properties(gdn_scan_split_test PROPERTIES TIMEOUT 1800)


b70_unit_test(int4_test kernels/int4_test.cc)

# The kernel directory lookup (src/kernels/kernel_dir.cc): compiled-in path first, <executable>/../kernels in an
# extracted release tarball, a plain sentence naming both when neither exists. Host only.
b70_unit_test(kernel_dir_test kernels/kernel_dir_test.cc b70_kernel_dir)

# the small-M GEMM's fp64 reference and gemv's fp32 host twin. Host only.
add_executable(gemm_sm_ref_test kernels/gemm_sm_ref_test.cc)
target_include_directories(gemm_sm_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME gemm_sm_ref_test COMMAND gemm_sm_ref_test)

# the production small-M GEMM. gemm_sm_names_test (host): kernels::kSmallMTuning against the CMake
# block's binaries. gemm_sm_test (device): N2 against fp64 and gemv, N3 property R, every row at every built M.
get_property(B70_GEMM_SM_KERNELS GLOBAL PROPERTY B70_GEMM_SM_KERNELS)
get_property(B70_GEMM_SM_CONSUMERS GLOBAL PROPERTY B70_GEMM_SM_CONSUMERS)
get_property(B70_GEMM_SM_NX_KERNELS GLOBAL PROPERTY B70_GEMM_SM_NX_KERNELS)
if(B70_MTP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  add_executable(gemm_sm_names_test kernels/gemm_sm_names_test.cc)
  target_include_directories(gemm_sm_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(gemm_sm_names_test)
  add_test(NAME gemm_sm_names_test COMMAND gemm_sm_names_test ${B70_GEMM_SM_KERNELS} -- ${B70_GEMM_SM_CONSUMERS} --
           ${B70_GEMM_SM_NX_KERNELS})

  # The capture rule (runtime/gemv_kind.h): M = 1 on gemv for every list, M >= 2 on gemm_sm, the override.
  add_executable(gemv_kind_test runtime/gemv_kind_test.cc)
  target_include_directories(gemv_kind_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(gemv_kind_test PRIVATE b70_model)
  b70_target_kernel_dir(gemv_kind_test)
  add_test(NAME gemv_kind_test COMMAND gemv_kind_test)

  add_executable(gemm_sm_test kernels/gemm_sm_test.cc)
  target_include_directories(gemm_sm_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(gemm_sm_test PRIVATE b70_l0)
  b70_target_kernel_dir(gemm_sm_test)
  add_dependencies(gemm_sm_test ${B70_GEMM_SM_KERNELS})
  get_property(_pi8h GLOBAL PROPERTY B70_PI8H_KERNELS)   # the head rows' n-major twins
  add_dependencies(gemm_sm_test ${_pi8h})
  add_test(NAME gemm_sm_test COMMAND gemm_sm_test)
  set_tests_properties(gemm_sm_test PROPERTIES TIMEOUT 1800)

  # gemm_sm_norm_test (device): the builds with the residual norm in the activation load bitwise the fold + finish +
  # linear (+ SiLU) they replace, every row at every built M up to 16; --bench the site's time both ways.
  add_executable(gemm_sm_norm_test kernels/gemm_sm_norm_test.cc)
  target_include_directories(gemm_sm_norm_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(gemm_sm_norm_test PRIVATE b70_l0)
  b70_target_kernel_dir(gemm_sm_norm_test)
  add_dependencies(gemm_sm_norm_test ${B70_GEMM_SM_KERNELS} ${B70_GEMM_SM_NX_KERNELS} ${B70_GEMM_SM_CONSUMERS})
  foreach(MM 1 2 3 4 5 6 7 8 16)
    add_dependencies(gemm_sm_norm_test kernel_prep_res_fold_M${MM}_K5120_SP4_G20 kernel_prep_norm_finish_M${MM}_K5120_G20_W20)
  endforeach()
  add_test(NAME gemm_sm_norm_test COMMAND gemm_sm_norm_test)
  set_tests_properties(gemm_sm_norm_test PROPERTIES TIMEOUT 600)
endif()

# the verify attention's fp64 reference at M rows (bf16 and int8 KV) and
# v2's block view. Host only.
add_executable(attn_verify_ref_test kernels/attn_verify_ref_test.cc)
target_include_directories(attn_verify_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME attn_verify_ref_test COMMAND attn_verify_ref_test)

# the capture's verify-attention rule (runtime/verify_attn.h), host only; the built
# attn_verify_dpas names are its arguments (every (M, KV form) the rule can bind must be on a CMake line).
set(_vattn_built)
foreach(MM 2 3 4 5 6 7 8 16 32 64)   # 16: wide list; 32 / 64: deep lists
  foreach(SFX "" _KV8 _Q12KV2 _Q12KV2_KV8 _Q16KV2)   # the per-card 12 / 2 builds; 16 / 2 (q4m)
    if(TARGET kernel_attn_verify_dpas_M${MM}_T32${SFX})
      list(APPEND _vattn_built attn_verify_dpas_M${MM}_T32${SFX})
    endif()
  endforeach()
endforeach()
# the 8-row lists' 8 key blocks (runtime::verify_attn_blocks), unpaged and paged, with their reduce; a tp card's walk
# split over two work-groups (kernels::attn_verify_slice_wgs, _SW2)
foreach(SFX "" _KV8 _Q12KV2 _Q12KV2_KV8 _Q12KV2_SW2 _Q12KV2_KV8_SW2 _PG${KV_PAGE} _KV8_PG${KV_PAGE})
  foreach(K attn_verify_dpas attn_v2)
    if(TARGET kernel_${K}_M8_T8${SFX})
      list(APPEND _vattn_built ${K}_M8_T8${SFX})
    endif()
  endforeach()
endforeach()
# one sequence's one form (runtime::one_form_attn): the pool's key blocks at every M, unpaged
foreach(MM 1 2 3 4 5 6 7 8 16 32 64)
  foreach(SFX "" _KV8)
    foreach(K attn_verify_dpas attn_v2)
      if(TARGET kernel_${K}_M${MM}_T8${SFX})
        list(APPEND _vattn_built ${K}_M${MM}_T8${SFX})
      endif()
    endforeach()
  endforeach()
endforeach()
add_executable(verify_attn_test runtime/verify_attn_test.cc)
target_include_directories(verify_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(verify_attn_test PRIVATE b70_model)
b70_target_kernel_dir(verify_attn_test)
add_test(NAME verify_attn_test COMMAND verify_attn_test ${_vattn_built})

# the production attn_verify_dpas binaries + v2's reduce on the card - N1, property R,
# against v2 at M = 1. Part S always; part D on capture when B70_VERIFY_ATTN_DUMP names it.
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(B70_VERIFY_ATTN_DUMP "" CACHE PATH "the verify-attention capture")
  if(NOT B70_VERIFY_ATTN_DUMP AND DEFINED ENV{B70_DATA})
    set(B70_VERIFY_ATTN_DUMP "$ENV{B70_DATA}/logs/spec28c/vattn-dump" CACHE PATH "the verify-attention capture" FORCE)
  endif()
  add_executable(attn_verify_dpas_test kernels/attn_verify_dpas_test.cc)
  target_include_directories(attn_verify_dpas_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                             ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(attn_verify_dpas_test PRIVATE b70_l0)
  b70_target_kernel_dir(attn_verify_dpas_test)
  set(_vdpas_deps)
  foreach(MM 2 3 4 5 6 7 8)
    list(APPEND _vdpas_deps kernel_attn_verify_dpas_M${MM}_T32 kernel_attn_v2_M${MM}_T32)
  endforeach()
  foreach(MM 2 3 4 5 6 7 8)
    list(APPEND _vdpas_deps kernel_attn_verify_dpas_M${MM}_T32_KV8 kernel_attn_v2_M${MM}_T32_KV8)
  endforeach()
  add_dependencies(attn_verify_dpas_test ${_vdpas_deps} kernel_attn_v2_M1_T32 kernel_attn_v2_M1_T32_KV8)
  add_test(NAME attn_verify_dpas_test COMMAND attn_verify_dpas_test ${B70_VERIFY_ATTN_DUMP})
  set_tests_properties(attn_verify_dpas_test PROPERTIES TIMEOUT 3600)
  add_test(NAME attn_verify_dpas_kv8_m8_test COMMAND attn_verify_dpas_test --kv8-m8)
  set_tests_properties(attn_verify_dpas_kv8_m8_test PROPERTIES LABELS "kv8;dflash" TIMEOUT 300)
endif()

# The production attn_verify_dpas[_kv8] against its frozen copy (kernels/attn_verify_control.cl:
# the source with its settings and options, hardcoded here so a change of one shows up as a mismatch), every partial and
# reduced word, bf16 and int8 at M = 2..8 (2..4 without B70_VERIFY_M8).
if(B70_VERIFY_DPAS AND B70_MTP AND B70_KV8)
  set(_vctl_m 2 3 4)
  if(B70_VERIFY_M8)
    list(APPEND _vctl_m 5 6 7 8)
  endif()
  set(_vctl_deps)
  foreach(MM ${_vctl_m})
    foreach(_kv 0 1)
      set(_sfx "")
      if(_kv)
        set(_sfx _KV8)
      endif()
      add_ocloc_kernel(attn_verify_control_M${MM}${_sfx} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/attn_verify_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1 KV8=${_kv}
        OPTIONS -cl-intel-256-GRF-per-thread)
      list(APPEND _vctl_deps kernel_attn_verify_control_M${MM}${_sfx} kernel_attn_verify_dpas_M${MM}_T32${_sfx}
                             kernel_attn_v2_M${MM}_T32${_sfx})
    endforeach()
  endforeach()
  if(B70_VERIFY_M8)   # the 16-row line (KS 1 DSPLIT 128) against the same frozen copy
    add_ocloc_kernel(attn_verify_control_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/attn_verify_control.cl
      DEFINES CTRL_POS=0 CTRL_NACT=1 M=16 TGT=32 KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1 KV8=0
      OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND _vctl_deps kernel_attn_verify_control_M16 kernel_attn_verify_dpas_M16_T32 kernel_attn_v2_M16_T32)
  endif()
  add_executable(attn_verify_bitwise_test kernels/attn_verify_bitwise_test.cc)
  target_include_directories(attn_verify_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(attn_verify_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(attn_verify_bitwise_test)
  add_dependencies(attn_verify_bitwise_test ${_vctl_deps})
  if(B70_VERIFY_M8)
    target_compile_definitions(attn_verify_bitwise_test PRIVATE B70_VERIFY_TEST_M8=1)
  endif()
  add_test(NAME attn_verify_bitwise_test COMMAND attn_verify_bitwise_test)
  set_tests_properties(attn_verify_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 900)
endif()

# a tp card's 8-row DPAS attention with its key slices over two work-groups and their merge (the _SW2 binaries the
# lists bind) against the one-work-group build, every partial and reduced word, bf16 and int8, unpaged and paged; one
# card. --bench times the two at 4k and 32k keys.
if(B70_TP AND B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(attn_slice_wg_test kernels/attn_slice_wg_test.cc)
  target_include_directories(attn_slice_wg_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(attn_slice_wg_test PRIVATE b70_l0)
  b70_target_kernel_dir(attn_slice_wg_test)
  set(_sw_deps)
  foreach(KV "" _KV8)
    foreach(PG "" _PG${KV_PAGE})
      list(APPEND _sw_deps kernel_attn_verify_dpas_M8_T8_Q12KV2${KV}${PG} kernel_attn_verify_dpas_M8_T8_Q12KV2${KV}_SW2${PG}
                           kernel_attn_v2_M8_T8_Q12KV2${KV}${PG})
    endforeach()
  endforeach()
  foreach(KV "" _KV8)   # the 5..7-row lists against the 8-row one
    foreach(MM 5 6 7 8)
      foreach(TT T8 T32)
        list(APPEND _sw_deps kernel_attn_verify_dpas_M${MM}_${TT}_Q12KV2${KV} kernel_attn_v2_M${MM}_${TT}_Q12KV2${KV})
      endforeach()
      list(APPEND _sw_deps kernel_attn_verify_dpas_M${MM}_T8_Q12KV2${KV}_PG${KV_PAGE} kernel_attn_v2_M${MM}_T8_Q12KV2${KV}_PG${KV_PAGE})
    endforeach()
  endforeach()
  add_dependencies(attn_slice_wg_test ${_sw_deps})
  add_test(NAME attn_slice_wg_test COMMAND attn_slice_wg_test)
  set_tests_properties(attn_slice_wg_test PROPERTIES LABELS "kv8;tp" TIMEOUT 900)
endif()

# the 16-row list's draft-tree attention (attn_prep_M16_TREE, attn_verify_dpas_M16_T8_TREE) against the one form's
# 16-row binaries: a chain bit for bit, a row's ancestors alone reach it, a row equal to its path's chain (ulps printed)
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8)
  add_executable(attn_tree_test kernels/attn_tree_test.cc)
  target_include_directories(attn_tree_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(attn_tree_test PRIVATE b70_l0)
  b70_target_kernel_dir(attn_tree_test)
  add_dependencies(attn_tree_test kernel_attn_verify_dpas_M16_T8 kernel_attn_verify_dpas_M16_T8_TREE
                   kernel_attn_v2_M16_T8 kernel_attn_v2_M16_T8_TREE kernel_attn_prep_M16 kernel_attn_prep_M16_TREE)
  add_test(NAME attn_tree_test COMMAND attn_tree_test)
  set_tests_properties(attn_tree_test PROPERTIES TIMEOUT 600)
endif()

add_executable(gemv_test kernels/gemv_test.cc)
target_include_directories(gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_test)
add_dependencies(gemv_test
  kernel_gemv_control_M1_K6144_N5120_S4_L0
  kernel_gemv_M1_K6144_N5120_S4_L0 kernel_gemv_M1_K5120_N14336_S2_L0
  kernel_gemv_M1_K5120_N16384_S1_L1 kernel_gemv_M1_K5120_N34816_S8_L0
  kernel_gemv_M1_K17408_N5120_S4_L0 kernel_gemv_M2_K6144_N5120_S1_L0)
if(B70_TP AND B70_Q4EXP)   # the tp cards' qkv||z (_KS4)
  add_dependencies(gemv_test kernel_gemv_M1_K5120_N8192_S1_L1_KS4 kernel_gemv_M1_K2560_N8192_S1_L0_KS4)
endif()
add_test(NAME gemv_test COMMAND gemv_test)
# Muse Glimmer 1.5's decode linears in both weight forms on the card: checked against a double reference and timed.
add_executable(muse_gemv_test kernels/muse_gemv_test.cc)
target_include_directories(muse_gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(muse_gemv_test PRIVATE b70_l0 b70_muse_loader)
b70_target_kernel_dir(muse_gemv_test)
add_dependencies(muse_gemv_test ${B70_MUSE_GEMV_KERNELS})
add_test(NAME muse_gemv_test COMMAND muse_gemv_test)
set_tests_properties(muse_gemv_test PROPERTIES LABELS muse_gpu)
# muse_sm_fq4 (every decode, verify and drafter linear): a row's bits at every row count and in both binaries of a
# shape, and each row against a host reference of the format.
add_executable(muse_sm_fq4_test kernels/muse_sm_fq4_test.cc)
target_include_directories(muse_sm_fq4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_sm_fq4_test PRIVATE b70_l0 b70_muse_loader)
b70_target_kernel_dir(muse_sm_fq4_test)
add_dependencies(muse_sm_fq4_test kernel_muse_sm_fq4 kernel_muse_sm_fq4_M8 kernel_muse_sm_fq4_KS3_M8
                 kernel_muse_sm_fq4_KS3_M16)
add_test(NAME muse_sm_fq4_test COMMAND muse_sm_fq4_test)
set_tests_properties(muse_sm_fq4_test PROPERTIES LABELS muse_gpu)
# muse_prep.cl's kernels against their chains on the host, both layer kinds.
add_executable(muse_prep_test kernels/muse_prep_test.cc)
target_include_directories(muse_prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_prep_test PRIVATE b70_l0)
b70_target_kernel_dir(muse_prep_test)
add_dependencies(muse_prep_test kernel_muse_prep_M1_W2048_R8192 kernel_muse_prep_M1_W0
                 kernel_muse_prep_M4096_I8 kernel_muse_pf_gemm_fq4_A8_B1_S4 kernel_muse_pf_gemm_w4a8_RG8
                 kernel_pf_gemm_T0_B16)
add_test(NAME muse_prep_test COMMAND muse_prep_test)
set_tests_properties(muse_prep_test PROPERTIES LABELS muse_gpu)
# Its decode attention (muse/muse_attn.cl at 32 / 2 heads) against a double softmax: the window wrapping the ring,
# not yet full, and a global layer.
add_executable(muse_attn_test kernels/muse_attn_test.cc)
target_include_directories(muse_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(muse_attn_test)
add_dependencies(muse_attn_test kernel_muse_attn_M1_T34_Q32KV2_W2048_R8192 kernel_muse_attn_M1_T128_Q32KV2_F
                 kernel_muse_attn_M2_T128_Q32KV2_F kernel_muse_attn_M4_T128_Q32KV2_F kernel_muse_attn_M8_T128_Q32KV2_F
                 kernel_muse_attn_M16_T128_Q32KV2_F kernel_muse_attn_M1_T128_Q16KV1_F kernel_muse_attn_M2_T128_Q16KV1_F
                 kernel_muse_attn_M4_T128_Q16KV1_F kernel_muse_attn_M8_T128_Q16KV1_F kernel_muse_attn_M16_T128_Q16KV1_F
                 kernel_muse_pf_attn_Q32KV2_W2048_R8192
                 kernel_muse_pf_attn_Q32KV2_F kernel_muse_pf_attn_Q32KV2_F_SPLIT kernel_muse_prep_M1_W2048_R8192)
add_test(NAME muse_attn_test COMMAND muse_attn_test)
set_tests_properties(muse_attn_test PROPERTIES LABELS muse_gpu)
# Muse Glimmer 1.5's kernels one at a time against the model's definition (kernels/muse_kref.h: tools/oracle/muse_ref.py's
# qat recipe and common/fq4.h on the host), on inputs whose result does not depend on a sum's order, so bit for bit:
# the row kernels of the step, the verify lists and the prompt pass; the linears; attention; the two cards' crossings
# with the host as the peer; the drafter's entries; the vision tower's. One card, no checkpoint.
set(_muse_exact_step_kernels)
foreach(_m 1 2 4 8 16)
  list(APPEND _muse_exact_step_kernels kernel_muse_prep_M${_m}_W2048_R8192 kernel_muse_prep_M${_m}_W0
       kernel_muse_prep_M${_m}_W2048_R8192_TP kernel_muse_prep_M${_m}_W0_TP)
endforeach()
set(_muse_exact_attn_kernels)
foreach(_m 1 2 4 8 16)
  list(APPEND _muse_exact_attn_kernels kernel_muse_attn_M${_m}_T34_Q32KV2_W2048_R8192
       kernel_muse_attn_M${_m}_T128_Q32KV2_F kernel_muse_attn_M${_m}_T34_Q16KV1_W2048_R8192
       kernel_muse_attn_M${_m}_T128_Q16KV1_F kernel_muse_prep_M${_m}_W2048_R8192
       kernel_muse_prep_M${_m}_W2048_R8192_TP)
endforeach()
set(_muse_exact_prompt_kernels kernel_muse_prep_M4096_W2048_R8192 kernel_muse_prep_M4096_W0 kernel_muse_prep_M4096_I8
    kernel_muse_prep_M4096_W2048_R8192_TP kernel_muse_prep_M4096_W0_TP kernel_muse_prep_M4096_I8_TP)
# The global layers' cache kernels, flat and on the pool, at the other register count too (test only): the attention
# ships at 256 registers a thread, the row kernels at 128.
set(_muse_exact_pool_kernels ${B70_MUSE_POOL_KERNELS})
function(_muse_regs_twin NAME REGS)
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(${NAME}_G${REGS} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES}
                   OPTIONS -cl-intel-${REGS}-GRF-per-thread)
endfunction()
foreach(_m 1 2 4 8 16 4096)
  foreach(_v muse_prep_M${_m}_W0 muse_prep_M${_m}_W0_TP)
    foreach(_p "" _PG${KV_PAGE})
      _muse_regs_twin(${_v}${_p} 256)
      list(APPEND _muse_exact_pool_kernels kernel_${_v}${_p}_G256)
    endforeach()
  endforeach()
  if(_m LESS_EQUAL 16)
    foreach(_v muse_attn_M${_m}_T128_Q32KV2_F muse_attn_M${_m}_T128_Q16KV1_F)
      foreach(_p "" _PG${KV_PAGE})
        _muse_regs_twin(${_v}${_p} 128)
        list(APPEND _muse_exact_pool_kernels kernel_${_v}${_p}_G128)
      endforeach()
    endforeach()
  endif()
endforeach()
foreach(_t rows linear attn tp df vis)
  add_executable(muse_${_t}_exact_test kernels/muse_${_t}_exact_test.cc)
  target_include_directories(muse_${_t}_exact_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse_${_t}_exact_test PRIVATE b70_l0)
  b70_target_kernel_dir(muse_${_t}_exact_test)
  add_test(NAME muse_${_t}_exact_test COMMAND muse_${_t}_exact_test)
  set_tests_properties(muse_${_t}_exact_test PROPERTIES LABELS muse_gpu)
endforeach()
add_dependencies(muse_rows_exact_test ${_muse_exact_step_kernels} ${_muse_exact_prompt_kernels}
                 ${_muse_exact_pool_kernels})
target_link_libraries(muse_linear_exact_test PRIVATE b70_muse_loader)
add_dependencies(muse_linear_exact_test kernel_muse_sm_fq4 kernel_muse_sm_fq4_M8 kernel_muse_sm_fq4_KS3_M8
                 kernel_muse_sm_fq4_KS3_M16 kernel_muse_pf_gemm_fq4_A8_B1_S4 kernel_muse_pf_gemm_w4a8_RG8
                 kernel_muse_prep_M4096_W2048_R8192 kernel_muse_prep_M4096_W2048_R8192_TP)
add_dependencies(muse_attn_exact_test ${_muse_exact_attn_kernels} ${_muse_exact_pool_kernels} kernel_muse_prep_M4096_W0
                 kernel_muse_prep_M4096_W0_TP kernel_muse_pf_attn_Q32KV2_W2048_R8192 kernel_muse_pf_attn_Q32KV2_F
                 kernel_muse_pf_attn_Q32KV2_F_SPLIT kernel_muse_pf_attn_Q16KV1_W2048_R8192
                 kernel_muse_pf_attn_Q16KV1_F kernel_muse_pf_attn_Q16KV1_F_SPLIT)
add_dependencies(muse_tp_exact_test ${_muse_exact_step_kernels} kernel_muse_prep_M1_W2048_R8192_TP kernel_muse_prep_M2_W2048_R8192_TP
                 kernel_muse_prep_M4_W2048_R8192_TP kernel_muse_prep_M8_W2048_R8192_TP
                 kernel_muse_prep_M16_W2048_R8192_TP kernel_muse_prep_M4096_W2048_R8192_TP
                 kernel_muse_prep_M4096_I8_TP kernel_muse_tp_argmax_B0 kernel_muse_tp_argmax_B101024
                 kernel_muse_tp_argmax_W16_B0 kernel_muse_tp_argmax_W16_B101024)
add_dependencies(muse_df_exact_test kernel_muse_df_embed kernel_muse_df_embed_TP kernel_muse_df_topk
                 kernel_muse_df_topk_B0 kernel_muse_df_topk_B101024 kernel_muse_df_select_M16
                 kernel_muse_df_prep_M16 kernel_muse_df_prep_M16_TP)
add_dependencies(muse_vis_exact_test kernel_vis_muse kernel_vis_ln_1536 kernel_vis_epi_resid kernel_vis_epi_gelu_erf
                 kernel_vis_flash_attn_hd96 kernel_muse_argmax_stage1_M1 kernel_muse_argmax_stage2
                 kernel_muse_argmax_stage2_W16 kernel_pf_gemm_T0_B16_RG8)
# The whole model on one card (runtime::muse::MuseEngine): run by hand with the checkpoint and a prompt's ids.
add_executable(muse_decode_test runtime/muse_decode_test.cc)
target_include_directories(muse_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_decode_test PRIVATE b70_muse_runtime)
set(B70_MUSE_ENGINE_KERNELS ${B70_MUSE_GEMV_KERNELS} ${B70_MUSE_POOL_KERNELS} kernel_muse_sm_fq4 kernel_muse_sm_fq4_M8
  kernel_muse_sm_fq4_KS3_M8 kernel_muse_sm_fq4_KS3_M16 kernel_muse_argmax_stage2_W16
  kernel_muse_prep_M1_W2048_R8192 kernel_muse_prep_M1_W0
  kernel_muse_attn_M1_T34_Q32KV2_W2048_R8192 kernel_muse_attn_M1_T128_Q32KV2_F kernel_muse_argmax_stage1_M1
  kernel_muse_argmax_stage2 kernel_muse_prep_M4096_W2048_R8192 kernel_muse_prep_M4096_W0 kernel_muse_prep_M4096_I8
  kernel_muse_pf_attn_Q32KV2_W2048_R8192 kernel_muse_pf_attn_Q32KV2_F kernel_muse_pf_attn_Q32KV2_F_SPLIT
  kernel_pf_gemm_T0_B16
  kernel_pf_gemm_T0_B16_RG8 kernel_muse_pf_gemm_fq4_A8_B1_S4 kernel_muse_pf_gemm_w4a8_RG8)
add_dependencies(muse_decode_test ${B70_MUSE_ENGINE_KERNELS})

add_executable(gemv_bf16_test kernels/gemv_bf16_test.cc)
target_include_directories(gemv_bf16_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_bf16_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_bf16_test)
# Both a||b tilings: the test runs the `{64, 1}` build and the retiled one the
# runtime binds over one set of inputs, and holds each - and their difference -
# to the reference tolerance (the retiled a||b reorders the sum).
add_dependencies(gemv_bf16_test kernel_gemv_bf16_M1_K5120_N128
  kernel_gemv_bf16_M1_K5120_N128_C16_S16 kernel_gemv_bf16_M1_K5120_N248320)
# The verify rows on the DPAS: the 2..8-row and ROWG builds against the one-row ones.
if(B70_MTP AND B70_VERIFY_M8)
  foreach(_kn K5120_N128_C16_S16 K10240_N5120 K5120_N14336)
    foreach(_m 1 2 3 4 5 6 7 8)
      add_dependencies(gemv_bf16_test kernel_gemv_bf16_M${_m}_${_kn})
    endforeach()
    add_dependencies(gemv_bf16_test kernel_gemv_bf16_M8_${_kn}_RG)
  endforeach()
endif()
# The Qwen4 family's 16-row builds and their ROWG groups (the scalar chain).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(_kn K2048_N128_C16_S16:2 K2048_N272_C16_S16:4 K2048_N640_C16_S16:8 K2048_N9216:8 K2560_N128_C16_S16:2
              K2560_N528_C16_S16:8 K2560_N640_C16_S16:8 K2560_N13312:8)
    string(REPLACE ":" ";" _kn ${_kn})
    list(GET _kn 0 _n)
    list(GET _kn 1 _g)
    add_dependencies(gemv_bf16_test kernel_gemv_bf16_M16_${_n} kernel_gemv_bf16_M${_g}_${_n}_RGS)
  endforeach()
endif()
# DSpine's code bridge (its 16-row builds and their ROWG groups)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_dependencies(gemv_bf16_test kernel_gemv_bf16_M16_K5120_N1024_C16_S16 kernel_gemv_bf16_M8_K5120_N1024_C16_S16_RGS
                   kernel_gemv_bf16_M16_K512_N5120 kernel_gemv_bf16_M4_K512_N5120_RGS)
endif()
add_test(NAME gemv_bf16_test COMMAND gemv_bf16_test)

# the int8 lm_head GEMV at its real shape, M = 1 and 4, against
# an fp64 reference; prints the launch's GB/s.
add_executable(gemv_i8w_test kernels/gemv_i8w_test.cc)
target_include_directories(gemv_i8w_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_i8w_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_i8w_test)
add_dependencies(gemv_i8w_test kernel_gemv_i8w_M1_K5120_N248320 kernel_gemv_i8w_M4_K5120_N248320
                 kernel_pi8h_gemv_i8w_M1_K5120_N248320_NM kernel_pi8h_gemv_i8w_M4_K5120_N248320_NM)
add_test(NAME gemv_i8w_test COMMAND gemv_i8w_test)
set_tests_properties(gemv_i8w_test PROPERTIES TIMEOUT 900)

add_executable(prep_test kernels/prep_test.cc)
target_include_directories(prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(prep_test PRIVATE b70_l0)
b70_target_kernel_dir(prep_test)
# Both shapes of the residual norm: the single-work-group `prep_res_norm` and
# the `prep_res_fold` + `prep_norm_finish` pair the runtime binds. The test runs the pair against the single
# kernel's own
# reference (`resid` bit-identical, `x` to the ulp bar for the reordered
# Sigma), so both must exist. `_W1` is the single-work-group finish, run to
# prove the grid changes no bits.
add_dependencies(prep_test kernel_prep_res_norm_M1_K5120_SP0 kernel_prep_res_norm_M1_K5120_SP4
  kernel_prep_res_fold_M1_K5120_SP0_G20 kernel_prep_res_fold_M1_K5120_SP4_G20
  kernel_prep_norm_finish_M1_K5120_G20_W20 kernel_prep_norm_finish_M1_K5120_G20_W1
  kernel_prep_res_fold_M1_K2048_SP0_G20 kernel_prep_res_fold_M1_K2048_SP4_G20 kernel_prep_norm_finish_M1_K2048_G20_W20
  kernel_prep_res_fold_M1_K2560_SP0_G20 kernel_prep_norm_finish_M1_K2560_G20_W20
  kernel_prep_silu_mul_M1 kernel_prep_gated_head_M1)
add_test(NAME prep_test COMMAND prep_test)

# The GDN decode step. Its reference (gdn_ref.h) reproduces the kernel's tree
# orders exactly, so the bars are ulp-tight and the conv ring is bit-exact.
add_executable(gdn_step_test kernels/gdn_step_test.cc)
target_include_directories(gdn_step_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_step_test PRIVATE b70_l0)
b70_target_kernel_dir(gdn_step_test)
add_dependencies(gdn_step_test kernel_gdn_step_M1 kernel_gdn_step_M2)
add_test(NAME gdn_step_test COMMAND gdn_step_test)
# the SPEC_SLOTS build's per-row state against M = 1 steps.
if(B70_MTP)
  add_executable(gdn_step_slots_test kernels/gdn_step_slots_test.cc)
  target_include_directories(gdn_step_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(gdn_step_slots_test PRIVATE b70_l0)
  b70_target_kernel_dir(gdn_step_slots_test)
  add_dependencies(gdn_step_slots_test kernel_gdn_step_M1 kernel_gdn_step_slots_M1
    kernel_gdn_step_slots_M2 kernel_gdn_step_slots_M3 kernel_gdn_step_slots_M4)
  foreach(MM RANGE 1 8)   # DFlash's 8-slot builds too (B70_VERIFY_M8, on with MTP by default)
    add_dependencies(gdn_step_slots_test kernel_gdn_step_slots_M${MM}_N8)
    if(B70_VERIFY_M8 AND B70_DFLASH)   # the deferred builds it checks (gdn_step_defer_M<M>, B70_DFLASH's block)
      add_dependencies(gdn_step_slots_test kernel_gdn_step_defer_M${MM})
    endif()
  endforeach()
  if(B70_VERIFY_M8 AND B70_DFLASH)   # and against their 64-column twins at 4, 8 and 16 rows
    foreach(MM 4 8 16)
      add_dependencies(gdn_step_slots_test kernel_gdn_step_defer_M${MM} kernel_gdn_step_defer_M${MM}_C64)
    endforeach()
    add_dependencies(gdn_step_slots_test kernel_gdn_step_defer_M16_TREE kernel_gdn_step_defer_M16_C64_TREE)
  endif()
  if(B70_TP AND B70_VERIFY_M8 AND B70_KV8)   # the row lists' deferred build (column form) and its band-tree twin
    foreach(_v M8 M8_W32 M8_GK8V24 M8_W32_GK8V24)
      add_dependencies(gdn_step_slots_test kernel_gdn_step_rows_defer_${_v} kernel_gdn_step_rows_defer_${_v}_BAND)
    endforeach()
    add_dependencies(gdn_step_slots_test kernel_gdn_step_rows_defer_M8_C64 kernel_gdn_step_rows_defer_M8_W32_C64)
    add_dependencies(gdn_step_slots_test kernel_gdn_step_rows_defer_M8_W32_PREP kernel_gdn_step_rows_defer_M8_W32_GK8V24_PREP)
  endif()
  foreach(MM 8 16)   # the 16-row deferred step against the 8-row one twice, at every head split
    foreach(_v "" _GK8V24 _G1 _GK8V24_G1 _GK16V32_G1 _GK8V16_G1)
      if(TARGET kernel_gdn_step_defer_M${MM}${_v})
        add_dependencies(gdn_step_slots_test kernel_gdn_step_defer_M${MM}${_v})
      endif()
    endforeach()
  endforeach()
  add_test(NAME gdn_step_slots_test COMMAND gdn_step_slots_test)
endif()
# every name probe_mtp_steps' verify lists at M = 5..8 and
# probe_draft_cost bind is built by src/kernels/CMakeLists.txt's B70_VERIFY_M8 block (or
# reused), and the block builds nothing they do not bind. Host only (names, no device).
if(B70_VERIFY_M8 AND B70_MTP)
  set(B70_VERIFY_M8_KERNELS)
  foreach(MM 5 6 7 8)
    list(APPEND B70_VERIFY_M8_KERNELS
      kernel_gemv_M${MM}_K5120_N16384_S1_L1 kernel_gemv_M${MM}_K6144_N5120_S4_L0
      kernel_gemv_M${MM}_K5120_N34816_S8_L0 kernel_gemv_M${MM}_K17408_N5120_S4_L0
      kernel_gemv_M${MM}_K5120_N14336_S2_L0 kernel_gemv_i8w_M${MM}_K5120_N248320
      kernel_gemv_bf16_M${MM}_K5120_N128_C16_S16 kernel_prep_res_fold_M${MM}_K5120_SP0_G20
      kernel_prep_res_fold_M${MM}_K5120_SP4_G20 kernel_prep_norm_finish_M${MM}_K5120_G20_W20
      kernel_prep_silu_mul_M${MM} kernel_prep_gated_head_M${MM} kernel_embed_gather_M${MM}
      kernel_argmax_stage1_M${MM} kernel_attn_prep_M${MM} kernel_attn_v2_M${MM}_T${ATTN_V2_TGT}
      kernel_gdn_step_slots_M${MM}_N8 kernel_gemv_bf16_M${MM}_K10240_N5120
      kernel_gemv_bf16_M${MM}_K5120_N14336 kernel_prep_norm_finish_M${MM}_K5120_G20_W20_X10240_P2
      kernel_prep_res_fold_M${MM}_K5120_SP0_G20_P2 kernel_prep_res_fold_M${MM}_K5120_SP1_G20_Z kernel_attn_prep_M${MM}_S1)
  endforeach()
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048)
    list(APPEND B70_VERIFY_M8_KERNELS kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN})
  endforeach()
  foreach(KN K5120_N1280 K5120_N256)
    list(APPEND B70_VERIFY_M8_KERNELS kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN}_C16_S16)
  endforeach()
  list(APPEND B70_VERIFY_M8_KERNELS kernel_gemv_M8_K5120_N6144_S4_L0 kernel_gemv_M8_K4096_N5120_S4_L0
    kernel_gemv_M8_K5120_N1280_S16_L0 kernel_gemv_M8_K5120_N2048_S8_L0
    kernel_gemv_M8_K25600_N5120_S8_L0 kernel_gemv_M8_K5120_N256_S16_L0)
  set(_v19a_reused kernel_argmax_stage2)
  get_property(_v28b_gemm_sm GLOBAL PROPERTY B70_GEMM_SM_KERNELS)   # the verify lists' gemm_sm
  get_property(_v28b_cons GLOBAL PROPERTY B70_GEMM_SM_CONSUMERS)    # and gate||up's SiLU at S 1
  get_property(_v28b_nx GLOBAL PROPERTY B70_GEMM_SM_NX_KERNELS)     # and the rows with the norm in their x load
  list(APPEND _v19a_reused ${_v28b_gemm_sm} ${_v28b_cons} ${_v28b_nx})
  foreach(t ${B70_VERIFY_M8_KERNELS} ${_v19a_reused})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
  add_executable(verify_m8_names_test kernels/verify_m8_names_test.cc)
  target_include_directories(verify_m8_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tools/probe)
  target_link_libraries(verify_m8_names_test PRIVATE b70_model)
  b70_target_kernel_dir(verify_m8_names_test)
  add_test(NAME verify_m8_names_test COMMAND verify_m8_names_test ${B70_VERIFY_M8_KERNELS} --
    ${_v19a_reused})
endif()

# The decode-attention trio (attn_prep, shared with v2; attn_decode / attn_reduce, v1 - the
# test-only reference attn_v2_test grades v2 against). Its
# reference (attn_ref.h) reproduces the kernels'
# norm tree, score tree, wave order and block-merge order exactly, so the KV
# cache and the norm/RoPE outputs are held bit-exact and only the `exp`-carrying
# tensors have a tolerance. M = 2 is run, not just compiled: it is the only
# cover for per-m causal masking.
add_executable(attn_test kernels/attn_test.cc)
target_include_directories(attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(attn_test PRIVATE b70_l0)
b70_target_kernel_dir(attn_test)
add_dependencies(attn_test kernel_attn_prep_M1
  kernel_attn_decode_M1_L4096_B${ATTN_BLOCK} kernel_attn_reduce_M1_L4096_B${ATTN_BLOCK}
  kernel_attn_prep_M2
  kernel_attn_decode_M2_L4096_B${ATTN_BLOCK} kernel_attn_reduce_M2_L4096_B${ATTN_BLOCK})
add_test(NAME attn_test COMMAND attn_test)

# decode attention v2 against v1. Part S (synthetic)
# always; part D on a real capture when B70_ATTN_V2_DUMP names it (its default is under
# $B70_DATA/scratch; without B70_DATA part D skips).
set(B70_ATTN_V2_DUMP "" CACHE PATH "the decode-attention capture")
if(NOT B70_ATTN_V2_DUMP AND DEFINED ENV{B70_DATA})
  set(B70_ATTN_V2_DUMP "$ENV{B70_DATA}/scratch/spec10a-dump" CACHE PATH "the decode-attention capture" FORCE)
endif()
add_executable(attn_v2_test kernels/attn_v2_test.cc)
target_include_directories(attn_v2_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(attn_v2_test PRIVATE b70_l0)
b70_target_kernel_dir(attn_v2_test)
add_dependencies(attn_v2_test
  kernel_attn_decode_M1_L4096_B${ATTN_BLOCK} kernel_attn_reduce_M1_L4096_B${ATTN_BLOCK}
  kernel_attn_decode_M1_L131072_B${ATTN_BLOCK} kernel_attn_reduce_M1_L131072_B${ATTN_BLOCK}
  kernel_attn_v2_M1_T${ATTN_V2_TGT} kernel_attn_v2_M2_T${ATTN_V2_TGT}
  kernel_attn_v2_M3_T${ATTN_V2_TGT} kernel_attn_v2_M4_T${ATTN_V2_TGT})
add_test(NAME attn_v2_test COMMAND attn_v2_test ${B70_ATTN_V2_DUMP})
set_tests_properties(attn_v2_test PROPERTIES TIMEOUT 900)

# the MoE block's host reference (tests/kernels/moe_ref.h) against the
# spec's formula and an independent double-precision MoE - top-k ties to the lower id,
# the fixed slot order, SiLU x up, the layout-1 GEMV. Host only.
b70_unit_test(moe_ref_test kernels/moe_ref_test.cc)

# The two kernels at a token's boundary. Both read the shared control block at
# *execution* time, which is what the replayed list needs and what a kernel
# argument (captured at append - tests/l0/arg_capture_test.cc) could not give.
add_executable(embed_gather_test kernels/embed_gather_test.cc)
target_include_directories(embed_gather_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(embed_gather_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(embed_gather_test)
add_dependencies(embed_gather_test kernel_embed_gather_M1)
add_test(NAME embed_gather_test COMMAND embed_gather_test)

add_executable(argmax_test kernels/argmax_test.cc)
target_include_directories(argmax_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(argmax_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(argmax_test)
add_dependencies(argmax_test kernel_argmax_stage1_M1 kernel_argmax_stage2)
add_test(NAME argmax_test COMMAND argmax_test)

# draft_prob.cl against a host reference (the whole row, a TP card's half, the halves merged).
if(B70_TP AND B70_MTP)
  add_executable(draft_prob_test kernels/draft_prob_test.cc)
  target_include_directories(draft_prob_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(draft_prob_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(draft_prob_test)
  add_dependencies(draft_prob_test kernel_draft_prob_N248320_U248077 kernel_draft_prob_N124160_U124160
                   kernel_draft_prob_N124160_U123917)
  add_test(NAME draft_prob_test COMMAND draft_prob_test)
endif()
