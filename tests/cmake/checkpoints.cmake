# The five checkpoint-labelled tests below (loader::load, argv[1] or [3])
# default with no argument to the HF repo id
# "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ", which loader::resolve_snapshot
# (src/loader/snapshot.cc) follows through the cache's refs/main pointer -
# whatever revision was downloaded last, not necessarily one this
# loader accepts: refs/main has pointed at a snapshot whose config.json carries
# a broken non-exclusion dynamic-quant rule that src/loader/quant.cc correctly
# refuses (see the benchmark record). A bare `ctest` must not depend on that pointer,
# so every add_test below for these five passes a snapshot directory
# explicitly - resolve_snapshot takes a directory verbatim, bypassing
# refs/main entirely. An overridable default rather than a hardcoded path: a
# CMake cache variable (B70_TEST_SNAPSHOT), defaulted to the gate checkpoint's
# known-good snapshot, resolved against $HF_HOME (or ~/.cache/huggingface) the
# same way the loader itself does. Override with -DB70_TEST_SNAPSHOT=<dir> at
# configure time if our cache moves the working snapshot; this never
# mutates the HF cache itself.
#
# 2026-09-09: the gate checkpoint is
# urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ at snapshot 84575a1 (GPTQ g64
# sym, bf16 lm_head, exclusion-only dynamic rules). The previous default,
# Vishva007's 2a90776, was deleted from the test machine on 2026-09-09; its golden set in
# `oracle-out/` belongs to THAT checkpoint's weights and is not reused - the
# golden registrations below take B70_TEST_ORACLE_DIR, one golden set per
# checkpoint (tools/oracle/README.md), and SKIP (77) until it has
# dumped it.
if(DEFINED ENV{HF_HOME})
  set(_b70_hf_home "$ENV{HF_HOME}")
else()
  set(_b70_hf_home "$ENV{HOME}/.cache/huggingface")
endif()
# b70_hf_snapshot(VAR REPO_DIR PINNED SUFFIX TYPE DOC): VAR = REPO_DIR's snapshot in the HF cache - the one refs/main
# names (what is downloaded), PINNED when the cache has no refs/main - plus SUFFIX (a file inside, or empty). A cached
# value that no longer exists (the snapshot moved on: a re-download, a new upstream revision) is replaced; one that
# exists - an override with -D - is kept. (kolibri_tokenizer_test skipped for weeks on a pinned id the test machine no longer
# had, 2026-11-07.)
function(b70_hf_snapshot var repo pinned suffix type doc)
  set(_sha "${pinned}")
  if(EXISTS "${_b70_hf_home}/hub/${repo}/refs/main")
    file(READ "${_b70_hf_home}/hub/${repo}/refs/main" _sha)
    string(STRIP "${_sha}" _sha)
  endif()
  if(NOT DEFINED CACHE{${var}} OR NOT EXISTS "$CACHE{${var}}")
    set(${var} "${_b70_hf_home}/hub/${repo}/snapshots/${_sha}${suffix}" CACHE ${type} "${doc}" FORCE)
  endif()
endfunction()
b70_hf_snapshot(B70_TEST_SNAPSHOT models--urakozz--Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
  84575a18f209992ef96d819b31f924b489e3d55d "" PATH "Checkpoint snapshot directory the checkpoint-labelled tests load")
# The CPU reference sets every golden / judged test reads: $B70_DATA/oracle-out/<model>/<set> (tools/oracle/README.md).
# Without B70_DATA the root does not exist and those tests skip (77). A build tree configured before the sets moved
# there caches their old in-tree paths (<source>/oracle-out-<name>): those entries are dropped, so the defaults below
# apply.
if(DEFINED ENV{B70_DATA})
  set(B70_ORACLE "$ENV{B70_DATA}/oracle-out" CACHE PATH "The CPU reference sets' root" FORCE)
elseif(NOT DEFINED CACHE{B70_ORACLE})
  set(B70_ORACLE "${CMAKE_BINARY_DIR}/no-reference-data" CACHE PATH "The CPU reference sets' root (B70_DATA unset)")
endif()
get_cmake_property(_b70_cache CACHE_VARIABLES)
foreach(v IN LISTS _b70_cache)
  if("$CACHE{${v}}" MATCHES "^${CMAKE_SOURCE_DIR}/oracle-out-")
    unset(${v} CACHE)
  endif()
endforeach()
set(B70_TEST_ORACLE_DIR "${B70_ORACLE}/qwen38/golden"
  CACHE PATH "The CPU-oracle golden set dumped from B70_TEST_SNAPSHOT (tools/oracle/golden.sh OUT_DIR)")

# Needs the real 19 GB checkpoint and a B70: label `checkpoint` so it can be
# excluded (`ctest -LE checkpoint`) where the model or the card is absent.
add_executable(load_checkpoint_test loader/load_checkpoint_test.cc)
target_include_directories(load_checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(load_checkpoint_test PRIVATE b70_loader b70_model)
add_test(NAME load_checkpoint_test COMMAND load_checkpoint_test ${B70_TEST_SNAPSHOT})
set_tests_properties(load_checkpoint_test PROPERTIES LABELS checkpoint TIMEOUT 600)

# Every variant runtime::build binds, by name: a missing .bin is a
# zeModuleCreate failure minutes into a load otherwise (kernel_table_test makes
# the same point for the model table's GEMV rows). One list, because all three
# tests below capture the same decode list. (src/cli/b70-decode deliberately
# depends on ALL kernels instead - see src/cli/CMakeLists.txt.)
#
# None of the three calls `b70_target_kernel_dir`, and that is not an omission:
# they *build* the variants (add_dependencies) but never name a path, because
# `runtime::build` is what opens the modules and B70_KERNEL_DIR is PRIVATE to
# b70_runtime's own compile of capture.cc. Adding the call back would define an
# unused macro in three translation units that do not include kernels/kernels.h.
set(B70_DECODE_LIST_KERNELS
  kernel_embed_gather_M1 kernel_argmax_stage1_M1 kernel_argmax_stage2
  kernel_prep_res_fold_M1_K5120_SP0_G20 kernel_prep_res_fold_M1_K5120_SP4_G20
  kernel_prep_norm_finish_M1_K5120_G20_W20
  kernel_prep_silu_mul_M1 kernel_prep_gated_head_M1 kernel_gdn_step_M1
  kernel_attn_prep_M1 kernel_attn_v2_M1_T${ATTN_V2_TGT}
  kernel_gemv_M1_K5120_N16384_S1_L1 kernel_gemv_M1_K5120_N14336_S2_L0
  kernel_gemv_M1_K6144_N5120_S4_L0 kernel_gemv_M1_K5120_N34816_S8_L0
  kernel_gemv_M1_K17408_N5120_S4_L0 kernel_gemv_M1_K5120_N248320_S1_L1
  kernel_gemv_bf16_M1_K5120_N128_C16_S16 kernel_gemv_bf16_M1_K5120_N248320
  kernel_gemv_i8w_M1_K5120_N248320)

# The captured decode list, replayed: determinism proof and the
# acceptance for every kernel. Needs the real checkpoint and a B70
# (label `checkpoint`), and it is the one test that runs all 774 kernels.
add_executable(replay_determinism_test runtime/replay_determinism_test.cc)
target_include_directories(replay_determinism_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replay_determinism_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(replay_determinism_test ${B70_DECODE_LIST_KERNELS})
add_test(NAME replay_determinism_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT})
set_tests_properties(replay_determinism_test PROPERTIES LABELS checkpoint TIMEOUT 900)
# replay determinism with the int8 lm_head (quantised at load).
add_test(NAME replay_determinism_i8head_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT} int8)
set_tests_properties(replay_determinism_i8head_test PROPERTIES LABELS checkpoint TIMEOUT 900)

# The same list driven through runtime::Engine - ingestion, greedy generation,
# reset, the max_len wall and the timing the CLI prints. Same checkpoint, same
# card, so the same label; two runs of 16 + 8 tokens rather than three of 16 + 8
# with full state snapshots, so it is the cheaper of the two.
add_executable(engine_smoke_test runtime/engine_smoke_test.cc)
target_include_directories(engine_smoke_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(engine_smoke_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(engine_smoke_test ${B70_DECODE_LIST_KERNELS})
add_test(NAME engine_smoke_test COMMAND engine_smoke_test ${B70_TEST_SNAPSHOT})
set_tests_properties(engine_smoke_test PROPERTIES LABELS checkpoint TIMEOUT 900)

# The same list captured twice - plain and profiled. It is
# the profiler's calibration: the instrumented list must generate the same 8
# tokens as the plain one, its 774 timestamps must tile the step in walk order,
# and their sum must fit inside the fence wall. Same checkpoint and card as the
# two above, so the same label; ~49 replays of the real step, no oracle dumps.
add_executable(profile_capture_test runtime/profile_capture_test.cc)
target_include_directories(profile_capture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(profile_capture_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(profile_capture_test ${B70_DECODE_LIST_KERNELS})
add_test(NAME profile_capture_test COMMAND profile_capture_test ${B70_TEST_SNAPSHOT})
set_tests_properties(profile_capture_test PROPERTIES LABELS checkpoint TIMEOUT 900)

# The golden gate: the engine against the CPU oracle, 3 prompts x 32
# greedy tokens, element-exact, plus the per-layer / GDN-state / logit-row
# diagnostics. Needs what engine_smoke_test needs AND the ~1 GB of oracle dumps
# that live only on the GPU machine - hence the second label and the SKIP_RETURN_CODE:
# absent goldens make the test exit 77, which ctest reports as SKIP rather than
# a failure. Both directories are passed absolute so the test does not depend on
# ctest's working directory; the prompt ids are committed, so a missing .ids
# file is a real failure and not a skip.
add_executable(golden_gate_test golden/golden_gate_test.cc)
target_include_directories(golden_gate_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(golden_gate_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(golden_gate_test ${B70_DECODE_LIST_KERNELS})
# cjk row 9 (golden 95895 over 105874 by 0.0625 = one bf16 ulp at 13.94, the row the l0-int8 prefill gate's near-tie
# allowance takes) went to 105874 when decode's a||b moved to the bf16 DPAS (judged against the f32 reference; served
# ids moved): accepted for that id only, on the Qwen3.8 gates that miss it.
set(B70_QWEN_ACCEPT --accept=cjk:9=105874)
add_test(NAME golden_gate_test COMMAND golden_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} ${B70_QWEN_ACCEPT})
set_tests_properties(golden_gate_test PROPERTIES
  LABELS "checkpoint;golden" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the same gate with the int8 lm_head (argv[4]); the oracle stays bf16.
add_test(NAME golden_gate_i8head_test COMMAND golden_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} int8 ${B70_QWEN_ACCEPT})
set_tests_properties(golden_gate_i8head_test PROPERTIES
  LABELS "checkpoint;golden" SKIP_RETURN_CODE 77 TIMEOUT 1800)

# --- the prefill gates -------------------------------------
# Registered HERE rather than beside the kernel tests above because these need
# B70_TEST_SNAPSHOT and B70_DECODE_LIST_KERNELS, both defined between there and here.
#
# Every binary the prefill walk opens. The decode list is part of it because
# `step_head`'s lm_head and its two argmax stages ARE decode's own M = 1
# binaries -- the prefill path re-uses them rather than compiling a second
# copy, which is also why the module count below is not a new number. The L0
# backend's own binaries are in the list too: pf_gemm IS
# its linears' and its attention's GEMM, and the slab dequants feed them.
set(B70_PREFILL_KERNELS
  kernel_pf_gemm_small_A2_B2_S4 kernel_pf_gemm_small_A4_B2_S4
  kernel_pf_gemm_small_A2_B2_S4_SILU kernel_pf_gemm_small_A4_B2_S4_SILU
  kernel_pf_gemm_q4_A4_B1_S1_L0 kernel_pf_gemm_q4_A4_B1_S1_L1
  kernel_pf_gemm_q4_A8_B1_S2_L0 kernel_pf_gemm_q4_A8_B1_S2_L1
  kernel_pf_gemm_q4_A1_B2_S4_L0_SILU kernel_pf_gemm_q4_A4_B2_S1_L0_SILU
  kernel_pf_gemm_q4_A8_B1_S4_L0_SLM_SILU
  kernel_pf_embed_gather kernel_pf_res_fold_K5120_SP0_G20
  kernel_pf_res_fold_K5120_SP1_G20 kernel_pf_norm_finish_K5120_G20_W20
  kernel_pf_silu_mul kernel_pf_gated_head kernel_pf_ab_proj kernel_pf_route_slab_K5120_N128_P256 kernel_pf_gdn_conv_AB256
  kernel_pf_attn_prep_q16 kernel_pf_attn kernel_pf_flash_attn kernel_pf_flash_attn_pair kernel_pf_flash_attn_split kernel_pf_flash_merge
  kernel_pf_gdn_conv kernel_pf_gdn_wy kernel_pf_gdn_scan
  kernel_pf_gdn_front_PL kernel_pf_gdn_scan_OB kernel_pf_gated_head_OB kernel_pf_gdn_wy_WB kernel_pf_gdn_intra
  kernel_pf_gdn_front_PB kernel_pf_gated_head_PB kernel_pf_gemm_T0_B16 kernel_pf_gemm_T0_B16_R kernel_pf_gemm_i8_B16
  kernel_pf_dequant_tile_K5120_N16384_L1_T0
  kernel_pf_dequant_tile_K6144_N5120_L0_T0
  kernel_pf_dequant_tile_K5120_N34816_L0_T0
  kernel_pf_dequant_tile_K17408_N5120_L0_T0
  kernel_pf_dequant_tile_K5120_N14336_L0_T0
  kernel_pf_gemm_T0 kernel_pf_gemm_T1 kernel_pf_gemm_T0_SILU
  kernel_pf_dequant_slab_K5120_N16384_L1 kernel_pf_dequant_slab_K6144_N5120_L0
  kernel_pf_dequant_slab_K5120_N34816_L0 kernel_pf_dequant_slab_K17408_N5120_L0
  kernel_pf_dequant_slab_K5120_N14336_L0
  # the walk of a chunk wider than 2048 rows.
  kernel_pf_gemm_T0_R kernel_pf_gemm_T0_SILU_R
  kernel_pf_dequant_slab_K5120_N16384_L1_BS kernel_pf_dequant_slab_K6144_N5120_L0_BS
  kernel_pf_dequant_slab_K5120_N34816_L0_BS kernel_pf_dequant_slab_K17408_N5120_L0_BS
  kernel_pf_dequant_slab_K5120_N14336_L0_BS
  # h8 path, which `--prefill-backend l0-int8` runs (pf_colmax_rot is in the
  # pf_requant_rot binaries).
  kernel_pf_quant_had_K5120 kernel_pf_quant_had_K6144 kernel_pf_quant_had_K17408
  kernel_pf_res_norm_quant_K5120_SP0_G20 kernel_pf_res_norm_quant_K5120_SP1_G20
  kernel_pf_requant_rot_L0 kernel_pf_requant_rot_L1 kernel_pf_gemm_i8 kernel_pf_gemm_i8_SILU
  # out_proj / o_proj / down folding into the residual in the int8 GEMM's store.
  kernel_pf_gemm_i8_RES
  # the int8 GEMM's 128-row work-groups (kernels::pf_gemm_i8_wg_m)
  kernel_pf_gemm_i8_M128 kernel_pf_gemm_i8_M128_B16 kernel_pf_gemm_i8_M128_RES kernel_pf_gemm_i8_M128_SILU
  # the operands rotated and quantised from fp32 in their producers (runtime/prefill/fp32_operands.h)
  kernel_pf_res_norm_quant_K5120_SP0_G20_F32 kernel_pf_res_norm_quant_K5120_SP1_G20_F32
  kernel_pf_res_norm_quant_K5120_SP0_G20_F32_X kernel_pf_res_norm_quant_K5120_SP1_G20_F32_X
  kernel_pf_gated_head_OB_F32 kernel_pf_gated_head_PB_F32 kernel_pf_attn_F32
  ${B70_DECODE_LIST_KERNELS})
if(B70_KV8)
  list(APPEND B70_PREFILL_KERNELS kernel_pf_attn_gate_kv8_F32)
endif()
if(B70_TP)   # a tp card's
  list(APPEND B70_PREFILL_KERNELS kernel_pf_norm_finish_quant_K5120_G20_F32 kernel_pf_norm_finish_quant_K5120_G20_F32_X
       kernel_pf_gated_head_GK8V24_OB_F32 kernel_pf_attn_Q12KV2_F32)
  if(B70_KV8)
    list(APPEND B70_PREFILL_KERNELS kernel_pf_attn_gate_kv8_Q12KV2_F32)
  endif()
endif()

# The three gates. `tests/golden` is on the include path for
# golden_common.h -- the decode gate's machinery, extracted verbatim, so the
# prefill gate grades on the same code rather than on a copy of it.
add_executable(prefill_lazy_setup_test prefill/prefill_lazy_setup_test.cc)
target_include_directories(prefill_lazy_setup_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefill_lazy_setup_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(prefill_lazy_setup_test ${B70_PREFILL_KERNELS})
add_test(NAME prefill_lazy_setup_test COMMAND prefill_lazy_setup_test ${B70_TEST_SNAPSHOT}
  bf16 ${CMAKE_CURRENT_BINARY_DIR}/prefill-lazy-setup-bf16.raw)
set_tests_properties(prefill_lazy_setup_test PROPERTIES LABELS "checkpoint;prefill" TIMEOUT 180)
if(B70_KV8)
  add_test(NAME prefill_lazy_setup_kv8_test COMMAND prefill_lazy_setup_test ${B70_TEST_SNAPSHOT}
    int8 ${CMAKE_CURRENT_BINARY_DIR}/prefill-lazy-setup-int8.raw)
  set_tests_properties(prefill_lazy_setup_kv8_test PROPERTIES LABELS "checkpoint;prefill;kv8" TIMEOUT 180)
endif()
foreach(t prefill_gate prefill_consistency prefill_determinism prefill_int8)
  add_executable(${t}_test prefill/${t}_test.cc)
  target_include_directories(${t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(${t}_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  add_dependencies(${t}_test ${B70_PREFILL_KERNELS})
endforeach()
# flash_long_test, the 32704-id prefill of the committed prompt in
#   both modes (flash, and the composed reference set by the test) on both backends, every logit
#   finite; flash-vs-composed printed as information. A 32k CPU oracle
#   (tools/oracle/last_logits.py) measured 11359 s to reach 8192 ids, so it is not part of the
#   suite; given one, `flash_long_test ... <file>` applies the bar at depth. Its `--128k <ids>`
#   mode (K3b, determinism at max_len 131072) is run by hand. (flash_vs_oracle_test,
#   K3a's golden-set bar, ran the gate under B70_PREFILL_ATTN=composed; it went with the variable
#   in the zero-config cleanup, its bar long met.)
add_executable(flash_long_test prefill/flash_long_test.cc)
target_include_directories(flash_long_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(flash_long_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(flash_long_test ${B70_PREFILL_KERNELS})
add_test(NAME flash_long_test COMMAND flash_long_test ${B70_TEST_SNAPSHOT}
  ${CMAKE_SOURCE_DIR}/tests/golden/prompts/long32k.ids)
set_tests_properties(flash_long_test PROPERTIES LABELS "checkpoint;prefill"
  SKIP_RETURN_CODE 77 TIMEOUT 3600)
# Prefill continuation (fix-prefill-continuation): N ids in one prefill call against two
# calls split at 1..2049 and against M = 1 decode; per-row KV cosine per FA layer, GDN
# state, last-row logits. Bars in the source.
add_executable(prefill_split_test prefill/prefill_split_test.cc)
target_include_directories(prefill_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(prefill_split_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(prefill_split_test ${B70_DECODE_LIST_KERNELS} ${B70_PREFILL_KERNELS})
foreach(b l0 l0-int8)
  add_test(NAME prefill_split_${b}_test COMMAND prefill_split_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/long32k.ids ${b})
  set_tests_properties(prefill_split_${b}_test PROPERTIES LABELS "checkpoint;prefill"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # at chunk cap 4096 (one 2600-row chunk; the split at 2048 = the 2048 chunking, bitwise).
  add_test(NAME prefill_split_${b}_cap4096_test COMMAND prefill_split_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/long32k.ids ${b} --chunk-cap 4096)
  set_tests_properties(prefill_split_${b}_cap4096_test PROPERTIES LABELS "checkpoint;prefill"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endforeach()
# The prompt pass's kernels need no scratch: the walk's pf_* binaries, every entry (its immediate list keeps the
# scratch it first got, which a decode list's larger scratch frees).
add_executable(prefill_scratch_test prefill/prefill_scratch_test.cc)
target_include_directories(prefill_scratch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefill_scratch_test PRIVATE b70_l0)
b70_target_kernel_dir(prefill_scratch_test)
add_dependencies(prefill_scratch_test ${B70_PREFILL_KERNELS})
list(TRANSFORM B70_PREFILL_KERNELS REPLACE "^kernel_" "" OUTPUT_VARIABLE _prefill_bins)
add_test(NAME prefill_scratch_test COMMAND prefill_scratch_test ${_prefill_bins})
# down's fp32-operand forms (B70_FP32_OPERANDS; the fused ones are in B70_PREFILL_KERNELS above)
set(_fp32_operand_bins pf_gemm_i8_SILU_F32 pf_gemm_i8_M128_SILU_F32 pf_quant_had_K17408_F32 pf_quant_had_K8704_F32)
list(TRANSFORM _fp32_operand_bins PREPEND kernel_ OUTPUT_VARIABLE _fp32_operand_targets)
add_dependencies(prefill_scratch_test ${_fp32_operand_targets})
add_test(NAME prefill_scratch_fp32_operands_test COMMAND prefill_scratch_test ${_fp32_operand_bins})
# state and KV snapshots restore bitwise; the block hook.
add_executable(snapshot_test runtime/snapshot_test.cc)
target_include_directories(snapshot_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(snapshot_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(snapshot_test ${B70_DECODE_LIST_KERNELS} ${B70_PREFILL_KERNELS})
add_test(NAME snapshot_test COMMAND snapshot_test ${B70_TEST_SNAPSHOT})
# at chunk cap 4096 the hooks of D-F are unchanged (the tail) and case G checks the mixed chunks.
add_test(NAME snapshot_cap4096_test COMMAND snapshot_test ${B70_TEST_SNAPSHOT} --chunk-cap 4096)
set_tests_properties(snapshot_test snapshot_cap4096_test PROPERTIES LABELS checkpoint
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 900)
# l0-int8 on the engine - a smoke cosine against l0 and the
# launch delta step_chunk_launches derives (every linear an h8 walk). The int8 kernels are in
# B70_PREFILL_KERNELS above.
add_test(NAME prefill_int8_test COMMAND prefill_int8_test ${B70_TEST_SNAPSHOT})
set_tests_properties(prefill_int8_test PROPERTIES LABELS "checkpoint;prefill"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# l0, every build.
add_test(NAME prefill_gate_l0_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0 ${B70_QWEN_ACCEPT})
set_tests_properties(prefill_gate_l0_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# the same gate on l0-int8, for A2/A3 against the l0 run above
# (tools/rotate/gate_compare.py <l0 log> <int8 log>). The gate's own verdict is the
# token rule; A2/A3 are the comparison's.
add_test(NAME prefill_gate_int8_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0-int8 1)
set_tests_properties(prefill_gate_int8_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# the l0 and l0-int8 gates again with the int8 lm_head (argv[8]). argv[7] is
# each backend's standing near-tie allowance (0 on l0, 1 on l0-int8), unchanged - except l0 with the int8 head,
# which takes the same one: cjk row 9, accepted by the owner 2026-11-23 (the engine's 105874 vs the golden's 95895,
# 0.003 apart in the engine's logits and one bf16 ulp apart in the golden, 13.9375 vs 13.875).
add_test(NAME prefill_gate_l0_i8head_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0 1 int8)
add_test(NAME prefill_gate_int8_i8head_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0-int8 1 int8)
set_tests_properties(prefill_gate_l0_i8head_test prefill_gate_int8_i8head_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME prefill_gate_int8_c1000_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 1000 l0-int8 1)
set_tests_properties(prefill_gate_int8_c1000_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# Multi-chunk on the golden set: chunk 16 puts every prompt through 3 or 4 chunks (the
# quantiser scratch reused across chunks, KV and GDN carried). The plan's multi-chunk pin
# is prefill_gate_long_int8_test below (2820 ids at C = 1024); this pair covers chunk counts
# the long prompt does not.
add_test(NAME prefill_gate_l0_c16_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 16 l0)
add_test(NAME prefill_gate_int8_c16_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 16 l0-int8 1)
set_tests_properties(prefill_gate_l0_c16_test prefill_gate_int8_c16_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# Short turns deep in a session (16 / 64 / 128 rows at 16000 / 32000 keys) with the split-K flash and
# without, each run judged by its own f32 reference (B70_FORCED_JUDGE; SKIP 77 without one). Both KV forms.
add_executable(prefill_turns_test prefill/prefill_turns_test.cc)
target_include_directories(prefill_turns_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(prefill_turns_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(prefill_turns_test ${B70_PREFILL_KERNELS})
add_test(NAME prefill_turns_test COMMAND prefill_turns_test ${B70_TEST_SNAPSHOT} bf16)
set_tests_properties(prefill_turns_test PROPERTIES LABELS "checkpoint;golden;prefill"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
if(B70_KV8)
  add_dependencies(prefill_turns_test kernel_pf_attn_prep_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_attn_gate_kv8
    kernel_pf_flash_attn_kv8_raw_pair kernel_pf_flash_attn_kv8_split kernel_pf_flash_attn_kv8_raw_split)
  add_test(NAME prefill_turns_kv8_test COMMAND prefill_turns_test ${B70_TEST_SNAPSHOT} int8)
  set_tests_properties(prefill_turns_kv8_test PROPERTIES LABELS "checkpoint;golden;prefill;kv8"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
add_test(NAME prefill_consistency_l0_test COMMAND prefill_consistency_test
  ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
add_test(NAME prefill_determinism_l0_test COMMAND prefill_determinism_test
  ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
set_tests_properties(prefill_consistency_l0_test prefill_determinism_l0_test PROPERTIES
  LABELS "checkpoint;prefill" TIMEOUT 3600)
# the gates at chunk cap 4096 (--chunk-cap, tests/chunk_cap_arg.h): every chunk-0 case
# runs at the cap, so a prompt above 2048 positions is ONE chunk.
add_test(NAME prefill_gate_l0_cap4096_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0 --chunk-cap 4096 ${B70_QWEN_ACCEPT})
add_test(NAME prefill_gate_int8_cap4096_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
  prose,code,cjk 0 l0-int8 1 --chunk-cap 4096)
set_tests_properties(prefill_gate_l0_cap4096_test prefill_gate_int8_cap4096_test PROPERTIES
  LABELS "checkpoint;golden;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME prefill_consistency_l0_cap4096_test COMMAND prefill_consistency_test
  ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0 --chunk-cap 4096)
add_test(NAME prefill_determinism_l0_cap4096_test COMMAND prefill_determinism_test
  ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0 --chunk-cap 4096)
set_tests_properties(prefill_consistency_l0_cap4096_test prefill_determinism_l0_cap4096_test PROPERTIES
  LABELS "checkpoint;prefill" TIMEOUT 3600)

# `Engine::prefill` end to end: the chunk walk, the Control handoff, the
# launch arithmetic and the rejections, on the L0 backend; section 8
# measures the L0 chunk's live launch delta.
add_executable(prefill_smoke_test prefill/prefill_smoke_test.cc)
target_include_directories(prefill_smoke_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefill_smoke_test PRIVATE b70_prefill_host b70_runtime b70_loader
                      b70_l0 b70_model)
add_dependencies(prefill_smoke_test ${B70_PREFILL_KERNELS})
add_test(NAME prefill_smoke_test COMMAND prefill_smoke_test ${B70_TEST_SNAPSHOT})
set_tests_properties(prefill_smoke_test PROPERTIES LABELS "checkpoint;prefill" TIMEOUT 1800)
# the smoke at chunk cap 4096 (the scratch, the Int8State and the chunk walk at 4096 rows).
add_test(NAME prefill_smoke_cap4096_test COMMAND prefill_smoke_test ${B70_TEST_SNAPSHOT} --chunk-cap 4096)
set_tests_properties(prefill_smoke_cap4096_test PROPERTIES LABELS "checkpoint;prefill" TIMEOUT 1800)

# the multi-chunk golden gate. ONE oracle prompt of >= 2048 ids
# (`tools/oracle/make_long_prompt.sh` builds 2820 from the three committed id
# streams) gated at C = 1024, so every chunk boundary is crossed in
# attention-over-cache AND in the GDN state carry.
#
# **This row was once "expected-limited" and that limitation is
# GONE.** It was the retired `PrefillScratch::kAttnC = 64` sub-chunk; the
# composed attention runs the whole chunk in one pass, and
# `prefill_gate_test` at chunk 16 and 1024 already measures 62/62 determined
# rows exact on the short prompts. What is still untested here and nowhere
# else is DEPTH: 2820 positions of chunked GDN carry against 141.
#
# The long prompt's reference is in the primary golden set beside the short three
# (`long.golden.safetensors`, `PROMPTS=long tools/oracle/golden.sh`, tools/oracle/README.md);
# the test SKIPs (77) until it is there. It was wired to the RTN checkpoint until
# 2026-11-12, which left the test machine, so neither test was registered.
# Row 19 accepted at 602: d6dbbbed (decode's a||b on the bf16 DPAS, judged against the f32 reference) flipped the
# engine's own near-tie there (602 over 68042 by 0.013 logit; the row was at cosine 0.84 to the golden before it).
add_test(NAME prefill_gate_long_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts
  ${B70_TEST_SNAPSHOT} long 1024 --accept=long:19=602)
set_tests_properties(prefill_gate_long_test PROPERTIES
  LABELS "checkpoint;golden;prefill;long" SKIP_RETURN_CODE 77 TIMEOUT 7200)
# the same 2820-id, two-chunk gate on l0-int8.
add_test(NAME prefill_gate_long_int8_test COMMAND prefill_gate_test
  ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts
  ${B70_TEST_SNAPSHOT} long 1024 l0-int8 1)
set_tests_properties(prefill_gate_long_int8_test PROPERTIES
  LABELS "checkpoint;golden;prefill;long" SKIP_RETURN_CODE 77 TIMEOUT 7200)
