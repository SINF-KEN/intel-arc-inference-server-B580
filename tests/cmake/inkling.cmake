add_executable(expert_fp_test loader/expert_fp_test.cc)
target_include_directories(expert_fp_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(expert_fp_test PRIVATE b70_loader)
add_test(NAME expert_fp_test COMMAND expert_fp_test)
# The Inkling tests' model snapshots: a -D value always wins; otherwise the HF cache's refs/main
# snapshot of the model (b70_hf_snapshot, like B70_TEST_SNAPSHOT above) - the drafter preferring our
# packed int4 export over the bf16 release. Not in the cache: empty, the tests stay unregistered.
if(NOT B70_INKLING_SNAPSHOT)
  b70_hf_snapshot(B70_INKLING_SNAPSHOT models--thinkingmachines--Inkling-2-Mini
    b85c3cfa615fc413cc9af3379f491b963f3b586a "" PATH "Inkling-2-Mini snapshot for the sampled expert format test")
  if(NOT EXISTS "${B70_INKLING_SNAPSHOT}")
    set(B70_INKLING_SNAPSHOT "" CACHE PATH "Inkling-2-Mini snapshot for the sampled expert format test" FORCE)
  endif()
endif()
if(NOT B70_INKLING_DFLASH2)
  b70_hf_snapshot(B70_INKLING_DFLASH2 models--urakozz--Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound
    8844a79cdd01d2d6094d8abea416ab6346fee112 "" PATH "the DFlash 2 drafter's snapshot (the DFlash 2 drafter's tests; empty: skipped)")
  if(NOT EXISTS "${B70_INKLING_DFLASH2}")
    b70_hf_snapshot(B70_INKLING_DFLASH2 models--incoai--Inkling-2-Mini-DFlash2
      4f9088ea66c21f2b99ed657d1941c306b03e84d2 "" PATH "the DFlash 2 drafter's snapshot (the DFlash 2 drafter's tests; empty: skipped)")
  endif()
  if(NOT EXISTS "${B70_INKLING_DFLASH2}")
    set(B70_INKLING_DFLASH2 "" CACHE PATH "the DFlash 2 drafter's snapshot (the DFlash 2 drafter's tests; empty: skipped)" FORCE)
  endif()
endif()
# The bf16 release on its own (the int8-at-load path's loader test checks its bytes): a -D value wins, else the cache's.
if(NOT B70_INKLING_DFLASH2_BF16)
  b70_hf_snapshot(B70_INKLING_DFLASH2_BF16 models--incoai--Inkling-2-Mini-DFlash2
    4f9088ea66c21f2b99ed657d1941c306b03e84d2 "" PATH "the bf16 DFlash 2 release's snapshot (the int8-at-load loader test; empty: skipped)")
  if(NOT EXISTS "${B70_INKLING_DFLASH2_BF16}")
    set(B70_INKLING_DFLASH2_BF16 "" CACHE PATH "the bf16 DFlash 2 release's snapshot (the int8-at-load loader test; empty: skipped)" FORCE)
  endif()
endif()
message(STATUS "Inkling model snapshots: Inkling-2-Mini=${B70_INKLING_SNAPSHOT} DFlash2=${B70_INKLING_DFLASH2} DFlash2 bf16=${B70_INKLING_DFLASH2_BF16}")
if(B70_INKLING_SNAPSHOT)
  add_test(NAME expert_fp_release_test COMMAND expert_fp_test "${B70_INKLING_SNAPSHOT}")
endif()
# served stop with Inkling's own tower on: one request, SIGTERM, exit 0 (tools/serve/stop_exit.py)
if(TARGET b70-serve)
  add_test(NAME inkling_served_stop_vision_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/serve/stop_exit.py
    $<TARGET_FILE:b70-serve> "${B70_INKLING_SNAPSHOT}" -- --parallel 1 --vision on)
  set_tests_properties(inkling_served_stop_vision_test PROPERTIES LABELS "checkpoint;inkling2"
    SKIP_RETURN_CODE 77 TIMEOUT 1200)
endif()

add_executable(expert_fp_gpu_test kernels/expert_fp_gpu_test.cc)
target_include_directories(expert_fp_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(expert_fp_gpu_test PRIVATE b70_loader b70_l0)
b70_target_kernel_dir(expert_fp_gpu_test)
add_dependencies(expert_fp_gpu_test kernel_expert_fp_bytes_NVFP4 kernel_expert_fp_bytes_MXFP8)
foreach(fmt NVFP4 MXFP8)
  add_dependencies(expert_fp_gpu_test kernel_kol_moe_E128_T8_D2304_I1152_${fmt}
                   kernel_pf_moe_q4gemm_K2304_N2304_SILU_${fmt} kernel_pf_moe_q4gemm_K1152_N2304_${fmt})
endforeach()
add_test(NAME expert_fp_gpu_test COMMAND expert_fp_gpu_test)

add_executable(inkling2_pf_moe_test kernels/inkling2_pf_moe_test.cc)
target_include_directories(inkling2_pf_moe_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pf_moe_test PRIVATE b70_inkling2_loader b70_l0)
b70_target_kernel_dir(inkling2_pf_moe_test)
add_dependencies(inkling2_pf_moe_test kernel_kol_route_E128_T8_N128_L128_RENORM
                 kernel_pf_moe_sort_mw_E128_T8_INK kernel_kol_pf_moe_E128_T8_D2304_I1152_INK_BF16)
foreach(fmt NVFP4 MXFP8)
  add_dependencies(inkling2_pf_moe_test kernel_pf_moe_q4gemm_K2304_N2304_BF16_INK_${fmt}
                   kernel_pf_moe_q4gemm_K1152_N2304_BF16_INK_${fmt} kernel_pf_moe_q4gemm_K576_N2304_BF16_INK_${fmt})
endforeach()
add_dependencies(inkling2_pf_moe_test kernel_ink_int8_K2304 kernel_pf_moe_q4gemm_K2304_N1152_BF16_INK_NVFP4
                 kernel_pf_moe_q4gemm_K2304_N1152_BF16_INK_MXFP8)
foreach(n 2304 1152)
  add_dependencies(inkling2_pf_moe_test kernel_pf_moe_w4a8_K2304_N${n}_INK_S4)
endforeach()
add_dependencies(inkling2_pf_moe_test kernel_pf_moe_i8gu_K2304_N1152_INK_S4)
add_test(NAME inkling2_pf_moe_test COMMAND inkling2_pf_moe_test)

# the int8 prompt pass's linears (rotation, quantiser, pf_gemm_i8) against the fp32 product.
add_executable(inkling2_int8_linear_test kernels/inkling2_int8_linear_test.cc)
target_include_directories(inkling2_int8_linear_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_int8_linear_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_int8_linear_test)
add_dependencies(inkling2_int8_linear_test kernel_ink_int8_K2304 kernel_ink_int8_K3072 kernel_pf_gemm_i8)
add_test(NAME inkling2_int8_linear_test COMMAND inkling2_int8_linear_test)

# the int8 prompt pass's operands from fp32 (ink_mix, ink_ctrl, ink_wo): the `_F32` quantisers, the glue's `_Q` /
# `_Q64` builds and the flash's `_F32` forms against tests/kernels/rotq_ref.h and the bf16 forms.
add_executable(inkling2_fp32_ops_test kernels/inkling2_fp32_ops_test.cc)
target_include_directories(inkling2_fp32_ops_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(inkling2_fp32_ops_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_fp32_ops_test)
foreach(_k ink_int8_K1536 ink_int8_K2304 ink_int8_K3072)
  add_dependencies(inkling2_fp32_ops_test kernel_${_k} kernel_${_k}_F32)
endforeach()
foreach(_g ink_glue_H2304_PREFILL_BF16 ink_glue_H2304_PREFILL_BF16_TP)
  foreach(_s "" _Q _Q_DUMP _Q64 _Q64_DUMP)
    add_dependencies(inkling2_fp32_ops_test kernel_${_g}${_s})
  endforeach()
endforeach()
foreach(_h Q24KV8 Q12KV4)
  foreach(_f W1024_R4096_PAIR F_PAIR F_KV8_I8S_PAIR)
    add_dependencies(inkling2_fp32_ops_test kernel_kol_pf_flash_attn_${_h}_REL16_SINK_GATE_${_f}
                     kernel_kol_pf_flash_attn_${_h}_REL16_SINK_GATE_${_f}_F32)
  endforeach()
endforeach()
add_test(NAME inkling2_fp32_ops_test COMMAND inkling2_fp32_ops_test)

add_executable(inkling2_pf_attn_test kernels/inkling2_pf_attn_test.cc)
target_include_directories(inkling2_pf_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pf_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_pf_attn_test)
add_dependencies(inkling2_pf_attn_test kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_W1024_R4096
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F kernel_ink_prep_Q24KV8_D128_REL16_PREFILL
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_W1024_R4096_PAIR
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_PAIR)
add_test(NAME inkling2_pf_attn_test COMMAND inkling2_pf_attn_test)

# the int8 cache's writer bitwise kv8.h at head_dim 128, its decode and prompt readers against a
# double twin.
add_executable(inkling2_kv8_test kernels/inkling2_kv8_test.cc)
target_include_directories(inkling2_kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_kv8_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_kv8_test)
add_dependencies(inkling2_kv8_test kernel_ink_prep_Q24KV8_D128_REL16_FUSED kernel_ink_prep_Q24KV8_D128_REL16_FUSED_KV8
                 kernel_kol_attn_M1_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
                 kernel_kol_attn_M8_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR
                 kernel_kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR)
add_test(NAME inkling2_kv8_test COMMAND inkling2_kv8_test)

# card 0: the kernels of several requests on the KV page pool against their one-request builds, bitwise - a request's
# own forms (its page table, identity and scattered) and the row step's (the rows of three requests at once).
add_executable(inkling2_pool_kernels_test kernels/inkling2_pool_kernels_test.cc)
target_include_directories(inkling2_pool_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pool_kernels_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_pool_kernels_test)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  if(name MATCHES "_PAGED$|_ROWS$|_INKPOST$|^kol_attn_M[1-8]_T32_Q(24KV8|12KV4)|^kol_moe_M[1-8]_E128|^ink_prep_Q(24KV8|12KV4)_D128_REL16_(FUSED|PREFILL)|^ink_glue_H2304(_TP)?$|^kol_pf_flash_attn_Q(24KV8|12KV4)_REL16_SINK_GATE_F_")
    add_dependencies(inkling2_pool_kernels_test kernel_${name})
  endif()
endforeach()
add_test(NAME inkling2_pool_kernels_test COMMAND inkling2_pool_kernels_test)

add_executable(inkling2_chunks_test runtime/inkling2_chunks_test.cc)
target_include_directories(inkling2_chunks_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_chunks_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_chunks_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_chunks_test COMMAND inkling2_chunks_test "${B70_INKLING_SNAPSHOT}")
endif()

add_executable(inkling2_host_test loader/inkling2_host_test.cc)
target_include_directories(inkling2_host_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_host_test PRIVATE b70_inkling2_plan)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_host_test COMMAND inkling2_host_test "${B70_INKLING_SNAPSHOT}")
endif()

add_executable(inkling2_prefill_plan_test runtime/inkling2_prefill_plan_test.cc)
target_include_directories(inkling2_prefill_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_prefill_plan_test PRIVATE b70_inkling2_plan)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_prefill_plan_test COMMAND inkling2_prefill_plan_test "${B70_INKLING_SNAPSHOT}")
endif()

# `--parallel tp`'s placement and plan (host, the snapshot's headers).
add_executable(inkling2_tp_plan_test runtime/inkling2_tp_plan_test.cc)
target_include_directories(inkling2_tp_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_tp_plan_test PRIVATE b70_inkling2_plan b70_runtime)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_tp_plan_test COMMAND inkling2_tp_plan_test "${B70_INKLING_SNAPSHOT}")
endif()

# host, the checkpoint's headers: --max-num-seqs's KV page pools - every prompt pass, KV form, mode (one card,
# replica, tp) and drafter at --max-len auto and 1,048,576; the refusals of N and of what does not fit.
add_executable(inkling2_pool_plan_test runtime/inkling2_pool_plan_test.cc)
target_include_directories(inkling2_pool_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pool_plan_test PRIVATE b70_inkling2_plan b70_runtime b70_vision b70_vision_tower)
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2)
  add_test(NAME inkling2_pool_plan_test COMMAND inkling2_pool_plan_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_DFLASH2}")
  set_tests_properties(inkling2_pool_plan_test PROPERTIES LABELS inkling)
endif()

add_executable(inkling2_variant_names_test kernels/inkling2_variant_names_test.cc)
target_include_directories(inkling2_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_variant_names_test PRIVATE b70_inkling2_model)
add_test(NAME inkling2_variant_names_test COMMAND inkling2_variant_names_test)

# ==== Inkling 2 Mini's DFlash 2 drafter (label inkling) ==== (begin) ====
# The descriptor: the published config held to its kernels and to Inkling. Host only.
add_executable(inkling2_dflash_desc_test model/inkling2_dflash_desc_test.cc)
target_include_directories(inkling2_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_dflash_desc_test PRIVATE b70_dflash_model)
add_test(NAME inkling2_dflash_desc_test
         COMMAND inkling2_dflash_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2_dflash/config.json)
set_tests_properties(inkling2_dflash_desc_test PROPERTIES LABELS inkling)
# Every binary the drafter's lists name is compiled (src/kernels/CMakeLists.txt's block and the DFlash drafter block's). Host
# only (reads the kernel directory).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(inkling2_dflash_names_test kernels/inkling2_dflash_names_test.cc)
  target_include_directories(inkling2_dflash_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(inkling2_dflash_names_test PRIVATE b70_inkling2_model)
  b70_target_kernel_dir(inkling2_dflash_names_test)
  add_test(NAME inkling2_dflash_names_test COMMAND inkling2_dflash_names_test)
  set_tests_properties(inkling2_dflash_names_test PROPERTIES LABELS inkling)
endif()
# The loader arm on the real checkpoints (the drafter in DSpark's place, its device form bitwise; refusals). Host.
add_executable(inkling2_dflash_loader_test loader/inkling2_dflash_loader_test.cc)
target_include_directories(inkling2_dflash_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_dflash_loader_test PRIVATE b70_inkling2_loader)
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2_BF16)
  add_test(NAME inkling2_dflash_loader_test
           COMMAND inkling2_dflash_loader_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_DFLASH2_BF16}")
  set_tests_properties(inkling2_dflash_loader_test PROPERTIES LABELS inkling)
endif()
# The draft list on the card against the CPU reference on a tap dump's anchors: the code and chat sets'
# $B70_ORACLE/inkling/df2-drafts/<set>.txt (dflash_accept.py drafts' text; the test skips 77 without it).
add_executable(inkling2_dflash_draft_test golden/inkling2_dflash_draft_test.cc)
target_include_directories(inkling2_dflash_draft_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_dflash_draft_test PRIVATE b70_inkling2_runtime)
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2)
  foreach(set code chat)
    add_test(NAME inkling2_dflash_draft_${set}_test COMMAND inkling2_dflash_draft_test "${B70_INKLING_SNAPSHOT}"
             --draft-model "${B70_INKLING_DFLASH2}" "${B70_ORACLE}/inkling/df2-drafts/${set}.txt")
    set_tests_properties(inkling2_dflash_draft_${set}_test PROPERTIES LABELS "inkling;gpu" SKIP_RETURN_CODE 77)
  endforeach()
endif()
# ==== Inkling 2 Mini's DFlash 2 drafter ==== (end) ====

b70_unit_test(inkling2_ops_test kernels/inkling2_ops_test.cc)

# the taps kernel's host twin (tests/kernels/tap_mean_ref.h, the same arithmetic as
# kernels/tap_mean.cl) on random data. Host only; the card test comes with the lists.
b70_unit_test(tap_mean_test kernels/tap_mean_test.cc)
set_tests_properties(tap_mean_test PROPERTIES LABELS "qwen4exp;dflash")

add_executable(inkling2_golden_test golden/inkling2_golden_test.cc)
target_include_directories(inkling2_golden_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_golden_test PRIVATE b70_inkling2_model b70_loader)
set(B70_INKLING_GOLDEN "" CACHE FILEPATH "Inkling FP32 CPU golden for the judge's self-check")
if(B70_INKLING_GOLDEN)
  add_test(NAME inkling2_golden_file_test COMMAND inkling2_golden_test "${B70_INKLING_GOLDEN}")
endif()

add_executable(inkling2_ops_gpu_test kernels/inkling2_ops_gpu_test.cc)
target_include_directories(inkling2_ops_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_ops_gpu_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_ops_gpu_test)
add_dependencies(inkling2_ops_gpu_test kernel_ink_glue_H2304 kernel_ink_glue_H2304_CTRL kernel_ink_glue_H2304_CTRL_SPLIT
                 kernel_ink_prep_Q24KV8_D128_REL16
                 kernel_kol_route_E128_T8_N128_L128_RENORM kernel_kol_route_E128_T8_N128_L128_RENORM_M1_FUSED
                 kernel_kol_attn_M1_T32_Q24KV8_REL16E1024_SINK_GATE_F
                 kernel_kol_moe_M2_E128_T8_D2304_I1152_CAP_NVFP4
                 kernel_kol_moe_M2_E128_T8_D2304_I1152_CAP_MXFP8)
foreach(M RANGE 1 16)   # the controllers' two projections at every row count
  add_dependencies(inkling2_ops_gpu_test kernel_gemv_bf16_M${M}_K4608_N64_C16_S16_INKCTRL
                   kernel_gemv_bf16_M${M}_K64_N2304_INKCTRL)
endforeach()
add_test(NAME inkling2_ops_gpu_test COMMAND inkling2_ops_gpu_test)

add_executable(inkling2_decode_test golden/inkling2_decode_test.cc)
target_include_directories(inkling2_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_decode_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS)
  add_dependencies(inkling2_decode_test kernel_${name})
endforeach()
# The DFlash 2 drafter's binaries an Inkling test binds (`dflash=`): the drafter block and its linears at Inkling's
# shapes (the gemm_sm rows the block adds, the batched draft's 2-bit head pass at 31 rows).
get_property(_ink_gemm_sm GLOBAL PROPERTY B70_GEMM_SM_KERNELS)
set(INKLING_DFLASH_DEPS)
foreach(name IN LISTS B70_DFLASH_KERNELS)
  list(APPEND INKLING_DFLASH_DEPS kernel_${name})
endforeach()
foreach(t IN LISTS _ink_gemm_sm)
  if(t MATCHES "_K(2304|9216|6912|4096)_N(2304|6144|13824|576|256|2048)_S[0-9]+_L1_mg(_c[0-9]+)?(_t[0-9]+)?(_pf)?(_xa)?(_rc32_pf1_g256)?$|_M31_K2304_N200064_S1_L3_mg_g256_xa_rs$")
    list(APPEND INKLING_DFLASH_DEPS ${t})
  endif()
endforeach()
foreach(M RANGE 1 8)   # its one-row context projections on gemv (the block's gemv rows)
  foreach(kns "9216_N2304_S8" "2304_N2048_S4")
    if(TARGET kernel_gemv_M${M}_K${kns}_L1)
      list(APPEND INKLING_DFLASH_DEPS kernel_gemv_M${M}_K${kns}_L1)
    endif()
  endforeach()
endforeach()
if(INKLING_DFLASH_DEPS)
  add_dependencies(inkling2_decode_test ${INKLING_DFLASH_DEPS})
endif()
set(B70_INKLING_PROMPT "" CACHE FILEPATH "Token IDs for the Inkling FP32 CPU golden")
# The tp tests' short prompt after their synthetic context: any real ids; the oracle set's golden code prompt.
set(B70_INKLING_BRIEF "${B70_ORACLE}/inkling/golden/code.ids" CACHE FILEPATH "Token IDs the Inkling tp tests end with")
if(B70_INKLING_SNAPSHOT AND B70_INKLING_GOLDEN AND B70_INKLING_PROMPT)
  add_test(NAME inkling2_decode_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
           "${B70_INKLING_PROMPT}" "${B70_INKLING_GOLDEN}")
  add_test(NAME inkling2_draft_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
           "${B70_INKLING_PROMPT}" "${B70_INKLING_GOLDEN}" draft)
endif()

# Drafted ids equal plain ids after a real prompt's prompt pass: 200 ids (bf16) and ~30k (both caches). A verify row is
# not bitwise the one-row step, so drafted ids may leave plain's at a near-tie (the int8 cache's 200-id case does at
# id 7, the bf16 one at id 30, 1.27 bf16 ulp): without a reference the engine's own replayed row judges a difference
# (the two ids its top two within 2 ulp); the golden ones below judge it by the f32 reference.
if(B70_INKLING_SNAPSHOT)
  foreach(c "200;prose-followup-200;bf16" "30000;prose-32768;bf16 kv8")
    list(GET c 0 len)
    list(GET c 1 file)
    list(GET c 2 caches)
    separate_arguments(caches)
    foreach(kv IN LISTS caches)
      add_test(NAME inkling2_same_ids_${len}_${kv}_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}" same
               "${B70_ORACLE}/inkling/prose/${file}.ids" ${len} 128 ${kv})
      set_tests_properties(inkling2_same_ids_${len}_${kv}_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    endforeach()
  endforeach()
  # The two prompts with an f32 golden, both caches: where drafted ids leave plain's, the reference row accepts both.
  foreach(g "compat;prose.compat" "4096;prose-4096.fp32")
    list(GET g 0 tag)
    list(GET g 1 file)
    foreach(kv bf16 kv8)
      add_test(NAME inkling2_same_ids_golden_${tag}_${kv}_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
               same-golden "${B70_ORACLE}/inkling/prose/${file}.golden.safetensors" ${kv})
      set_tests_properties(inkling2_same_ids_golden_${tag}_${kv}_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    endforeach()
  endforeach()
  # The int8 cache's ids, plain and drafted, judged by its own f32 reference (--kv int8; skipped, 77, until it is made).
  foreach(s "code;golden/code" "chat;golden/chat" "agentic;golden/agentic" "prose4096;prose/prose-4096")
    list(GET s 0 tag)
    list(GET s 1 stem)
    # the bf16 cache by the plain f32 reference beside them: the int8 cache's comparison
    add_test(NAME inkling2_golden_${tag}_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/${stem}.ids" "${B70_ORACLE}/inkling/${stem}.fp32.golden.safetensors")
    add_test(NAME inkling2_golden_${tag}_draft_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/${stem}.ids" "${B70_ORACLE}/inkling/${stem}.fp32.golden.safetensors" draft)
    add_test(NAME inkling2_golden_${tag}_kv8_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/${stem}.ids" "${B70_ORACLE}/inkling/${stem}.fp32-kv8.golden.safetensors" kv8)
    add_test(NAME inkling2_golden_${tag}_kv8_draft_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/${stem}.ids" "${B70_ORACLE}/inkling/${stem}.fp32-kv8.golden.safetensors" draft kv8)
    set_tests_properties(inkling2_golden_${tag}_test inkling2_golden_${tag}_draft_test inkling2_golden_${tag}_kv8_test
                         inkling2_golden_${tag}_kv8_draft_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  endforeach()
endif()

# DSpark's acceptance on code.ids, one card and tp, against a floor of 25 %: it keeps 36.0 % of its drafts on one card
# and 70.9 % under tp. Its window layers' attention over half the ring kept 6.5 % and every drafted id still matched.
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_accept_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}" accept
           "${B70_ORACLE}/inkling/golden/code.ids" floor=25)
  add_test(NAME inkling2_tp_accept_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}" accept
           "${B70_ORACLE}/inkling/golden/code.ids" floor=25 tp)
  set_tests_properties(inkling2_accept_test inkling2_tp_accept_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
endif()

# the same judgements with the DFlash 2 drafter in DSpark's place (dflash=DIR) - drafted ids equal plain or
# judged by the f32 golden, both caches, and the accept mode's one-submission round against the three calls.
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2)
  foreach(g "compat;prose.compat" "4096;prose-4096.fp32")
    list(GET g 0 tag)
    list(GET g 1 file)
    foreach(kv bf16 kv8)
      add_test(NAME inkling2_dflash_same_ids_golden_${tag}_${kv}_test COMMAND inkling2_decode_test
               "${B70_INKLING_SNAPSHOT}" same-golden "${B70_ORACLE}/inkling/prose/${file}.golden.safetensors" ${kv}
               "dflash=${B70_INKLING_DFLASH2}")
      set_tests_properties(inkling2_dflash_same_ids_golden_${tag}_${kv}_test PROPERTIES LABELS inkling
                           SKIP_RETURN_CODE 77)
    endforeach()
  endforeach()
  foreach(s "code;golden/code" "chat;golden/chat" "agentic;golden/agentic" "prose4096;prose/prose-4096")
    list(GET s 0 tag)
    list(GET s 1 stem)
    add_test(NAME inkling2_dflash_golden_${tag}_kv8_draft_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/${stem}.ids" "${B70_ORACLE}/inkling/${stem}.fp32-kv8.golden.safetensors" draft kv8
             "dflash=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_dflash_golden_${tag}_kv8_draft_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  endforeach()
  # floor 25 %: code.ids keeps 35.6 % of its drafts, chat.ids 47.1 %
  add_test(NAME inkling2_dflash_accept_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}" accept
           "${B70_ORACLE}/inkling/golden/code.ids" "${B70_ORACLE}/inkling/golden/chat.ids"
           "dflash=${B70_INKLING_DFLASH2}" floor=25)
  set_tests_properties(inkling2_dflash_accept_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
endif()

# card (two for tp; skipped, 77, without): Inkling's images - a request's embedding rows over the image tokens of the
# prompt pass, on one card and tp: identity rows, cuts through the image, the rows used, the drafter, nothing held
# over.
add_executable(inkling2_media_test runtime/inkling2_media_test.cc)
target_include_directories(inkling2_media_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_media_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_media_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_media_test COMMAND inkling2_media_test "${B70_INKLING_SNAPSHOT}")
  add_test(NAME inkling2_media_kv8_test COMMAND inkling2_media_test "${B70_INKLING_SNAPSHOT}" kv8)
  add_test(NAME inkling2_media_int8_test COMMAND inkling2_media_test "${B70_INKLING_SNAPSHOT}" int8)
  set_tests_properties(inkling2_media_test inkling2_media_kv8_test inkling2_media_int8_test
                       PROPERTIES LABELS "inkling;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  if(B70_INKLING_DFLASH2)   # the DFlash 2 drafter in DSpark's place
    add_test(NAME inkling2_dflash_media_test COMMAND inkling2_media_test "${B70_INKLING_SNAPSHOT}"
             "dflash=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_dflash_media_test PROPERTIES LABELS "inkling;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  endif()
endif()

# card 0: several requests on one card's KV page pool (the engine's pool form; the drafter off) - a request alone is
# the one-request engine, a row step of two requests bitwise each run alone, two requests decoding together against each
# alone, request 0 isolated from request 1, a prompt into a request's pages from mid-page, snapshots across the engines;
# bf16, the int8 cache and the int8 prompt pass.
# a verified row's bits whatever list computes it (one card, 1..8 rows against the plain step, both caches)
add_executable(inkling2_verify_rows_bitwise_test runtime/inkling2_verify_rows_bitwise_test.cc)
target_include_directories(inkling2_verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_verify_rows_bitwise_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_verify_rows_bitwise_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_verify_rows_bitwise_test COMMAND inkling2_verify_rows_bitwise_test "${B70_INKLING_SNAPSHOT}"
           "${B70_ORACLE}/inkling/golden")
  add_test(NAME inkling2_verify_rows_bitwise_kv8_test COMMAND inkling2_verify_rows_bitwise_test "${B70_INKLING_SNAPSHOT}"
           "${B70_ORACLE}/inkling/golden" kv8)
  set_tests_properties(inkling2_verify_rows_bitwise_test inkling2_verify_rows_bitwise_kv8_test PROPERTIES LABELS inkling
                       SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
add_executable(inkling2_pool_test runtime/inkling2_pool_test.cc)
target_include_directories(inkling2_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pool_test PRIVATE b70_inkling2_runtime b70_runtime b70_server)
if(TARGET b70_tokenizer)   # record= renders and encodes its prompts
  target_link_libraries(inkling2_pool_test PRIVATE b70_tokenizer)
  target_compile_definitions(inkling2_pool_test PRIVATE B70_HAVE_TOKENIZER)
endif()
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_pool_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_pool_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}" "${B70_ORACLE}/inkling/golden")
  add_test(NAME inkling2_pool_kv8_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}" "${B70_ORACLE}/inkling/golden"
           kv8)
  add_test(NAME inkling2_pool_int8_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}" "${B70_ORACLE}/inkling/golden"
           int8)
  set_tests_properties(inkling2_pool_test inkling2_pool_kv8_test inkling2_pool_int8_test PROPERTIES LABELS inkling
                       SKIP_RETURN_CODE 77)
  if(B70_INKLING_DFLASH2)   # the DFlash 2 drafter (packed int4): a request alone, the batched draft, rounds together
    foreach(kv "" "kv8")
      set(_n inkling2_pool_dflash_test)
      if(kv)
        set(_n inkling2_pool_dflash_kv8_test)
      endif()
      add_test(NAME ${_n} COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}" "${B70_ORACLE}/inkling/golden"
               "dflash=${B70_INKLING_DFLASH2}" ${kv})
      set_tests_properties(${_n} PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    endforeach()
    # a request paused in its answer and resumed: the ids it writes without the pause
    add_test(NAME inkling2_pool_pause_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "pause=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_pool_pause_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    # eight requests: the drafter's two groups (a batched pass and a rows commit each)
    add_test(NAME inkling2_pool_dflash8_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "dflash8=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_pool_dflash8_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    # the next round's draft submitted behind the running row step
    add_test(NAME inkling2_pool_behind_test COMMAND inkling2_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "behind=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_pool_behind_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  endif()
endif()
if(INKLING_DFLASH_DEPS)
  add_dependencies(inkling2_pool_test ${INKLING_DFLASH_DEPS})
endif()

# cli::SlotsEngineT over Inkling's traits with a mock pool engine (the real per-request adapter): several requests'
# row steps against each alone, truncate_to and a reset inside a run, lookup inside the drafter in a row step, the
# pending id sent once, every request's commit before any call. No card (cli/no_card.h).
b70_unit_test(inkling2_slots_test cli/inkling2_slots_test.cc b70_inkling2_runtime b70_runtime b70_server b70_l0)
set_tests_properties(inkling2_slots_test PROPERTIES LABELS inkling)

# Every virtual call of the server's two engine interfaces is answered by each engine adapter or named with its reason,
# cli::ReplicaEngine passes every one on, and the table of features a model, mode and number of requests has no empty
# cell (cli/engine_features_test.cc). Host only: types read by reflection, nothing constructed.
add_executable(engine_features_test cli/engine_features_test.cc)
target_include_directories(engine_features_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(engine_features_test PRIVATE b70_inkling2_runtime b70_qwen4exp_runtime b70_muse_runtime b70_runtime
                                                   b70_server b70_l0)
add_test(NAME engine_features_test COMMAND engine_features_test)

# The scheduler's prompt calls against what each engine's prompt pass takes (runtime/prompt_call.h), every model on one card
# and two: prompts alone, behind a prefix cache hit, with a system prompt's end inside, several at once, beside answers.
add_executable(prompt_calls_test cli/prompt_calls_test.cc)
target_include_directories(prompt_calls_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prompt_calls_test PRIVATE b70_inkling2_runtime b70_qwen4exp_runtime b70_muse_runtime b70_runtime
                                                b70_server b70_l0)
add_test(NAME prompt_calls_test COMMAND prompt_calls_test)

# cli::SlotsEngineT's batched DFlash step with sampled requests over a mock pool engine (the real per-request adapter,
# a mock drafter that walks like df_select.cl): each request's ids follow its own filtered rows (chi-square) - four
# requests of different temperatures, top-k / top-p and a greedy one in one row step, and one alone; every walk at
# its request's temperature with a seed of its own. No card (cli/no_card.h).
add_executable(dflash_sampled_slots_test cli/dflash_sampled_slots_test.cc)
target_include_directories(dflash_sampled_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_sampled_slots_test PRIVATE b70_inkling2_runtime b70_runtime b70_server b70_l0)
foreach(_part rows behind1 behind2 behind3 planned1 planned2 planned3 scheduler_tp scheduler_one)   # side by side
  add_test(NAME dflash_sampled_slots_${_part}_test COMMAND dflash_sampled_slots_test ${_part})
  set_tests_properties(dflash_sampled_slots_${_part}_test PROPERTIES LABELS dflash TIMEOUT 900)
endforeach()

# Muse Glimmer 1.5's planned rounds, chains and draft trees with the next draft behind them, over a stand-in engine under the
# scheduler and the prefix cache: a request's text to its end by max_tokens, a stop id or through a pause, and its next turn
# from the cache. No card.
b70_unit_test(muse_rounds_test cli/muse_rounds_test.cc b70_muse_runtime b70_server)

# `--parallel tp` against itself where the order is kept (two cards; skipped, 77, with one); its ids against the f32
# judge are inkling2_tp_decode_test / inkling2_tp_draft_test.
add_executable(inkling2_tp_test runtime/inkling2_tp_test.cc)
target_include_directories(inkling2_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_tp_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_tp_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_tp_test COMMAND inkling2_tp_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_BRIEF}")
  add_test(NAME inkling2_tp_kv8_test COMMAND inkling2_tp_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_BRIEF}" kv8)
  add_test(NAME inkling2_tp_int8_test COMMAND inkling2_tp_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_BRIEF}" int8)
  set_tests_properties(inkling2_tp_test inkling2_tp_kv8_test inkling2_tp_int8_test PROPERTIES SKIP_RETURN_CODE 77)
  if(B70_INKLING_DFLASH2)   # the DFlash 2 drafter whole on both cards
    add_test(NAME inkling2_dflash_tp_test COMMAND inkling2_tp_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_BRIEF}"
             "dflash=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_dflash_tp_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  endif()
endif()
# Several requests under tp (two cards; skipped, 77, with one): a request alone is the one-request tp engine, the cards'
# page
# tables equal after every pool operation, four requests' row steps with both cards' ids equal.
add_executable(inkling2_tp_pool_test runtime/inkling2_tp_pool_test.cc)
target_include_directories(inkling2_tp_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_tp_pool_test PRIVATE b70_inkling2_runtime b70_runtime b70_server)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_tp_pool_test kernel_${name})
endforeach()
if(INKLING_DFLASH_DEPS)
  add_dependencies(inkling2_tp_pool_test ${INKLING_DFLASH_DEPS})
endif()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_tp_pool_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
           "${B70_ORACLE}/inkling/golden")
  add_test(NAME inkling2_tp_pool_kv8_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
           "${B70_ORACLE}/inkling/golden" kv8)
  add_test(NAME inkling2_tp_pool_int8_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
           "${B70_ORACLE}/inkling/golden" int8)
  set_tests_properties(inkling2_tp_pool_test inkling2_tp_pool_kv8_test inkling2_tp_pool_int8_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  if(B70_INKLING_DFLASH2)
    add_test(NAME inkling2_tp_pool_dflash_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "dflash=${B70_INKLING_DFLASH2}")
    add_test(NAME inkling2_tp_pool_pause_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "pause=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_tp_pool_pause_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
    add_test(NAME inkling2_tp_pool_dflash8_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "dflash8=${B70_INKLING_DFLASH2}")
    add_test(NAME inkling2_tp_pool_behind_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "behind=${B70_INKLING_DFLASH2}")
    add_test(NAME inkling2_tp_pool_many_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "many=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_tp_pool_dflash_test inkling2_tp_pool_dflash8_test inkling2_tp_pool_behind_test
                         inkling2_tp_pool_many_test
                         PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  endif()
endif()
if(B70_INKLING_SNAPSHOT AND B70_INKLING_GOLDEN AND B70_INKLING_PROMPT)
  add_test(NAME inkling2_tp_decode_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
           "${B70_INKLING_PROMPT}" "${B70_INKLING_GOLDEN}" tp)
  add_test(NAME inkling2_tp_draft_test COMMAND inkling2_decode_test "${B70_INKLING_SNAPSHOT}"
           "${B70_INKLING_PROMPT}" "${B70_INKLING_GOLDEN}" draft tp)
  set_tests_properties(inkling2_tp_decode_test inkling2_tp_draft_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(inkling2_prefill_test golden/inkling2_prefill_test.cc)
target_include_directories(inkling2_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_prefill_test PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_prefill_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT AND B70_INKLING_GOLDEN)
  add_test(NAME inkling2_prefill_prose_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_GOLDEN}")
endif()
# judge sets (tools/oracle/inkling_refs.sh; skipped, 77, until they are made): the golden prompts with the
# bf16 cache and every set with `--kv-cache int8` against its int8-aware references.
if(B70_INKLING_SNAPSHOT)
  set(_ink "${B70_ORACLE}/inkling")
  foreach(p code chat agentic)
    add_test(NAME inkling2_prefill_${p}_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
             "${_ink}/golden/${p}.fp32.golden.safetensors" "${_ink}/golden/${p}.bf16.golden.safetensors")
    add_test(NAME inkling2_prefill_${p}_kv8_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
             "${_ink}/golden/${p}.fp32-kv8.golden.safetensors" "${_ink}/golden/${p}.bf16-kv8.golden.safetensors" kv8)
    # the int8 prompt pass (on the int8 cache) against the same int8-aware references.
    add_test(NAME inkling2_prefill_${p}_int8_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
             "${_ink}/golden/${p}.fp32-kv8.golden.safetensors" "${_ink}/golden/${p}.bf16-kv8.golden.safetensors" int8)
    set_tests_properties(inkling2_prefill_${p}_test inkling2_prefill_${p}_kv8_test inkling2_prefill_${p}_int8_test
                         PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  # The agentic prompt under tp, as inkling2_prefill_agentic_test on one card: 12,116 ids in 4,096-row chunks, the last
  # 3,924 rows with an 84-row tail past its 256-row tiles (a linear's whole N in one slab once wrote that tail past
  # its padded output: DEVICE_LOST under tp).
  add_test(NAME inkling2_prefill_agentic_tp_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
           "${_ink}/golden/agentic.fp32.golden.safetensors" "${_ink}/golden/agentic.bf16.golden.safetensors" tp)
  set_tests_properties(inkling2_prefill_agentic_tp_test PROPERTIES SKIP_RETURN_CODE 77)
  foreach(n 4096 32768)
    foreach(mode kv8 int8)
      add_test(NAME inkling2_prefill_prose${n}_${mode}_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
               "${_ink}/prose/prose-${n}.fp32-kv8.golden.safetensors"
               "${_ink}/prose/prose-${n}.bf16-kv8.golden.safetensors" ${mode})
      set_tests_properties(inkling2_prefill_prose${n}_${mode}_test PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
  endforeach()
endif()
foreach(size 4K 32K)
  set(B70_INKLING_PREFILL_${size} "" CACHE FILEPATH "Inkling ${size} FP32 prompt golden")
  set(B70_INKLING_PREFILL_${size}_BF16 "" CACHE FILEPATH "Inkling ${size} BF16 prompt golden twin")
  if(B70_INKLING_SNAPSHOT AND B70_INKLING_PREFILL_${size} AND B70_INKLING_PREFILL_${size}_BF16)
    add_test(NAME inkling2_prefill_${size}_test COMMAND inkling2_prefill_test "${B70_INKLING_SNAPSHOT}"
             "${B70_INKLING_PREFILL_${size}}" "${B70_INKLING_PREFILL_${size}_BF16}")
  endif()
endforeach()
# Inkling's chat template (thinkingmachines/Inkling-2-Mini at b85c3cfa's chat_template.jinja, vendored with
# its tokenizer_config / generation_config at tests/tokenizer/inkling2/, Apache-2.0) on 20 message lists (every effort level
# and a number, tools, a call history, tool results, reasoning, content parts, an image part; an unknown effort and an
# audio part refused by the template) against transformers' apply_chat_template (tools/tokenizer/dump_inkling2.py); and its
# tokenizer against HF's (ignore_merges words, the corpus, every render's ids, the A4 set's ids once the CPU queue made it).
if(B70_TOKENIZER_ENABLED)
  add_test(NAME template_inkling2_test COMMAND template_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/inkling2 inkling2_template_cases.json inkling2)
  b70_hf_snapshot(B70_INKLING2_TOKENIZER_JSON models--thinkingmachines--Inkling-2-Mini
    b85c3cfa615fc413cc9af3379f491b963f3b586a /tokenizer.json FILEPATH
    "Inkling 2 Mini's tokenizer.json for inkling2_tokenizer_test (-D or the environment variable)")
  add_executable(inkling2_tokenizer_test tokenizer/inkling2_tokenizer_test.cc)
  target_include_directories(inkling2_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(inkling2_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME inkling2_tokenizer_test COMMAND inkling2_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/inkling2 ${B70_INKLING2_TOKENIZER_JSON} ${B70_ORACLE}/inkling/a4/set)
  set_tests_properties(template_inkling2_test inkling2_tokenizer_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
endif()
# The serial server's prompt encode (tok::Tokenizer::encode_extending: the ids of the previous prompt's shared start
# kept) equals encode on growing, edited, cut and unrelated conversations - Qwen3.8's, Inkling's
# and Kolibri's tokenizers; each one absent is skipped.
if(B70_TOKENIZER_ENABLED)
  add_executable(tokenizer_extend_test tokenizer/tokenizer_extend_test.cc)
  target_include_directories(tokenizer_extend_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tokenizer_extend_test PRIVATE b70_tokenizer)
  add_test(NAME tokenizer_extend_test COMMAND tokenizer_extend_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    default=template_ ${B70_INKLING2_TOKENIZER_JSON}=inkling2_template_
    ${B70_KOLIBRI_TOKENIZER_JSON}=kolibri_template_)
  set_tests_properties(tokenizer_extend_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
# A long text's encode in pieces on several threads equals the encode on one (encode, encode_plain, encode_extending)
# on the corpus, a ~32k-id chat prompt and the golden prompts - Qwen3.8's, Qwen4-35B-A3B's, Flash-Next's, Inkling's and
# Kolibri's tokenizers; each one absent is skipped.
if(B70_TOKENIZER_ENABLED)
  add_executable(tokenizer_pieces_test tokenizer/tokenizer_pieces_test.cc)
  target_include_directories(tokenizer_pieces_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tokenizer_pieces_test PRIVATE b70_tokenizer)
  add_test(NAME tokenizer_pieces_test COMMAND tokenizer_pieces_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts default ${B70_QWEN4_TOKENIZER_JSON} ${B70_Q4EXP_TOKENIZER_JSON}
    ${B70_INKLING2_TOKENIZER_JSON}
    ${B70_KOLIBRI_TOKENIZER_JSON})
  set_tests_properties(tokenizer_pieces_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
# host, the checkpoint's headers: Inkling's served context on one card - with and without the drafter,
# bf16 and int8 cache (replica plans the same on each card), and the refusal of what does not fit.
add_executable(inkling2_plan_test runtime/inkling2_plan_test.cc)
target_include_directories(inkling2_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_plan_test PRIVATE b70_inkling2_plan b70_runtime)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_plan_test COMMAND inkling2_plan_test "${B70_INKLING_SNAPSHOT}" ${B70_INKLING_DFLASH2})
  set_tests_properties(inkling2_plan_test PROPERTIES LABELS inkling)
endif()
# card: Inkling's prefix-cache snapshots through the scheduler and the serving adapter - a
# follow-up turn, a fork after 4096, the same prompt again (the head image), --prefix-split-last and a reset after a
# long session, each bitwise its cold run, plain and drafted; bf16 and int8 cache.
add_executable(inkling2_snapshot_test runtime/inkling2_snapshot_test.cc)
target_include_directories(inkling2_snapshot_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_snapshot_test PRIVATE b70_inkling2_runtime b70_server)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(inkling2_snapshot_test kernel_${name})
endforeach()
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_snapshot_test COMMAND inkling2_snapshot_test "${B70_INKLING_SNAPSHOT}")
  add_test(NAME inkling2_snapshot_kv8_test COMMAND inkling2_snapshot_test "${B70_INKLING_SNAPSHOT}" kv8)
  add_test(NAME inkling2_snapshot_int8_test COMMAND inkling2_snapshot_test "${B70_INKLING_SNAPSHOT}" int8)
  set_tests_properties(inkling2_snapshot_test inkling2_snapshot_kv8_test inkling2_snapshot_int8_test PROPERTIES
                       LABELS inkling SKIP_RETURN_CODE 77
                       TIMEOUT 3600)
  if(B70_INKLING_DFLASH2)   # the DFlash 2 drafter's rings in the snapshots, one card, both caches
    add_test(NAME inkling2_dflash_snapshot_test COMMAND inkling2_snapshot_test "${B70_INKLING_SNAPSHOT}"
             "dflash=${B70_INKLING_DFLASH2}")
    add_test(NAME inkling2_dflash_snapshot_kv8_test COMMAND inkling2_snapshot_test "${B70_INKLING_SNAPSHOT}" kv8
             "dflash=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_dflash_snapshot_test inkling2_dflash_snapshot_kv8_test PROPERTIES LABELS inkling
                         SKIP_RETURN_CODE 77 TIMEOUT 3600)
  endif()
endif()
# host: Inkling's reasoning, text and JSON call blocks (server/toolcall_inkling2.h) - the template's
# round trip, drift, refusals, cuts and a 1000-output fuzz, every parse split-invariant.
add_executable(toolcall_inkling2_test server/toolcall_inkling2_test.cc)
target_include_directories(toolcall_inkling2_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_inkling2_test PRIVATE b70_server)
add_test(NAME toolcall_inkling2_test COMMAND toolcall_inkling2_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
set_tests_properties(toolcall_inkling2_test PROPERTIES LABELS inkling)
# host: the server's Inkling chat path with the real template over a mock engine - thinking off ends the prompt in an open
# text block and the reply is the answer; thinking on comes back as reasoning_content; no block marker
# reaches a client, body or stream.
if(B70_TOKENIZER_ENABLED)
  add_executable(inkling_server_test server/inkling_server_test.cc)
  target_include_directories(inkling_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(inkling_server_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME inkling_server_test COMMAND inkling_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/inkling2)
  set_tests_properties(inkling_server_test PROPERTIES LABELS inkling)
  add_test(NAME template_muse15_test COMMAND template_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15 muse15_template_cases.json muse15)
  b70_hf_snapshot(B70_MUSE15_TOKENIZER_JSON models--meta-models--Muse-Glimmer-1.5-30B-INT4
    a40eef960bfbb0afd41ced4ba1fc168f46d968bf /tokenizer.json FILEPATH
    "Muse Glimmer 1.5 tokenizer.json for muse15_tokenizer_test (-D or the environment variable)")
  add_executable(muse15_tokenizer_test tokenizer/muse15_tokenizer_test.cc)
  target_include_directories(muse15_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse15_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME muse15_tokenizer_test COMMAND muse15_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15 ${B70_MUSE15_TOKENIZER_JSON})
  set_tests_properties(template_muse15_test muse15_tokenizer_test PROPERTIES LABELS muse SKIP_RETURN_CODE 77)
  add_executable(muse_server_test server/muse_server_test.cc)
  target_include_directories(muse_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse_server_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME muse_server_test COMMAND muse_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15)
endif()
b70_unit_test(muse_plan_test runtime/muse_plan_test.cc b70_muse_model b70_dflash_model)

b70_unit_test(muse_tree_reach_test runtime/muse_tree_reach_test.cc b70_muse_runtime)

b70_hf_snapshot(B70_MUSE15_SNAPSHOT models--meta-models--Muse-Glimmer-1.5-30B-INT4
  a40eef960bfbb0afd41ced4ba1fc168f46d968bf "" PATH
  "Muse Glimmer 1.5 INT4 snapshot for muse_vision_test, muse_byte_test and muse_golden_test")

# The image path against transformers on the CPU: the oracle's cases under $B70_DATA/oracle-out/muse-vision
# (tools/oracle/muse_vision_ref.py writes them) and the release's snapshot. SKIP 77 without a card, the snapshot or the
# cases.
add_executable(muse_vision_test runtime/muse_vision_test.cc)
target_include_directories(muse_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_vision_test PRIVATE b70_vision_tower b70_vision b70_l0)
b70_target_kernel_dir(muse_vision_test)
add_dependencies(muse_vision_test kernel_vis_ln_1536 kernel_vis_flash_attn_hd96 kernel_vis_muse
                 kernel_vis_epi_bias kernel_vis_epi_resid kernel_vis_epi_gelu_erf kernel_pf_gemm_T0
                 kernel_pf_gemm_small_A2_B2_S4 kernel_pf_gemm_small_A4_B2_S4)
add_test(NAME muse_vision_test COMMAND muse_vision_test "${B70_MUSE15_SNAPSHOT}" ${B70_ORACLE}/muse-vision)
set_tests_properties(muse_vision_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)

add_executable(muse_byte_test runtime/muse_byte_test.cc)
target_include_directories(muse_byte_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_byte_test PRIVATE b70_muse_runtime)
b70_target_kernel_dir(muse_byte_test)
add_dependencies(muse_byte_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_TP_KERNELS})
foreach(_m load replay prefill consistency snapshot)
  set(_tname "muse_${_m}_test")
  if(_m STREQUAL "load")
    set(_tname muse_load_readback_test)
  elseif(_m STREQUAL "replay")
    set(_tname muse_replay_determinism_test)
  elseif(_m STREQUAL "prefill")
    set(_tname muse_prefill_determinism_test)
  elseif(_m STREQUAL "consistency")
    set(_tname muse_prefill_consistency_test)
  endif()
  add_test(NAME ${_tname} COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" ${_m})
  set_tests_properties(${_tname} PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 600)
endforeach()

# A prefix cache hit against a cold run around 4,096 and 8,192 positions: both prompt passes, one card and both.
add_test(NAME muse_cache_hits_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits)
add_test(NAME muse_cache_hits_int8_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits --w4a8)
# The hit restored into a second request's place (`--max-num-seqs 2`).
add_test(NAME muse_cache_hits_seqs_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits --seqs 2)
set_tests_properties(muse_cache_hits_test muse_cache_hits_int8_test muse_cache_hits_seqs_test
                     PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME muse_cache_hits_tp_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits --tp)
add_test(NAME muse_cache_hits_tp_int8_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits --tp --w4a8)
add_test(NAME muse_cache_hits_tp_seqs_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" hits --tp --seqs 2)
set_tests_properties(muse_cache_hits_tp_test muse_cache_hits_tp_int8_test muse_cache_hits_tp_seqs_test
                     PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)

# A prompt read in cut calls beside running requests against the same prompt alone.
add_test(NAME muse_cut_calls_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" cuts --seqs 2)
add_test(NAME muse_cut_calls_int8_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" cuts --seqs 2 --w4a8)
set_tests_properties(muse_cut_calls_test muse_cut_calls_int8_test
                     PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME muse_cut_calls_tp_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" cuts --seqs 2 --tp)
add_test(NAME muse_cut_calls_tp_int8_test COMMAND muse_byte_test "${B70_MUSE15_SNAPSHOT}" cuts --seqs 2 --tp --w4a8)
set_tests_properties(muse_cut_calls_tp_test muse_cut_calls_tp_int8_test
                     PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)

b70_hf_snapshot(B70_MUSE15_DFLASH_SNAPSHOT models--meta-models--Muse-Glimmer-1.5-30B-INT4-assistant
  1966a87abdb368b106ae19d1382667ecf6d0b928 "" PATH
  "Muse Glimmer 1.5 INT4 DFlash 2 drafter snapshot for the Muse tests that draft")
add_executable(muse_verify_rows_bitwise_test runtime/muse_verify_rows_bitwise_test.cc)
target_include_directories(muse_verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_verify_rows_bitwise_test PRIVATE b70_muse_runtime)
b70_target_kernel_dir(muse_verify_rows_bitwise_test)
add_dependencies(muse_verify_rows_bitwise_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS}
                 ${B70_MUSE_DFLASH_KERNELS} ${B70_MUSE_TP_KERNELS})
# One request's lists, then two requests' rows in one list with the drafter's cache behind them and one draft pass over
# up to eight; one card, then both (`tp`).
add_test(NAME muse_verify_rows_bitwise_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts")
add_test(NAME muse_verify_rows_bitwise_seqs_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --seqs 8 --draft "${B70_MUSE15_DFLASH_SNAPSHOT}")
set_tests_properties(muse_verify_rows_bitwise_test muse_verify_rows_bitwise_seqs_test
                     PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME muse_verify_rows_bitwise_tp_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --tp)
add_test(NAME muse_verify_rows_bitwise_tp_seqs_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --tp --seqs 8 --draft "${B70_MUSE15_DFLASH_SNAPSHOT}")
set_tests_properties(muse_verify_rows_bitwise_tp_test muse_verify_rows_bitwise_tp_seqs_test
                     PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the draft pass of eight requests alone: each request's drafts its own pass's, then the pass timed with a linear's 32
# rows in one launch and in two; one card, then both
add_test(NAME muse_draft_pass_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --draft-pass --seqs 8 --draft "${B70_MUSE15_DFLASH_SNAPSHOT}")
set_tests_properties(muse_draft_pass_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME muse_draft_pass_tp_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --tp --draft-pass --seqs 8 --draft "${B70_MUSE15_DFLASH_SNAPSHOT}")
set_tests_properties(muse_draft_pass_tp_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77
                     TIMEOUT 900)
# sixteen requests on two cards: nine to sixteen requests' blocks in one pass, each request's drafts its own pass's
add_test(NAME muse_draft_pass_tp16_test
         COMMAND muse_verify_rows_bitwise_test "${B70_MUSE15_SNAPSHOT}" "${CMAKE_SOURCE_DIR}/tests/golden/prompts"
                 --tp --draft-pass --seqs 16 --draft "${B70_MUSE15_DFLASH_SNAPSHOT}")
set_tests_properties(muse_draft_pass_tp16_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77
                     TIMEOUT 900)

add_executable(muse_dflash_test runtime/muse_dflash_test.cc)
target_include_directories(muse_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_dflash_test PRIVATE b70_muse_runtime)
if(TARGET b70_tokenizer)   # --record renders and encodes its prompts
  target_link_libraries(muse_dflash_test PRIVATE b70_server b70_tokenizer)
  target_compile_definitions(muse_dflash_test PRIVATE B70_HAVE_TOKENIZER)
endif()
b70_target_kernel_dir(muse_dflash_test)
add_dependencies(muse_dflash_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_DFLASH_KERNELS})
add_test(NAME muse_dflash_test
         COMMAND muse_dflash_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                 "${CMAKE_SOURCE_DIR}/tests/golden/prompts")
set_tests_properties(muse_dflash_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)

add_executable(muse_slots_test runtime/muse_slots_test.cc)
target_include_directories(muse_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_slots_test PRIVATE b70_muse_runtime b70_server)
b70_target_kernel_dir(muse_slots_test)
add_dependencies(muse_slots_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_DFLASH_KERNELS})
add_test(NAME muse_slots_test
         COMMAND muse_slots_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                 "${CMAKE_SOURCE_DIR}/tests/golden/prompts")
set_tests_properties(muse_slots_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)

# The global layers' page pool under several requests: one load a card mode, about a minute.
add_executable(muse_pool_test runtime/muse_pool_test.cc)
target_include_directories(muse_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_pool_test PRIVATE b70_muse_runtime b70_server)
b70_target_kernel_dir(muse_pool_test)
add_dependencies(muse_pool_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_DFLASH_KERNELS}
                 ${B70_MUSE_TP_KERNELS})
add_test(NAME muse_pool_test COMMAND muse_pool_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                                     "${CMAKE_SOURCE_DIR}/tests/golden/prompts")
add_test(NAME muse_pool_tp_test COMMAND muse_pool_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                                        "${CMAKE_SOURCE_DIR}/tests/golden/prompts" --tp)
# the next round's draft submitted behind the running row step
add_test(NAME muse_pool_behind_test COMMAND muse_pool_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                                            "${CMAKE_SOURCE_DIR}/tests/golden/prompts" --behind)
add_test(NAME muse_pool_behind_tp_test COMMAND muse_pool_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}"
                                               "${CMAKE_SOURCE_DIR}/tests/golden/prompts" --tp --behind)
set_tests_properties(muse_pool_behind_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
set_tests_properties(muse_pool_behind_tp_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
set_tests_properties(muse_pool_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
set_tests_properties(muse_pool_tp_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)

add_executable(muse_tp_test runtime/muse_tp_test.cc)
target_include_directories(muse_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_tp_test PRIVATE b70_muse_runtime b70_server)
b70_target_kernel_dir(muse_tp_test)
add_dependencies(muse_tp_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_DFLASH_KERNELS}
                 ${B70_MUSE_TP_KERNELS})
add_test(NAME muse_tp_test
         COMMAND muse_tp_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}")
# The same with what a default server runs: the l0 pass, no --deterministic, one request, the drafter, and a context
# past the sliding rings' 8192 rows.
add_test(NAME muse_tp_served_test
         COMMAND muse_tp_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}" --l0 --no-deterministic
                 --seqs 1 --max-len 16384)
set_tests_properties(muse_tp_test muse_tp_served_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint"
                     SKIP_RETURN_CODE 77 TIMEOUT 1800)

# A request's image rows in the prompt pass, the rows the model's own embedding rows: the bits of the text prompt. One
# card and two, both passes, the drafter attached. SKIP 77 without the snapshot or the cards.
add_executable(muse_media_test runtime/muse_media_test.cc)
target_include_directories(muse_media_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_media_test PRIVATE b70_muse_runtime)
b70_target_kernel_dir(muse_media_test)
add_dependencies(muse_media_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_VERIFY_KERNELS} ${B70_MUSE_DFLASH_KERNELS}
                 ${B70_MUSE_TP_KERNELS})
foreach(_pass l0 l0-int8)
  set(_flag "")
  if(_pass STREQUAL "l0-int8")
    set(_flag --l0-int8)
  endif()
  add_test(NAME muse_media_${_pass}_test
           COMMAND muse_media_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}" ${_flag})
  set_tests_properties(muse_media_${_pass}_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77
                       TIMEOUT 900)
  add_test(NAME muse_media_tp_${_pass}_test
           COMMAND muse_media_test "${B70_MUSE15_SNAPSHOT}" "${B70_MUSE15_DFLASH_SNAPSHOT}" --tp ${_flag})
  set_tests_properties(muse_media_tp_${_pass}_test PROPERTIES LABELS "muse_gpu;two_cards;checkpoint"
                       SKIP_RETURN_CODE 77 TIMEOUT 900)
endforeach()

add_executable(muse_golden_test golden/muse_golden_test.cc)
target_include_directories(muse_golden_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_golden_test PRIVATE b70_muse_runtime b70_loader)
b70_target_kernel_dir(muse_golden_test)
add_dependencies(muse_golden_test ${B70_MUSE_ENGINE_KERNELS} ${B70_MUSE_TP_KERNELS})
# The judge is qat-f32; `baseline:` its bf16 twin and `spread:` the judge's own recipe in another pass shape are the
# reference's own spread the engine is held to. Two cards are judged against the two-scale set qat-f32-split2.
foreach(_p prose code cjk)
  set(_muse_refs "baseline:${B70_ORACLE}/muse/qat-bf16/${_p}.golden.safetensors"
    "spread:${B70_ORACLE}/muse/qat-f32-reorder/${_p}.golden.safetensors"
    --prompt "${CMAKE_CURRENT_SOURCE_DIR}/golden/prompts/muse_${_p}.ids")
  add_test(NAME muse_golden_${_p}_decode_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32/${_p}.golden.safetensors" ${_muse_refs})
  add_test(NAME muse_golden_${_p}_prefill_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32/${_p}.golden.safetensors" ${_muse_refs} --prefill)
  add_test(NAME muse_golden_${_p}_prefill_int8_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32/${_p}.golden.safetensors" ${_muse_refs} --prefill --w4a8)
  add_test(NAME muse_golden_${_p}_tp_decode_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32-split2/${_p}.golden.safetensors" ${_muse_refs} --tp)
  add_test(NAME muse_golden_${_p}_tp_prefill_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32-split2/${_p}.golden.safetensors" ${_muse_refs} --tp --prefill)
  add_test(NAME muse_golden_${_p}_tp_prefill_int8_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32-split2/${_p}.golden.safetensors" ${_muse_refs} --tp --prefill --w4a8)
  set_tests_properties(muse_golden_${_p}_decode_test muse_golden_${_p}_prefill_test muse_golden_${_p}_prefill_int8_test
    PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 600)
  set_tests_properties(muse_golden_${_p}_tp_decode_test muse_golden_${_p}_tp_prefill_test
    muse_golden_${_p}_tp_prefill_int8_test
    PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
endforeach()
# The long prompts (3,240, 4,096 and 10,782 ids: past the 2,048-key window, a 4,096-row chunk and 8,192 positions),
# prompt pass only.
foreach(_p long 4k agentic)
  set(_muse_refs "baseline:${B70_ORACLE}/muse/qat-bf16/${_p}.golden.safetensors"
    --prompt "${CMAKE_CURRENT_SOURCE_DIR}/golden/prompts/muse_${_p}.ids" --prefill)
  add_test(NAME muse_golden_${_p}_prefill_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32/${_p}.golden.safetensors" ${_muse_refs})
  add_test(NAME muse_golden_${_p}_prefill_int8_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32/${_p}.golden.safetensors" ${_muse_refs} --w4a8)
  add_test(NAME muse_golden_${_p}_tp_prefill_test COMMAND muse_golden_test "${B70_MUSE15_SNAPSHOT}"
    "${B70_ORACLE}/muse/qat-f32-split2/${_p}.golden.safetensors" ${_muse_refs} --tp)
  set_tests_properties(muse_golden_${_p}_prefill_test muse_golden_${_p}_prefill_int8_test
    PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  set_tests_properties(muse_golden_${_p}_tp_prefill_test
    PROPERTIES LABELS "muse_gpu;two_cards;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
endforeach()
