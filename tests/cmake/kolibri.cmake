# ==== Kolibri-1 decode (label kolibri) ==== (begin) ====
# One delimited block for every Kolibri decode registration (and Kolibri's blocks stay apart). Host
# tests first (they run on the Mac), then the card's (GPU only; validation
# queue row 24). Real-checkpoint tests SKIP (77) until checkpoint exists; the synthetic
# checkpoints (tools/oracle/kolibri_ref.py synth) carry KL2 / KL3 before it.
# the model table.
add_executable(kolibri1_test model/kolibri1_test.cc)
target_include_directories(kolibri1_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kolibri1_test PRIVATE b70_kolibri_model)
add_test(NAME kolibri1_test COMMAND kolibri1_test ${CMAKE_SOURCE_DIR}/tests/model/kolibri1/config.json
  ${CMAKE_SOURCE_DIR}/tests/model/kolibri1/synth5_bf16attn.json)
set_tests_properties(kolibri1_test PROPERTIES LABELS kolibri)
# the loader's host half on a synthetic checkpoint (both attention arms), the RoPE table
# against torch's; then the card's load of the synthetic checkpoints and of the real one truncated.
foreach(t kolibri1_repack_test kolibri1_rope_test)
  add_executable(${t} loader/${t}.cc)
  target_include_directories(${t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(${t} PRIVATE b70_kolibri_loader)
  add_test(NAME ${t} COMMAND ${t})
  set_tests_properties(${t} PROPERTIES LABELS kolibri)
endforeach()
set(B70_KOLIBRI_SNAPSHOT "urakozz/Kolibri-1-W4A16-g64-AutoRound-GPTQ" CACHE STRING "Kolibri-1 int4 checkpoint")
set(B70_KOLIBRI_SYNTH_DIR "${B70_ORACLE}/kolibri/synth" CACHE PATH
  "The synthetic checkpoints and golden sets (tools/oracle/kolibri_ref.py synth)")
add_executable(kolibri1_load_checkpoint_test loader/kolibri1_load_checkpoint_test.cc)
target_include_directories(kolibri1_load_checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kolibri1_load_checkpoint_test PRIVATE b70_kolibri_loader b70_l0)
add_test(NAME kolibri1_load_synth_int4attn_test COMMAND kolibri1_load_checkpoint_test ${B70_KOLIBRI_SYNTH_DIR}/int4attn/ckpt)
add_test(NAME kolibri1_load_synth_bf16attn_test COMMAND kolibri1_load_checkpoint_test ${B70_KOLIBRI_SYNTH_DIR}/bf16attn/ckpt int8)
add_test(NAME kolibri1_load_partial_test COMMAND kolibri1_load_checkpoint_test ${B70_KOLIBRI_SNAPSHOT} bf16 30)
set_tests_properties(kolibri1_load_synth_int4attn_test kolibri1_load_synth_bf16attn_test kolibri1_load_partial_test
  PROPERTIES LABELS "checkpoint;kolibri" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the kernels' host twin (tests/kernels/kolibri_ref.h) against kolibri_ref.py's own outputs
# (tests/kernels/kolibri_fixture.h) and the semantics' properties. Host only, headers only.
b70_unit_test(kolibri_ref_test kernels/kolibri_ref_test.cc)
set_tests_properties(kolibri_ref_test PROPERTIES LABELS kolibri)
if(B70_KOLIBRI)
  # Every binary a Kolibri decode list binds, any arm / head / attention: the kolibri kernel table's rows
  # (src/kernels/CMakeLists.txt's Kolibri block).
  list(TRANSFORM B70_KOLIBRI_DECODE_KERNELS PREPEND kernel_ OUTPUT_VARIABLE KOLIBRI_DECODE_TARGETS)
  # Host: the names the capture binds (kernels::kolibri::decode_variants) are exactly the table's.
  add_executable(kolibri_variant_names_test kernels/kolibri_variant_names_test.cc)
  target_include_directories(kolibri_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_variant_names_test PRIVATE b70_kolibri_model)
  b70_target_kernel_dir(kolibri_variant_names_test)
  add_test(NAME kolibri_variant_names_test COMMAND kolibri_variant_names_test)
  set_tests_properties(kolibri_variant_names_test PROPERTIES LABELS kolibri)
  # K1 on the card: every Kolibri kernel at the real shapes against kolibri_ref.h (no checkpoint).
  add_executable(kolibri_kernels_test kernels/kolibri_kernels_test.cc)
  target_include_directories(kolibri_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_kernels_test PRIVATE b70_l0 b70_kolibri_loader)
  b70_target_kernel_dir(kolibri_kernels_test)
  add_dependencies(kolibri_kernels_test ${KOLIBRI_DECODE_TARGETS})
  add_test(NAME kolibri_kernels_test COMMAND kolibri_kernels_test)
  set_tests_properties(kolibri_kernels_test PROPERTIES LABELS kolibri TIMEOUT 900)
endif()
# the runtime. The planner and the launch counts on the host ...
b70_unit_test(kolibri_plan_test runtime/kolibri_plan_test.cc b70_kolibri_plan)
set_tests_properties(kolibri_plan_test PROPERTIES LABELS kolibri)
# ... and on the card: plan == allocation, K3 replay determinism and the ring (kolibri_decode_test); KL2,
# the tie-aware gate with the routing diagnostic (kolibri_golden_test) on both synthetic arms, flash and
# eager, and the int8 head; the real checkpoint truncated to 30 layers on one card (kolibri_partial_test,
# development mode; needs the real checkpoint). SKIP 77 without the data (tools/oracle/kolibri_ref.py).
if(B70_KOLIBRI)
  set(B70_KOLIBRI_ORACLE_DIR "${B70_ORACLE}/kolibri/golden"
    CACHE PATH "The real checkpoint's golden set (kolibri_oracle.sh real): <prompt>.ids + .golden.safetensors")
  # Kolibri's golden gates judged by the f32 reference teacher-forced on each
  # golden's tokens (kolibri_oracle.sh real-f32 / synth-f32; kolibri_golden_test.cc / kolibri_partial_test.cc
  # `--judge=`): the engine no further from f32 than the bf16 golden.
  set(B70_KOLIBRI_F32_DIR "${B70_ORACLE}/kolibri/f32"
    CACHE PATH "The real checkpoint's f32 judge (kolibri_oracle.sh real-f32)")
  set(B70_KOLIBRI_SYNTH_F32_DIR "${B70_ORACLE}/kolibri/synth-f32"
    CACHE PATH "The synthetic arms' f32 judges, <arm>/ (kolibri_oracle.sh synth-f32)")
  foreach(t kolibri_decode_test kolibri_golden_test kolibri_partial_test)
    if(t STREQUAL "kolibri_decode_test")
      add_executable(${t} runtime/${t}.cc)
    else()
      add_executable(${t} golden/${t}.cc)
    endif()
    target_include_directories(${t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(${t} PRIVATE b70_kolibri_runtime b70_l0)
    b70_target_kernel_dir(${t})
    add_dependencies(${t} ${KOLIBRI_DECODE_TARGETS})
  endforeach()
  set(_kol_synth ${B70_KOLIBRI_SYNTH_DIR})
  add_test(NAME kolibri_decode_synth_test COMMAND kolibri_decode_test ${_kol_synth}/int4attn/ckpt
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/kolibri_bench.ids)
  add_test(NAME kolibri_golden_synth_int4attn_test COMMAND kolibri_golden_test ${_kol_synth}/int4attn/ckpt
    ${_kol_synth}/int4attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/int4attn)
  add_test(NAME kolibri_golden_synth_bf16attn_test COMMAND kolibri_golden_test ${_kol_synth}/bf16attn/ckpt
    ${_kol_synth}/bf16attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/bf16attn)
  add_test(NAME kolibri_golden_synth_i8head_test COMMAND kolibri_golden_test ${_kol_synth}/int4attn/ckpt
    ${_kol_synth}/int4attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/int4attn int8)
  add_test(NAME kolibri_partial_test COMMAND kolibri_partial_test ${B70_KOLIBRI_SNAPSHOT} ${B70_KOLIBRI_ORACLE_DIR} --judge=${B70_KOLIBRI_F32_DIR} 30)
  set_tests_properties(kolibri_decode_synth_test kolibri_golden_synth_int4attn_test kolibri_golden_synth_bf16attn_test
    kolibri_golden_synth_i8head_test kolibri_partial_test
    PROPERTIES LABELS "checkpoint;golden;kolibri" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# Kolibri-1 is refused by b70-decode and b70-serve (cli/dropped_models.h: cli_reject_decode_kolibri,
# cli_reject_serve_kolibri); its kernels and its one-card engine keep their tests above.
# ==== Kolibri-1 decode ==== (end) ====

# ==== Kolibri-1 prefill (labels kolibri;prefill) ==== (begin) ====
# One delimited block for every prefill registration, after the decode block's. Written blind on the Mac: host tests first (the host checks run them), then the card's; the checkpoint ones SKIP (77)
# until the synthetic sets (kolibri_oracle.sh synth) or, for the real checkpoint, the checkpoint itself exist.
# the prefill kernels' host twin (tests/kernels/kolibri_pf_ref.h) - the 384-expert sort and its
# adversaries, the combine == Kolibri's decode chain and torch's fixture row, the windowed flash walk over
# the ring in fp64, eager_window against the fixture's eager rows, the bf16 slab tail. Headers only.
b70_unit_test(kolibri_pf_ref_test kernels/kolibri_pf_ref_test.cc)
set_tests_properties(kolibri_pf_ref_test PROPERTIES LABELS "kolibri;prefill")
if(B70_KOLIBRI)
  # every binary the prefill walk binds, both attention arms and forms (src/kernels/CMakeLists.txt's
  # block; pf_gemm_T0 and Kolibri's kol_route are reused).
  list(TRANSFORM B70_KOLIBRI_PREFILL_KERNELS PREPEND kernel_ OUTPUT_VARIABLE KOLIBRI_PREFILL_TARGETS)
  add_executable(kolibri_pf_variant_names_test kernels/kolibri_pf_variant_names_test.cc)
  target_include_directories(kolibri_pf_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_pf_variant_names_test PRIVATE b70_kolibri_model)
  b70_target_kernel_dir(kolibri_pf_variant_names_test)
  add_test(NAME kolibri_pf_variant_names_test COMMAND kolibri_pf_variant_names_test)
  set_tests_properties(kolibri_pf_variant_names_test PROPERTIES LABELS "kolibri;prefill")
  # K1 for the prefill on the card, no checkpoint: every prefill kernel at the real shapes against
  # kolibri_pf_ref.h, grouped == dense (pf_gemm_T0_SILU / pf_gemm_T0), the windowed flash against fp64.
  add_executable(kolibri_pf_kernels_test kernels/kolibri_pf_kernels_test.cc)
  target_include_directories(kolibri_pf_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_pf_kernels_test PRIVATE b70_prefill_host b70_kolibri_loader b70_l0)
  b70_target_kernel_dir(kolibri_pf_kernels_test)
  add_dependencies(kolibri_pf_kernels_test ${KOLIBRI_PREFILL_TARGETS} ${KOLIBRI_DECODE_TARGETS}
    kernel_pf_gemm_T0_SILU)
  add_test(NAME kolibri_pf_kernels_test COMMAND kolibri_pf_kernels_test)
  set_tests_properties(kolibri_pf_kernels_test PROPERTIES LABELS "kolibri;prefill" TIMEOUT 1800)
endif()
# the prefill walk on the card (GPU only; SKIP 77 without the synthetic sets / the real checkpoint).
#   kolibri_prefill_test: the walk's launches and the plan, K3 (two prefills, recorded == replayed, chunks
#       of 16 == chunks of 2048, all bitwise), (KV / rings / routes / tokens against decode's
#       fill); its `split` mode is prefill_split_kolibri_test;
#   kolibri_golden_test's `prefill` mode: KL2 on prefill (the synthetic arms; the real checkpoint once its int4 export exists).
if(B70_KOLIBRI)
  add_executable(kolibri_prefill_test runtime/kolibri_prefill_test.cc)
  target_include_directories(kolibri_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(kolibri_prefill_test PRIVATE b70_kolibri_prefill b70_l0)
  add_dependencies(kolibri_prefill_test ${KOLIBRI_PREFILL_TARGETS} ${KOLIBRI_DECODE_TARGETS})
  set(_kol_synth ${B70_KOLIBRI_SYNTH_DIR})
  set(_kol_ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/kolibri_bench.ids)
  add_test(NAME kolibri_prefill_synth_int4attn_test COMMAND kolibri_prefill_test ${_kol_synth}/int4attn/ckpt ${_kol_ids} all)
  add_test(NAME kolibri_prefill_synth_bf16attn_test COMMAND kolibri_prefill_test ${_kol_synth}/bf16attn/ckpt ${_kol_ids} all)
  add_test(NAME prefill_split_kolibri_test COMMAND kolibri_prefill_test ${_kol_synth}/int4attn/ckpt ${_kol_ids} split)
  set_tests_properties(kolibri_prefill_synth_int4attn_test kolibri_prefill_synth_bf16attn_test
    prefill_split_kolibri_test
    PROPERTIES LABELS "checkpoint;kolibri;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # KL2 on prefill: Kolibri's golden test in its prefill mode (one chunk, and chunks of 16), both synthetic arms,
  # eager, the int8 head.
  target_link_libraries(kolibri_golden_test PRIVATE b70_kolibri_prefill)
  add_dependencies(kolibri_golden_test ${KOLIBRI_PREFILL_TARGETS})
  add_test(NAME kolibri_golden_prefill_synth_int4attn_test COMMAND kolibri_golden_test ${_kol_synth}/int4attn/ckpt
    ${_kol_synth}/int4attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/int4attn prefill)
  add_test(NAME kolibri_golden_prefill_synth_bf16attn_test COMMAND kolibri_golden_test ${_kol_synth}/bf16attn/ckpt
    ${_kol_synth}/bf16attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/bf16attn prefill)
  add_test(NAME kolibri_golden_prefill_synth_c16_test COMMAND kolibri_golden_test ${_kol_synth}/int4attn/ckpt
    ${_kol_synth}/int4attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/int4attn prefill:16)
  add_test(NAME kolibri_golden_prefill_synth_i8head_test COMMAND kolibri_golden_test ${_kol_synth}/int4attn/ckpt
    ${_kol_synth}/int4attn --judge=${B70_KOLIBRI_SYNTH_F32_DIR}/int4attn int8 prefill)
  set_tests_properties(kolibri_golden_prefill_synth_int4attn_test kolibri_golden_prefill_synth_bf16attn_test
    kolibri_golden_prefill_synth_c16_test kolibri_golden_prefill_synth_i8head_test
    PROPERTIES LABELS "checkpoint;golden;kolibri;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# ==== Kolibri-1 prefill ==== (end) ====
# ==== Kolibri-1 served (label kolibri) ==== (begin) ====
if(B70_TOKENIZER_ENABLED)
  # Kolibri-1's chat template - Aleph-Alpha/Kolibri-1-BF16 at 8c8b3489's tokenizer_config.json "chat_template"
  # (the release ships no chat_template.jinja; chat::Template reads the string), vendored with its
  # generation_config at tests/tokenizer/kolibri/ (Apache-2.0) - on 16 message lists (every reasoning_effort,
  # enable_thinking off, tools with and without a system turn, call history, parallel calls and their tool
  # results, reasoning before and after the last query, the `reasoning` field, <think> inside content, German)
  # against transformers' apply_chat_template (tools/tokenizer/dump_kolibri.py).
  add_test(NAME template_kolibri_test COMMAND template_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/kolibri kolibri_template_cases.json kolibri)
  # ... and its 128k tokenizer against HF's (the id count and the two ids the head has but the tokenizer does
  # not define, every tag, a German-heavy text set, corpus.txt's digests, three chat renders' ids).
  # tokenizer.json (9.5 MB) is not vendored: the BF16 release's in the HF cache (Kolibri's export copies it
  # unchanged), or -DB70_KOLIBRI_TOKENIZER_JSON / the environment variable of the same name. Absent:
  # disabled on the Mac (host_only), SKIP (77) elsewhere.
  b70_hf_snapshot(B70_KOLIBRI_TOKENIZER_JSON models--Aleph-Alpha--Kolibri-1-BF16
    8c8b34899c7bc77b349f7916b07158e3ba29456a /tokenizer.json FILEPATH
    "Kolibri-1's tokenizer.json for kolibri_tokenizer_test (-D or the environment variable)")
  add_executable(kolibri_tokenizer_test tokenizer/kolibri_tokenizer_test.cc)
  target_include_directories(kolibri_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME kolibri_tokenizer_test COMMAND kolibri_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/kolibri ${B70_KOLIBRI_TOKENIZER_JSON})
  set_tests_properties(template_kolibri_test kolibri_tokenizer_test PROPERTIES LABELS kolibri SKIP_RETURN_CODE 77)
  # The 2026-11-04 tool-call item: a 20-turn tool session through the server with the vendored template (every prompt
  # the template's render, by induction; reasoning echoed or not; repaired raw-newline calls), the thinking switches
  # (top-level reasoning_effort included) and a max_tokens cut inside the reasoning, over a scripted engine.
  add_executable(kolibri_session_test server/kolibri_session_test.cc)
  target_include_directories(kolibri_session_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kolibri_session_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME kolibri_session_test COMMAND kolibri_session_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/kolibri)
  set_tests_properties(kolibri_session_test PROPERTIES LABELS kolibri)
endif()
# host: Kolibri's reasoning (opened by the model) and hermes JSON tool calls - server/toolcall_kolibri.h
# over the template renders above, German bytes and a 2000-output fuzz, every parse
# split-invariant; the server's kolibri1 dispatch (kwargs, list content, both EOS ids, streamed frames) and the
# model-scoped sampling defaults from the vendored generation_config.json, over a mock engine.
add_executable(toolcall_kolibri_test server/toolcall_kolibri_test.cc)
target_include_directories(toolcall_kolibri_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_kolibri_test PRIVATE b70_server)
add_test(NAME toolcall_kolibri_test COMMAND toolcall_kolibri_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
add_executable(kolibri_server_test server/kolibri_server_test.cc)
target_include_directories(kolibri_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kolibri_server_test PRIVATE b70_server)
add_test(NAME kolibri_server_test COMMAND kolibri_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/kolibri)
set_tests_properties(toolcall_kolibri_test kolibri_server_test PROPERTIES LABELS kolibri)
# On the card (GPU only; SKIP 77 without the synthetic sets / the real checkpoint): kolibri_snapshot_gpu_test -
# KolibriEngine's snapshot calls on one card: restores at the block end 4096 (bitwise the cold run), at the
# request ends 2049 and 300 (bitwise the session that never left).
if(B70_KOLIBRI)
  add_executable(kolibri_snapshot_gpu_test runtime/kolibri_snapshot_gpu_test.cc)
  target_include_directories(kolibri_snapshot_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(kolibri_snapshot_gpu_test PRIVATE b70_kolibri_prefill b70_l0)
  add_dependencies(kolibri_snapshot_gpu_test ${KOLIBRI_PREFILL_TARGETS} ${KOLIBRI_DECODE_TARGETS})
  set(_kol_synth ${B70_KOLIBRI_SYNTH_DIR})
  set(_kol_ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/kolibri_bench.ids)
  add_test(NAME kolibri_snapshot_gpu_synth_test COMMAND kolibri_snapshot_gpu_test ${_kol_synth}/int4attn/ckpt ${_kol_ids})
  set_tests_properties(kolibri_snapshot_gpu_synth_test PROPERTIES LABELS "checkpoint;kolibri" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# ==== Kolibri-1 served ==== (end) ====
