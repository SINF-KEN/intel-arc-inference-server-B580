# --- MTP in the engine ------------------------------------------------
# Every kernel binary is an ALL target, so these depend on the whole kernel set the way the
# CLIs do (src/cli/CMakeLists.txt) rather than on a hand-kept list of the MTP variants.
if(B70_MTP)
  get_property(_b70_mtp_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels
               PROPERTY BUILDSYSTEM_TARGETS)
  get_property(_b70_mtp_pf_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
               PROPERTY BUILDSYSTEM_TARGETS)
  foreach(t mtp_head mtp_prefill mtp_verify)
    if(t STREQUAL "mtp_prefill")
      set(_src prefill/${t}_test.cc)
    else()
      set(_src runtime/${t}_test.cc)
    endif()
    add_executable(${t}_test ${_src})
    target_include_directories(${t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
    target_link_libraries(${t}_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
    add_dependencies(${t}_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
  endforeach()
  # M1: the head's draft logits against tools/oracle/mtp_ref.py --dump (SKIP without it).
  add_test(NAME mtp_head_test COMMAND mtp_head_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_ORACLE}/qwen38/mtp-head/m1
    ${B70_ORACLE}/qwen38/mtp-head)
  set_tests_properties(mtp_head_test PROPERTIES LABELS "checkpoint;golden;mtp"
    SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the head's KV after prefill against M = 1 fills.
  add_test(NAME mtp_prefill_test COMMAND mtp_prefill_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(mtp_prefill_test PROPERTIES LABELS "checkpoint;prefill;mtp"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  add_test(NAME mtp_prefill_cap4096_test COMMAND mtp_prefill_test ${B70_TEST_SNAPSHOT} --chunk-cap 4096)
  set_tests_properties(mtp_prefill_cap4096_test PROPERTIES LABELS "checkpoint;prefill;mtp"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # M2 + verify at M = k + 1, per-row GDN slots, commit, snapshots, replay.
  # tests/server/spec_judge.h: Qwen3.8's speculative output graded by the f32 judges of its forced
  # contexts - tools/oracle/qwen_forced.py forced-qwen makes them on the CPU into the data tree's
  # $B70_DATA/oracle-out/qwen38/f32{,-i8head}-forced; the bf16 head's for the checkpoint-head tests, the
  # int8 head's for the tests that load LmHeadForm::Int8. A divergence whose judge is not there yet AWAITS it: the
  # test exits 77 (SKIP) when nothing else failed.
  set(B70_QWEN_FORCED_JUDGE "${B70_ORACLE}/qwen38/f32-forced" CACHE PATH
    "Qwen3.8's f32 judges of the forced contexts, bf16 head (spec_judge.h's B70_FORCED_JUDGE)")
  set(B70_QWEN_FORCED_JUDGE_I8HEAD "${B70_ORACLE}/qwen38/f32-i8head-forced" CACHE PATH
    "Qwen3.8's f32 judges of the forced contexts, the engine's int8 head")
  # The judge by prefill form: the tests that prefill with l0-int8 (every mtp_gpu_test
  # registration) are judged by references whose prompt pass applies the same int8 rounding - f32_refs.sh
  # forced-qwen-pfi8 (qwen_forced.py --pfi8-re), both head forms in one dir (the keys carry the form). int8
  # on every prompt linear.
  set(B70_QWEN_FORCED_JUDGE_PFI8ALL "${B70_ORACLE}/qwen38/f32-pfi8all-forced" CACHE PATH
    "Qwen3.8's f32 judges of the forced contexts with the l0-int8 prompt pass (the mtp_gpu_test registrations)")
  # The judge by KV form: the int8 KV cache's twins (mtp_gpu_kv8_test, the DFlash *_kv8_test) are judged by references
  # whose attention reads K / V through the same int8 rounding - f32_refs.sh forced-qwen-kv8 / forced-qwen-pfi8-kv8
  # (qwen_forced.py --kv8: int8_sim.kv8_fq, bitwise kv8.h's codes, kv8_sim_test).
  set(B70_QWEN_FORCED_JUDGE_PFI8ALL_KV8 "${B70_ORACLE}/qwen38/f32-pfi8all-kv8-forced" CACHE PATH
    "Qwen3.8's f32 judges with the l0-int8 prompt pass and the int8 KV cache (mtp_gpu_kv8_test)")
  set(B70_QWEN_FORCED_JUDGE_I8HEAD_KV8 "${B70_ORACLE}/qwen38/f32-i8head-kv8-forced" CACHE PATH
    "Qwen3.8's f32 judges with the int8 head and the int8 KV cache (the DFlash *_kv8_test)")
  # The bf16-unstable rule (spec_judge.h): standard transformers bf16 references, top-k only
  # (tools/oracle/qwen_bf16_top.py: <key>.bf16top.safetensors, both head forms in one dir), read as B70_FORCED_BF16.
  set(B70_QWEN_FORCED_BF16TOP "${B70_ORACLE}/qwen38/bf16top-forced" CACHE PATH
    "Qwen3.8's standard-bf16 top-k references of the forced contexts (spec_judge.h's bf16-unstable rule)")
  add_test(NAME mtp_verify_test COMMAND mtp_verify_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(mtp_verify_test PROPERTIES LABELS "checkpoint;mtp" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # the 16-row verify list (W16 alone; the int8 head, the int8 head's judges).
  add_test(NAME mtp_verify_wide_test COMMAND mtp_verify_test ${B70_TEST_SNAPSHOT} 16384 rule wide)
  set_tests_properties(mtp_verify_wide_test PROPERTIES LABELS "checkpoint;mtp" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 1800)
  # the 32- and 64-row lists bitwise the 16-row list's rows (no judge: the 16-row list's record carries over).
  add_test(NAME mtp_verify_deep_test COMMAND mtp_verify_test ${B70_TEST_SNAPSHOT} 16384 rule deep)
  set_tests_properties(mtp_verify_deep_test PROPERTIES LABELS "checkpoint;mtp" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 1800)
  # runtime::Engine's sequence slots on the KV page pool - S1 a slot alone is the one-request
  # engine, S2 the slots' isolation (prefill, decode, reset, snapshots), S3 B1 / B3 for the row kernels (bitwise, mixed K and depth), S4 B1
  # by the f32 judge (the int8 head's references; a divergence without one AWAITS it: 77), S5 determinism. Both KV forms.
  if(B70_VERIFY_M8 AND B70_KV8)   # the row builds (src/kernels: B70_MTP, B70_VERIFY_M8, B70_KV8)
    add_executable(pool_test runtime/pool_test.cc)
    target_include_directories(pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
    target_link_libraries(pool_test PRIVATE b70_server b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
    if(TARGET b70_dflash_runtime)   # cli::SlotsEngine's
      target_link_libraries(pool_test PRIVATE b70_dflash_runtime)
    endif()
    add_dependencies(pool_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
    add_test(NAME pool_test COMMAND pool_test ${B70_TEST_SNAPSHOT})
    add_test(NAME pool_kv8_test COMMAND pool_test ${B70_TEST_SNAPSHOT})
    add_test(NAME pool_nomtp_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --mtp off)
    # the KV page pool's own cases (pool_test.cc's --pool: pages in any order, reset, growth,
    # a full pool, shared prefix pages).
    add_test(NAME pool_pages_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --pool)
    add_test(NAME pool_pages_kv8_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --pool)
    # a request paused in its answer and resumed: the ids it writes without the pause
    add_test(NAME pool_pause_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --pause)
    set_tests_properties(pool_pause_test PROPERTIES LABELS "checkpoint;mtp;pool" SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 900)
    set_tests_properties(pool_pages_test PROPERTIES LABELS "checkpoint;mtp;pool" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
      TIMEOUT 3600)
    set_tests_properties(pool_pages_kv8_test PROPERTIES LABELS "checkpoint;mtp;pool;kv8" SKIP_RETURN_CODE 77 ENVIRONMENT "B70_KV_CACHE=int8"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    set_tests_properties(pool_nomtp_test PROPERTIES LABELS "checkpoint;pool" SKIP_RETURN_CODE 77
      ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    set_tests_properties(pool_test PROPERTIES LABELS "checkpoint;mtp;pool" SKIP_RETURN_CODE 77
      ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    set_tests_properties(pool_kv8_test PROPERTIES LABELS "checkpoint;mtp;pool;kv8" SKIP_RETURN_CODE 77
      ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    # several slots' prompt rows in one prompt pass (Engine::prefill_runs): one run is Engine::prefill bitwise, runs on
    # one side of every kernel class edge bitwise their alone prefill, runs across an edge by the f32 judge, isolation,
    # a block end's snapshot restored. Both KV forms, both prompt passes; MTP and neither (DFlash: beside
    # dflash_pool_test).
    add_executable(prefill_runs_test runtime/prefill_runs_test.cc)
    target_include_directories(prefill_runs_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
    target_link_libraries(prefill_runs_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader b70_l0
      b70_model)
    add_dependencies(prefill_runs_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
    foreach(_pr_kv bf16 int8)
      foreach(_pr_be l0 l0-int8)
        if(_pr_be STREQUAL "l0-int8" AND _pr_kv STREQUAL "bf16")
          continue()   # the int8 pass turns on the int8 cache
        endif()
        set(_pr_env "B70_KV_CACHE=${_pr_kv};B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
        add_test(NAME prefill_runs_${_pr_kv}_${_pr_be}_test COMMAND prefill_runs_test ${B70_TEST_SNAPSHOT} --backend ${_pr_be})
        add_test(NAME prefill_runs_${_pr_kv}_${_pr_be}_nomtp_test COMMAND prefill_runs_test ${B70_TEST_SNAPSHOT}
          --backend ${_pr_be} --mtp off)
        set_tests_properties(prefill_runs_${_pr_kv}_${_pr_be}_test prefill_runs_${_pr_kv}_${_pr_be}_nomtp_test PROPERTIES
          LABELS "checkpoint;mtp;pool" SKIP_RETURN_CODE 77 ENVIRONMENT "${_pr_env}"
          WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
      endforeach()
    endforeach()
  endif()
  # M3 (greedy MTP is identical to plain), RF1 on the card, M5, M4 end to end,
  # through EngineAdapter (the server's engine calls); and the bench (--bench K).
  if(B70_TOKENIZER_ENABLED)
    add_executable(mtp_gpu_test server/mtp_gpu_test.cc)
    target_include_directories(mtp_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
    target_link_libraries(mtp_gpu_test PRIVATE b70_server b70_tokenizer b70_runtime b70_loader
      b70_model b70_l0 b70_prefill_host)
    add_dependencies(mtp_gpu_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
    add_test(NAME mtp_gpu_test COMMAND mtp_gpu_test ${B70_TEST_SNAPSHOT} l0-int8)
    set_tests_properties(mtp_gpu_test PROPERTIES LABELS "checkpoint;mtp" SKIP_RETURN_CODE 77
      ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_PFI8ALL};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 5400)
    # prompt lookup inside MTP through EngineAdapter - greedy against the plain loop on golden, A4 and the
    # edit / copy set's 8k / 32k prompts by the f32 judge (the int8 head's references), the warm head, a truncate
    # inside a lookup burst, a seeded sampled run reproducible.
    add_executable(mtp_lookup_gpu_test server/mtp_lookup_gpu_test.cc)
    target_include_directories(mtp_lookup_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
    target_link_libraries(mtp_lookup_gpu_test PRIVATE b70_server b70_tokenizer b70_runtime b70_loader
      b70_model b70_l0 b70_prefill_host)
    add_dependencies(mtp_lookup_gpu_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
    add_test(NAME mtp_lookup_gpu_test COMMAND mtp_lookup_gpu_test ${B70_TEST_SNAPSHOT})
    set_tests_properties(mtp_lookup_gpu_test PROPERTIES LABELS "checkpoint;mtp" SKIP_RETURN_CODE 77
      ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
  endif()
  # MTP at every context length; mtp_verify_test (M2, RF3 at
  # max_len - 4, RF4 deep - with MTP at ~70k on the 131072 run) and mtp_gpu_test's
  # M3 gate at max_len 32768 and 131072. Label `longctx`. Each exits 77 (SKIP) at once unless
  # B70_LONGCTX_TESTS=1, so a plain `ctest` costs what it did; the validation run (r6.mtp_long)
  # sets it. The variable is read here, by the wrapper, not by the tests.
  set(_b70_longctx_gate [==[
if [ "${B70_LONGCTX_TESTS:-0}" != 1 ]
then
  echo "SKIP: a long-context MTP variant (validation queue row 6); B70_LONGCTX_TESTS=1 runs it"
  exit 77
fi
exec "$@"
]==])
  foreach(_len 32768 131072)
    if(_len EQUAL 32768)
      set(_tag 32k)
    else()
      set(_tag 128k)
    endif()
    add_test(NAME mtp_verify_${_tag}_test COMMAND sh -c "${_b70_longctx_gate}" b70_longctx
      $<TARGET_FILE:mtp_verify_test> ${B70_TEST_SNAPSHOT} ${_len})
    set_tests_properties(mtp_verify_${_tag}_test PROPERTIES LABELS "checkpoint;mtp;longctx"
      SKIP_RETURN_CODE 77 ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE}"
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
    if(TARGET mtp_gpu_test)
      add_test(NAME mtp_gpu_${_tag}_test COMMAND sh -c "${_b70_longctx_gate}" b70_longctx
        $<TARGET_FILE:mtp_gpu_test> ${B70_TEST_SNAPSHOT} l0-int8 --max-len ${_len})
      # The bf16-unstable rule's references as for mtp_gpu_test (the same prompts and positions;
      # their own contexts' bf16 top-k files come from the longctx runs' own dumps).
      set_tests_properties(mtp_gpu_${_tag}_test PROPERTIES LABELS "checkpoint;mtp;longctx"
        SKIP_RETURN_CODE 77
        ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_PFI8ALL};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
    endif()
  endforeach()
endif()

# max_len auto: the memory plan against the card - every planned component
# and every buffer equal to what the engine allocated, at max_len 16384 and at `auto`
# (the largest the plan fits with the default reserve, reached as the CLIs reach
# it). At `auto` the engine fills the card to the reserve, so this is also where a
# too-small reserve shows up as an allocation failure. Depends on the whole kernel set,
# like the CLIs: the MTP variant captures the draft and verify lists.
get_property(_b70_plan_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
get_property(_b70_plan_pf_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_executable(memory_plan_box_test runtime/memory_plan_box_test.cc)
target_include_directories(memory_plan_box_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(memory_plan_box_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(memory_plan_box_test ${_b70_plan_kernels} ${_b70_plan_pf_kernels})
add_test(NAME memory_plan_box_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT})
set(_b70_plan_box_tests memory_plan_box_test)
if(B70_MTP)
  add_test(NAME memory_plan_box_mtp_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT} mtp)
  list(APPEND _b70_plan_box_tests memory_plan_box_mtp_test)
endif()
set_tests_properties(${_b70_plan_box_tests} PROPERTIES LABELS checkpoint
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 1800)

# The prompt pass's split rule on the host (runtime/prefill/attn.h): the span count, the span taken at Qwen3.8's heads
# and a tp card's by depth and width, the int8 forms, and where the passes cut at the grid. Host only.
add_executable(flash_split_rule_test prefill/flash_split_rule_test.cc)
target_include_directories(flash_split_rule_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(flash_split_rule_test PRIVATE b70_prefill_host b70_model)
b70_target_kernel_dir(flash_split_rule_test)
add_test(NAME flash_split_rule_test COMMAND flash_split_rule_test)
