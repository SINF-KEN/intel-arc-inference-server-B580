# --- tokenizer (host-only; needs the checkpoint's tokenizer.json) ---
if(B70_TOKENIZER_ENABLED)
  b70_unit_test(tokenizer_smoke_test tokenizer/tokenizer_smoke_test.cc b70_tokenizer)
  # A tokenizer.json's truncation / padding never apply (a quantised repo has shipped truncation at
  # 2048, which cut every long prompt's tail): a synthetic file, no data needed.
  b70_unit_test(no_truncation_test tokenizer/no_truncation_test.cc b70_tokenizer)
  add_executable(parity_test tokenizer/parity_test.cc)
  target_include_directories(parity_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(parity_test PRIVATE b70_tokenizer)
  add_test(NAME parity_test COMMAND parity_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
  b70_unit_test(grammar_mask_test server/grammar_mask_test.cc b70_server b70_tokenizer b70_loader)
  set_tests_properties(grammar_mask_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(template_test tokenizer/template_test.cc)
  target_include_directories(template_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(template_test PRIVATE b70_tokenizer b70_server)
  add_test(NAME template_test COMMAND template_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
  add_executable(streamer_test tokenizer/streamer_test.cc)
  target_include_directories(streamer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(streamer_test PRIVATE b70_tokenizer)
  add_test(NAME streamer_test COMMAND streamer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
  # The server's chat prompt ids are transformers' (Qwen3.8, key order kept): every A4 and edit / copy request's
  # committed .ids, and one session per tests/server/prompt_order_cases.json case whose turn N+1 (the server's own tool
  # calls echoed back) starts with turn N's prompt + generated ids + EOS. Exit 77 without the snapshot.
  add_executable(prompt_order_test server/prompt_order_test.cc)
  target_include_directories(prompt_order_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(prompt_order_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME prompt_order_test COMMAND prompt_order_test ${CMAKE_SOURCE_DIR})
  set_tests_properties(prompt_order_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  add_executable(golden_server_test server/golden_server_test.cc)
  target_include_directories(golden_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(golden_server_test PRIVATE b70_server)
  add_dependencies(golden_server_test b70-serve b70-decode)
  add_test(NAME golden_server_test COMMAND golden_server_test
    $<TARGET_FILE:b70-serve> $<TARGET_FILE:b70-decode> ${CMAKE_SOURCE_DIR}/tests/golden/prompts
    ${B70_TEST_SNAPSHOT})
  set_tests_properties(golden_server_test PROPERTIES TIMEOUT 600)

  # Host sampling: the sampler function alone, over
  # synthetic logits rows -- no device, no checkpoint, no Engine instantiated.
  # It includes serve_adapters.h (where `sample()` and `EngineAdapter` live),
  # so it links what b70-serve links (b70_prefill_host) even though this test
  # never constructs an EngineAdapter.
  add_executable(sampling_test server/sampling_test.cc)
  target_include_directories(sampling_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(sampling_test PRIVATE b70_server b70_tokenizer b70_runtime b70_loader
    b70_model b70_l0 b70_prefill_host)
  add_test(NAME sampling_test COMMAND sampling_test)

  # the prefix cache's request path on the card, cached against
  # cold under the tie-aware rule, on both L0 backends. serve_adapters.h again, so it links
  # what b70-serve links.
  add_executable(prefix_gpu_test server/prefix_gpu_test.cc)
  target_include_directories(prefix_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(prefix_gpu_test PRIVATE b70_server b70_tokenizer b70_runtime b70_loader
    b70_model b70_l0 b70_prefill_host)
  add_dependencies(prefix_gpu_test ${B70_DECODE_LIST_KERNELS} ${B70_PREFILL_KERNELS})
  # l0 takes the near-tie allowance of 1 too: sequence e's
  # row 30 flip (0.108 bf16 ulp) is the GDN chunk-boundary rounding class of
  # docs/08-decode-vs-prefill.md ("How prefill got here"), not a cache fault.
  add_test(NAME prefix_gpu_l0_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0 1)
  # int8 takes 2: sequence e (the side request restored at 5064 of 5764) flips two sub-ulp near-ties against cold,
  # row 15 (0.384 bf16 ulp) and row 30 (0.485), determinant cosine 0.9999 - int8 rounding, every other case exact.
  add_test(NAME prefix_gpu_int8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8 2)
  # The opt-in split_last path (b70-serve --prefix-split-last), same sequences, with l0's near-tie allowance of 1:
  # the split only feeds the prompt's last id by a decode replay, and sequence e's row 30 is the same sub-ulp flip.
  add_test(NAME prefix_gpu_split_l0_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0 1 1)
  add_test(NAME prefix_gpu_split_int8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8 2 1)
  # the same sequences at 4096-row chunks (Qwen3.8's default where the plan has room).
  add_test(NAME prefix_gpu_l0_cap4096_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0 1 --chunk-cap 4096)
  set_tests_properties(prefix_gpu_l0_test prefix_gpu_int8_test prefix_gpu_split_l0_test
    prefix_gpu_split_int8_test prefix_gpu_l0_cap4096_test PROPERTIES LABELS checkpoint TIMEOUT 1800)
  # C2 with the MTP head loaded and the adapter at --spec mtp.
  if(B70_MTP)
    add_test(NAME prefix_gpu_mtp_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8 1 0 3)
    set_tests_properties(prefix_gpu_mtp_test PROPERTIES LABELS checkpoint TIMEOUT 1800)
  endif()
endif()
