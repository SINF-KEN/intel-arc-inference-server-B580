# --- HTTP server (host-only mock tests) ---
b70_unit_test(openai_test server/openai_test.cc b70_server)

# the Qwen XML tool-call parser over the golden tool-call outputs.
add_executable(toolcall_test server/toolcall_test.cc)
target_include_directories(toolcall_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_test PRIVATE b70_server)
add_test(NAME toolcall_test COMMAND toolcall_test ${CMAKE_SOURCE_DIR}/tests/server/toolcall_expected.json
  ${CMAKE_SOURCE_DIR}/tests/golden/toolcall)

# the repetition-loop guard and the thinking budget: the detector and the server over scripted and batched mock engines.
b70_unit_test(loop_guard_test server/loop_guard_test.cc b70_server)

# the prefix cache store and plan, and the request path over a mock.
b70_unit_test(prefix_cache_test server/prefix_cache_test.cc b70_server)
b70_unit_test(prefix_disk_test server/prefix_disk_test.cc b70_server)
# host: an encoded prompt's images expanded (server/images.h) - the ids, the M-RoPE positions and delta against
# transformers' get_rope_index (tests/server/qwen4_mrope_cases.json), the prefix cache's keys, the feature rows.
add_executable(images_test server/images_test.cc)
target_include_directories(images_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(images_test PRIVATE b70_server)
add_test(NAME images_test COMMAND images_test ${CMAKE_SOURCE_DIR})
b70_unit_test(images_allocation_test server/images_allocation_test.cc b70_server)
# host: chat requests with images over HTTP on the mock engines and a fake vision side - the serial server and the
# scheduler, the prefix cache on and off (restores past an unchanged image only), /tokenize, the refusals.
b70_unit_test(images_server_test server/images_server_test.cc b70_server)

b70_unit_test(prefix_server_test server/prefix_server_test.cc b70_server)

# the speculative acceptance rule, host only.
b70_unit_test(spec_accept_test server/spec_accept_test.cc b70_server)

# the prompt-lookup matcher against a brute force, host only.
b70_unit_test(prompt_lookup_test server/prompt_lookup_test.cc b70_server)

# multi-turn coding-agent reasoning and raw tool-call JSON memory, host only.
b70_unit_test(reasoning_memory_test server/reasoning_memory_test.cc b70_server)

# b70-serve's new-version check: the version comparison, host only.
b70_unit_test(update_check_test server/update_check_test.cc b70_server)

# the golden tie rule for the speculative greedy gates (tests/server/greedy_tie.h).
add_executable(greedy_tie_test server/greedy_tie_test.cc)
target_include_directories(greedy_tie_test PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/server)
add_test(NAME greedy_tie_test COMMAND greedy_tie_test)
# grading (tests/server/spec_judge.h): awaiting vs judged, the exit code (77 = awaiting a reference).
add_executable(spec_judge_test server/spec_judge_test.cc)
target_include_directories(spec_judge_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/server ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(spec_judge_test PRIVATE b70_loader b70_model)
add_test(NAME spec_judge_test COMMAND spec_judge_test)

# the server over a scripted speculative engine, host only.
b70_unit_test(mtp_server_test server/mtp_server_test.cc b70_server)
# b70-serve's reconfigure in place (POST /v1/control/reconfigure, cli/serve_reconfigure.h), host only.
b70_unit_test(reconfigure_server_test server/reconfigure_server_test.cc b70_server)

# the server with external prompt lookup over a mock engine that verifies
# external drafts, host only.
b70_unit_test(lookup_server_test server/lookup_server_test.cc b70_server)

# prompt lookup inside DFlash - the policy (ENTER / STAY / EXIT, the window, K caps) and the
# server over a mock DFlash engine (responses byte-identical to plain, the proposals, the warm ring), host only.
b70_unit_test(lookup_in_dflash_test server/lookup_in_dflash_test.cc b70_server)
b70_unit_test(dflash_lookup_server_test server/dflash_lookup_server_test.cc b70_server)
# prompt lookup inside MTP through the server - identical output, the policy's proposals, the per-step
# choice kept on the MTP iterations, the refusals.
b70_unit_test(mtp_lookup_server_test server/mtp_lookup_server_test.cc b70_server)

# the --spec mtp policy on synthetic acceptance sequences, host only.
b70_unit_test(adaptive_k_test server/adaptive_k_test.cc b70_server)
# what a drafting round verifies: the drafts' odds, the steps' costs, chains or trees, one request or several (host only)
b70_unit_test(round_planner_test server/round_planner_test.cc b70_server)
# which of two ways a round runs, learned from the server's own rounds (host only)
b70_unit_test(round_ways_test server/round_ways_test.cc b70_server)

# --session-record (server::SessionRecord), host only.
b70_unit_test(session_record_test server/session_record_test.cc b70_server)

# the session store builder (server::session_store_build) against the Python reference, host only.
add_executable(session_store_build_test server/session_store_build_test.cc)
target_include_directories(session_store_build_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(session_store_build_test PRIVATE B70_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(session_store_build_test PRIVATE b70_server)
add_test(NAME session_store_build_test COMMAND session_store_build_test)

add_executable(session_store_test server/session_store_test.cc)
target_include_directories(session_store_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(session_store_test PRIVATE B70_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(session_store_test PRIVATE b70_server)
add_test(NAME session_store_test COMMAND session_store_test)

b70_unit_test(session_lookup_test server/session_lookup_test.cc b70_server)


# the per-step draft choice (server::StepK) from given probabilities, costs and calibration, host only.
b70_unit_test(step_k_test server/step_k_test.cc b70_server)

# the batching scheduler over a mock batched engine, host only.
b70_unit_test(scheduler_test server/scheduler_test.cc b70_server)
# the shared KV memory as one component: the scheduler, the prefix cache per slot and the mock engine's page pool
# under random sequences of requests, against the invariants of pages, positions, the store's budget and each
# request's ids, and a request whose slot's idle session shares pages with a running chat on a full pool (host only).
b70_unit_test(kv_component_test server/kv_component_test.cc b70_server)
# a decode round's parts (common::RoundParts, B70_STEP_LOG): the arithmetic on given times, and the scheduler's lines over
# mock engines - one card, several requests and one, each card stepping on its own. Host only.
b70_unit_test(round_parts_test server/round_parts_test.cc b70_server)

# Both cards' work at once (runtime::SideThread::both). Host only.
b70_unit_test(side_thread_test runtime/side_thread_test.cc)

# cli::ReplicaEngine (b70-serve --parallel replica: one engine per card behind the scheduler) over
# two host mock engines - threads, bitwise per card, a card's failure, a restore across cards, the prefill cut. Host only.
b70_unit_test(replica_engine_test cli/replica_engine_test.cc b70_server)
# the server's scheduler path over HTTP (cli::ReplicaEngine over two mock cards) against the serial
# server - replies equal alone and concurrent, streamed, split-last, a disconnect, the 503, the request log. Host only.
b70_unit_test(replica_server_test server/replica_server_test.cc b70_server)
# a lost card, work that never ends and a card that stays full under the server: every client's error, the reason on
# stderr, exit code 1 in bounded time - the driver's calls replaced in the test. Host only.
b70_unit_test(lost_card_test server/lost_card_test.cc b70_server b70_l0)
set_tests_properties(lost_card_test PROPERTIES TIMEOUT 120)

# under --parallel replica: lookup inside MTP per request on each card, against the serial server.
b70_unit_test(replica_lookup_server_test server/replica_lookup_server_test.cc b70_server)

# b70-serve --metrics: the Prometheus text (vLLM's names, buckets, label escaping) and what a request through the
# serial server and the scheduler records; no route without the flag. Host only.
b70_unit_test(metrics_test server/metrics_test.cc b70_server)

# b70-serve --metrics --otlp-traces-endpoint: a collector stub in the test receives each request's spans (the
# traceparent header's parent kept, the queue / prompt / decode spans and their attributes); no exporter thread without
# the endpoint, the endpoint refused without --metrics, the drop counter while the stub stalls. Host only.
b70_unit_test(trace_test server/trace_test.cc b70_server)

b70_unit_test(protocol_test server/protocol_test.cc b70_server)

# GET /ready, --max-queued-requests' 429 and --request-timeout's finish_reason, serial and under the scheduler.
b70_unit_test(ready_limits_server_test server/ready_limits_server_test.cc b70_server)

# --api-key: 401 on every API route for a wrong key (each API's error shape), served with the key or none; health, ready
# and metrics open; the LoadingListener and d1's routes; the flag over B70_API_KEY.
b70_unit_test(api_key_server_test server/api_key_server_test.cc b70_server)

b70_unit_test(thinking_sign_test server/thinking_sign_test.cc b70_server)

# The Messages API: the golden client requests of tests/golden/messages, the translation's rules and the routes over
# the mock engine.
add_executable(anthropic_test server/anthropic_test.cc)
target_include_directories(anthropic_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(anthropic_test PRIVATE b70_server)
add_test(NAME anthropic_test COMMAND anthropic_test ${CMAKE_SOURCE_DIR}/tests/golden/messages)

# A chat's history in the next prompt: numbers digit by digit, the typing of call arguments, roles and parts, the
# Messages API's assistant turn in the model's order, the shapes clients send, and two thinking blocks in one reply.
add_executable(chat_history_test server/chat_history_test.cc)
target_include_directories(chat_history_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(chat_history_test PRIVATE b70_server)
add_test(NAME chat_history_test COMMAND chat_history_test ${CMAKE_SOURCE_DIR}/tests/golden/history)

# A schema from a client is bounded: references that lead back to themselves, schemas and JSON nested too deep, a
# grammar too large - each a refusal, never a crash or a run without end.
b70_unit_test(grammar_bounds_test server/grammar_bounds_test.cc b70_server)

# Structured output: JSON Schema to grammar, the mask, the output grammar, the constrained sampler and the 400s.
b70_unit_test(structured_output_test server/structured_output_test.cc b70_server)

# tool_choice without a grammar: each format's forced call where the answer starts, the banned ids, both APIs' forms,
# and the server's serial loop and scheduler over the mock engines.
b70_unit_test(tool_choice_test server/tool_choice_test.cc b70_server)
