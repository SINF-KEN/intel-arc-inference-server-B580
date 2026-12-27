# Each test is add_executable + b70_target_kernel_dir + add_test. No framework:
# tests/check.h exits non-zero on the first failed CHECK. The exception is the
# `b70_cli_reject` block at the bottom, which has no source file of its own: it
# drives the shipped `b70-decode` binary and asserts its exit code.

add_executable(spin_wait_test l0/spin_wait_test.cc)
target_include_directories(spin_wait_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME spin_wait_test COMMAND spin_wait_test)

add_executable(copy_test l0/copy_test.cc)
target_include_directories(copy_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(copy_test PRIVATE b70_l0)
add_test(NAME copy_test COMMAND copy_test)

add_executable(launch_test l0/launch_test.cc)
target_include_directories(launch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(launch_test PRIVATE b70_l0)
b70_target_kernel_dir(launch_test)
add_dependencies(launch_test kernel_noop)
add_test(NAME launch_test COMMAND launch_test)

add_executable(arg_capture_test l0/arg_capture_test.cc)
target_include_directories(arg_capture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(arg_capture_test PRIVATE b70_l0)
b70_target_kernel_dir(arg_capture_test)
add_dependencies(arg_capture_test kernel_noop)
add_test(NAME arg_capture_test COMMAND arg_capture_test)

# Kernel-timestamp events (profiler foundation): the device timer
# calibration and the signal parameter on launch, on a two-launch regular list.
# Same shape as launch_test - a GPU and the noop binary, no checkpoint - so it
# carries no label, like every other test in this l0 group.
add_executable(event_test l0/event_test.cc)
target_include_directories(event_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(event_test PRIVATE b70_l0)
b70_target_kernel_dir(event_test)
add_dependencies(event_test kernel_noop)
add_test(NAME event_test COMMAND event_test)

# l0::MemKind::HostLocked (host memory locked against swap): mlock on a driver allocation locks nothing, a HostLocked
# allocation under a covering limit is locked and read by a copy and an indirect kernel read on every card, and under a
# limit that does not cover it is plain Host memory. Two cards when visible.
add_executable(host_lock_test l0/host_lock_test.cc)
target_include_directories(host_lock_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(host_lock_test PRIVATE b70_l0)
b70_target_kernel_dir(host_lock_test)
add_dependencies(host_lock_test kernel_host_read)
add_test(NAME host_lock_test COMMAND host_lock_test)

# The prefill execution context: the Level Zero list, through
# b70_prefill_host.
add_executable(context_test prefill/context_test.cc)
target_include_directories(context_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(context_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(context_test)
add_dependencies(context_test kernel_noop kernel_pf_probe_chain)
add_test(NAME context_test COMMAND context_test)

add_executable(bf16_stream_test prefill/bf16_stream_test.cc)
target_include_directories(bf16_stream_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(bf16_stream_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(bf16_stream_test)
add_dependencies(bf16_stream_test kernel_pf_gemm_T1 kernel_pf_gemm_small_T1 kernel_pf_silu_mul
                 kernel_pf_silu_mul_separate kernel_pf_unpack_bf16_3bit)
add_test(NAME bf16_stream_test COMMAND bf16_stream_test)

# pf_gemm at every prefill shape against a host fp64 reference (bar 1, re-stated
# 2026-10-27 as a cos / max-ulp bound: tests/prefill/pf_gemm_test.cc).
add_executable(pf_gemm_test prefill/pf_gemm_test.cc)
target_include_directories(pf_gemm_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_gemm_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(pf_gemm_test)
add_dependencies(pf_gemm_test kernel_pf_gemm_T0 kernel_pf_gemm_T1 kernel_pf_gemm_T0_SILU
                 kernel_pf_silu_mul)
foreach(_t A2_B2_S4 A4_B2_S4)   # gemm_l0's short-chunk tiles
  add_dependencies(pf_gemm_test kernel_pf_gemm_small_${_t} kernel_pf_gemm_small_${_t}_SILU)
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1 A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU)   # the int4 short-chunk tiles
  add_dependencies(pf_gemm_test kernel_pf_gemm_q4_${_t})
endforeach()
add_dependencies(pf_gemm_test kernel_pf_dequant_slab_K5120_N34816_L0 kernel_pf_dequant_slab_K5120_N16384_L1
                 kernel_pf_dequant_slab_K17408_N5120_L0)
add_dependencies(pf_gemm_test kernel_pf_gemm_q4_A8_B1_S4_L0_SLM_SILU)
add_test(NAME pf_gemm_test COMMAND pf_gemm_test)
set_tests_properties(pf_gemm_test PROPERTIES TIMEOUT 1800)

# Unused setup, bitwise output and later slab fallback, without a checkpoint.
add_executable(linear_l0_lazy_test prefill/linear_l0_lazy_test.cc)
target_include_directories(linear_l0_lazy_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_l0_lazy_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_l0_lazy_test)
foreach(_layout 0 1)
  add_ocloc_kernel(pf_dequant_slab_K256_N2048_L${_layout}
    SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_dequant_slab.cl
    DEFINES K=256 N=2048 LAYOUT=${_layout})
  add_dependencies(linear_l0_lazy_test kernel_pf_dequant_slab_K256_N2048_L${_layout})
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1
           A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU A8_B1_S4_L0_SLM_SILU)
  add_dependencies(linear_l0_lazy_test kernel_pf_gemm_q4_${_t})
endforeach()
add_dependencies(linear_l0_lazy_test kernel_pf_gemm_small_A2_B2_S4
                 kernel_pf_gemm_small_A2_B2_S4_SILU)
add_test(NAME linear_l0_lazy_test COMMAND linear_l0_lazy_test)
set_tests_properties(linear_l0_lazy_test PROPERTIES TIMEOUT 120)

add_executable(pf_int8_test prefill/pf_int8_test.cc)
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_int8_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_int8_test)
add_dependencies(pf_int8_test kernel_pf_quant_had_K3072 kernel_pf_quant_had_K8704
                 kernel_pf_requant_rot_L0_PAD kernel_pf_requant_rot_L1_PAD
                 kernel_pf_quant_had_K5120 kernel_pf_quant_had_K6144
                 kernel_pf_quant_had_K17408 kernel_pf_requant_rot_L0 kernel_pf_requant_rot_L1
                 kernel_pf_gemm_i8 kernel_pf_gemm_i8_SILU kernel_pf_gemm_i8_RES kernel_pf_gemm_T0_SILU)
# the fp32 SwiGLU rows and down's quantiser over them (SILU_F32, QUANT_F32)
add_dependencies(pf_int8_test kernel_pf_gemm_i8_SILU_F32 kernel_pf_gemm_i8_M128_SILU_F32 kernel_pf_gemm_i8_M128_SILU
                 kernel_pf_quant_had_K17408_F32 kernel_pf_quant_had_K8704_F32)
foreach(_k pf_quant_had_K2048_F32 pf_quant_had_K2560_F32)
  if(TARGET kernel_${_k})
    add_dependencies(pf_int8_test kernel_${_k})
  endif()
endforeach()
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME pf_int8_test COMMAND pf_int8_test)

# pf_flash_attn against an fp64 reference.
add_executable(pf_flash_attn_test prefill/pf_flash_attn_test.cc)
target_include_directories(pf_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_flash_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_flash_attn_test)
add_dependencies(pf_flash_attn_test kernel_pf_flash_attn)
add_test(NAME pf_flash_attn_test COMMAND pf_flash_attn_test)
set_tests_properties(pf_flash_attn_test PROPERTIES TIMEOUT 1800)

add_executable(linear_i8_test prefill/linear_i8_test.cc)
target_include_directories(linear_i8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_i8_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_i8_test)
add_dependencies(linear_i8_test kernel_pf_quant_had_K5120 kernel_pf_quant_had_K6144
                 kernel_pf_quant_had_K17408 kernel_pf_requant_rot_L0 kernel_pf_requant_rot_L1
                 kernel_pf_gemm_i8 kernel_pf_gemm_i8_SILU kernel_pf_gemm_T0_SILU kernel_pf_gemm_i8_M128
                 kernel_pf_gemm_i8_M128_B16 kernel_pf_gemm_i8_M128_RES kernel_pf_gemm_i8_M128_SILU)
add_test(NAME linear_i8_test COMMAND linear_i8_test)
add_test(NAME linear_i8_cap4096_test COMMAND linear_i8_test --chunk-cap 4096)   # the 4096-row scratch

# --- HTTP server (host-only mock tests) ---
add_executable(openai_test server/openai_test.cc)
target_include_directories(openai_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(openai_test PRIVATE b70_server)
add_test(NAME openai_test COMMAND openai_test)

# the Qwen XML tool-call parser over the golden tool-call outputs.
add_executable(toolcall_test server/toolcall_test.cc)
target_include_directories(toolcall_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_test PRIVATE b70_server)
add_test(NAME toolcall_test COMMAND toolcall_test ${CMAKE_SOURCE_DIR}/tests/server/toolcall_expected.json
  ${CMAKE_SOURCE_DIR}/tests/golden/toolcall)

# the repetition-loop guard and the thinking budget: the detector and the server over scripted and batched mock engines.
add_executable(loop_guard_test server/loop_guard_test.cc)
target_include_directories(loop_guard_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(loop_guard_test PRIVATE b70_server)
add_test(NAME loop_guard_test COMMAND loop_guard_test)

# the prefix cache store and plan, and the request path over a mock.
add_executable(prefix_cache_test server/prefix_cache_test.cc)
target_include_directories(prefix_cache_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_cache_test PRIVATE b70_server)
add_test(NAME prefix_cache_test COMMAND prefix_cache_test)
add_executable(prefix_disk_test server/prefix_disk_test.cc)
target_include_directories(prefix_disk_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_disk_test PRIVATE b70_server)
add_test(NAME prefix_disk_test COMMAND prefix_disk_test)
# host: an encoded prompt's images expanded (server/images.h) - the ids, the M-RoPE positions and delta against
# transformers' get_rope_index (tests/server/qwen4_mrope_cases.json), the prefix cache's keys, the feature rows.
add_executable(images_test server/images_test.cc)
target_include_directories(images_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(images_test PRIVATE b70_server)
add_test(NAME images_test COMMAND images_test ${CMAKE_SOURCE_DIR})
# host: chat requests with images over HTTP on the mock engines and a fake vision side - the serial server and the
# scheduler, the prefix cache on and off (restores past an unchanged image only), /tokenize, the refusals.
add_executable(images_server_test server/images_server_test.cc)
target_include_directories(images_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(images_server_test PRIVATE b70_server)
add_test(NAME images_server_test COMMAND images_server_test)

add_executable(prefix_server_test server/prefix_server_test.cc)
target_include_directories(prefix_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_server_test PRIVATE b70_server)
add_test(NAME prefix_server_test COMMAND prefix_server_test)

# the speculative acceptance rule, host only.
add_executable(spec_accept_test server/spec_accept_test.cc)
target_include_directories(spec_accept_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(spec_accept_test PRIVATE b70_server)
add_test(NAME spec_accept_test COMMAND spec_accept_test)

# the prompt-lookup matcher against a brute force, host only.
add_executable(prompt_lookup_test server/prompt_lookup_test.cc)
target_include_directories(prompt_lookup_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prompt_lookup_test PRIVATE b70_server)
add_test(NAME prompt_lookup_test COMMAND prompt_lookup_test)

# multi-turn coding-agent reasoning and raw tool-call JSON memory, host only.
add_executable(reasoning_memory_test server/reasoning_memory_test.cc)
target_include_directories(reasoning_memory_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(reasoning_memory_test PRIVATE b70_server)
add_test(NAME reasoning_memory_test COMMAND reasoning_memory_test)

# b70-serve's new-version check: the version comparison, host only.
add_executable(update_check_test server/update_check_test.cc)
target_include_directories(update_check_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(update_check_test PRIVATE b70_server)
add_test(NAME update_check_test COMMAND update_check_test)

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
add_executable(mtp_server_test server/mtp_server_test.cc)
target_include_directories(mtp_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mtp_server_test PRIVATE b70_server)
add_test(NAME mtp_server_test COMMAND mtp_server_test)
# b70-serve's reconfigure in place (POST /v1/control/reconfigure, cli/serve_reconfigure.h), host only.
add_executable(reconfigure_server_test server/reconfigure_server_test.cc)
target_include_directories(reconfigure_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(reconfigure_server_test PRIVATE b70_server)
add_test(NAME reconfigure_server_test COMMAND reconfigure_server_test)

# the server with external prompt lookup over a mock engine that verifies
# external drafts, host only.
add_executable(lookup_server_test server/lookup_server_test.cc)
target_include_directories(lookup_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lookup_server_test PRIVATE b70_server)
add_test(NAME lookup_server_test COMMAND lookup_server_test)

# prompt lookup inside DFlash - the policy (ENTER / STAY / EXIT, the window, K caps) and the
# server over a mock DFlash engine (responses byte-identical to plain, the proposals, the warm ring), host only.
add_executable(lookup_in_dflash_test server/lookup_in_dflash_test.cc)
target_include_directories(lookup_in_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lookup_in_dflash_test PRIVATE b70_server)
add_test(NAME lookup_in_dflash_test COMMAND lookup_in_dflash_test)
add_executable(dflash_lookup_server_test server/dflash_lookup_server_test.cc)
target_include_directories(dflash_lookup_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_lookup_server_test PRIVATE b70_server)
add_test(NAME dflash_lookup_server_test COMMAND dflash_lookup_server_test)
# prompt lookup inside MTP through the server - identical output, the policy's proposals, the per-step
# choice kept on the MTP iterations, the refusals.
add_executable(mtp_lookup_server_test server/mtp_lookup_server_test.cc)
target_include_directories(mtp_lookup_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mtp_lookup_server_test PRIVATE b70_server)
add_test(NAME mtp_lookup_server_test COMMAND mtp_lookup_server_test)

# the --spec mtp policy on synthetic acceptance sequences, host only.
add_executable(adaptive_k_test server/adaptive_k_test.cc)
target_include_directories(adaptive_k_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(adaptive_k_test PRIVATE b70_server)
add_test(NAME adaptive_k_test COMMAND adaptive_k_test)

# --session-record (server::SessionRecord), host only.
add_executable(session_record_test server/session_record_test.cc)
target_include_directories(session_record_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(session_record_test PRIVATE b70_server)
add_test(NAME session_record_test COMMAND session_record_test)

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

add_executable(session_lookup_test server/session_lookup_test.cc)
target_include_directories(session_lookup_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(session_lookup_test PRIVATE b70_server)
add_test(NAME session_lookup_test COMMAND session_lookup_test)


# the per-step draft choice (server::StepK) from given probabilities, costs and calibration, host only.
add_executable(step_k_test server/step_k_test.cc)
target_include_directories(step_k_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(step_k_test PRIVATE b70_server)
add_test(NAME step_k_test COMMAND step_k_test)

# the batching scheduler over a mock batched engine, host only.
add_executable(scheduler_test server/scheduler_test.cc)
target_include_directories(scheduler_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(scheduler_test PRIVATE b70_server)
add_test(NAME scheduler_test COMMAND scheduler_test)

# cli::ReplicaEngine (b70-serve --parallel replica: one engine per card behind the scheduler) over
# two host mock engines - threads, bitwise per card, a card's failure, a restore across cards, the prefill cut. Host only.
add_executable(replica_engine_test cli/replica_engine_test.cc)
target_include_directories(replica_engine_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replica_engine_test PRIVATE b70_server)
add_test(NAME replica_engine_test COMMAND replica_engine_test)
# the server's scheduler path over HTTP (cli::ReplicaEngine over two mock cards) against the serial
# server - replies equal alone and concurrent, streamed, split-last, a disconnect, the 503, the request log. Host only.
add_executable(replica_server_test server/replica_server_test.cc)
target_include_directories(replica_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replica_server_test PRIVATE b70_server)
add_test(NAME replica_server_test COMMAND replica_server_test)

# under --parallel replica: lookup inside MTP per request on each card, against the serial server.
add_executable(replica_lookup_server_test server/replica_lookup_server_test.cc)
target_include_directories(replica_lookup_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replica_lookup_server_test PRIVATE b70_server)
add_test(NAME replica_lookup_server_test COMMAND replica_lookup_server_test)

# b70-serve --metrics: the Prometheus text (vLLM's names, buckets, label escaping) and what a request through the
# serial server and the scheduler records; no route without the flag. Host only.
add_executable(metrics_test server/metrics_test.cc)
target_include_directories(metrics_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(metrics_test PRIVATE b70_server)
add_test(NAME metrics_test COMMAND metrics_test)

# b70-serve --metrics --otlp-traces-endpoint: a collector stub in the test receives each request's spans (the
# traceparent header's parent kept, the queue / prompt / decode spans and their attributes); no exporter thread without
# the endpoint, the endpoint refused without --metrics, the drop counter while the stub stalls. Host only.
add_executable(trace_test server/trace_test.cc)
target_include_directories(trace_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(trace_test PRIVATE b70_server)
add_test(NAME trace_test COMMAND trace_test)

add_executable(protocol_test server/protocol_test.cc)
target_include_directories(protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(protocol_test PRIVATE b70_server)
add_test(NAME protocol_test COMMAND protocol_test)

# GET /ready, --max-queued-requests' 429 and --request-timeout's finish_reason, serial and under the scheduler.
add_executable(ready_limits_server_test server/ready_limits_server_test.cc)
target_include_directories(ready_limits_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ready_limits_server_test PRIVATE b70_server)
add_test(NAME ready_limits_server_test COMMAND ready_limits_server_test)

# --api-key: 401 on every API route for a wrong key (each API's error shape), served with the key or none; health, ready
# and metrics open; the LoadingListener and d1's routes; the flag over B70_API_KEY.
add_executable(api_key_server_test server/api_key_server_test.cc)
target_include_directories(api_key_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(api_key_server_test PRIVATE b70_server)
add_test(NAME api_key_server_test COMMAND api_key_server_test)

add_executable(thinking_sign_test server/thinking_sign_test.cc)
target_include_directories(thinking_sign_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(thinking_sign_test PRIVATE b70_server)
add_test(NAME thinking_sign_test COMMAND thinking_sign_test)

# The Messages API: the golden client requests of tests/golden/messages, the translation's rules and the routes over
# the mock engine.
add_executable(anthropic_test server/anthropic_test.cc)
target_include_directories(anthropic_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(anthropic_test PRIVATE b70_server)
add_test(NAME anthropic_test COMMAND anthropic_test ${CMAKE_SOURCE_DIR}/tests/golden/messages)

# Structured output: JSON Schema to grammar, the mask, the output grammar, the constrained sampler and the 400s.
add_executable(structured_output_test server/structured_output_test.cc)
target_include_directories(structured_output_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(structured_output_test PRIVATE b70_server)
add_test(NAME structured_output_test COMMAND structured_output_test)

# tool_choice without a grammar: each format's forced call where the answer starts, the banned ids, both APIs' forms,
# and the server's serial loop and scheduler over the mock engines.
add_executable(tool_choice_test server/tool_choice_test.cc)
target_include_directories(tool_choice_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tool_choice_test PRIVATE b70_server)
add_test(NAME tool_choice_test COMMAND tool_choice_test)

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
                 pf_attn_prep_kv8_own_Q12KV2 pf_attn_prep_q16_Q12KV2_MR pf_attn_prep_kv8_Q12KV2_MR
                 pf_attn_prep_kv8_own_Q12KV2_MR)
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
# The walk binds the SPLIT scan and the vector solve (gdn.cc; their B70_PREFILL_GDN_SCAN /
# B70_PREFILL_GDN_SOLVE selectors went in the zero-config cleanup). These rows fail if either
# entry moves without the record and the gate evidence moving with it. The solve row observes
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
add_dependencies(attn_chunk_test kernel_pf_attn kernel_pf_attn_prep_q16 kernel_pf_flash_attn kernel_pf_flash_attn_pair
                 kernel_pf_gemm_T0 kernel_pf_gemm_T1)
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


add_executable(int4_test kernels/int4_test.cc)
target_include_directories(int4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME int4_test COMMAND int4_test)

# The kernel directory lookup (src/kernels/kernel_dir.cc): compiled-in path first, <executable>/../kernels in an
# extracted release tarball, a plain sentence naming both when neither exists. Host only.
add_executable(kernel_dir_test kernels/kernel_dir_test.cc)
target_include_directories(kernel_dir_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kernel_dir_test PRIVATE b70_kernel_dir)
add_test(NAME kernel_dir_test COMMAND kernel_dir_test)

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

# The production attn_verify_dpas[_kv8] against its frozen copy (kernels/attn_verify_control.cl, main 865da900's
# source with main's levers and options, hardcoded here so a lever change shows up as a mismatch), every partial and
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
  if(B70_VERIFY_M8)   # the 16-row line (levers, KS 1 DSPLIT 128) against the same frozen copy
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
# the `prep_res_fold` + `prep_norm_finish` pair the runtime binds since the
# split of the norm. The test runs the pair against the single kernel's own
# reference (`resid` bit-identical, `x` to the ruled ulp bar for the reordered
# Sigma), so both must exist - the same arrangement the retiling left for
# gemv_bf16's two tilings. `_W1` is stage B's single-work-group finish, run to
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
# test-only reference attn_v2_test grades v2 against since the zero-config cleanup). Its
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
# always; part D on real capture when B70_ATTN_V2_DUMP names it (default
# $B70_DATA/scratch/spec10a-dump; without B70_DATA part D skips).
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
add_executable(moe_ref_test kernels/moe_ref_test.cc)
target_include_directories(moe_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME moe_ref_test COMMAND moe_ref_test)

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

# common::parallel_for: every index once, a thread the system cannot start done without (pthread_create stood in
# for), a ThreadBudget shared by several calls never exceeded. No device.
add_executable(parallel_for_test common/parallel_for_test.cc)
target_include_directories(parallel_for_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(parallel_for_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME parallel_for_test COMMAND parallel_for_test)

add_executable(json_test common/json_test.cc)
target_include_directories(json_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME json_test COMMAND json_test)

# the int8 KV cache's rotkv arithmetic on the host (src/common/kv8.h) - the
# probe's signs, binary16 RNE, the rotation and the quantiser. No device.
add_executable(kv8_test common/kv8_test.cc)
target_include_directories(kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kv8_test COMMAND kv8_test)
# ... and the f32 judges' simulation of it (tools/oracle/int8_sim.py kv8_*, qwen_forced.py --kv8) against kv8.h bit
# for bit on tools/oracle/kv8_sim_fixture.py's rows. No device.
add_executable(kv8_sim_test common/kv8_sim_test.cc)
target_include_directories(kv8_sim_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv8_sim_test PRIVATE b70_loader)
add_test(NAME kv8_sim_test COMMAND kv8_sim_test ${CMAKE_CURRENT_SOURCE_DIR}/loader/kv8_sim_fixture.safetensors)

# Fix round A: the pieces a large host <-> device copy is cut into (src/common/copy_chunks.h). No device.
add_executable(copy_chunks_test common/copy_chunks_test.cc)
target_include_directories(copy_chunks_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME copy_chunks_test COMMAND copy_chunks_test)

# GCC 16.2 drops a contract_assert that is a loop's whole body: the std::all_of form the tree uses dies on a bad
# element, and the lone form's behaviour is pinned per compiler (tests/common/contract_loop_test.cc). No device.
# TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form.
add_executable(contract_loop_test common/contract_loop_test.cc)
target_include_directories(contract_loop_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME contract_loop_test COMMAND contract_loop_test)
# ... and the tree kept free of the pattern: no loop in src/, tests/ or tools/ whose body is one contract_assert.
# TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and drop the lint with the folds.
add_test(NAME contract_loop_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/contract_loop_lint.py
  ${CMAKE_SOURCE_DIR})

add_executable(safetensors_test loader/safetensors_test.cc)
target_include_directories(safetensors_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(safetensors_test PRIVATE b70_loader)
add_test(NAME safetensors_test COMMAND safetensors_test)

# the int8 lm_head's host quantisation, on synthetic rows.
add_executable(lm_head_int8_test loader/lm_head_int8_test.cc)
target_include_directories(lm_head_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lm_head_int8_test PRIVATE b70_loader)
add_test(NAME lm_head_int8_test COMMAND lm_head_int8_test)

# 2-bit Lloyd-Max funnel lm_head quantiser and CPU Stage-2 exact int8 rescorer.
add_executable(lm_head_funnel_test loader/lm_head_funnel_test.cc)
target_include_directories(lm_head_funnel_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lm_head_funnel_test PRIVATE b70_loader b70_cpu)
add_test(NAME lm_head_funnel_test COMMAND lm_head_funnel_test)

add_executable(quant_test loader/quant_test.cc)
target_include_directories(quant_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(quant_test PRIVATE b70_loader)
add_test(NAME quant_test COMMAND quant_test)

# the compressed-tensors symmetric pack-quantized loader - exact repack onto
# the GPTQ layout (g64 / g128, f16 / bf16 scales), the startup note, the refusals, and
# real repos' quantization_config (tests/loader/ct/). Host only.
add_executable(ct_loader_test loader/ct_loader_test.cc)
target_include_directories(ct_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ct_loader_test PRIVATE b70_loader)
add_test(NAME ct_loader_test COMMAND ct_loader_test ${CMAKE_SOURCE_DIR}/tests/loader/ct)

add_executable(dequant_fixture_test loader/dequant_fixture_test.cc)
target_include_directories(dequant_fixture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dequant_fixture_test PRIVATE b70_loader)
add_test(NAME dequant_fixture_test COMMAND dequant_fixture_test ${CMAKE_SOURCE_DIR}/tests/golden/dequant_fixture.safetensors)

# the GDN a||b in the checkpoint's form (loader/ab.h) - the int4 checkpoint's
# a||b repacked exactly with its zero padding, its bf16 prefill copy, the bf16 row
# untouched - on a fixture the test writes at a 2048-wide a/b shape. Host only.
add_executable(ab_int4_test loader/ab_int4_test.cc)
target_include_directories(ab_int4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ab_int4_test PRIVATE b70_loader)
add_test(NAME ab_int4_test COMMAND ab_int4_test)

# config.json's max_position_embeddings (text_config or top level), the
# bound of --max-len. Host only; inline JSON.
# b70-serve --prefix-cache-gb auto: host-only, the size rule over /proc/meminfo text.
# a drafter's origin on its startup line and the newer drafter named for an outdated one (cli/drafter_origin.h)
add_executable(drafter_origin_test cli/drafter_origin_test.cc)
target_include_directories(drafter_origin_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(drafter_origin_test PRIVATE b70_loader)
add_test(NAME drafter_origin_test COMMAND drafter_origin_test)
add_executable(prefix_cache_size_test cli/prefix_cache_size_test.cc)
target_include_directories(prefix_cache_size_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME prefix_cache_size_test COMMAND prefix_cache_size_test)

add_executable(trained_context_test loader/trained_context_test.cc)
target_include_directories(trained_context_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(trained_context_test PRIVATE b70_loader)
add_test(NAME trained_context_test COMMAND trained_context_test)

# --weights-cache keeps one entry a checkpoint and layout (host only).
add_executable(weights_cache_test loader/weights_cache_test.cc)
target_include_directories(weights_cache_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(weights_cache_test PRIVATE b70_loader)
add_test(NAME weights_cache_test COMMAND weights_cache_test)

add_executable(qwen35_test model/qwen35_test.cc)
target_include_directories(qwen35_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen35_test PRIVATE b70_model)
add_test(NAME qwen35_test COMMAND qwen35_test)

# the model descriptor (host-only).
add_executable(model_desc_test model/model_desc_test.cc)
target_include_directories(model_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(model_desc_test PRIVATE b70_model)
set_target_properties(model_desc_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the Qwen3.8 config: ccache 4.12 does not hash an #embed file
add_test(NAME model_desc_test COMMAND model_desc_test)

# the kernel variant names built from a descriptor - main's names at
# Qwen3.8's shapes, suffixed ones at other heads. Host only; names only.
add_executable(variant_names_test kernels/variant_names_test.cc)
target_include_directories(variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(variant_names_test PRIVATE b70_model)
b70_target_kernel_dir(variant_names_test)
add_test(NAME variant_names_test COMMAND variant_names_test)

# The model table and src/kernels/CMakeLists.txt are two lists that have to
# agree: every row's compiled variant must exist before the capture binds it. No
# device, no checkpoint - just the filenames.
add_executable(kernel_table_test kernels/kernel_table_test.cc)
target_include_directories(kernel_table_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kernel_table_test PRIVATE b70_model)
b70_target_kernel_dir(kernel_table_test)
add_dependencies(kernel_table_test
  kernel_gemv_M1_K5120_N16384_S1_L1 kernel_gemv_M1_K6144_N5120_S4_L0
  kernel_gemv_M1_K5120_N34816_S8_L0 kernel_gemv_M1_K17408_N5120_S4_L0
  kernel_gemv_M1_K5120_N14336_S2_L0 kernel_gemv_M1_K5120_N248320_S1_L1
  kernel_gemv_bf16_M1_K5120_N128_C16_S16 kernel_gemv_bf16_M1_K5120_N248320
  kernel_gemv_i8w_M1_K5120_N248320)
add_test(NAME kernel_table_test COMMAND kernel_table_test)

# Every decode allocation, sized from the model constants: the two byte totals
# are pinned so a size change has to be argued for in the test's arithmetic.
add_executable(buffers_test runtime/buffers_test.cc)
target_include_directories(buffers_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(buffers_test PRIVATE b70_runtime b70_l0 b70_model)
add_test(NAME buffers_test COMMAND buffers_test)

# max_len auto: the memory planner on the host - buffers_test's table
# from the size functions alone, measured 128k line, max_len_that_fits's
# contract. No device, no checkpoint.
add_executable(memory_plan_test runtime/memory_plan_test.cc)
target_include_directories(memory_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(memory_plan_test PRIVATE b70_plan)
add_test(NAME memory_plan_test COMMAND memory_plan_test)
# The startup log's VRAM chart (runtime/vram_bars.h), host only: 64 cells, free stretches, shades, wrap, ASCII.
add_executable(vram_bars_test runtime/vram_bars_test.cc)
target_include_directories(vram_bars_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vram_bars_test PRIVATE b70_plan)
add_test(NAME vram_bars_test COMMAND vram_bars_test)
# the batching probe's row table, its rules and the layouts' memory (runtime/batch_rows.h), host only.
add_executable(batch_rows_test runtime/batch_rows_test.cc)
target_include_directories(batch_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(batch_rows_test PRIVATE b70_plan)
add_test(NAME batch_rows_test COMMAND batch_rows_test)

# the planner's sequences of one card (plan_pool, pool_that_fits), host only.
add_executable(pool_plan_test runtime/pool_plan_test.cc)
target_include_directories(pool_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pool_plan_test PRIVATE b70_plan)
add_test(NAME pool_plan_test COMMAND pool_plan_test)
# the slots' KV page allocator (runtime/kv_pool.h), host only.
add_executable(kv_pool_test runtime/kv_pool_test.cc)
target_include_directories(kv_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv_pool_test PRIVATE b70_plan)
add_test(NAME kv_pool_test COMMAND kv_pool_test)
# the KV page pool's growth into the expert cache (runtime/kv_elastic.h) over a mock of the driver's virtual memory.
add_executable(kv_elastic_test runtime/kv_elastic_test.cc)
target_include_directories(kv_elastic_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kv_elastic_test COMMAND kv_elastic_test)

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

# --- b70-decode's host-side rejections ---------------------------------------
# The product binary had no automated test at all. These are the argument
# rejections that short-circuit BEFORE `l0::Context` is constructed
# (src/cli/b70_decode.cc: the parse loop, the mode checks, then `read_ids`) - so
# they need neither a GPU nor the 19 GB checkpoint, and they carry no label:
# they belong in the plain suite that runs everywhere.
#
# Each case runs the real binary and requires **exit 1**, the code `main`'s
# catch-all returns. `WILL_FAIL TRUE` would have been shorter and wrong: it
# accepts *any* non-zero status, and a segfault is non-zero, so a CLI that
# crashed on a bad flag would pass it. The `sh -c` wrapper pins the exact
# number, so exit 0, exit 2 and a signal all fail.
#
# It also greps the output for the `device:` line the CLI prints immediately
# after `l0::Context` is built. That is the guard on this block's own premise:
# if one of these rejections ever moved to after the device is opened it would
# still exit 1 (a bogus model path throws in the loader), the test would still
# pass, and it would silently have stopped testing what it says it tests.
# `EXPECT <substring>` pins WHICH rejection fired. Without it a case only
# asserts "exit 1 before the device", which every unknown flag satisfies too -
# so a test for a flag the parser does not know yet passes for the wrong reason
# and keeps passing if the feature is deleted. The default expectation is
# `b70-decode:`, the prefix `main`'s catch-all prints on every rejection (and
# which `usage()`'s own "b70-decode <snapshot-or-repo>" lines do not match), so
# the nine cases written before this argument existed gain a free check and
# none of them changes.
function(b70_cli_reject name)
  cmake_parse_arguments(R "" "EXPECT" "" ${ARGN})
  if(NOT R_EXPECT)
    set(R_EXPECT "b70-decode:")
  endif()
  add_test(NAME ${name} COMMAND sh -c [==[
expect=$1
shift
out=$("$@" 2>&1)
rc=$?
printf '%s\n' "$out" >&2
if [ "$rc" -ne 1 ]
then
  echo "b70_cli_reject: expected exit 1, got $rc" >&2
  exit 1
fi
if printf '%s\n' "$out" | grep -qF 'this machine requires a GPU lock before a device opens'
then
  echo "b70_cli_reject: the rejection reached device enumeration" >&2
  exit 1
fi
if ! printf '%s\n' "$out" | grep -qF -- "$expect"
then
  echo "b70_cli_reject: exit 1, but the message does not contain '$expect'" >&2
  exit 1
fi
]==] b70_cli_reject "${R_EXPECT}" $<TARGET_FILE:b70-decode> ${R_UNPARSED_ARGUMENTS})
  set_tests_properties(${name} PROPERTIES TIMEOUT 60
    ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
endfunction()

# The model argument is a path that does not exist, on purpose: every case below
# must reject before anything tries to open it. The lock guard makes reaching the device a failure.
set(B70_NO_MODEL /nonexistent/b70-model)
# tests/cli/ok.ids is three ids from the bench prompt, all in vocabulary. Cases
# that are not about the file's contents use it deliberately, so that a pass
# means the flag combination was rejected and not that the file was bad.
set(B70_OK_IDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/ok.ids)
# tests/cli/oov.ids is one legal id followed by 248320 - `Qwen35::kVocab`
# exactly, the first row `read_ids` rejects (rows [kVocabUsed, kVocab) are
# legitimate; beyond kVocab embed_gather would read past the allocation).
set(B70_OOV_IDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/oov.ids)

# The flag parser's own refusals, and every flag accepted (the run gets past the parser to the model, which does not
# exist) - pinned before the flags became one struct (src/cli/flags.h).
b70_cli_reject(cli_reject_flag_needs_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n EXPECT "--n needs a value")
b70_cli_reject(cli_reject_flag_u32_text ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n x
  EXPECT "--n expects a non-negative integer, got 'x'")
b70_cli_reject(cli_reject_flag_u32_range ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4294967296
  EXPECT "--n is out of range: 4294967296")
b70_cli_reject(cli_reject_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
b70_cli_reject(cli_reject_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
b70_cli_reject(cli_reject_flag_no_model --ids ${B70_OK_IDS} --n 4 EXPECT "a snapshot directory or HF repo id is required")
b70_cli_reject(cli_reject_flag_layers_zero ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --layers 0
  EXPECT "--layers 0 would load no layer")
b70_cli_reject(cli_reject_flag_kv_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --kv-cache fp8
  EXPECT "--kv-cache / B70_KV_CACHE fp8: expected bf16 or int8")
b70_cli_reject(cli_reject_flag_parallel_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel 3
  EXPECT "--parallel expects auto, 1, tp, replica or replica-tp, got '3'")
b70_cli_reject(cli_reject_flag_parallel_pp_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel pp
  EXPECT "--parallel pp was removed - use tp, replica or replica-tp")
b70_cli_reject(cli_accept_flags_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --prefill --max-len auto --kv-cache bf16
  --parallel 1 --spec off --prefill-chunk 256 --prefill-backend l0 EXPECT "not a directory and not an <org>/<name> repo id")
b70_cli_reject(cli_accept_flags_bench ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64 --prefill-chunk 64
  --prefill-backend l0-int8 --max-len 4096 --layers 4 EXPECT "--layers belongs to Qwen3.8-Flash-Next's")
# a --prefill-length list passes every check before the model is read, for every model (here: past them to --layers).
b70_cli_reject(cli_accept_prefill_length_list ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64,128 --max-len 4096
  --layers 4 EXPECT "--layers belongs to Qwen3.8-Flash-Next's")
b70_cli_reject(cli_accept_flags_profile ${B70_NO_MODEL} --profile --depth 64 --steps 2 --repeats 1)
b70_cli_reject(cli_reject_pipeline_split_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --pipeline-split 32
  EXPECT "unknown option '--pipeline-split'")
# --help: exit 0, every flag named.
add_test(NAME cli_decode_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_decode_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_decode_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_decode_help $<TARGET_FILE:b70-decode> --ids --n --prefill --spec --spec-max --draft-model --max-len --parallel
  --layers --bench --depth --tg --prefill-length --prefill-chunk --profile --steps --repeats --kv-cache
  --prefill-backend)

# --ids beside --bench is one run of each on one load: accepted (the run gets past the parser to the model).
b70_cli_reject(cli_accept_ids_and_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --bench --tg 8 --prefill-length 64
  EXPECT "not a directory and not an <org>/<name> repo id")
# "--n belongs to --ids" - --bench sizes its run with --depth and --tg.
b70_cli_reject(cli_reject_n_with_bench ${B70_NO_MODEL} --bench --n 4)
# "--depth and --tg belong to --bench" - the mirror of the case above.
b70_cli_reject(cli_reject_depth_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --depth 64)
b70_cli_reject(cli_reject_tg_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --tg 8)
# "--prefill-backend belongs to --prefill-length and --prefill".
b70_cli_reject(cli_reject_prefill_backend_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  --prefill-backend l0 EXPECT "--prefill-backend belongs to --prefill-length and --prefill")
# "--prefill-backend expects l0 or l0-int8".
b70_cli_reject(cli_reject_prefill_backend_value ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend cuda EXPECT "--prefill-backend expects l0 or l0-int8")
# l0-int8 on a dense model runs on the int8 context - an explicit --kv-cache bf16 is refused (the missing
# model reads as dense); --turbo is gone, an unknown flag.
b70_cli_reject(cli_reject_int8_kv_bf16 ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend l0-int8 --kv-cache bf16 EXPECT "--prefill-backend l0-int8 runs on the int8 context")
b70_cli_reject(cli_reject_turbo_unknown ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend l0-int8 --turbo EXPECT "unknown option")
# the int8 prompt pass's startup notice - printed with l0-int8 on the dense model, not with l0. A real load (the
# model's descriptor decides), so `checkpoint`; each run must reach its "prefill backend:" line.
function(b70_int8_notice name want snapshot backend)
  add_test(NAME ${name} COMMAND sh -c [==[
want=$1
shift
out=$("$@" 2>&1)
printf '%s
' "$out" >&2
printf '%s
' "$out" | grep -q '^prefill backend: ' || { echo "b70_int8_notice: the run never reached its prefill" >&2; exit 1; }
if printf '%s
' "$out" | grep -qF 'the int8 prompt pass is on'; then got=1; else got=0; fi
[ "$got" = "$want" ] || { echo "b70_int8_notice: notice printed $got, expected $want" >&2; exit 1; }
]==] b70_int8_notice ${want} $<TARGET_FILE:b70-decode> ${snapshot} --bench --prefill-length 64 --tg 1
    --prefill-backend ${backend})
  set_tests_properties(${name} PROPERTIES LABELS checkpoint TIMEOUT 600)
endfunction()
b70_int8_notice(cli_int8_notice 1 ${B70_TEST_SNAPSHOT} l0-int8)
b70_int8_notice(cli_no_int8_notice 0 ${B70_TEST_SNAPSHOT} l0)
# "unknown option" - anything starting with '-' the parse loop does not know.
b70_cli_reject(cli_reject_unknown_flag ${B70_NO_MODEL} --bench --frobnicate)
# "a snapshot directory or HF repo id is required" - no positional argument.
b70_cli_reject(cli_reject_no_model --bench)
# "--ids needs --n" - the mode is chosen but not sized.
b70_cli_reject(cli_reject_ids_without_n ${B70_NO_MODEL} --ids ${B70_OK_IDS})
# "cannot open --ids file" - a typo'd prompt path must not cost a 13-second load.
b70_cli_reject(cli_reject_missing_ids_file ${B70_NO_MODEL} --ids /nonexistent/prompt.ids --n 4
  EXPECT "cannot open --ids file")
b70_cli_reject(cli_reject_missing_snapshot ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  EXPECT "not a directory and not an <org>/<name> repo id")
# "id 248320 is outside the vocabulary" - read_ids' bound, from the fixture.
b70_cli_reject(cli_reject_oov_id ${B70_NO_MODEL} --ids ${B70_OOV_IDS} --n 4
  EXPECT "outside the vocabulary")
# a dropped model refused at startup by its config.json's architecture (tests/cli/config_qwen35_moe) and by its
# name (a repo id that is not on the machine: nothing is resolved or downloaded first).
set(B70_DROPPED_REFUSAL "Ornith 1.5 35B-A3B is no longer supported")
b70_cli_reject(cli_reject_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe --ids ${B70_OK_IDS}
  --n 4 EXPECT "${B70_DROPPED_REFUSAL}")
b70_cli_reject(cli_reject_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ --ids ${B70_OK_IDS} --n 4
  EXPECT "${B70_DROPPED_REFUSAL}")
# --profile is a third mode, exclusive with the other two: it replays an
# INSTRUMENTED list (774 host-scope event signals per step), so it can never
# produce a bench row, and it sizes its own run with --depth and --steps rather
# than with --ids/--n. Both rejections are the mode check, host-side - and both
# name the message, because "exit 1 before the device" is also what an unknown
# flag does: without EXPECT these two would pass on a binary that had never
# heard of --profile.
b70_cli_reject(cli_reject_profile_and_bench ${B70_NO_MODEL} --profile --bench
  EXPECT "exactly one of --ids, --bench and --profile")
b70_cli_reject(cli_reject_profile_and_ids ${B70_NO_MODEL} --profile --ids ${B70_OK_IDS} --n 4
  EXPECT "exactly one of --ids, --bench and --profile")
# "--depth 0 would ingest nothing" - both synthetic modes measure a step at a
# context depth, and depth 0 is not one.
b70_cli_reject(cli_reject_depth_zero_bench ${B70_NO_MODEL} --bench --depth 0
  EXPECT "--depth 0 would ingest nothing")
b70_cli_reject(cli_reject_depth_zero_profile ${B70_NO_MODEL} --profile --depth 0
  EXPECT "--depth 0 would ingest nothing")
# `--repeats` is repeated-run averaging of the INSTRUMENTED replays and belongs
# to --profile alone (src/cli/b70_decode.cc). Both
# rejections are host-side and land before l0::Context, like every case above.
b70_cli_reject(cli_reject_repeats_with_bench ${B70_NO_MODEL} --bench --repeats 5
  EXPECT "--repeats belongs to --profile")
b70_cli_reject(cli_reject_repeats_zero ${B70_NO_MODEL} --profile --repeats 0
  EXPECT "--repeats 0 would profile nothing")
# `--prefill-length` / `--prefill-chunk` / `--prefill` (interfaces.md's CLI contract;
# `--pp` / `--pp-chunk` until the 2026-10-06 rename).
# These five are host-side argument validation. Each names its message: "exit 1 before the device" is
# also what an unknown flag does, and without EXPECT these cases would pass on a
# binary that had never heard of the flag.
b70_cli_reject(cli_reject_prefill_length_without_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  --prefill-length 64 EXPECT "--prefill-length belongs to --bench")
b70_cli_reject(cli_reject_prefill_length_and_depth ${B70_NO_MODEL} --bench --prefill-length 64
  --depth 64 EXPECT "--prefill-length and --depth are exclusive")
b70_cli_reject(cli_reject_prefill_length_zero ${B70_NO_MODEL} --bench --prefill-length 0
  EXPECT "--prefill-length 0 would prefill nothing")
b70_cli_reject(cli_reject_prefill_chunk_without_length ${B70_NO_MODEL} --bench --prefill-chunk 1024
  EXPECT "--prefill-chunk belongs to --prefill-length")
b70_cli_reject(cli_reject_prefill_chunk_word ${B70_NO_MODEL} --bench --prefill-length 64 --prefill-chunk wide
  EXPECT "--prefill-chunk expects auto, 4k, 8k, 16k or a number of rows, got 'wide'")
# `--prefill` is the ids-mode equivalent of `--prefill-length`; it must not be accepted as
# an unknown flag or leak as far as l0::Context.
b70_cli_reject(cli_reject_prefill_without_ids ${B70_NO_MODEL} --bench --prefill
  EXPECT "--prefill belongs to --ids")
# --max-len is `auto` or a positive integer, parsed host-side, before the snapshot or
# the device is touched.
b70_cli_reject(cli_reject_max_len_zero ${B70_NO_MODEL} --bench --max-len 0
  EXPECT "--max-len 0 is not a model length")
b70_cli_reject(cli_reject_max_len_word ${B70_NO_MODEL} --bench --max-len big
  EXPECT "--max-len expects auto or a positive integer")
# `--spec mtp` is --ids mode's greedy speculative decoding (queue row 6's
# long-context checks without the server); parsed and placed before the device like the rest.
b70_cli_reject(cli_reject_mtp_with_bench ${B70_NO_MODEL} --bench --spec mtp
  EXPECT "--spec belongs to --ids")
b70_cli_reject(cli_reject_mtp_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec mtp --spec-max 4
  EXPECT "expects 1..3")


# --- tokenizer (host-only; needs the checkpoint's tokenizer.json) ---
if(B70_TOKENIZER_ENABLED)
  add_executable(tokenizer_smoke_test tokenizer/tokenizer_smoke_test.cc)
  target_include_directories(tokenizer_smoke_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tokenizer_smoke_test PRIVATE b70_tokenizer)
  add_test(NAME tokenizer_smoke_test COMMAND tokenizer_smoke_test)
  # A tokenizer.json's truncation / padding never apply (a quantised repo has shipped truncation at
  # 2048, which cut every long prompt's tail): a synthetic file, no data needed.
  add_executable(no_truncation_test tokenizer/no_truncation_test.cc)
  target_include_directories(no_truncation_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(no_truncation_test PRIVATE b70_tokenizer)
  add_test(NAME no_truncation_test COMMAND no_truncation_test)
  add_executable(parity_test tokenizer/parity_test.cc)
  target_include_directories(parity_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(parity_test PRIVATE b70_tokenizer)
  add_test(NAME parity_test COMMAND parity_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
  add_executable(grammar_mask_test server/grammar_mask_test.cc)
  target_include_directories(grammar_mask_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(grammar_mask_test PRIVATE b70_server b70_tokenizer b70_loader)
  add_test(NAME grammar_mask_test COMMAND grammar_mask_test)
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
  # on every prompt linear, so a new dir and variable name - the old ones hold the MLP-only form's references, and a
  # build tree's cache would keep the old path.
  set(B70_QWEN_FORCED_JUDGE_PFI8ALL "${B70_ORACLE}/qwen38/f32-pfi8all-forced" CACHE PATH
    "Qwen3.8's f32 judges of the forced contexts with the l0-int8 prompt pass (the mtp_gpu_test registrations)")
  # The judge by KV form: the int8 KV cache's twins (mtp_gpu_kv8_test, the DFlash *_kv8_test) are judged by references
  # whose attention reads K / V through the same int8 rounding - f32_refs.sh forced-qwen-kv8 / forced-qwen-pfi8-kv8
  # (qwen_forced.py --kv8: int8_sim.kv8_fq, bitwise kv8.h's codes, kv8_sim_test).
  set(B70_QWEN_FORCED_JUDGE_PFI8ALL_KV8 "${B70_ORACLE}/qwen38/f32-pfi8all-kv8-forced" CACHE PATH
    "Qwen3.8's f32 judges with the l0-int8 prompt pass and the int8 KV cache (mtp_gpu_kv8_test)")
  set(B70_QWEN_FORCED_JUDGE_I8HEAD_KV8 "${B70_ORACLE}/qwen38/f32-i8head-kv8-forced" CACHE PATH
    "Qwen3.8's f32 judges with the int8 head and the int8 KV cache (the DFlash *_kv8_test)")
  # The bf16-unstable rule (2026-11-04, spec_judge.h): standard transformers bf16 references, top-k only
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
  # runtime::Engine's sequence slots on the KV page pool - S1 a slot alone is today's
  # engine, S2 the slots' isolation (prefill, decode, reset, snapshots), S3 B1 / B3 for the row kernels (bitwise, mixed K and depth), S4 B1
  # by the f32 judge (the int8 head's references; a divergence without one AWAITS it: 77), S5 determinism. Both KV forms.
  if(B70_VERIFY_M8 AND B70_KV8)   # the row builds (src/kernels: B70_MTP, B70_VERIFY_M8, B70_KV8)
    add_executable(pool_test runtime/pool_test.cc)
    target_include_directories(pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src
      ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
    target_link_libraries(pool_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
    add_dependencies(pool_test ${_b70_mtp_kernels} ${_b70_mtp_pf_kernels})
    add_test(NAME pool_test COMMAND pool_test ${B70_TEST_SNAPSHOT})
    add_test(NAME pool_kv8_test COMMAND pool_test ${B70_TEST_SNAPSHOT})
    add_test(NAME pool_nomtp_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --mtp off)
    # the KV page pool's own cases (pool_test.cc's --pool: pages in any order, reset, growth,
    # a full pool, shared prefix pages).
    add_test(NAME pool_pages_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --pool)
    add_test(NAME pool_pages_kv8_test COMMAND pool_test ${B70_TEST_SNAPSHOT} --pool)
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
      # their own contexts' bf16 top-k files come from f32_refs.sh bf16top-qwen over r69.forced_dumps' longctx dumps).
      set_tests_properties(mtp_gpu_${_tag}_test PROPERTIES LABELS "checkpoint;mtp;longctx"
        SKIP_RETURN_CODE 77
        ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_PFI8ALL};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
    endif()
  endforeach()
endif()

# max_len auto: the memory plan against the card - every planned component
# and every buffer equal to what the engine allocated, at max_len 16384 and at `auto`
# (the largest the plan fits with the default 1 GB reserve, reached as the CLIs reach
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
add_test(NAME flash_split_rule_test COMMAND flash_split_rule_test)

# --- the int8 KV cache (`--kv-cache int8`, src/kernels/kv8.cl) ----------------
# Written blind on the Mac. `kv8` labels all of them: `ctest -L kv8`.
if(B70_KV8)
  set(B70_KV8_KERNELS
    kernel_attn_prep_M1_KV8 kernel_attn_prep_M2_KV8 kernel_attn_prep_M3_KV8 kernel_attn_prep_M4_KV8
    kernel_attn_v2_M1_T${ATTN_V2_TGT}_KV8 kernel_attn_v2_M2_T${ATTN_V2_TGT}_KV8
    kernel_attn_v2_M3_T${ATTN_V2_TGT}_KV8 kernel_attn_v2_M4_T${ATTN_V2_TGT}_KV8
    kernel_pf_attn_prep_kv8 kernel_pf_flash_attn_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_pair
    kernel_pf_attn_gate_kv8 kernel_pf_flash_attn_kv8_split kernel_pf_flash_attn_kv8_raw_split
    kernel_pf_attn_prep_kv8_I8S kernel_pf_flash_attn_kv8_raw_pair_I8S)   # (the int8 pass's scores)
  if(B70_MTP)
    list(APPEND B70_KV8_KERNELS kernel_attn_prep_M1_S1_KV8 kernel_attn_prep_M2_S1_KV8
      kernel_attn_prep_M3_S1_KV8 kernel_attn_prep_M4_S1_KV8)
  endif()

  # The kernels against tests/kernels/kv8_ref.h, no checkpoint: the writers BITWISE (decode
  # M = 1..4, the MTP head's S1, prefill), decode v2 over int8 against the fp64 attention
  # (cosine >= 0.99999 per head) with verify rows bitwise the M = 1 steps, the flash + gate
  # (pf_o >= 0.99999; gated >= 0.9999, PROVISIONAL).
  add_executable(kv8_kernels_test kernels/kv8_kernels_test.cc)
  target_include_directories(kv8_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(kv8_kernels_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_kernels_test)
  add_dependencies(kv8_kernels_test ${B70_KV8_KERNELS})
  if(B70_VERIFY_M8)
    target_compile_definitions(kv8_kernels_test PRIVATE B70_TEST_VERIFY_M8=1)
    foreach(MM 5 6 7 8)
      add_dependencies(kv8_kernels_test kernel_attn_prep_M${MM}_KV8 kernel_attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8)
    endforeach()
  endif()
  add_test(NAME kv8_kernels_test COMMAND kv8_kernels_test)
  set_tests_properties(kv8_kernels_test PROPERTIES LABELS kv8 TIMEOUT 1800)

  add_ocloc_kernel(kv8_flash_control SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_flash_control.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_executable(kv8_flash_bitwise_test kernels/kv8_flash_bitwise_test.cc)
  target_include_directories(kv8_flash_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_flash_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_flash_bitwise_test)
  add_dependencies(kv8_flash_bitwise_test kernel_kv8_flash_control
    kernel_pf_flash_attn_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_pair kernel_pf_attn_gate_kv8)
  # The split-K short-chunk attention (both KV forms) against today's kernels and fp64.
  add_executable(flash_split_test prefill/flash_split_test.cc)
  target_include_directories(flash_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/prefill)
  target_link_libraries(flash_split_test PRIVATE b70_l0)
  b70_target_kernel_dir(flash_split_test)
  add_dependencies(flash_split_test kernel_pf_flash_attn kernel_pf_flash_attn_split kernel_pf_flash_merge
    kernel_pf_flash_attn_kv8_raw kernel_pf_flash_attn_kv8_raw_split kernel_pf_flash_attn_kv8_split)
  add_test(NAME flash_split_test COMMAND flash_split_test)
  set_tests_properties(flash_split_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # The span-fold builds: a row's pf_o words bitwise the same in a 2048-row chunk's walk and in a short chunk's split
  # (bf16 and int8 cache, bf16 and int8 scores, one card's and a tp card's heads, contiguous and paged).
  set(_fold pf_flash_attn_pair pf_flash_attn_split pf_flash_merge pf_flash_attn_kv8_raw_pair pf_flash_attn_kv8_split
      pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
      pf_flash_attn_kv8_raw_split_I8S)
  set(_fold_today pf_flash_attn_pair pf_flash_attn_kv8_raw_pair pf_flash_attn_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(n pf_flash_attn pf_flash_attn_split pf_flash_attn_kv8_raw pf_flash_attn_kv8_split
            pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
            pf_flash_attn_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_PG${KV_PAGE})
    endforeach()
    list(APPEND _fold_today pf_flash_attn_PG${KV_PAGE} pf_flash_attn_kv8_raw_PG${KV_PAGE}
         pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    foreach(n pf_flash_attn pf_flash_attn_split pf_flash_merge pf_flash_attn_kv8_raw pf_flash_attn_kv8_split
            pf_flash_attn_kv8_raw_split pf_flash_attn_kv8_raw_pair_I8S pf_flash_attn_kv8_split_I8S
            pf_flash_attn_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_Q12KV2)
      if(B70_MTP AND B70_VERIFY_M8 AND NOT n STREQUAL "pf_flash_merge")
        list(APPEND _fold ${n}_Q12KV2_PG${KV_PAGE})
      endif()
    endforeach()
    list(APPEND _fold_today pf_flash_attn_Q12KV2 pf_flash_attn_kv8_raw_Q12KV2 pf_flash_attn_kv8_raw_pair_I8S_Q12KV2)
    if(B70_MTP AND B70_VERIFY_M8)
      list(APPEND _fold_today pf_flash_attn_Q12KV2_PG${KV_PAGE} pf_flash_attn_kv8_raw_Q12KV2_PG${KV_PAGE}
           pf_flash_attn_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE})
    endif()
  endif()
  foreach(n ${_fold})
    add_dependencies(flash_split_test kernel_${n}_FOLD)
  endforeach()
  foreach(n ${_fold_today})
    add_dependencies(flash_split_test kernel_${n})
  endforeach()
  add_test(NAME flash_fold_test COMMAND flash_split_test --fold)
  set_tests_properties(flash_fold_test PROPERTIES LABELS kv8 SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME kv8_flash_bitwise_test COMMAND kv8_flash_bitwise_test)
  set_tests_properties(kv8_flash_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  add_test(NAME kv8_flash_raw_bitwise_test COMMAND kv8_flash_bitwise_test
    ${B70_KERNEL_DIR}/pf_flash_attn_kv8_raw.bin --raw)
  set_tests_properties(kv8_flash_raw_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  add_test(NAME kv8_flash_raw_pair_bitwise_test COMMAND kv8_flash_bitwise_test
    ${B70_KERNEL_DIR}/pf_flash_attn_kv8_raw_pair.bin --raw --pair)
  set_tests_properties(kv8_flash_raw_pair_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # the int8 prompt pass: the int8-score writer and pair (kv8.cl KV8_I8S) - the writer bitwise its host twin, the pair
  # bitwise the bf16 pair on power-of-two q scales (and paged bitwise contiguous), real scales against the CPU twin.
  add_executable(kv8_i8s_test kernels/kv8_i8s_test.cc)
  target_include_directories(kv8_i8s_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(kv8_i8s_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_i8s_test)
  add_dependencies(kv8_i8s_test kernel_pf_attn_prep_kv8_I8S kernel_pf_flash_attn_kv8_raw_pair
    kernel_pf_flash_attn_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    add_dependencies(kv8_i8s_test kernel_pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    add_dependencies(kv8_i8s_test kernel_pf_flash_attn_kv8_raw_Q12KV2 kernel_pf_flash_attn_kv8_raw_pair_I8S_Q12KV2)
  endif()
  add_test(NAME kv8_i8s_test COMMAND kv8_i8s_test)
  set_tests_properties(kv8_i8s_test PROPERTIES LABELS kv8 SKIP_RETURN_CODE 77 TIMEOUT 1800)

  add_ocloc_kernel(kv8_scale_test SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_scale_test.cl
    DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
    DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl OPTIONS -cl-intel-256-GRF-per-thread)
  add_executable(kv8_scale_test kernels/kv8_scale_test.cc)
  target_include_directories(kv8_scale_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_scale_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_scale_test)
  add_dependencies(kv8_scale_test kernel_kv8_scale_test)
  add_test(NAME kv8_scale_test COMMAND kv8_scale_test)
  set_tests_properties(kv8_scale_test PROPERTIES LABELS kv8 TIMEOUT 60)

  # Production and probe loads versus the frozen reader.
  foreach(_m 1 2 3 4 8)
    set(_rows "")
    if(_m EQUAL 8)
      set(_rows BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4)
    endif()
    foreach(_kind 0 1 2)
      set(_name kv8_decode_probe${_kind}_M${_m})
      add_ocloc_kernel(${_name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${_m} TGT=32 KV8_PROBE_KIND=${_kind} ${_rows}
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/probe/kv8_decode_loads.cl)
      list(APPEND KV8_DECODE_PROBE_KERNELS kernel_${_name})
    endforeach()
  endforeach()
  add_ocloc_kernel(kv8_decode_scale_prod SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_scale_prod.cl
    DEFINES CTRL_POS=0 CTRL_NACT=1 KV8_DEC=1 M=1 TGT=32 DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl)
  add_executable(kv8_decode_bitwise_test kernels/kv8_decode_bitwise_test.cc)
  target_include_directories(kv8_decode_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_decode_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_decode_bitwise_test)
  add_dependencies(kv8_decode_bitwise_test ${KV8_DECODE_PROBE_KERNELS} kernel_kv8_decode_scale_prod
    kernel_attn_v2_M1_T32_KV8 kernel_attn_v2_M2_T32_KV8 kernel_attn_v2_M3_T32_KV8
    kernel_attn_v2_M4_T32_KV8)
  if(TARGET kernel_attn_v2_M8_T32_KV8_ROWS)
    target_compile_definitions(kv8_decode_bitwise_test PRIVATE B70_KV8_TEST_ROWS=1)
    add_dependencies(kv8_decode_bitwise_test kernel_attn_v2_M8_T32_KV8_ROWS)
    # The production row reader at M = 2..7 too, each against the frozen reader's BATCH_ROWS build.
    foreach(_m 2 3 4 5 6 7)
      add_ocloc_kernel(kv8_decode_probe0_M${_m}_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${_m} TGT=32 KV8_PROBE_KIND=0
                BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/probe/kv8_decode_loads.cl)
      add_dependencies(kv8_decode_bitwise_test kernel_kv8_decode_probe0_M${_m}_ROWS kernel_attn_v2_M${_m}_T32_KV8_ROWS)
    endforeach()
  endif()
  add_test(NAME kv8_decode_bitwise_test COMMAND kv8_decode_bitwise_test)
  set_tests_properties(kv8_decode_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 600)

  # The gates over the int8 cache: the SAME binaries and command lines as the
  # bf16 registrations they twin, with B70_KV_CACHE=int8 (runtime::default_kv_cache - the
  # Engine's, the planner's and b70-decode's default). Bars unchanged unless named:
  #   Q2   golden_gate_kv8 / _i8head_kv8 (decode), prefill_gate_{int8,l0}_kv8 - the tie
  #        rule's allowance unchanged; kv8_vs_oracle_test - mean logit cos vs the oracle
  #        within 1e-4 of bf16 KV's (tools/probe/kv8_vs_oracle.sh; the Qwen3.8 repeat of the KV int8 probe).
  #   Q3   flash_long_kv8_test - 1 - cos(int8 KV, bf16 KV) <= 2e-3 at each of 4k..32k and
  #        <= 5e-4 averaged over them (the Qwen3.8 repeat of the KV int8 probe);
  #        passkey 3/3 at 120k (and at 250k, which only int8 fits) is run by hand:
  #        B70_KV_CACHE=int8 tools/probe/passkey.sh l0-int8.
  #   Q4   A4 by hand: B70_KV_CACHE=int8 tools/toolcall/engine_generate.sh into its own dir.
  #   Q5   replay / prefill determinism and replay bitwise; snapshot_kv8 (int8 rows +
  #        scales); mtp_verify_kv8 (verify rows bitwise the plain steps) and
  #        mtp_gpu_kv8 (greedy MTP identical to plain); prefix_gpu_*_kv8; the planner against
  #        the allocations (memory_plan_box_kv8).
  set(_kv8_env "B70_KV_CACHE=int8")
  macro(b70_kv8_twin name)
    if(TEST ${name}_kv8_test)
      set_tests_properties(${name}_kv8_test PROPERTIES ENVIRONMENT "${_kv8_env}")
      get_test_property(${name}_test LABELS _kv8_labels)
      if(NOT _kv8_labels)
        set(_kv8_labels "")
      endif()
      list(APPEND _kv8_labels kv8)
      set_tests_properties(${name}_kv8_test PROPERTIES LABELS "${_kv8_labels}")
      get_test_property(${name}_test TIMEOUT _kv8_timeout)
      if(_kv8_timeout)
        set_tests_properties(${name}_kv8_test PROPERTIES TIMEOUT ${_kv8_timeout})
      endif()
      get_test_property(${name}_test SKIP_RETURN_CODE _kv8_skip)
      if(_kv8_skip)
        set_tests_properties(${name}_kv8_test PROPERTIES SKIP_RETURN_CODE ${_kv8_skip})
      endif()
      get_test_property(${name}_test WORKING_DIRECTORY _kv8_wd)
      if(_kv8_wd)
        set_tests_properties(${name}_kv8_test PROPERTIES WORKING_DIRECTORY ${_kv8_wd})
      endif()
    endif()
  endmacro()

  foreach(exe replay_determinism_test engine_smoke_test golden_gate_test prefill_gate_test prefill_lazy_setup_test
              prefill_determinism_test prefill_consistency_test snapshot_test
              flash_long_test memory_plan_box_test mtp_verify_test mtp_gpu_test prefix_gpu_test)
    if(TARGET ${exe})
      add_dependencies(${exe} ${B70_KV8_KERNELS})
    endif()
  endforeach()

  add_test(NAME replay_determinism_kv8_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(replay_determinism)
  add_test(NAME engine_smoke_kv8_test COMMAND engine_smoke_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(engine_smoke)
  add_test(NAME golden_gate_kv8_test COMMAND golden_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(golden_gate)
  add_test(NAME golden_gate_i8head_kv8_test COMMAND golden_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} int8)
  b70_kv8_twin(golden_gate_i8head)
  add_test(NAME prefill_gate_int8_kv8_test COMMAND prefill_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
    prose,code,cjk 0 l0-int8 1)
  b70_kv8_twin(prefill_gate_int8)
  add_test(NAME prefill_gate_l0_kv8_test COMMAND prefill_gate_test
    ${B70_TEST_ORACLE_DIR} ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT}
    prose,code,cjk 0 l0)
  b70_kv8_twin(prefill_gate_l0)
  add_test(NAME kv8_vs_oracle_test COMMAND ${CMAKE_SOURCE_DIR}/tools/probe/kv8_vs_oracle.sh
    ${B70_TEST_ORACLE_DIR} ${B70_TEST_SNAPSHOT})
  set_tests_properties(kv8_vs_oracle_test PROPERTIES LABELS "checkpoint;golden;prefill;kv8"
    SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  add_test(NAME flash_long_kv8_test COMMAND flash_long_test ${B70_TEST_SNAPSHOT} --kv8
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/long32k.ids)
  set_tests_properties(flash_long_kv8_test PROPERTIES LABELS "checkpoint;prefill;kv8"
    SKIP_RETURN_CODE 77 TIMEOUT 5400)
  add_test(NAME prefill_determinism_l0_kv8_test COMMAND prefill_determinism_test
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
  b70_kv8_twin(prefill_determinism_l0)
  add_test(NAME prefill_consistency_l0_kv8_test COMMAND prefill_consistency_test
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts ${B70_TEST_SNAPSHOT} l0)
  b70_kv8_twin(prefill_consistency_l0)
  add_test(NAME snapshot_kv8_test COMMAND snapshot_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(snapshot)
  add_test(NAME memory_plan_box_kv8_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(memory_plan_box)
  if(TEST mtp_verify_test)
    add_test(NAME mtp_verify_kv8_test COMMAND mtp_verify_test ${B70_TEST_SNAPSHOT})
    b70_kv8_twin(mtp_verify)
    set_property(TEST mtp_verify_kv8_test APPEND PROPERTY ENVIRONMENT
      "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE}")
    add_test(NAME memory_plan_box_mtp_kv8_test COMMAND memory_plan_box_test ${B70_TEST_SNAPSHOT} mtp)
    b70_kv8_twin(memory_plan_box_mtp)
  endif()
  if(TEST mtp_gpu_test)
    add_test(NAME mtp_gpu_kv8_test COMMAND mtp_gpu_test ${B70_TEST_SNAPSHOT} l0-int8)
    b70_kv8_twin(mtp_gpu)
    set_property(TEST mtp_gpu_kv8_test APPEND PROPERTY ENVIRONMENT
      "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_PFI8ALL_KV8}" "B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
  endif()
  if(TEST prefix_gpu_int8_test)
    add_test(NAME prefix_gpu_int8_kv8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8)
    b70_kv8_twin(prefix_gpu_int8)
  endif()
  if(TEST prefix_gpu_mtp_test)
    add_test(NAME prefix_gpu_mtp_kv8_test COMMAND prefix_gpu_test ${B70_TEST_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts l0-int8 1 0 3)
    b70_kv8_twin(prefix_gpu_mtp)
  endif()
endif()

# The MoE prompt pass's host reference (tests/kernels/pf_moe_ref.h): the sort's invariants and tile bound, row
# independence, the combine == decode's, the whole chunk against decode's chain. Host only.
add_executable(pf_moe_ref_test kernels/pf_moe_ref_test.cc)
target_include_directories(pf_moe_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME pf_moe_ref_test COMMAND pf_moe_ref_test)

# pf_gdn_front (the GDN front's conv1d + SiLU and l2norm in one launch) against the two launches it replaces.
add_executable(gdn_front_test prefill/gdn_front_test.cc)
target_include_directories(gdn_front_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_front_test PRIVATE b70_l0)
b70_target_kernel_dir(gdn_front_test)
add_dependencies(gdn_front_test kernel_pf_gdn_conv kernel_pf_gdn_front_PL)
add_test(NAME gdn_front_test COMMAND gdn_front_test)
set_tests_properties(gdn_front_test PROPERTIES LABELS "prefill")
# the q4m heads' (16 / 2) prompt-pass attention prep with the MTP head's KV out.
if(B70_MTP AND TARGET pf_attn_prep_kvo_test AND B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  add_dependencies(pf_attn_prep_kvo_test kernel_pf_attn_prep_q16_Q16KV2 kernel_pf_attn_prep_q16_Q16KV2_KVO)
  add_test(NAME pf_attn_prep_kvo_q16kv2_test COMMAND pf_attn_prep_kvo_test 16 2)
  set_tests_properties(pf_attn_prep_kvo_q16kv2_test PROPERTIES LABELS "prefill;mtp")
endif()

# The renderer extensions - third_party/minja's b70 patches (third_party/VERSIONS) - each
# against Jinja2's own render (tools/tokenizer/dump_minja_ext.py).
add_executable(minja_ext_test tokenizer/minja_ext_test.cc)
target_include_directories(minja_ext_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(minja_ext_test PRIVATE b70_third_party_minja)
add_test(NAME minja_ext_test COMMAND minja_ext_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
# b70-serve's refusals before the device (b70-decode's b70_cli_reject, for b70-serve).
if(TARGET b70-serve)
  function(b70_serve_reject name)
    cmake_parse_arguments(R "" "EXPECT" "" ${ARGN})
    add_test(NAME ${name} COMMAND sh -c [==[
expect=$1
shift
out=$("$@" 2>&1)
rc=$?
printf '%s\n' "$out" >&2
if [ "$rc" -ne 1 ]
then
  echo "b70_serve_reject: expected exit 1, got $rc" >&2
  exit 1
fi
if printf '%s\n' "$out" | grep -qF 'this machine requires a GPU lock before a device opens'
then
  echo "b70_serve_reject: the rejection reached device enumeration" >&2
  exit 1
fi
if ! printf '%s\n' "$out" | grep -qF -- "$expect"
then
  echo "b70_serve_reject: exit 1, but the message does not contain '$expect'" >&2
  exit 1
fi
]==] b70_serve_reject "${R_EXPECT}" $<TARGET_FILE:b70-serve> ${R_UNPARSED_ARGUMENTS})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60
      ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
  endfunction()
  # The flag parser's own refusals, and every flag accepted (pinned before the flags became one struct, src/cli/flags.h).
  b70_serve_reject(cli_reject_serve_flag_needs_value ${B70_NO_MODEL} --port EXPECT "--port needs a value")
  b70_serve_reject(cli_reject_serve_flag_u32 ${B70_NO_MODEL} --port x EXPECT "--port expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_port ${B70_NO_MODEL} --port 65536 EXPECT "--port is out of range")
  b70_serve_reject(cli_reject_serve_otlp_without_metrics ${B70_NO_MODEL} --otlp-traces-endpoint http://127.0.0.1:4318
    EXPECT "--otlp-traces-endpoint exports request traces, which run only with --metrics")
  b70_serve_reject(cli_reject_serve_otlp_d1 ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_lfm3 --metrics
    --otlp-traces-endpoint http://127.0.0.1:4318 EXPECT "--otlp-traces-endpoint: d1-Omni-2B and d1-2B serve their own routes")
  b70_serve_reject(cli_reject_serve_flag_seqs_zero ${B70_NO_MODEL} --max-num-seqs 0
    EXPECT "--max-num-seqs 0 would serve no request")
  b70_serve_reject(cli_reject_serve_flag_layers_zero ${B70_NO_MODEL} --layers 0 EXPECT "--layers 0 would load no layer")
  b70_serve_reject(cli_reject_serve_flag_cache_gb ${B70_NO_MODEL} --prefix-cache-gb x
    EXPECT "--prefix-cache-gb expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_disk_missing ${B70_NO_MODEL} --prefix-cache-disk /nonexistent/b70-kv
    EXPECT "--prefix-cache-disk: /nonexistent/b70-kv does not exist")
  b70_serve_reject(cli_reject_serve_flag_disk_without_ram ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-gb 0 EXPECT "--prefix-cache-disk needs the prefix cache in RAM")
  b70_serve_reject(cli_reject_serve_flag_disk_gb ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-disk-gb x EXPECT "--prefix-cache-disk-gb expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_disk_gb_zero ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-disk-gb 0 EXPECT "--prefix-cache-disk-gb 0 would store nothing")
  b70_serve_reject(cli_reject_serve_flag_disk_gb_alone ${B70_NO_MODEL} --prefix-cache-disk-gb x
    EXPECT "--prefix-cache-disk-gb caps the disk tier, which is off without --prefix-cache-disk")
  # the d1 models' one-pass route reads no images (tests/model/d1: its model_type stub)
  b70_serve_reject(cli_reject_serve_d1_vision ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --vision on
    EXPECT "--vision: d1-Omni-2B and d1-2B answer on text ids and read no images")
  b70_serve_reject(cli_reject_serve_d1_request_timeout ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --request-timeout 30
    EXPECT "--request-timeout: d1-Omni-2B and d1-2B answer each request in one pass")
  b70_serve_reject(cli_reject_serve_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
  b70_serve_reject(cli_reject_serve_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
  b70_serve_reject(cli_reject_serve_flag_no_model --port 1 EXPECT "a snapshot directory or HF repo id is required")
  b70_serve_reject(cli_reject_serve_missing_snapshot ${B70_NO_MODEL} --port 0
    EXPECT "not a directory and not an <org>/<name> repo id")
  b70_serve_reject(cli_accept_serve_flags ${B70_NO_MODEL} --host 127.0.0.1 --port 8001 --max-len 8192 --max-num-seqs 1
    --log-requests /nonexistent/log --prefix-cache-gb 0 --prefix-split-last --spec mtp --spec-max 2 --prefill-backend l0
    --kv-cache bf16 --parallel 1 EXPECT "cannot create directories: Permission denied [/nonexistent/log]")
  b70_serve_reject(cli_accept_serve_flags_draft ${B70_NO_MODEL} --spec dflash --draft-model /nonexistent/drafter
    --prefix-cache-gb auto --parallel auto --max-len auto
    EXPECT "not a directory and not an <org>/<name> repo id: /nonexistent/drafter")
  add_test(NAME cli_serve_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_serve_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_serve_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_serve_help $<TARGET_FILE:b70-serve> --spec --spec-max --draft-model --max-num-seqs --max-len --parallel
    --host --port --log-requests --metrics --otlp-traces-endpoint --prefix-cache-gb --prefix-cache-disk --prefix-cache-disk-gb --prefix-split-last
    --layers --kv-cache
    --prefill-backend --vision --vision-max-pixels --vision-min-pixels --limit-mm-per-prompt)
  # The flag tables (README.md: b70-serve, docs/18-development.md: b70-decode) against both binaries' generated --help:
  # the same flags, the same defaults.
  add_test(NAME cli_readme_flags COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cli/readme_flags_test.py
    ${CMAKE_SOURCE_DIR}/docs/17-running-models.md ${CMAKE_SOURCE_DIR}/docs/18-development.md $<TARGET_FILE:b70-serve> $<TARGET_FILE:b70-decode>)
endif()


# ==== the --parallel flag and the two-card hardware checks ================================
# Host, no device: b70-decode's and b70-serve's --parallel parsing (cli/pipeline_args.h), the pair check, the link.
find_package(Threads REQUIRED)
# the TP all-reduce's crossing protocol (tools/probe/tp_protocol.h, the host mirror of
# probe_tp.cl's tp_send / tp_wait and probe_tp's CPU-sum thread) on host threads - every route, stamps, the two-slot
# landing, the fixed-order sum bitwise on both "cards", a skipped data write caught, a dropped write timed out.
add_executable(tp_crossing_protocol_test runtime/tp_crossing_protocol_test.cc)
target_include_directories(tp_crossing_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tools/probe)
target_link_libraries(tp_crossing_protocol_test PRIVATE Threads::Threads)
add_test(NAME tp_crossing_protocol_test COMMAND tp_crossing_protocol_test)
add_executable(pipeline_args_test cli/pipeline_args_test.cc)
target_include_directories(pipeline_args_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pipeline_args_test PRIVATE b70_plan)
add_test(NAME pipeline_args_test COMMAND pipeline_args_test)

add_executable(hardware_pair_test cli/hardware_pair_test.cc)
target_include_directories(hardware_pair_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hardware_pair_test PRIVATE b70_l0)
add_test(NAME hardware_pair_test COMMAND hardware_pair_test)
add_executable(pcie_link_test cli/pcie_link_test.cc)
target_include_directories(pcie_link_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME pcie_link_test COMMAND pcie_link_test)

# b70-decode's --parallel refusals, before any device (cli/pipeline_args.h); the model path does not exist.
b70_cli_reject(cli_reject_pipeline_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel 3
  EXPECT "--parallel expects auto, 1, tp, replica or replica-tp")
# two requests at once is b70-serve's.
b70_cli_reject(cli_reject_pipeline_replica_decode ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel replica
  EXPECT "--parallel replica is b70-serve's")
# ==== the --parallel flag and the two-card hardware checks ==== (end) ====

# ==== tensor parallel decode across two B70s (`--parallel tp`) ================================
# Host, no device: the per-card descriptor, plan and kernel names
# (tp_desc_test); the per-card slicing rules, card tiles = one-card tiles, the one-card gather of state and KV
# (tp_slice_test); the crossing's protocol on two host threads, both forms, a stale and a dropped send
# (tp_protocol_test); the bf16 wire's packing and fixed sum order as a host twin on random data (tp_wire_bf16_test).
# The --parallel tp pool planner across --prefill-backend x --kv-cache x the proposer x N 1..8 x --max-len (host).
add_executable(tp_plan_test runtime/tp_plan_test.cc)
target_include_directories(tp_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_plan_test PRIVATE b70_plan b70_dflash_plan b70_dflash_loader b70_model)
set_target_properties(tp_plan_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the drafter configs: ccache 4.12 does not hash an #embed file
add_test(NAME tp_plan_test COMMAND tp_plan_test)

add_executable(tp_desc_test model/tp_desc_test.cc)
target_include_directories(tp_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_desc_test PRIVATE b70_plan b70_model)
b70_target_kernel_dir(tp_desc_test)
add_test(NAME tp_desc_test COMMAND tp_desc_test)
add_executable(tp_slice_test loader/tp_slice_test.cc)
target_include_directories(tp_slice_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_slice_test PRIVATE b70_loader b70_plan b70_model)
add_test(NAME tp_slice_test COMMAND tp_slice_test)
add_executable(tp_protocol_test runtime/tp_protocol_test.cc)
target_include_directories(tp_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_protocol_test PRIVATE b70_model Threads::Threads)
add_test(NAME tp_protocol_test COMMAND tp_protocol_test)
set_tests_properties(tp_protocol_test PROPERTIES TIMEOUT 300)
add_executable(tp_wire_bf16_test runtime/tp_wire_bf16_test.cc)
target_include_directories(tp_wire_bf16_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_wire_bf16_test PRIVATE b70_model Threads::Threads)
add_test(NAME tp_wire_bf16_test COMMAND tp_wire_bf16_test)
set_tests_properties(tp_wire_bf16_test PROPERTIES TIMEOUT 300)

# Every binary Qwen3.8's tp lists bind (runtime::tp_decode_names, tp_prefill_names) is compiled, and every tp build is
# bound or a named exception. Host only (names, no device).
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8 AND B70_VERIFY_DPAS)
  add_executable(qwen38_tp_names_test kernels/qwen38_tp_names_test.cc)
  target_include_directories(qwen38_tp_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen38_tp_names_test PRIVATE b70_runtime)
  b70_target_kernel_dir(qwen38_tp_names_test)
  add_test(NAME qwen38_tp_names_test COMMAND qwen38_tp_names_test)
  set_tests_properties(qwen38_tp_names_test PROPERTIES LABELS tp)
endif()

# Both cards; SKIP (77) with fewer than two GPUs or without peer access both ways.
# tp_kernels_test (no checkpoint): the crossing against prep_res_fold, bitwise (slices) / the host's sum (folded),
# 300 replays. tp_decode_test (T1 / T2): the prose prompt + 64 greedy ids against one card on card 0 - both crossings
# judged by the golden tie rule (slices since in-work-group K split of a card's qkv||z), both T1 bitwise
# between the cards and replayed after reset bitwise; its `bench` mode times one crossing (row 79's speed stage). tp_fail_test (T4): a card's list
# dropped, the step throws within its bounds, reset() recovers.
list(TRANSFORM B70_TP_KERNELS PREPEND kernel_ OUTPUT_VARIABLE TP_TARGETS)   # the tp kernel table's builds
add_dependencies(gdn_chunk_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})   # --slices: one card's and a tp card's walk
add_executable(tp_kernels_test kernels/tp_kernels_test.cc)
target_include_directories(tp_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_kernels_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(tp_kernels_test)
add_dependencies(tp_kernels_test ${TP_TARGETS} kernel_prep_res_fold_M1_K5120_SP4_G20)
# its draft case and bench-draft: the drafter's crossing at 16 and 32 rows (a flag a chunk, tp.cl TP_CHUNK_FLAG)
# against its twin with a flag a row (_RF, test-only: the same sums, the send's grid (FOLD_G, M))
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(MM 16 32)
    foreach(R 0 1)
      add_ocloc_kernel(tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/tp.cl
                       DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4 TP_MROWS=32)
      add_dependencies(tp_kernels_test kernel_tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF
                       kernel_tp_cross_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32)
    endforeach()
  endforeach()
endif()
add_test(NAME tp_kernels_test COMMAND tp_kernels_test)
# the folded crossing's tp_send as the linear's tail against the plain linear + tp_send, both sides on ONE card
# (no checkpoint; ctest -R tp_fold_send_test): bitwise at M 1 and the verify rows built (gemm_sm, the capture's rows).
add_executable(tp_fold_send_test kernels/tp_fold_send_test.cc)
target_include_directories(tp_fold_send_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_fold_send_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(tp_fold_send_test)
add_dependencies(tp_fold_send_test ${TP_TARGETS})
set(_tfs_m 1)
if(B70_MTP)
  set(_tfs_m 1 2 3 4)
  if(B70_VERIFY_M8)
    set(_tfs_m 1 2 3 4 5 6 7 8)
  endif()
  foreach(MM ${_tfs_m})
    if(NOT MM EQUAL 1)
      add_dependencies(tp_fold_send_test kernel_tp_cross_M${MM}_K5120_G20_S4_F_R0 kernel_tp_cross_M${MM}_K5120_G20_S4_F_R1)
    endif()
  endforeach()
endif()
foreach(MM ${_tfs_m})
  add_dependencies(tp_fold_send_test kernel_gemm_sm_M${MM}_K3072_N5120_S4_L0_mg_b2d
                   kernel_gemm_sm_M${MM}_K8704_N5120_S4_L0_mg_b2d)
endforeach()
add_test(NAME tp_fold_send_test COMMAND tp_fold_send_test ${_tfs_m})
set_tests_properties(tp_fold_send_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
add_executable(tp_decode_test runtime/tp_decode_test.cc)
target_include_directories(tp_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_decode_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_decode_test ${B70_DECODE_LIST_KERNELS} ${TP_TARGETS})
add_test(NAME tp_decode_test COMMAND tp_decode_test ${B70_TEST_SNAPSHOT} both)
add_executable(tp_fail_test runtime/tp_fail_test.cc)
target_include_directories(tp_fail_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(tp_fail_test PRIVATE b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_fail_test ${TP_TARGETS})
add_test(NAME tp_fail_test COMMAND tp_fail_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_kernels_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
set_tests_properties(tp_decode_test tp_fail_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
if(B70_KV8 AND COMMAND b70_kv8_twin)
  add_test(NAME tp_decode_kv8_test COMMAND tp_decode_test ${B70_TEST_SNAPSHOT} both)
  b70_kv8_twin(tp_decode)
endif()

# Qwen3.8-27B's images in runtime::Engine, one card / tp: M-RoPE positions and injected rows through the prompt pass
# (cut inside, before and after the image) and the decode lists. SKIP 77 without a card (or two for tp).
# Run: ctest -R qwen_media, or the binary with `<checkpoint> one tp [--mtp]`.
add_executable(qwen_media_test runtime/qwen_media_test.cc)
target_include_directories(qwen_media_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(qwen_media_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(qwen_media_test ${B70_DECODE_LIST_KERNELS} ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME qwen_media_test COMMAND qwen_media_test ${B70_TEST_SNAPSHOT})
set_tests_properties(qwen_media_test PROPERTIES LABELS "checkpoint;vision" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME qwen_media_mtp_test COMMAND qwen_media_test ${B70_TEST_SNAPSHOT} one tp --mtp)
set_tests_properties(qwen_media_mtp_test PROPERTIES LABELS "checkpoint;vision;mtp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600)
# tensor-parallel prefill on both cards (both cards visible) - tp_prefill_test against one card's Engine::prefill
# on card 0: T1 (Controls, the following decode steps' residual taps) bitwise between the cards, T2 judged by the
# golden tie rule (ids), chunk invariance (1024 vs 2048) and replay bitwise; bf16 and (the _kv8 twin) int8 KV.
add_executable(tp_prefill_test runtime/tp_prefill_test.cc)
target_include_directories(tp_prefill_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_prefill_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_prefill_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
# A divergence that is not a near-tie goes to the int8 head's f32 judge of its context (forced_judge.h; the judges:
# tools/oracle/qwen_forced.py forced-qwen with QWEN_KEYS_RE='^tp_prefill_'), and awaits it as SKIP (77).
set(_tp_pf_judge "${B70_ORACLE}/qwen38/f32-i8head-forced")
add_test(NAME tp_prefill_test COMMAND tp_prefill_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_prefill_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge}")
add_executable(tp_prefill_int8_test runtime/tp_prefill_int8_test.cc)
target_include_directories(tp_prefill_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(tp_prefill_int8_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_prefill_int8_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME tp_prefill_int8_test COMMAND tp_prefill_int8_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_prefill_int8_test PROPERTIES
  LABELS "checkpoint;tp;prefill" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  SKIP_RETURN_CODE 77 TIMEOUT 3600 ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge}")
if(B70_KV8)
  # the int8 pass on the int8 cache (its served form), a follow-up turn's tail as split chunks; the same
  # contexts and f32 judges as tp_prefill_int8_test.
  add_test(NAME tp_prefill_int8_kv8_test COMMAND tp_prefill_int8_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_prefill_int8_kv8_test PROPERTIES
    LABELS "checkpoint;tp;prefill;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${_tp_pf_judge}")
  add_test(NAME tp_prefill_kv8_test COMMAND tp_prefill_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_prefill_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8}")
endif()

# MTP, the snapshots' restore and the server's calls under tensor parallel (both cards visible) - tp_mtp_test:
# speculative greedy ids at K = 1..3 against plain TP decode (the golden tie rule, then the f32 judge of a non-tie's
# context: tools/oracle/qwen_forced.py forced-qwen with QWEN_KEYS_RE='^tp_mtp_'), T1 of the head between the cards,
# the logits gathers, the block hook and a restore bitwise the cold run, one card's snapshot into TP and back
# (judged), a dropped verify step bounded; bf16 and (the _kv8 twin) int8 KV. `cost <depth>` measures the TP cost table.
add_executable(tp_mtp_test runtime/tp_mtp_test.cc)
target_include_directories(tp_mtp_test PRIVATE ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_mtp_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_mtp_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})
add_test(NAME tp_mtp_test COMMAND tp_mtp_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_mtp_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
if(B70_KV8)
  add_test(NAME tp_mtp_kv8_test COMMAND tp_mtp_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_mtp_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
endif()

# Several requests on --parallel tp (both cards): TpEngine's sequence slots over one KV page pool - a slot alone is the
# one-sequence engine bitwise, both cards' page tables equal the host's, the row lists bitwise each run alone, the
# lists' widths in alternation, the batched drafts, the prompt pass into a slot's pages (tests/runtime/tp_slots_test.cc).
# tp_slots_kv8_test: int8 KV; tp_slots_int8_test: the prompt pass on l0-int8.
add_executable(tp_slots_test runtime/tp_slots_test.cc)
target_include_directories(tp_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
target_link_libraries(tp_slots_test PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
add_dependencies(tp_slots_test ${TP_TARGETS})
add_test(NAME tp_slots_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT})
set_tests_properties(tp_slots_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME tp_slots_far_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} far)
set_tests_properties(tp_slots_far_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 1800)
if(B70_KV8)
  add_test(NAME tp_slots_kv8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_slots_kv8_test PROPERTIES
    LABELS "checkpoint;tp;kv8" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_KV_CACHE=int8")
endif()
# Two tp pairs behind the replica engine and the scheduler, both on cards 0 and 1 (four cards' stand-in): every request's
# ids bitwise one pair's alone, both pairs serving, one request leaving the second idle.
add_executable(same_cards_replica_tp_test server/same_cards_replica_tp_test.cc)
target_include_directories(same_cards_replica_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(same_cards_replica_tp_test PRIVATE b70_server b70_prefill_host b70_runtime b70_loader b70_l0 b70_model b70_dflash_runtime)
b70_target_kernel_dir(same_cards_replica_tp_test)
add_dependencies(same_cards_replica_tp_test ${TP_TARGETS} ${B70_PREFILL_KERNELS})
add_test(NAME same_cards_replica_tp_test COMMAND same_cards_replica_tp_test ${B70_TEST_SNAPSHOT})
set_tests_properties(same_cards_replica_tp_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
# several slots' prompt rows in one call of two passes (TpEngine::prefill_runs): P-R1..P-R3 (the runs mode).
add_test(NAME tp_slots_runs_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs)
add_test(NAME tp_slots_runs_int8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs int8)
set_tests_properties(tp_slots_runs_test tp_slots_runs_int8_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "B70_KV_CACHE=int8;B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}")
add_test(NAME tp_slots_int8_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} int8)
set_tests_properties(tp_slots_int8_test PROPERTIES
  LABELS "checkpoint;tp" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)   # the drafter's tp kernels (tp_dflash_test's)
  target_link_libraries(tp_slots_test PRIVATE b70_dflash_runtime)
  add_test(NAME tp_slots_dflash_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} dflash)
  add_test(NAME tp_slots_runs_dflash_test COMMAND tp_slots_test ${B70_TEST_SNAPSHOT} runs dflash)
  set_tests_properties(tp_slots_runs_dflash_test PROPERTIES LABELS "checkpoint;tp;dflash"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}")
  set_tests_properties(tp_slots_dflash_test PROPERTIES
    LABELS "checkpoint;tp;dflash" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()

# DFlash under tensor parallel (both cards visible) - tp_dflash_test: speculative greedy ids at K = 7, 3, 1
# with the drafter split over both cards against plain TP decode (the golden tie rule, then the f32 judge:
# QWEN_KEYS_RE='^tp_dflash_'), T1 of the drafter halves between the cards, a restore bitwise, a dropped draft list
# bounded. `<ckpt> <drafter> cost <depth>` measures verify table and round. Built where the drafter's TP
# kernels are (B70_TP, B70_DFLASH, B70_VERIFY_M8, B70_MTP).
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(tp_dflash_test runtime/tp_dflash_test.cc)
  target_include_directories(tp_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/golden ${CMAKE_SOURCE_DIR}/tests/server)
  target_link_libraries(tp_dflash_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader b70_l0
    b70_model)
  add_test(NAME tp_dflash_test COMMAND tp_dflash_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(tp_dflash_test PROPERTIES
    LABELS "checkpoint;tp;dflash" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" SKIP_RETURN_CODE 77 TIMEOUT 3600
    ENVIRONMENT "B70_FORCED_JUDGE=${_tp_pf_judge};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}")
endif()

# b70-decode --parallel tp's refusals, before any device (cli/pipeline_args.h check_tp), and the missing card.
b70_cli_reject(cli_reject_tp_spec ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel tp --spec dflash
  --draft-model ${B70_NO_MODEL} EXPECT "b70-decode --parallel tp drafts with the MTP head only")
b70_cli_reject(cli_reject_tp_profile ${B70_NO_MODEL} --profile --parallel tp
  EXPECT "it has no --parallel tp")
# ==== tensor parallel decode across two B70s (`--parallel tp`) ==== (end) ====

# ==== b70-serve's --parallel refusals ====
# Before the device: the model's with tests/model/kolibri1 (config.json only), the rest before the snapshot is
# resolved (the model path does not exist).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_pp_value ${B70_NO_MODEL} --parallel 4096
    EXPECT "--parallel expects auto, 1, tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pp_removed ${B70_NO_MODEL} --parallel replica-pp
    EXPECT "--parallel replica-pp was removed - use tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pipeline_split_removed ${B70_NO_MODEL} --pipeline-split 20
    EXPECT "unknown option '--pipeline-split'")
  # Models the engine no longer runs, by name or config.json; Kolibri-1 (its layers split over two cards only).
  b70_serve_reject(cli_reject_serve_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe
    EXPECT "${B70_DROPPED_REFUSAL}")
  b70_serve_reject(cli_reject_serve_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ
    EXPECT "${B70_DROPPED_REFUSAL}")
  b70_serve_reject(cli_reject_serve_kolibri ${CMAKE_CURRENT_SOURCE_DIR}/model/kolibri1
    EXPECT "Kolibri-1 is not served for now")
  b70_serve_reject(cli_reject_serve_replica_no_model ${B70_NO_MODEL} --parallel replica
    EXPECT "no readable config.json")
  # A config.json that reads but names no architecture is not "no readable config.json".
  b70_serve_reject(cli_reject_serve_replica_no_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_no_architecture
    --parallel replica EXPECT "its config.json names no architecture or model_type")
endif()
b70_cli_reject(cli_reject_decode_kolibri ${CMAKE_CURRENT_SOURCE_DIR}/model/kolibri1 --ids ${B70_OK_IDS} --n 4
  EXPECT "Kolibri-1 is not served for now")
# ==== b70-serve's --parallel refusals ==== (end) ====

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
add_executable(kolibri_ref_test kernels/kolibri_ref_test.cc)
target_include_directories(kolibri_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kolibri_ref_test COMMAND kolibri_ref_test)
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
add_executable(kolibri_plan_test runtime/kolibri_plan_test.cc)
target_include_directories(kolibri_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kolibri_plan_test PRIVATE b70_kolibri_plan)
add_test(NAME kolibri_plan_test COMMAND kolibri_plan_test)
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
add_executable(kolibri_pf_ref_test kernels/kolibri_pf_ref_test.cc)
target_include_directories(kolibri_pf_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kolibri_pf_ref_test COMMAND kolibri_pf_ref_test)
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

# ==== Qwen3.8-Flash-Next descriptor and loader (label qwen4exp) ==== (begin) ====
# One delimited block for every descriptor and loader registration. Host tests first (they run on the Mac:
# the host checks), then the card's (GPU only): the loads SKIP (77)
# until the synthetic checkpoints (tools/quantize/qwen4exp/make_synth.py + ple_int8.py, r31.synth) or
# our export and its PLE file are on the GPU machine.
# the model table (the configs are built in code: the original's config.json is not vendored).
add_executable(qwen4exp_test model/qwen4exp_test.cc)
target_include_directories(qwen4exp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_test PRIVATE b70_qwen4exp_model)
set_target_properties(qwen4exp_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the Qwen4 shape configs: ccache 4.12 does not hash an #embed file
add_test(NAME qwen4exp_test COMMAND qwen4exp_test)
set_tests_properties(qwen4exp_test PROPERTIES LABELS qwen4exp)
# the loader's host half on synthetic real-width checkpoints (written by the test).
add_executable(qwen4exp_repack_test loader/qwen4exp_repack_test.cc)
target_include_directories(qwen4exp_repack_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_repack_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_repack_test COMMAND qwen4exp_repack_test)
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
set_tests_properties(qwen4exp_plan_test PROPERTIES LABELS qwen4exp)
# the loader on the card - the synthetic checkpoint (with the MTP head) and our export at 18 layers
# (development mode); each with its PLE int8 file beside it (<snapshot>-ple-int8/). SKIP 77 without the data.
set(B70_Q4EXP_SYNTH_DIR "${B70_ORACLE}/flash-next/synth" CACHE PATH
  "The synthetic checkpoint: <dir>/ours/ckpt and ckpt-ple-int8 (validation: r31.synth)")
set(B70_Q4EXP_SNAPSHOT "urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ" CACHE STRING
  "Our Qwen3.8-Flash-Next W4A16 g64 AutoRound export (its PLE file beside it: <snapshot>-ple-int8/)")
# the PLE table read from the drive on demand (--n-gram-location ssd): rows byte-equal to the file, synthetic and real.
add_executable(qwen4exp_ple_reader_test loader/qwen4exp_ple_reader_test.cc)
target_include_directories(qwen4exp_ple_reader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/loader)
target_link_libraries(qwen4exp_ple_reader_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_ple_reader_test COMMAND qwen4exp_ple_reader_test ${B70_Q4EXP_SNAPSHOT})
set_tests_properties(qwen4exp_ple_reader_test PROPERTIES LABELS qwen4exp TIMEOUT 600)
# The host half over the synthetic files themselves (make_synth.py's writer against the C++ reader; no device,
# minutes: the MTP head's RTN dominates) - label checkpoint, so the host checks leave it to the validation stage r31.load.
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
# One delimited block for every decode registration, after the descriptor and loader block's. Written blind on the Mac: host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets (tools/oracle/qwen4exp_ref.py synth) exist.
# the kernels' host twin (tests/kernels/qwen4exp_ref.h) against qwen4exp_ref.py's restated ops and
# transformers' modules (tests/kernels/qwen4exp_fixture.h) and the semantics' properties. Host only; the loader's
# host half for the RoPE table (q4_rope_table) and the PLE hash.
add_executable(qwen4exp_ref_test kernels/qwen4exp_ref_test.cc)
target_include_directories(qwen4exp_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_ref_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_ref_test COMMAND qwen4exp_ref_test)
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
  # the runtime on the card - F4 on decode (plan == allocation, two runs bitwise, the injected capture fed
  # the free run's lists = the free run) on the synthetic checkpoint past the selection's first cut (2200 ids of
  # q4exp_4k); F3 (tokens tie-aware, routing, gate S, PLE ids; free, int8 head, eager, injected) on the synthetic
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
  add_test(NAME qwen4exp_partial_test COMMAND qwen4exp_partial_test ${B70_Q4EXP_SNAPSHOT} ${B70_Q4EXP_ORACLE_DIR}
    ${B70_ORACLE}/flash-next/golden-ours-L18 18 int8)
  set_tests_properties(${_q4tests} qwen4exp_partial_test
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
    foreach(mode one tp)   # one card writes the reference rows tp reads (a fixture: ctest -R qwen4exp_tp_tp runs one first)
      add_test(NAME qwen4exp_tp_${mode}_test COMMAND qwen4exp_tp_test ${B70_Q4EXP_SNAPSHOT}
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_rows.f32)
      set_tests_properties(qwen4exp_tp_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
        TIMEOUT 3600)
    endforeach()
    set_tests_properties(qwen4exp_tp_one_test PROPERTIES FIXTURES_SETUP qwen4exp_tp_rows)
    set_tests_properties(qwen4exp_tp_tp_test PROPERTIES FIXTURES_REQUIRED qwen4exp_tp_rows)
    add_executable(qwen4exp_shared_host_test runtime/qwen4exp_shared_host_test.cc)
    target_include_directories(qwen4exp_shared_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/runtime)
    target_link_libraries(qwen4exp_shared_host_test PRIVATE b70_qwen4exp_prefill b70_l0)
    add_dependencies(qwen4exp_shared_host_test qwen4exp_tp_test)
    add_test(NAME qwen4exp_shared_host_test COMMAND qwen4exp_shared_host_test ${B70_Q4EXP_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
    set_tests_properties(qwen4exp_shared_host_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
      TIMEOUT 3600)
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
  EXPECT "--dump-taps runs on one card - Qwen3.8-Flash-Next runs on two cards")
b70_cli_reject(cli_reject_flash_next_layers_auto ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --layers auto
  EXPECT "--layers auto plans one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp --layers N")
# (cli_reject_qwen4exp_serve was removed: b70-serve serves this family now - its refusals are block's)
# ==== Qwen3.8-Flash-Next decode ==== (end) ====

# ==== Qwen3.8-Flash-Next prefill (labels qwen4exp;prefill) ==== (begin) ====
# One delimited block for every prefill registration, after the decode block's. Written blind on the Mac: host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets (qwen4exp_oracle.sh synth) or our export and its fp32 judges exist.
# the prefill kernels' host twin (tests/kernels/qwen4exp_pf_ref.h) - the 512-expert sort and its adversaries,
# the combine == decode chain, dense / sparse rows, the sparse attention over row lists in fp64 and eager, the
# indexer and PLE over a chunk == decode's M = 1 chains with their rings. Headers only (+ the PLE hash header).
add_executable(qwen4exp_pf_ref_test kernels/qwen4exp_pf_ref_test.cc)
target_include_directories(qwen4exp_pf_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_pf_ref_test PRIVATE b70_qwen4exp_loader)
add_test(NAME qwen4exp_pf_ref_test COMMAND qwen4exp_pf_ref_test)
set_tests_properties(qwen4exp_pf_ref_test PROPERTIES LABELS "qwen4exp;prefill" TIMEOUT 900)
if(B70_Q4EXP)
  # every binary a prefill chunk binds, both attention forms / PLE scale forms
  # (src/kernels/CMakeLists.txt's block; the reused binaries other blocks build - pf_gemm_T0, Qwen3.8's
  # pf_gdn_*, q4_route_M1, Kolibri's 6144 x 2560 int4 slab - are bound by name and listed too).
  set(B70_Q4EXP_PREFILL_KERNELS
    kernel_pf_embed_gather_D2560 kernel_q4_hc_combine_norm_M2048_E kernel_q4_hc_combine_norm_M2048_S1
    kernel_q4_hc_combine_norm_M2048_Y kernel_q4_hc_combine_norm_M2048_Y_MOE kernel_q4_hc_combine_norm_M2048_X kernel_q4_hc_combine_norm_M2048_Y_NN
    kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4 kernel_pf_gemm_small_A4_B2_S4 kernel_pf_ab_proj_D2560 kernel_q4_hc_up_gemm_M2048_D512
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
    # section 4: every M-RoPE KV writer (`_MR`) the build makes at the rows the test runs - decode (M 1..8, 16, 32; bf16,
    # int8, paged) and the prompt pass (bf16, int8, int8 q, own rows, paged) - and its plain twin, named to the test
    # (--mr): one of them not built, or not covered by a run, fails it
    get_property(_kv8_kernel_targets DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    set(_kv8_mr "")
    foreach(_t IN LISTS _kv8_kernel_targets)
      if(_t MATCHES "^kernel_attn_prep_M([1-8]|16|32)(_Q[0-9]+KV[0-9]+)?_MR(_KV8)?(_PG[0-9]+)?$" OR
         _t MATCHES "^kernel_pf_attn_prep_(q16|kv8)(_I8S|_own)?(_Q[0-9]+KV[0-9]+)?_MR(_I8S)?(_PG[0-9]+)?$")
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
  #   qwen4exp_golden_test's `prefill` mode: F3 on prefill (the synthetic; our export's --layers 18).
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
  foreach(n 18)
    set(_q4judge${n} "")
    # Relative counts require both complete routing audits; legacy single-reference dumps lack them.
    set(_q4ref "${B70_ORACLE}/flash-next/f32-aligned-L${n}/q4exp_4k.state.safetensors")
    if(EXISTS "${_q4ref}")
      set(_q4judge${n} "judge:${_q4ref}")
    endif()
  endforeach()
  add_test(NAME qwen4exp_prefill_l18_test COMMAND qwen4exp_prefill_test ${B70_Q4EXP_SNAPSHOT} ${_q4ids} all
    layers:18 int8 ${_q4judge18})
  set_tests_properties(qwen4exp_prefill_l18_test
    PROPERTIES LABELS "checkpoint;qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # F3 on prefill: golden test in its prefill mode (one chunk, chunks of 16, the int8 head, injected, eager) on
  # the synthetic golden set; our export's --layers 18 against its truncated set.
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
  add_test(NAME qwen4exp_golden_prefill_layers_test COMMAND qwen4exp_golden_test ${B70_Q4EXP_SNAPSHOT}
    ${B70_ORACLE}/flash-next/golden-ours-L18 layers:18 int8 prefill)
  list(APPEND _q4g qwen4exp_golden_prefill_layers_test)
  set_tests_properties(${_q4g} PROPERTIES LABELS "checkpoint;golden;qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# b70-decode's Qwen3.8-Flash-Next prefill backends and chunk, before the device (tests/model/qwen4exp: the
# model_type stub). cli_reject_qwen4exp_prefill (the --prefill refusal) is gone: this family prefills now.
set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
# ==== Qwen3.8-Flash-Next prefill ==== (end) ====
# the tensor-parallel prefill against one card at --layers 18 on our export, every expert resident: one card (`one`
# mode) writes its prefill's rows, tp reads them (ctest -R qwen4exp_tp_prefill_, in this order).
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
    add_test(NAME qwen4exp_tp_prefill_${mode}_test COMMAND qwen4exp_tp_prefill_test ${B70_Q4EXP_SNAPSHOT}
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} ${CMAKE_BINARY_DIR}/qwen4exp_tp_pf_rows.f32)
    set_tests_properties(qwen4exp_tp_prefill_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;tp" SKIP_RETURN_CODE 77
      TIMEOUT 3600)
  endforeach()
  set_tests_properties(qwen4exp_tp_prefill_one_test PROPERTIES FIXTURES_SETUP qwen4exp_tp_pf_rows)
  set_tests_properties(qwen4exp_tp_prefill_tp_test PROPERTIES FIXTURES_REQUIRED qwen4exp_tp_pf_rows)
  # the prefix cache's walk on tp, 18 layers: restores at the last block end and at the grid point bitwise the hooked
  # prefill, 4,500 and 6,000 ids
  add_test(NAME qwen4exp_tp_prefill_tphook_test COMMAND qwen4exp_tp_prefill_test ${B70_Q4EXP_SNAPSHOT}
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
  # the extra forms of the _X3 experts against the public binaries, bitwise (SKIP where kernels-extra/ has none)
  foreach(_f i8 q4gemm)
    add_test(NAME qwen4exp_pf_glue_x3_${_f}_against_test COMMAND qwen4exp_pf_glue_test --x3-against ${_f})
    set_tests_properties(qwen4exp_pf_glue_x3_${_f}_against_test PROPERTIES LABELS "qwen4exp;prefill"
                         SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endforeach()
  # the GDN walk (gdn_chunk_q4: front _PL, scan _OB, head _SIG_OB) against the plain forms it
  # replaced, no checkpoint - state, ring and y bitwise at one card's 16 / 48 heads and a tp card's 8 / 24, and the
  # walk on bf16 partials (_PB) against the old on fp32; `--time`
  # adds the three kernels' times old against new at C 2048 and the builds' spills.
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
  foreach(_k q4_rot_h_M1_I640 q4_rot_h_M1_I320_TP q4_rot_h_M4_I320_TP q4_rot_h_M16_I320_TP q4_rot_h_I320_TP_P)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME qwen4exp_tp_mail_test COMMAND qwen4exp_tp_mail_test)
  set_tests_properties(qwen4exp_tp_mail_test PROPERTIES LABELS "qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# ==== Qwen3.8-Flash-Next served (label qwen4exp) ==== (begin) ====
# host: the tokens and the template. The original's tokenizer.json is NOT Qwen3.8's (the split regex
# adds \p{M}), so qwen4exp_tokenizer_test holds the engine's tokenizer to
# tools/tokenizer/dump_qwen4exp.py's fixture (tests/tokenizer/qwen4exp_tokenizer.json: 24 texts, the added tokens
# both ways, corpus.txt's digests, three renders' ids) and the template to its hash (c3cf9e34... = Qwen3.8's)
# and the agnes_template_* renders (Qwen3.8's template, named after the dropped model they were first dumped for). Nothing of the release is vendored (its licence text unread): the original's small
# files are the synthetic checkpoint's (make_synth.py copies them; validation: r31.synth), or
# -DB70_Q4EXP_TOKENIZER_JSON / the environment variable of the same name (a directory holding the original's
# tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json). Absent: disabled on the
# Mac (host_only), SKIP (77) elsewhere.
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
# file at its top level), or -DB70_QWEN4_TOKENIZER_JSON. Absent: disabled on the Mac (host_only), SKIP (77) elsewhere.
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
add_executable(qwen4exp_snapshot_test runtime/qwen4exp_snapshot_test.cc)
target_include_directories(qwen4exp_snapshot_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_snapshot_test PRIVATE b70_qwen4exp_plan)
add_test(NAME qwen4exp_snapshot_test COMMAND qwen4exp_snapshot_test)
set_tests_properties(qwen4exp_snapshot_test PROPERTIES LABELS qwen4exp TIMEOUT 300)
# runtime/gpu_state.h - the rules and walks on a fixture, Flash-Next's reflected sums against the
# hand-written ones. Host only. Then the two builds that must fail (excluded from all; each test builds its target and
# passes on the refusal's text): a sizes member without an annotation, a buffer without a sizes member.
add_executable(gpu_state_test runtime/gpu_state_test.cc)
target_include_directories(gpu_state_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(gpu_state_test PRIVATE b70_qwen4exp_plan)
add_test(NAME gpu_state_test COMMAND gpu_state_test)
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
  set_tests_properties(qwen4exp_snapshot_gpu_synth_test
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
  # per-layer expert union; one card; our export's --layers 18 when present.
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
  add_test(NAME qwen4exp_mtp_layers_test COMMAND qwen4exp_mtp_test ${B70_Q4EXP_SNAPSHOT} ${_q4m}/ours-L18 ${_q4m_ids}
    layers:18 int8)
  # two requests' state in one engine, each bitwise itself alone
  add_test(NAME qwen4exp_mtp_seqs_test COMMAND qwen4exp_mtp_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt ${_q4m}/ours
    ${_q4m_ids} seqs)
  set_tests_properties(qwen4exp_mtp_synth_test qwen4exp_mtp_layers_test qwen4exp_mtp_seqs_test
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
      add_test(NAME qwen4exp_tp_mtp_${mode}_test COMMAND qwen4exp_tp_mtp_test ${B70_Q4EXP_SNAPSHOT}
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
# b70-serve serves this family (src/cli/qwen4exp_serve.h; cli_reject_qwen4exp_serve is gone). The
# adapter: cli::pp::PipelineEngineAdapterT instantiated over Qwen4ExpEngine (an object library - the Mac's
# Level Zero syntax check compiles it; b70-serve links the same instantiation). The refusals before the device, each by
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


# ==== the DFlash drafter (label dflash) ==== (begin) ====
# the descriptor (the published config vendored at tests/model/dflash/) and the loader's host half on tiny
# synthetic checkpoints the test writes itself (tests/loader/dflash_fixture.h). Host only.
add_executable(dflash_loader_test loader/dflash_loader_test.cc)
target_include_directories(dflash_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_loader_test PRIVATE b70_dflash_loader)
add_test(NAME dflash_loader_test COMMAND dflash_loader_test
  ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
set_tests_properties(dflash_loader_test PROPERTIES LABELS dflash)
# the drafter's halves for --parallel tp (loader/dflash_tp_split.h) in every device form, and a TP
# card's plan with its half at 262,144 positions. Host only.
add_executable(dflash_tp_split_test loader/dflash_tp_split_test.cc)
target_include_directories(dflash_tp_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_tp_split_test PRIVATE b70_dflash_loader b70_dflash_plan b70_plan b70_model)
add_test(NAME dflash_tp_split_test COMMAND dflash_tp_split_test)
set_tests_properties(dflash_tp_split_test PROPERTIES LABELS "dflash;tp")
add_executable(dflash_head_test loader/dflash_head_test.cc)
target_include_directories(dflash_head_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_head_test PRIVATE b70_dflash_loader)
add_test(NAME dflash_head_test COMMAND dflash_head_test)
set_tests_properties(dflash_head_test PROPERTIES LABELS dflash)
# device half: load_drafter beside the int4 gate checkpoint (int8 head), both formats - the bytes against
# the layout formula, linears / norms / codebook rows / the mask row read back from the card. SKIP 77 without either
# snapshot. B70_DFLASH_SNAPSHOT: a repo id (resolved in the HF cache) or a directory.
set(B70_DFLASH_SNAPSHOT "z-lab/Qwen3.8-27B-DFlash2" CACHE STRING
  "The DFlash drafter the dflash-labelled checkpoint tests load")
add_executable(dflash_load_checkpoint_test loader/dflash_load_checkpoint_test.cc)
target_include_directories(dflash_load_checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_load_checkpoint_test PRIVATE b70_dflash_loader b70_l0)
add_test(NAME dflash_load_checkpoint_test COMMAND dflash_load_checkpoint_test ${B70_TEST_SNAPSHOT}
  ${B70_DFLASH_SNAPSHOT})
set_tests_properties(dflash_load_checkpoint_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
  TIMEOUT 1800)
# The AutoRound int4 drafter (B70_DFLASH_PACKED_SNAPSHOT): its packed linears on the card, every one unpacked bitwise
# the CPU dequant of the shard.
set(B70_DFLASH_PACKED_SNAPSHOT "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound" CACHE STRING
  "The AutoRound int4 DFlash drafter the packed checkpoint tests load")
add_test(NAME dflash_load_packed_test COMMAND dflash_load_checkpoint_test ${B70_TEST_SNAPSHOT}
  ${B70_DFLASH_PACKED_SNAPSHOT})
set_tests_properties(dflash_load_packed_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# The int4 DSpine drafter (an export of tencent/Qwen3.8-27B-DSpine-b16 with its serial tables, B70_DSPINE_PACKED_SNAPSHOT)
set(_dspine_hf "urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound")
set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_hf}" CACHE STRING
  "The AutoRound int4 DSpine drafter the packed checkpoint tests load")
# a cached local path that is gone (an earlier configure stored the local export below, since removed) goes back to the
# HF id, so the tests do not skip on a stale path
if(IS_ABSOLUTE "${B70_DSPINE_PACKED_SNAPSHOT}" AND NOT EXISTS "${B70_DSPINE_PACKED_SNAPSHOT}/config.json")
  set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_hf}" CACHE STRING
    "The AutoRound int4 DSpine drafter the packed checkpoint tests load" FORCE)
endif()
# the local export under B70_DATA stands in while it exists, this configure only (the cache keeps the HF id)
set(_dspine_local "$ENV{B70_DATA}/quant/Qwen3.8-27B-DSpine-b16-W4A16-g64-2026-12-11")
if(B70_DSPINE_PACKED_SNAPSHOT STREQUAL _dspine_hf AND DEFINED ENV{B70_DATA} AND EXISTS "${_dspine_local}/config.json")
  set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_local}")
endif()
# the host twin (tests/kernels/dflash_ref.h) against tools/oracle/dflash_ref.py's own outputs
# (tests/loader/dflash_ref_fixture.safetensors, tools/oracle/dflash_fixture.py). Host only.
add_executable(dflash_ref_test kernels/dflash_ref_test.cc)
target_include_directories(dflash_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_ref_test PRIVATE b70_loader b70_dflash_model)
add_test(NAME dflash_ref_test COMMAND dflash_ref_test ${CMAKE_CURRENT_SOURCE_DIR}/loader/dflash_ref_fixture.safetensors)
set_tests_properties(dflash_ref_test PROPERTIES LABELS dflash)
# every binary the draft / projection lists bind (kernels::dflash::draft_variants) is built - by the DFlash drafter
# block (B70_DFLASH_KERNELS) or reused (B70_VERIFY_M8's drafter GEMVs and int8 heads) - and the block builds nothing
# unbound. Host only (names, no device).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  list(TRANSFORM B70_DFLASH_KERNELS PREPEND kernel_ OUTPUT_VARIABLE DFLASH_TARGETS)
  set(_v19b_reused kernel_gemv_i8w_M7_K5120_N248320)
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048)
    list(APPEND _v19b_reused kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN})
  endforeach()
  foreach(KN K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_gemv_i8w_M8_${KN} kernel_gemv_bf16_M8_${KN}_C16_S16)
  endforeach()
  # the int8 linears and heads on gemm_sm_i8w (block builds them; gemv_i8w above stays bound
  # under the tests' override, CaptureOptions::force_linear).
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048 K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_gemm_sm_i8w_M8_${KN}_wg)
    list(APPEND _v19b_reused kernel_gemm_sm_M8_${KN}_S1_L1_mg kernel_gemv_M8_${KN}_S1_L1)
  endforeach()
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N6144_S4_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K5120_N6144_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K4096_N5120_S4_L1_mg_c2_pf_xa kernel_gemv_M8_K4096_N5120_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N34816_S8_L1_mg_c2_pf_xa kernel_gemv_M8_K5120_N34816_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K17408_N5120_S4_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K17408_N5120_S4_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K25600_N5120_S8_L1_mg_c2_t2_pf_xa kernel_gemv_M8_K25600_N5120_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N2048_S8_L1_mg_xa kernel_gemv_M8_K5120_N2048_S8_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N1280_S16_L1_mg_xa kernel_gemv_M8_K5120_N1280_S16_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_M8_K5120_N256_S16_L1_mg_xa kernel_gemv_M8_K5120_N256_S16_L1)
  list(APPEND _v19b_reused kernel_gemm_sm_i8w_M7_K5120_N248320_wg)
  list(APPEND _v19b_reused kernel_gemm_sm_M7_K5120_N248320_S1_L1_mg kernel_gemv_M7_K5120_N248320_S1_L1
       kernel_gemm_sm_M7_K5120_N248320_S1_L3_mg_xa)   # the 2-bit candidate head
  foreach(t ${DFLASH_TARGETS} ${_v19b_reused})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
  add_executable(dflash_variant_names_test kernels/dflash_variant_names_test.cc)
  target_include_directories(dflash_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_variant_names_test PRIVATE b70_dflash_model)
  b70_target_kernel_dir(dflash_variant_names_test)
  add_test(NAME dflash_variant_names_test COMMAND dflash_variant_names_test
    ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
  set_tests_properties(dflash_variant_names_test PROPERTIES LABELS dflash)
  # on the card: every df_* kernel at the drafter's real shapes against the host twin, random data (no
  # checkpoint): bitwise where no transcendental is involved, within 1 bf16 ulp through exp, the window / wrap / K
  # cases, top-16 with planted ties / NaN / the mask, both head forms of the walk.
  add_executable(dflash_kernels_test kernels/dflash_kernels_test.cc)
  target_include_directories(dflash_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_kernels_test PRIVATE b70_l0)
  b70_target_kernel_dir(dflash_kernels_test)
  add_dependencies(dflash_kernels_test ${DFLASH_TARGETS} kernel_gemv_M8_K5120_N2048_S8_L1)
  add_executable(dflash_head_kernels_test kernels/dflash_head_kernels_test.cc)
  target_include_directories(dflash_head_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_head_kernels_test PRIVATE b70_l0 b70_dflash_plan)
  b70_target_kernel_dir(dflash_head_kernels_test)
  add_dependencies(dflash_head_kernels_test kernel_df_candidate_R7_N248320_U248077_K64
                   kernel_df_candidate_R7_N248320_U248077_K80
                   kernel_df_rerank_R7_K5120_U248077_C64_Q4 kernel_df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H1_B4_C
                   kernel_df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H4_B4_C)
  # its candidate readback check on a tp card's half and on Kolibri-1's head
  foreach(_k df_candidate_R7_N124160_U123917_K64 df_candidate_R7_N128000_U127998_K128)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # the rerank in today's n-major order, test-only twins - its output must be the production build's
  foreach(CC 64 80)
    add_ocloc_kernel(df_rerank_R7_K5120_U248077_C${CC}_Q4_NM SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_rerank.cl
                     DEFINES K=5120 USED=248077 C=${CC} N=248320 GEMV_KMAJOR=0)
    add_dependencies(dflash_head_kernels_test kernel_df_rerank_R7_K5120_U248077_C${CC}_Q4_NM)
  endforeach()
  # its RB2 check and --bench-spine-rb2: DSpine's DPAS part, grid z and RB2, with its reduce - one card and a tp card
  foreach(_k df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk
             df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             df_attn_M16_Q32KV8_D128_R8192_W8192_P128_H1_B4_C
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             df_attn_M16_Q16KV4_D128_R8192_W8192_P128_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # its draft attention check and --bench-draft-attn: the drafters' batched draft attention at every list
  foreach(_k df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  foreach(_m 8 16 32 64)
    foreach(_h Q16KV2 Q32KV8 Q16KV4)
      foreach(_k df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_C_SEQS df_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_SEQS)
        if(TARGET kernel_${_k})
          add_dependencies(dflash_head_kernels_test kernel_${_k})
        endif()
      endforeach()
    endforeach()
  endforeach()
  add_test(NAME dflash_head_kernels_test COMMAND dflash_head_kernels_test)
  set_tests_properties(dflash_head_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
  add_test(NAME dflash_kernels_test COMMAND dflash_kernels_test)
  set_tests_properties(dflash_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
endif()
# the drafter's buffers through the planner (sizes, DrafterPlan, the memory line, max_len auto), the RoPE
# table against the twin, the launch formulas. Host only.
add_executable(dflash_rows_test runtime/dflash_rows_test.cc)
target_include_directories(dflash_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_rows_test PRIVATE b70_dflash_plan)
add_test(NAME dflash_rows_test COMMAND dflash_rows_test)
set_tests_properties(dflash_rows_test PROPERTIES LABELS dflash)
add_executable(dflash_plan_test runtime/dflash_plan_test.cc)
target_include_directories(dflash_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_plan_test PRIVATE b70_dflash_plan b70_dflash_loader)
set_target_properties(dflash_plan_test PROPERTIES CXX_COMPILER_LAUNCHER "")   # #embeds the drafter configs: ccache 4.12 does not hash an #embed file
add_test(NAME dflash_plan_test COMMAND dflash_plan_test)
set_tests_properties(dflash_plan_test PROPERTIES LABELS dflash)
# on the card: the draft and projection lists end to end - the real drafter (B70_DFLASH_SNAPSHOT, both formats)
# beside a synthetic target (random embedding, random int8 / bf16 heads at Qwen3.8's shapes) against the host twin:
# the projection across the ring's wrap, a draft at p 2053, determinism, K by the control block, a sampled walk, a
# SKIP 77 without the drafter.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dflash_buffers_test runtime/dflash_buffers_test.cc)
  target_include_directories(dflash_buffers_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_buffers_test PRIVATE b70_dflash_runtime)
  add_test(NAME dflash_buffers_test COMMAND dflash_buffers_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
  set_tests_properties(dflash_buffers_test PROPERTIES LABELS dflash TIMEOUT 60)
  add_executable(dflash_draft_test runtime/dflash_draft_test.cc)
  b70_target_kernel_dir(dflash_draft_test)
  target_include_directories(dflash_draft_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_draft_test PRIVATE b70_dflash_runtime)
  add_dependencies(dflash_draft_test ${DFLASH_TARGETS} ${_v19b_reused})
  add_test(NAME dflash_draft_test COMMAND dflash_draft_test ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_draft_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME dflash_draft_packed_test COMMAND dflash_draft_test ${B70_DFLASH_PACKED_SNAPSHOT})
  set_tests_properties(dflash_draft_packed_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_test(NAME dspine_draft_test COMMAND dflash_draft_test ${B70_DSPINE_PACKED_SNAPSHOT})
  set_tests_properties(dspine_draft_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  add_executable(dflash_profile_test runtime/dflash_profile_test.cc)
  target_include_directories(dflash_profile_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_profile_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime)
  add_dependencies(dflash_profile_test ${DFLASH_TARGETS} ${_v19b_reused})
  add_test(NAME dflash_profile_test COMMAND dflash_profile_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_profile_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
# ==== the DFlash drafter (label dflash) ==== (end) ====

# ==== DFlash in the decode loop ==== (begin) ====
# The binaries the Engine's tap verify lists add (src/kernels/CMakeLists.txt's block): checked to exist as
# targets, as DFlash's block does.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(B70_DFLASH_VERIFY_KERNELS)
  foreach(MM 1 2 3 4)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_gdn_step_slots_M${MM}_N8)
  endforeach()
  foreach(MM 5 6 8)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_gemv_bf16_M${MM}_K5120_N248320)
  endforeach()
  foreach(t ${B70_DFLASH_VERIFY_KERNELS})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
endif()
# Host: the arithmetic the loop rests on
# (the tap sites, the verify slots, the planner's terms, the cost table, the sparse-q acceptance). On the card: the engine
# with the real drafter beside the gate checkpoint (dflash_engine_test).
# lossless sampling with the drafter's sparse q (server::accept_sparse), 10^6 seeded draws. Host only.
add_executable(dflash_accept_test server/dflash_accept_test.cc)
target_include_directories(dflash_accept_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_accept_test PRIVATE b70_server)
add_test(NAME dflash_accept_test COMMAND dflash_accept_test)
set_tests_properties(dflash_accept_test PROPERTIES LABELS dflash TIMEOUT 600)
# the GDN visiting order of a draft tree (host only)
add_executable(tree_schedule_test runtime/tree_schedule_test.cc)
target_include_directories(tree_schedule_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME tree_schedule_test COMMAND tree_schedule_test)
set_tests_properties(tree_schedule_test PROPERTIES LABELS dflash)
# a draft tree from DSpine's pairwise table, its list description and the acceptance along it (host only)
add_executable(draft_tree_test runtime/draft_tree_test.cc)
target_include_directories(draft_tree_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME draft_tree_test COMMAND draft_tree_test)
set_tests_properties(draft_tree_test PROPERTIES LABELS dflash)
add_executable(dflash_engine_host_test runtime/dflash_engine_host_test.cc)
target_include_directories(dflash_engine_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_engine_host_test PRIVATE b70_plan b70_server PkgConfig::ZE)
add_test(NAME dflash_engine_host_test COMMAND dflash_engine_host_test)
set_tests_properties(dflash_engine_host_test PROPERTIES LABELS dflash)
add_test(NAME dflash_engine_accept_oracle_test COMMAND python3
  ${CMAKE_SOURCE_DIR}/tools/oracle/test_dflash_engine_accept.py)
set_tests_properties(dflash_engine_accept_oracle_test PROPERTIES LABELS dflash)
# The engine with the real drafter beside the gate checkpoint (int8 head, bf16 KV): the lists' counts, the taps and
# the commit projection, wide verify at M = 1..8, partial acceptance (the GDN state at the last accepted row, the
# ring), greedy on the card at K 7 / 3 / 1, the last positions of max_len. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dflash_engine_test runtime/dflash_engine_test.cc)
  target_include_directories(dflash_engine_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_engine_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(dflash_engine_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_engine_test COMMAND dflash_engine_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_engine_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 5400)
  # a draft tree in the 16-row tap list against the chain list (the target and the DSpine export, given as args)
  add_executable(tree_verify_test runtime/tree_verify_test.cc)
  target_include_directories(tree_verify_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(tree_verify_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(tree_verify_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  # one card: a verified row is bitwise the plain step's at every list width (2..8, 16 and the tree list), so greedy
  # speculative text is plain greedy text - the int4 DFlash 2 drafter (8-row lists) and DSpine (its 16-row lists)
  add_executable(verify_rows_bitwise_test runtime/verify_rows_bitwise_test.cc)
  target_include_directories(verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(verify_rows_bitwise_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(verify_rows_bitwise_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  foreach(_vr dflash2 dspine)
    if(_vr STREQUAL "dflash2")
      set(_vr_snap ${B70_DFLASH_PACKED_SNAPSHOT})
    else()
      set(_vr_snap ${B70_DSPINE_PACKED_SNAPSHOT})
    endif()
    add_test(NAME verify_rows_bitwise_${_vr}_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT} ${_vr_snap})
    set_tests_properties(verify_rows_bitwise_${_vr}_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    # after two images (the _MR builds, every list at the media's rope shift); DSpine's also on the int8 KV cache and
    # the int8 prompt pass
    add_test(NAME verify_rows_bitwise_${_vr}_images_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${_vr_snap} --prompts images)
    set_tests_properties(verify_rows_bitwise_${_vr}_images_test PROPERTIES LABELS "checkpoint;dflash;vision"
      SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endforeach()
  add_test(NAME verify_rows_bitwise_dspine_images_int8_test COMMAND verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
    ${B70_DSPINE_PACKED_SNAPSHOT} --prompts images kv8 l0-int8)
  set_tests_properties(verify_rows_bitwise_dspine_images_int8_test PROPERTIES LABELS "checkpoint;dflash;vision"
    SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # tp --deterministic: a verified row is bitwise the plain step's (a pair without a proposer) at every list width -
  # one sequence's 1..8 and 16 (DSpine's block; tp serves DSpine to one sequence only), a slot's own lists and the row
  # lists across slots at 2..8, 16 and 32 - with the DFlash 2 drafter, DSpine and the MTP head (its 32-row lists over
  # eight requests)
  if(B70_TP)
    add_executable(tp_verify_rows_bitwise_test runtime/tp_verify_rows_bitwise_test.cc)
    target_include_directories(tp_verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
      ${CMAKE_SOURCE_DIR}/tests/golden)
    target_link_libraries(tp_verify_rows_bitwise_test PRIVATE b70_server b70_dflash_runtime b70_prefill_host
      b70_runtime b70_loader b70_l0 b70_model)
    b70_target_kernel_dir(tp_verify_rows_bitwise_test)
    add_dependencies(tp_verify_rows_bitwise_test ${TP_TARGETS} ${B70_PREFILL_KERNELS} ${DFLASH_TARGETS})
    add_test(NAME tp_verify_rows_bitwise_dflash2_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${B70_DFLASH_PACKED_SNAPSHOT} --deterministic --seqs 4)
    add_test(NAME tp_verify_rows_bitwise_dspine_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT}
      ${B70_DSPINE_PACKED_SNAPSHOT} --deterministic)
    add_test(NAME tp_verify_rows_bitwise_mtp_test COMMAND tp_verify_rows_bitwise_test ${B70_TEST_SNAPSHOT} mtp
      --deterministic --seqs 8)
    set_tests_properties(tp_verify_rows_bitwise_dflash2_test tp_verify_rows_bitwise_dspine_test
      tp_verify_rows_bitwise_mtp_test PROPERTIES LABELS "checkpoint;tp;dflash" SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endif()
  # the drafter beside sequence slots - a session per slot, bitwise the one-slot engine, isolated.
  add_executable(dflash_pool_test runtime/dflash_pool_test.cc)
  target_include_directories(dflash_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_pool_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model b70_server)
  add_dependencies(dflash_pool_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_pool_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_pool_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # the drafter beside the KV page pool - pages in any order, reset, a longer prompt: bitwise the
  # one-slot engine.
  add_test(NAME dflash_pool_pages_test COMMAND dflash_pool_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT} --pool)
  set_tests_properties(dflash_pool_pages_test PROPERTIES LABELS "checkpoint;dflash;pool" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # prefill_runs_test (above) beside the drafter: each run's taps and ring on its own slot.
  if(TARGET prefill_runs_test)
    add_dependencies(prefill_runs_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
    foreach(_pr_kv bf16 int8)
      add_test(NAME prefill_runs_${_pr_kv}_dflash_test COMMAND prefill_runs_test ${B70_TEST_SNAPSHOT} --dflash
        ${B70_DFLASH_SNAPSHOT})
      set_tests_properties(prefill_runs_${_pr_kv}_dflash_test PROPERTIES LABELS "checkpoint;dflash;pool"
        SKIP_RETURN_CODE 77 ENVIRONMENT "B70_KV_CACHE=${_pr_kv};B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    endforeach()
  endif()
  # The DFlash verify at M = 2..8 on the int8 KV cache against the plain loop: v2 + gemv lists bitwise (ids and the
  # KV rows they wrote) at every K, the production / gemm_sm / DPAS arms' first difference recorded.
  add_executable(dflash_verify_kv8_test runtime/dflash_verify_kv8_test.cc)
  target_include_directories(dflash_verify_kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_verify_kv8_test PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader
    b70_l0 b70_model)
  add_dependencies(dflash_verify_kv8_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_verify_kv8_test COMMAND dflash_verify_kv8_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_verify_kv8_test PROPERTIES LABELS "checkpoint;dflash;kv8" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 5400)
endif()
# Through EngineAdapter (what b70-serve's loop calls): greedy at K 7 / 3 / auto against the plain loop on the golden and A4
# prompts, truncate_to inside a burst, seeded sampling reproducible. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP AND B70_TOKENIZER_ENABLED)
  add_executable(dflash_gpu_test server/dflash_gpu_test.cc)
  target_include_directories(dflash_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_gpu_test COMMAND dflash_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
  # prompt lookup inside DFlash through EngineAdapter - greedy against the plain loop on golden, A4
  # and the edit / copy set's 8k / 32k prompts, the warm ring (bitwise the plain loop's after lookup runs), a seeded
  # sampled lookup run reproducible.
  add_executable(dflash_lookup_gpu_test server/dflash_lookup_gpu_test.cc)
  target_include_directories(dflash_lookup_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_lookup_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_lookup_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_lookup_gpu_test COMMAND dflash_lookup_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_lookup_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    ENVIRONMENT "B70_FORCED_JUDGE=${B70_QWEN_FORCED_JUDGE_I8HEAD};B70_FORCED_BF16=${B70_QWEN_FORCED_BF16TOP}" WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 7200)
endif()
# b70-decode --spec dflash's refusals before the device.
b70_cli_reject(cli_reject_dflash_bench ${B70_NO_MODEL} --bench --spec dflash EXPECT "--spec belongs to --ids")
b70_cli_reject(cli_reject_dflash_spec_max ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec dflash --spec-max 16
  EXPECT "expects 1..15")
# Qwen3.8's --spec dflash has no default drafter: the refusal names the two choices.
b70_cli_reject(cli_reject_dflash_no_draft_model ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec dflash
  EXPECT "needs --draft-model")
set_tests_properties(cli_reject_dflash_bench cli_reject_dflash_spec_max
  cli_reject_dflash_no_draft_model PROPERTIES LABELS dflash)
# b70-serve --spec dflash's refusals before the device (cli/dflash_args.h).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_dflash_model_alone ${B70_NO_MODEL} --draft-model x EXPECT "needs --spec dflash")
  b70_serve_reject(cli_reject_serve_dflash_spec_max ${B70_NO_MODEL} --spec dflash --spec-max 16 EXPECT "expects 1..15")
  set_tests_properties(cli_reject_serve_dflash_model_alone cli_reject_serve_dflash_spec_max
    PROPERTIES LABELS dflash)
  b70_serve_reject(cli_reject_serve_dflash_no_draft_model ${B70_NO_MODEL} --spec dflash
    EXPECT "needs --draft-model")
  b70_serve_reject(cli_reject_serve_dflash_no_draft_model_hint ${B70_NO_MODEL} --spec dflash
    EXPECT "--draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound (our packed int4 drafter")
  b70_serve_reject(cli_reject_serve_spec_value ${B70_NO_MODEL} --spec lookup
    EXPECT "--spec expects auto, off, mtp or dflash, got 'lookup'")
  set_tests_properties(cli_reject_serve_spec_value cli_reject_serve_dflash_no_draft_model
    cli_reject_serve_dflash_no_draft_model_hint
    PROPERTIES LABELS dflash)
endif()
# ==== DFlash in the decode loop ==== (end) ====
# ==== DFlash in the server ==== (begin) ====
# Host: the drafter's ring across a prefix-cache
# restore through PrefixSession, the store keyed by the drafter. On the card: the same.
add_executable(dflash_prefix_test server/dflash_prefix_test.cc)
target_include_directories(dflash_prefix_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_prefix_test PRIVATE b70_server)
add_test(NAME dflash_prefix_test COMMAND dflash_prefix_test)
set_tests_properties(dflash_prefix_test PROPERTIES LABELS dflash)
# speculative decoding under the batching scheduler (one drafter ring per slot) against the mock batched
# engine's speculative mode. Host only.
add_executable(dflash_scheduler_test server/dflash_scheduler_test.cc)
target_include_directories(dflash_scheduler_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_scheduler_test PRIVATE b70_server)
add_test(NAME dflash_scheduler_test COMMAND dflash_scheduler_test)
set_tests_properties(dflash_scheduler_test PROPERTIES LABELS dflash)
# The engine adapter without a device: cli::pp::PipelineEngineAdapterT over a fake engine with two "devices" - one
# device and two equal, snapshots moving between them, MTP, the request path, the server (engine_adapter_test); its
# DFlash path over a fake engine with a tap drafter - lossless greedy, seeded sampling, a restored turn drafting as
# the uninterrupted one, the refusals (engine_adapter_dflash_test).
add_executable(engine_adapter_test server/engine_adapter_test.cc)
target_include_directories(engine_adapter_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(engine_adapter_test PRIVATE b70_server b70_plan)
add_test(NAME engine_adapter_test COMMAND engine_adapter_test)
set_tests_properties(engine_adapter_test PROPERTIES TIMEOUT 300)
add_executable(engine_adapter_dflash_test server/engine_adapter_dflash_test.cc)
target_include_directories(engine_adapter_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(engine_adapter_dflash_test PRIVATE b70_server b70_plan)
add_test(NAME engine_adapter_dflash_test COMMAND engine_adapter_dflash_test)
set_tests_properties(engine_adapter_dflash_test PROPERTIES LABELS dflash)
# The same on the card, through PrefixSession over EngineAdapter (--spec dflash): the ring after a restore bitwise the
# uninterrupted session's (and a cold run's after a block-end restore with a long tail), the continuation's ids and
# per-iteration acceptance identical; a cold-ring control printed. SKIP 77 without either checkpoint.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP AND B70_TOKENIZER_ENABLED)
  add_executable(dflash_prefix_gpu_test server/dflash_prefix_gpu_test.cc)
  target_include_directories(dflash_prefix_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(dflash_prefix_gpu_test PRIVATE b70_server b70_tokenizer b70_dflash_runtime b70_prefill_host
    b70_runtime b70_loader b70_model b70_l0)
  add_dependencies(dflash_prefix_gpu_test ${DFLASH_TARGETS} ${_v19b_reused} ${B70_DFLASH_VERIFY_KERNELS})
  add_test(NAME dflash_prefix_gpu_test COMMAND dflash_prefix_gpu_test ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
  set_tests_properties(dflash_prefix_gpu_test PROPERTIES LABELS "checkpoint;dflash" SKIP_RETURN_CODE 77
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
endif()
# same checkpoint tests over the int8 cache. Keep the original environment and timeouts; the judge is the
# int8 KV cache's (B70_QWEN_FORCED_JUDGE_I8HEAD_KV8 in place of _I8HEAD).
if(B70_KV8 AND B70_VERIFY_DPAS)
  foreach(t dflash_engine_test dflash_gpu_test dflash_prefix_gpu_test)
    if(TARGET ${t})
      string(REPLACE "_test" "_kv8_test" twin ${t})
      add_test(NAME ${twin} COMMAND ${t} ${B70_TEST_SNAPSHOT} ${B70_DFLASH_SNAPSHOT})
      get_test_property(${t} TIMEOUT _df_timeout)
      get_test_property(${t} LABELS _df_labels)
      get_test_property(${t} ENVIRONMENT _df_env)
      set_tests_properties(${twin} PROPERTIES LABELS "${_df_labels};kv8" SKIP_RETURN_CODE 77
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT ${_df_timeout} ENVIRONMENT "B70_KV_CACHE=int8")
      if(_df_env)
        string(REPLACE "${B70_QWEN_FORCED_JUDGE_I8HEAD}" "${B70_QWEN_FORCED_JUDGE_I8HEAD_KV8}" _df_env "${_df_env}")
        set_property(TEST ${twin} APPEND PROPERTY ENVIRONMENT ${_df_env})
      endif()
      foreach(MM 5 6 7 8)
        add_dependencies(${t} kernel_attn_prep_M${MM}_KV8 kernel_attn_v2_M${MM}_T32_KV8
          kernel_attn_verify_dpas_M${MM}_T32_KV8)
      endforeach()
    endif()
  endforeach()
endif()
# ==== DFlash in the server ==== (end) ====

# probe_tp's tensor-parallel shapes (tools/probe/tp_shapes.h) from ModelDesc through a
# tp_rank / tp_size view - the per-card linears, 128 / 144 all-reduces of 20 KiB. Host only.
add_executable(tp_shapes_test kernels/tp_shapes_test.cc)
target_include_directories(tp_shapes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tools/probe)
target_link_libraries(tp_shapes_test PRIVATE b70_model)
add_test(NAME tp_shapes_test COMMAND tp_shapes_test)

# ==== Qwen3.8-Flash-Next's DFlash 2 drafter (labels qwen4exp;dflash) ==== (begin) ====
# The descriptor: the published config held to its kernels and to Flash-Next. Host only.
add_executable(flash_next_dflash_desc_test model/flash_next_dflash_desc_test.cc)
target_include_directories(flash_next_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(flash_next_dflash_desc_test PRIVATE b70_dflash_model b70_qwen4exp_model)
add_test(NAME flash_next_dflash_desc_test
         COMMAND flash_next_dflash_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/flash_next_dflash/config.json)
set_tests_properties(flash_next_dflash_desc_test PROPERTIES LABELS "qwen4exp;dflash")
# The loader arm at kFlashNext (loader::flash_next): the published config, the shape set's linear pairs, a tiny
# synthetic checkpoint in both load forms (Int8 at load, packed Int4G64). Host only. With the release in the HF
# cache, the header check runs against it too (the snapshot as the test's second argument).
add_executable(flash_next_dflash_loader_test loader/flash_next_dflash_loader_test.cc)
target_include_directories(flash_next_dflash_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(flash_next_dflash_loader_test PRIVATE b70_dflash_loader b70_qwen4exp_model)
if(NOT DEFINED CACHE{B70_FLASH_NEXT_DFLASH2})
  b70_hf_snapshot(B70_FLASH_NEXT_DFLASH2 models--incoai--Qwen3.8-Flash-Next-DFlash2
    "" "" PATH "Qwen3.8-Flash-Next-DFlash2 snapshot for the loader arm's header check (empty: the synthetic parts only)")
  if(NOT EXISTS "${B70_FLASH_NEXT_DFLASH2}")
    set(B70_FLASH_NEXT_DFLASH2 "" CACHE PATH "Qwen3.8-Flash-Next-DFlash2 snapshot for the loader arm's header check (empty: the synthetic parts only)" FORCE)
  endif()
endif()
if(B70_FLASH_NEXT_DFLASH2)
  add_test(NAME flash_next_dflash_loader_test COMMAND flash_next_dflash_loader_test
           ${CMAKE_CURRENT_SOURCE_DIR}/model/flash_next_dflash/config.json "${B70_FLASH_NEXT_DFLASH2}")
else()
  add_test(NAME flash_next_dflash_loader_test COMMAND flash_next_dflash_loader_test
           ${CMAKE_CURRENT_SOURCE_DIR}/model/flash_next_dflash/config.json)
endif()
set_tests_properties(flash_next_dflash_loader_test PROPERTIES LABELS "qwen4exp;dflash")
# Every binary the drafter's lists name is compiled (src/kernels/CMakeLists.txt's block and the DFlash drafter block's). Host
# only (reads the kernel directory).
if(B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(flash_next_dflash_names_test kernels/flash_next_dflash_names_test.cc)
  target_include_directories(flash_next_dflash_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(flash_next_dflash_names_test)
  add_test(NAME flash_next_dflash_names_test COMMAND flash_next_dflash_names_test)
  set_tests_properties(flash_next_dflash_names_test PROPERTIES LABELS "qwen4exp;dflash")
  # on the card: dflash_kernels_test's checks at the drafter's shapes (kFlashNext), its plain builds, random data
  add_executable(flash_next_dflash_kernels_test kernels/dflash_kernels_test.cc)
  target_compile_definitions(flash_next_dflash_kernels_test PRIVATE DF_FLASH_NEXT=1)
  target_include_directories(flash_next_dflash_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(flash_next_dflash_kernels_test PRIVATE b70_l0)
  b70_target_kernel_dir(flash_next_dflash_kernels_test)
  add_test(NAME flash_next_dflash_kernels_test COMMAND flash_next_dflash_kernels_test)
  set_tests_properties(flash_next_dflash_kernels_test PROPERTIES LABELS "qwen4exp;dflash" TIMEOUT 900)
  # several requests on the KV page pool with the drafter (our export and our drafter export, both cards): a drafter
  # session a request - two requests' greedy rounds, interleaved and in flight on two threads, each bitwise itself
  # alone (ids and drafts), the second from the first's snapshot; tp. SKIP 77 without the files.
  if(B70_TP)
    add_executable(qwen4exp_dflash_seqs_test runtime/qwen4exp_dflash_seqs_test.cc)
    b70_target_kernel_dir(qwen4exp_dflash_seqs_test)
    target_include_directories(qwen4exp_dflash_seqs_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_dflash_seqs_test PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_dflash_runtime
      b70_l0)
    target_compile_options(qwen4exp_dflash_seqs_test PRIVATE -freflection)
    get_property(_q4df_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    get_property(_q4df_pf DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
    add_dependencies(qwen4exp_dflash_seqs_test ${_q4df_kernels} ${_q4df_pf})   # b70-serve's
    set(_q4df_cache "")
    if(DEFINED ENV{B70_DATA})
      set(_q4df_cache "$ENV{B70_DATA}/cache/weights")
    endif()
    # floor 8 %: request 0 keeps 16.1 % of its drafts alone (27 of 168)
    add_test(NAME qwen4exp_dflash_seqs_tp_test COMMAND qwen4exp_dflash_seqs_test ${B70_Q4EXP_SNAPSHOT}
      urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids
      tp ${_q4df_cache} floor=8)
    set_tests_properties(qwen4exp_dflash_seqs_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 3600)
    # the int3-experts export at 4 and 8 requests: the batched draft (four blocks in 32 rows, eight in 64) and the
    # row lists (a group's 16-row list; a step over both groups past 4 requests the 32-row list)
    foreach(_n 4 8)
      add_test(NAME qwen4exp_int3_dflash_seqs${_n}_tp_test COMMAND qwen4exp_dflash_seqs_test
        urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} seqs:${_n} floor=8)
      set_tests_properties(qwen4exp_int3_dflash_seqs${_n}_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
  endif()
endif()
# ==== Qwen3.8-Flash-Next's DFlash 2 drafter ==== (end) ====

# ==== Qwen3.8-27B's DSpine drafter (label dflash) ==== (begin) ====
# The descriptor: the published config (tencent/Qwen3.8-27B-DSpine-b16) held to its kernels and to Qwen3.8-27B; the
# Qwen3.8 DFlash 2 config is refused as not DSpine. Host only.
add_executable(qwen38_dspine_desc_test model/qwen38_dspine_desc_test.cc)
target_include_directories(qwen38_dspine_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen38_dspine_desc_test PRIVATE b70_dflash_model)
add_test(NAME qwen38_dspine_desc_test
         COMMAND qwen38_dspine_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38_dspine/config.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
set_tests_properties(qwen38_dspine_desc_test PROPERTIES LABELS "dflash")
# ==== Qwen3.8-27B's DSpine drafter ==== (end) ====

# ==== Qwen4-35B-A3B's DFlash 2 drafter (labels qwen4exp;dflash) ==== (begin) ====
# The descriptor: the published config (RadixArk/Qwen4-35B-A3B-Dflash2) held to its kernels and to Qwen4-35B-A3B. Host only.
add_executable(qwen4_moe_dflash_desc_test model/qwen4_moe_dflash_desc_test.cc)
target_include_directories(qwen4_moe_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_moe_dflash_desc_test PRIVATE b70_dflash_loader b70_qwen4exp_model)
add_test(NAME qwen4_moe_dflash_desc_test
         COMMAND qwen4_moe_dflash_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4_moe_dflash/config.json)
set_tests_properties(qwen4_moe_dflash_desc_test PROPERTIES LABELS "qwen4exp;dflash")
if(B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  # every binary the drafter's lists name is compiled (src/kernels/CMakeLists.txt's block). Host only.
  add_executable(qwen4_moe_dflash_names_test kernels/qwen4_moe_dflash_names_test.cc)
  target_include_directories(qwen4_moe_dflash_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(qwen4_moe_dflash_names_test)
  add_test(NAME qwen4_moe_dflash_names_test COMMAND qwen4_moe_dflash_names_test)
  set_tests_properties(qwen4_moe_dflash_names_test PROPERTIES LABELS "qwen4exp;dflash")
  # on one card, the export and the bf16 drafter (int8 at load): the speculative greedy ids bitwise the plain greedy
  # run's, and the drafts accepted a round. SKIP 77 without the files (B70_QWEN4_MOE_SNAPSHOT: the export's snapshot
  # directory or repo id, its PLE file beside it).
  set(B70_QWEN4_MOE_SNAPSHOT "" CACHE STRING "Our Qwen4-35B-A3B W4A16 g64 export (its PLE file beside it)")
  add_executable(qwen4_moe_dflash_test runtime/qwen4_moe_dflash_test.cc)
  b70_target_kernel_dir(qwen4_moe_dflash_test)
  target_include_directories(qwen4_moe_dflash_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4_moe_dflash_test PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_dflash_runtime b70_l0)
  target_compile_options(qwen4_moe_dflash_test PRIVATE -freflection)
  add_test(NAME qwen4_moe_dflash_test COMMAND qwen4_moe_dflash_test "${B70_QWEN4_MOE_SNAPSHOT}"
    RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
  set_tests_properties(qwen4_moe_dflash_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash" SKIP_RETURN_CODE 77
    TIMEOUT 1800)
  # Qwen4-35B-A3B's images in the engine (runtime::PromptMedia): M-RoPE positions in every prep and rows injected over
  # the image pad ids, one card / tp; a text prompt with identity media is bitwise the plain run's. SKIP 77 without the
  # export, a card (or two for tp). Run: ctest -R qwen4exp_media, or the binary with `one tp --layers N`.
  add_executable(qwen4exp_media_test runtime/qwen4exp_media_test.cc)
  b70_target_kernel_dir(qwen4exp_media_test)
  target_include_directories(qwen4exp_media_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_media_test PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_l0)
  target_compile_options(qwen4exp_media_test PRIVATE -freflection)
  add_test(NAME qwen4exp_media_test COMMAND qwen4exp_media_test "${B70_QWEN4_MOE_SNAPSHOT}"
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids)
  set_tests_properties(qwen4exp_media_test PROPERTIES LABELS "checkpoint;qwen4exp;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # Qwen3.8-Flash-Next's: its export (B70_Q4EXP_SNAPSHOT), the whole model on tp (a load of about 80 s), and 18 layers
  # on tp with the int8 KV cache and the int8 prompt pass (the _KV8 and _I8S twins).
  add_test(NAME qwen4exp_media_flash_next_test COMMAND qwen4exp_media_test "${B70_Q4EXP_SNAPSHOT}"
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp)
  add_test(NAME qwen4exp_media_flash_next_layers_test COMMAND qwen4exp_media_test "${B70_Q4EXP_SNAPSHOT}"
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp kv8 l0-int8 --layers 18)
  set_tests_properties(qwen4exp_media_flash_next_test qwen4exp_media_flash_next_layers_test
    PROPERTIES LABELS "checkpoint;qwen4exp;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # Host: a request's images as the qwen4exp walks read them (runtime/qwen4exp/qwen4exp_media.h): each token's (t, h, w),
  # every chunk start's lead rows and staged rows, where a decode list may run, set_media's refusals.
  add_executable(qwen4exp_media_host_test runtime/qwen4exp_media_host_test.cc)
  target_include_directories(qwen4exp_media_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  add_test(NAME qwen4exp_media_host_test COMMAND qwen4exp_media_host_test)
  set_tests_properties(qwen4exp_media_host_test PROPERTIES LABELS "qwen4exp;vision")
  # Qwen4-35B-A3B's image requests from the image file on (processor, tower, expand_images, the engine) against
  # tools/oracle/qwen4exp_ref.py image's runs ($B70_DATA/oracle-out/qwen4/image): the positions exactly, each step's
  # logits within four times the bf16 reference's distance from fp32, the greedy ids, a cut inside the image. SKIP 77
  # without the export, a card or the reference set.
  add_executable(qwen4exp_image_oracle_test runtime/qwen4exp_image_oracle_test.cc)
  b70_target_kernel_dir(qwen4exp_image_oracle_test)
  target_include_directories(qwen4exp_image_oracle_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_image_oracle_test PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_vision_tower
    b70_vision b70_server b70_l0)
  target_compile_options(qwen4exp_image_oracle_test PRIVATE -freflection)
  add_dependencies(qwen4exp_image_oracle_test ${B70_VISION_KERNELS} kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4
    kernel_pf_gemm_small_A4_B2_S4)
  add_test(NAME qwen4exp_image_oracle_test COMMAND qwen4exp_image_oracle_test "${B70_QWEN4_MOE_SNAPSHOT}"
    ${B70_ORACLE}/qwen4/image)
  add_test(NAME qwen4exp_image_oracle_int8_test COMMAND qwen4exp_image_oracle_test "${B70_QWEN4_MOE_SNAPSHOT}"
    ${B70_ORACLE}/qwen4/image kv8 l0-int8)
  set_tests_properties(qwen4exp_image_oracle_test qwen4exp_image_oracle_int8_test
    PROPERTIES LABELS "checkpoint;qwen4exp;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # the same on two cards (tp), and two requests a drafter session each (one card, tp: each bitwise itself
  # alone in ids and drafts, tests/runtime/qwen4exp_dflash_seqs_test.cc)
  if(B70_TP)
    add_test(NAME qwen4_moe_dflash_tp_test COMMAND qwen4_moe_dflash_test "${B70_QWEN4_MOE_SNAPSHOT}"
      RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp)
    set_tests_properties(qwen4_moe_dflash_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endif()
  if(TARGET qwen4exp_dflash_seqs_test)
    foreach(mode one tp)
      add_test(NAME qwen4_moe_dflash_seqs_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode})
      set_tests_properties(qwen4_moe_dflash_seqs_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
      # three requests in a step: at K 3, then one at 8 rows and two at 4
      add_test(NAME qwen4_moe_dflash_seqs3_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} seqs:3)
      set_tests_properties(qwen4_moe_dflash_seqs3_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
      # the same over int8 KV (--kv-cache int8: the sparse attention's DPAS form at every row count)
      add_test(NAME qwen4_moe_dflash_seqs_kv8_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} kv8)
      set_tests_properties(qwen4_moe_dflash_seqs_kv8_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # tp at eight requests: two row groups, a step over both on the 32-row list with requests idle in it
    if(B70_TP)
      add_test(NAME qwen4_moe_dflash_seqs8_tp_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp seqs:8)
      set_tests_properties(qwen4_moe_dflash_seqs8_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endif()
  endif()
  # the same with our int4 export of the drafter (one card, tp; two requests too)
  set(_q4_packed_drafter urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound)
  set(_q4_dflash_modes one)
  if(B70_TP)
    list(APPEND _q4_dflash_modes tp)
  endif()
  foreach(mode IN LISTS _q4_dflash_modes)
    add_test(NAME qwen4_moe_dflash_int4_${mode}_test COMMAND qwen4_moe_dflash_test "${B70_QWEN4_MOE_SNAPSHOT}"
      ${_q4_packed_drafter} ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode})
    set_tests_properties(qwen4_moe_dflash_int4_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    if(TARGET qwen4exp_dflash_seqs_test)
      add_test(NAME qwen4_moe_dflash_int4_seqs_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        ${_q4_packed_drafter} ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode})
      set_tests_properties(qwen4_moe_dflash_int4_seqs_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endif()
  endforeach()
  # served: every request's ids the same alone, again, after a prefix cache hit and 2 / 4 / 8 at once, greedy and at
  # a fixed seed, with the default drafter and with --spec off, and the drafter's against spec off
  # (tools/serve/determinism.py): one card, and tp and replica on two cards
  if(TARGET b70-serve)
    set(_q4_det_modes one)
    if(B70_TP)
      list(APPEND _q4_det_modes tp replica)
    endif()
    foreach(mode IN LISTS _q4_det_modes)
      set(_q4_det_parallel ${mode})
      if(mode STREQUAL "one")
        set(_q4_det_parallel 1)
      endif()
      add_test(NAME qwen4_moe_served_determinism_${mode}_test COMMAND python3
        ${CMAKE_SOURCE_DIR}/tools/serve/determinism.py $<TARGET_FILE:b70-serve> "${B70_QWEN4_MOE_SNAPSHOT}"
        --out ${CMAKE_BINARY_DIR}/served_determinism_${mode} --parallel ${_q4_det_parallel})
      set_tests_properties(qwen4_moe_served_determinism_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp"
        SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endforeach()
    # served stop: one request with the vision tower on, then SIGTERM, exits 0 (tools/serve/stop_exit.py); the tower's
    # device memory freed after its card context segfaulted the exit
    add_test(NAME qwen4_moe_served_stop_vision_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/serve/stop_exit.py
      $<TARGET_FILE:b70-serve> "${B70_QWEN4_MOE_SNAPSHOT}" -- --parallel 1 --vision on)
    set_tests_properties(qwen4_moe_served_stop_vision_test PROPERTIES LABELS "checkpoint;qwen4exp"
      SKIP_RETURN_CODE 77 TIMEOUT 1200)
  endif()
  # a verified row is bitwise the plain step's at every list width the drafter reaches (verify(0), 2..8 rows, and the
  # 16-row list where it is built), so greedy speculative text is plain greedy text: one card and tp
  add_executable(qwen4exp_verify_rows_bitwise_test runtime/qwen4exp_verify_rows_bitwise_test.cc)
  b70_target_kernel_dir(qwen4exp_verify_rows_bitwise_test)
  target_include_directories(qwen4exp_verify_rows_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/golden)
  target_link_libraries(qwen4exp_verify_rows_bitwise_test PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill
    b70_dflash_runtime b70_l0)
  target_compile_options(qwen4exp_verify_rows_bitwise_test PRIVATE -freflection)
  add_test(NAME qwen4exp_verify_rows_bitwise_test COMMAND qwen4exp_verify_rows_bitwise_test
    "${B70_QWEN4_MOE_SNAPSHOT}" ${_q4_packed_drafter})
  add_test(NAME qwen4exp_verify_rows_bitwise_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
    "${B70_QWEN4_MOE_SNAPSHOT}" ${_q4_packed_drafter} tp)
  set_tests_properties(qwen4exp_verify_rows_bitwise_test qwen4exp_verify_rows_bitwise_tp_test PROPERTIES
    LABELS "checkpoint;qwen4exp;dflash" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  # after two images (the _MR builds, every list at the media's rope shift, the snapshot restored with the media set):
  # one card, on the int8 KV cache and the int8 prompt pass, and on tp
  add_test(NAME qwen4exp_verify_rows_bitwise_images_test COMMAND qwen4exp_verify_rows_bitwise_test
    "${B70_QWEN4_MOE_SNAPSHOT}" ${_q4_packed_drafter} --prompts images)
  add_test(NAME qwen4exp_verify_rows_bitwise_images_int8_test COMMAND qwen4exp_verify_rows_bitwise_test
    "${B70_QWEN4_MOE_SNAPSHOT}" ${_q4_packed_drafter} kv8 l0-int8 --prompts images)
  add_test(NAME qwen4exp_verify_rows_bitwise_images_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
    "${B70_QWEN4_MOE_SNAPSHOT}" ${_q4_packed_drafter} tp --prompts images)
  set_tests_properties(qwen4exp_verify_rows_bitwise_images_test
    qwen4exp_verify_rows_bitwise_images_int8_test qwen4exp_verify_rows_bitwise_images_tp_test
    PROPERTIES LABELS "checkpoint;qwen4exp;dflash;vision" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    TIMEOUT 3600)
  # Qwen3.8-Flash-Next's (our export, our drafter export) on tp: text, and after two images; and with its MTP head
  # (the default spec: the head's 2..4-row lists and the 16-row list)
  if(B70_TP)
    set(_fn_cache "")
    if(DEFINED ENV{B70_DATA})
      set(_fn_cache --weights-cache "$ENV{B70_DATA}/cache/weights")
    endif()
    add_test(NAME qwen4exp_verify_rows_bitwise_flash_next_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
      ${B70_Q4EXP_SNAPSHOT} urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound tp ${_fn_cache})
    add_test(NAME qwen4exp_verify_rows_bitwise_images_flash_next_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
      ${B70_Q4EXP_SNAPSHOT} urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound tp --prompts images ${_fn_cache})
    add_test(NAME qwen4exp_verify_rows_bitwise_flash_next_mtp_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
      ${B70_Q4EXP_SNAPSHOT} mtp tp ${_fn_cache})
    set_tests_properties(qwen4exp_verify_rows_bitwise_flash_next_tp_test
      qwen4exp_verify_rows_bitwise_flash_next_mtp_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    set_tests_properties(qwen4exp_verify_rows_bitwise_images_flash_next_tp_test PROPERTIES
      LABELS "checkpoint;qwen4exp;dflash;vision" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endif()
endif()
# ==== Qwen4-35B-A3B's DFlash 2 drafter ==== (end) ====

# ==== Kolibri DSpark: speculative decoding for Kolibri-1 (label kolibri) ==== (begin) ====
# intuit/Kolibri-1-dspark beside Kolibri-1 (docs/17-running-models.md "Kolibri-1 with DSpark"). Host tests run on the Mac's
# build tree and the test machine's; the card tests wait for the first run (after Flash-Next).
# The descriptor: the speculators config -> the DSpark form, held to its kernels and to Kolibri-1. Host only.
add_executable(dspark_desc_test model/dspark_desc_test.cc)
target_include_directories(dspark_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_desc_test PRIVATE b70_dflash_model b70_kolibri_model)
add_test(NAME dspark_desc_test COMMAND dspark_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dspark/config.json)
set_tests_properties(dspark_desc_test PROPERTIES LABELS "kolibri;dflash")
# The loader's host half on a tiny DSpark checkpoint the test writes: names both ways, the Markov tables as the codebooks,
# the bytes formula, a target by its parts. Host only.
add_executable(dspark_loader_test loader/dspark_loader_test.cc)
target_include_directories(dspark_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_loader_test PRIVATE b70_dflash_loader)
add_test(NAME dspark_loader_test COMMAND dspark_loader_test)
set_tests_properties(dspark_loader_test PROPERTIES LABELS "kolibri;dflash")
# The drafter's buffers, launch counts, snapshot bytes and key (runtime/dflash/dflash_sizes.h). Host only.
add_executable(dspark_plan_test runtime/dspark_plan_test.cc)
target_include_directories(dspark_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_plan_test PRIVATE b70_dflash_plan b70_dflash_loader)
add_test(NAME dspark_plan_test COMMAND dspark_plan_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dspark/config.json)
set_tests_properties(dspark_plan_test PROPERTIES LABELS "kolibri;dflash")
# Kolibri's verify lists in the plan: the scratch at 8 rows, the second Control block, the verify link, the launch counts,
# the drafter's prefill tail rule, and the two-card plan with the drafter and its replica on device 1 (DERIVED). Host only.
add_executable(kolibri_spec_plan_test runtime/kolibri_spec_plan_test.cc)
target_include_directories(kolibri_spec_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kolibri_spec_plan_test PRIVATE b70_kolibri_plan)
add_test(NAME kolibri_spec_plan_test COMMAND kolibri_spec_plan_test)
set_tests_properties(kolibri_spec_plan_test PROPERTIES LABELS kolibri)
# On the card (GPU only; SKIP 77 without the data): kolibri_verify_test - the verify lists against the plain decode
# list - every row's argmax the plain run's, its logits row cosine >= 0.99999 (bitwise expected, counted), partial
# commits, greedy lossless with the plain run's own ids as drafts, the launches at M 2..8 - on the synthetic set, one card.
if(B70_KOLIBRI AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(kolibri_verify_test runtime/kolibri_verify_test.cc)
  target_include_directories(kolibri_verify_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/runtime)
  target_link_libraries(kolibri_verify_test PRIVATE b70_kolibri_prefill b70_l0 b70_server)
  set(_kds_synth ${B70_KOLIBRI_SYNTH_DIR}/int4attn/ckpt)
  set(_kds_ids ${CMAKE_SOURCE_DIR}/tests/golden/prompts/kolibri_bench.ids)
  add_test(NAME kolibri_verify_synth_test COMMAND kolibri_verify_test ${_kds_synth} ${_kds_ids})
  set_tests_properties(kolibri_verify_synth_test PROPERTIES LABELS "checkpoint;kolibri" SKIP_RETURN_CODE 77 TIMEOUT 3600)
endif()
# Every binary the verify lists and the drafter's lists name is compiled (src/kernels/CMakeLists.txt's Kolibri DSpark
# block). Host only (reads the kernel directory).
if(B70_KOLIBRI AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dspark_names_test kernels/dspark_names_test.cc)
  target_include_directories(dspark_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dspark_names_test PRIVATE b70_kolibri_model)
  b70_target_kernel_dir(dspark_names_test)
  add_test(NAME dspark_names_test COMMAND dspark_names_test)
  set_tests_properties(dspark_names_test PROPERTIES LABELS "kolibri;dflash")
endif()
# ==== Kolibri DSpark ==== (end) ====
# Fix round A: every test executable declared above gets a line-buffered stdout
# (common/line_buffered_stdout.cc - a static initializer, so no main changes): crash logs
# keep the phase line printed just before the crash, under any launcher. Keep this last.
get_property(_b70_test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_t IN LISTS _b70_test_targets)
  get_target_property(_type ${_t} TYPE)
  if(_type STREQUAL "EXECUTABLE")
    target_sources(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common/line_buffered_stdout.cc)
  endif()
endforeach()

# tools/test_launcher.sh names a test's trace after the test.
get_property(_b70_all_tests DIRECTORY PROPERTY TESTS)
foreach(_t IN LISTS _b70_all_tests)
  set_property(TEST ${_t} APPEND PROPERTY ENVIRONMENT B70_TEST_NAME=${_t})
endforeach()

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
                   kernel_pf_moe_q4gemm_K1152_N2304_BF16_INK_${fmt})
endforeach()
add_dependencies(inkling2_pf_moe_test kernel_ink_int8_K2304 kernel_pf_moe_q4gemm_K2304_N1152_BF16_INK_NVFP4)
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

add_executable(inkling2_ops_test kernels/inkling2_ops_test.cc)
target_include_directories(inkling2_ops_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME inkling2_ops_test COMMAND inkling2_ops_test)

# the taps kernel's host twin (tests/kernels/tap_mean_ref.h, the same arithmetic as
# kernels/tap_mean.cl) on random data. Host only; the card test comes with the lists.
add_executable(tap_mean_test kernels/tap_mean_test.cc)
target_include_directories(tap_mean_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME tap_mean_test COMMAND tap_mean_test)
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
# today's engine, a row step of two requests bitwise each run alone, two requests decoding together against each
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
target_include_directories(inkling2_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pool_test PRIVATE b70_inkling2_runtime)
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
  endif()
endif()
if(INKLING_DFLASH_DEPS)
  add_dependencies(inkling2_pool_test ${INKLING_DFLASH_DEPS})
endif()

# cli::SlotsEngineT over Inkling's traits with a mock pool engine (the real per-request adapter): several requests'
# row steps against each alone, truncate_to and a reset inside a run, lookup inside the drafter in a row step, the
# pending id sent once, every request's commit before any call. A Level Zero context for the pinned rows, no kernel.
add_executable(inkling2_slots_test cli/inkling2_slots_test.cc)
target_include_directories(inkling2_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_slots_test PRIVATE b70_inkling2_runtime b70_runtime b70_server b70_l0)
add_test(NAME inkling2_slots_test COMMAND inkling2_slots_test)
set_tests_properties(inkling2_slots_test PROPERTIES LABELS inkling)

# cli::SlotsEngineT's batched DFlash step with sampled requests over a mock pool engine (the real per-request adapter,
# a mock drafter that walks like df_select.cl): each request's ids follow its own filtered rows (chi-square) - four
# requests of different temperatures, top-k / top-p and a greedy one in one row step, and one alone; every walk at
# its request's temperature with a seed of its own. A Level Zero context for the pinned rows, no kernel.
add_executable(dflash_sampled_slots_test cli/dflash_sampled_slots_test.cc)
target_include_directories(dflash_sampled_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_sampled_slots_test PRIVATE b70_inkling2_runtime b70_runtime b70_server b70_l0)
add_test(NAME dflash_sampled_slots_test COMMAND dflash_sampled_slots_test)
set_tests_properties(dflash_sampled_slots_test PROPERTIES LABELS dflash TIMEOUT 900)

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
# Several requests under tp (two cards; skipped, 77, with one): a request alone is today's tp engine, the cards' page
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
  set_tests_properties(inkling2_tp_pool_test inkling2_tp_pool_kv8_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
  if(B70_INKLING_DFLASH2)
    add_test(NAME inkling2_tp_pool_dflash_test COMMAND inkling2_tp_pool_test "${B70_INKLING_SNAPSHOT}"
             "${B70_ORACLE}/inkling/golden" "dflash=${B70_INKLING_DFLASH2}")
    set_tests_properties(inkling2_tp_pool_dflash_test PROPERTIES LABELS inkling SKIP_RETURN_CODE 77)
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
# card: Inkling's prefix-cache snapshots through server::PrefixSession and the serving adapter - a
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
endif()
# the host-RAM expert on the CPU (src/cpu): AVX2 (and AVX-512 where present) against the scalar fp32 twin. Host only.
add_executable(cpu_expert_test cpu/cpu_expert_test.cc)
target_include_directories(cpu_expert_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests/cpu)
target_link_libraries(cpu_expert_test PRIVATE b70_cpu)
add_test(NAME cpu_expert_test COMMAND cpu_expert_test)
set_tests_properties(cpu_expert_test PROPERTIES LABELS cpu TIMEOUT 600)
# the host-RAM expert from its layout-1 blocks (src/cpu/expert_q4.cc) against q4_moe.cl's host twin,
# bitwise. Host only.
add_executable(cpu_expert_q4_test cpu/cpu_expert_q4_test.cc)
target_include_directories(cpu_expert_q4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(cpu_expert_q4_test PRIVATE b70_cpu b70_qwen4exp_loader)
add_test(NAME cpu_expert_q4_test COMMAND cpu_expert_q4_test)
set_tests_properties(cpu_expert_q4_test PROPERTIES LABELS cpu TIMEOUT 600)
# tools/bench/served_bench.py (the README's code / prose / tool-call speeds): its stream and server-record timing and
# its table on canned responses. Host only.
add_test(NAME served_bench_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/bench/test_served_bench.py)
add_test(NAME readme_cells_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/docs/test_readme_cells.py)
# host: image decoding and preprocessing for the vision tower (src/vision) against transformers' Qwen2VLImageProcessor,
# from the fixtures tools/oracle/qwen4_image_fixtures.py wrote: smart_resize sweep, every fixture bit-exact (JPEG decode
# within a few levels), digest, data URLs, refusals, truncated and garbled inputs.
add_executable(image_test vision/image_test.cc)
target_include_directories(image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(image_test PRIVATE b70_vision)
add_test(NAME image_test COMMAND image_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# host: the hostile image files tools/oracle/hostile_image_corpus.py wrote (tests/vision/hostile): each decodes or is
# refused as cases.json says (a deflate bomb, lying headers, huge dimensions, CMYK, 16-bit, palette, animated GIF and
# WebP), none crashes; every decode path's peak resident memory is within what the server charges for it.
add_executable(hostile_image_test vision/hostile_image_test.cc)
target_include_directories(hostile_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_image_test PRIVATE b70_vision)
add_test(NAME hostile_image_test COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/vision/hostile
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(hostile_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# the same files on a server without libwebp7: a libwebp.so.7 that holds none of its symbols first on the library path
# (b70-serve opens libwebp at run time) - every WebP refused with a 400 naming libwebp7, every other file as before.
# (Built by the compiler alone: every CMake target links the contract handler's object, which is not position
# independent.)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                   COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/webp_stub
                   COMMAND ${CMAKE_CXX_COMPILER} -shared -fPIC -o ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                           ${CMAKE_CURRENT_SOURCE_DIR}/vision/webp_stub.cc
                   DEPENDS vision/webp_stub.cc)
add_custom_target(webp_stub DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7)
add_dependencies(hostile_image_test webp_stub)
add_test(NAME hostile_image_test_no_webp COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/vision/hostile
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures no-webp)
set_tests_properties(hostile_image_test_no_webp PROPERTIES
                     ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/webp_stub")

# host: audio clip decoding (src/audio: WAV, MP3, FLAC) and d1's resampler against d1's media.resampled (the fixtures
# tools/oracle/audio_fixtures.py wrote); with B70_DATA, d1-Omni-2B's golden audio clips against ffmpeg's decode
add_executable(audio_decode_test audio/audio_decode_test.cc)
target_include_directories(audio_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(audio_decode_test PRIVATE b70_audio b70_third_party_json)
add_test(NAME audio_decode_test COMMAND audio_decode_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures
         ${B70_ORACLE}/d1-omni-2b/audio/clips)
# host: hostile audio bytes (truncated, flipped, endless, lying headers) decode or are refused, never crash
add_executable(hostile_audio_test audio/hostile_audio_test.cc)
target_include_directories(hostile_audio_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_audio_test PRIVATE b70_audio)
add_test(NAME hostile_audio_test COMMAND hostile_audio_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures)
# host: d1-Omni-2B's log-mel front end against d1's feature extractor (filters bitwise, counts, features)
add_executable(log_mel_test audio/log_mel_test.cc)
target_include_directories(log_mel_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(log_mel_test PRIVATE b70_audio b70_third_party_json)
add_test(NAME log_mel_test COMMAND log_mel_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures)

# host: cli::VisionSide's image size limits (--vision-min-pixels, --vision-max-pixels)
add_executable(vision_side_test cli/vision_side_test.cc)
target_include_directories(vision_side_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_side_test PRIVATE b70_vision b70_vision_tower b70_server b70_l0)
add_test(NAME vision_side_test COMMAND vision_side_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)

# host: Inkling 2 Mini's image preprocessing (src/vision/inkling_image.h) against transformers' Inkling2ImageProcessor, from
# the fixtures tools/oracle/inkling2_image_fixtures.py wrote (its inputs are image_test's, plus Inkling's own pictures).
add_executable(inkling_image_test vision/inkling_image_test.cc)
target_include_directories(inkling_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_image_test PRIVATE b70_vision)
add_test(NAME inkling_image_test COMMAND inkling_image_test ${CMAKE_SOURCE_DIR}/tests/vision/inkling_fixtures
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(inkling_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7

# ==== Qwen4-35B-A3B's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Qwen4MoeVisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/qwen4-vision (tools/oracle/qwen4_vision_ref.py writes them) and the export's snapshot. SKIP 77
# without a card, the snapshot (B70_QWEN4_MOE_SNAPSHOT) or the cases.
set(B70_QWEN4_MOE_SNAPSHOT "" CACHE STRING "Our Qwen4-35B-A3B W4A16 g64 export (its PLE file beside it)")
add_executable(qwen4_vision_test runtime/qwen4_vision_test.cc)
target_include_directories(qwen4_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_vision_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(qwen4_vision_test)
add_dependencies(qwen4_vision_test ${B70_VISION_KERNELS} kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4
  kernel_pf_gemm_small_A4_B2_S4)
add_test(NAME qwen4_vision_test COMMAND qwen4_vision_test "${B70_QWEN4_MOE_SNAPSHOT}" ${B70_ORACLE}/qwen4-vision)
set_tests_properties(qwen4_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# vis_flash_attn against vis_attn on seeded random q, k, v at several frame sizes, and the device time of both; the same
# for Inkling's head size (vis_flash_attn_hd64 against vis_attn_hd64). No model data: it needs a card (SKIP 77 without).
add_executable(vis_flash_attn_test runtime/vis_flash_attn_test.cc)
target_include_directories(vis_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vis_flash_attn_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(vis_flash_attn_test)
add_dependencies(vis_flash_attn_test kernel_vis_attn kernel_vis_flash_attn kernel_vis_attn_hd64
  kernel_vis_flash_attn_hd64)
add_test(NAME vis_flash_attn_test COMMAND vis_flash_attn_test)
set_tests_properties(vis_flash_attn_test PROPERTIES LABELS vision SKIP_RETURN_CODE 77 TIMEOUT 600)
# the sizes and the description, host only
add_executable(qwen4_vision_plan_test runtime/qwen4_vision_plan_test.cc)
target_include_directories(qwen4_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_vision_plan_test PRIVATE b70_vision_tower b70_l0)
add_test(NAME qwen4_vision_plan_test COMMAND qwen4_vision_plan_test)
set_tests_properties(qwen4_vision_plan_test PROPERTIES LABELS vision)
# the tower's VRAM in Qwen3.8's plans - one card, its slots, replica, tp, replica-tp - through b70-serve's planners,
# host only
add_executable(qwen_vision_plan_test runtime/qwen_vision_plan_test.cc)
target_include_directories(qwen_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen_vision_plan_test PRIVATE b70_plan b70_vision b70_vision_tower b70_server b70_l0
  b70_dflash_plan b70_dflash_loader b70_model)
add_test(NAME qwen_vision_plan_test COMMAND qwen_vision_plan_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures
  ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json
  ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38_dspine/config.json)
set_tests_properties(qwen_vision_plan_test PROPERTIES LABELS vision)
# ==== Qwen4-35B-A3B's vision tower ==== (end) ====

# ==== Inkling 2 Mini's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Inkling2VisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/inkling2-vision (tools/oracle/inkling2_vision_ref.py writes them) and the Inkling 2 Mini
# snapshot.
# SKIP 77 without a card, the snapshot (B70_INKLING_SNAPSHOT) or the cases.
add_executable(inkling_vision_test runtime/inkling_vision_test.cc)
target_include_directories(inkling_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_vision_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(inkling_vision_test)
add_dependencies(inkling_vision_test ${B70_VISION_KERNELS} kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4
  kernel_pf_gemm_small_A4_B2_S4)
add_test(NAME inkling_vision_test COMMAND inkling_vision_test "${B70_INKLING_SNAPSHOT}" ${B70_ORACLE}/inkling2-vision)
set_tests_properties(inkling_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the sizes and the description, host only
add_executable(inkling_vision_plan_test runtime/inkling_vision_plan_test.cc)
target_include_directories(inkling_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_vision_plan_test PRIVATE b70_vision_tower b70_vision b70_l0)
add_test(NAME inkling_vision_plan_test COMMAND inkling_vision_plan_test)
set_tests_properties(inkling_vision_plan_test PROPERTIES LABELS vision)
# ==== Inkling 2 Mini's vision tower ==== (end) ====

# Qwen3-8B descriptor, memory plan, and kernel variant names (host only).
add_executable(qwen3_test model/qwen3_test.cc)
target_include_directories(qwen3_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen3_test PRIVATE b70_qwen3_plan b70_qwen3_model)
add_test(NAME qwen3_test COMMAND qwen3_test)
set_tests_properties(qwen3_test PROPERTIES LABELS qwen3)

# Host tests: the tests that pass on a machine with no GPU and no B70_DATA, from a build with B70_DEVICE_KERNELS=OFF
# (no device binary exists there). They carry the `host` label, and the `host_tests` target builds what they run:
#   cmake -S . -B build -DB70_DEVICE_KERNELS=OFF && cmake --build build --target host_tests && ctest --test-dir build -L host
set(B70_HOST_TESTS
  ab_int4_test adaptive_k_test api_key_server_test attn_verify_ref_test batch_rows_test cli_accept_flags_bench cli_accept_flags_ids
  cli_accept_flags_profile cli_accept_ids_and_bench cli_accept_prefill_length_list cli_accept_serve_flags_draft
  cli_decode_help cli_readme_flags cli_reject_decode_kolibri cli_reject_depth_with_ids cli_reject_depth_zero_bench
  cli_reject_depth_zero_profile cli_reject_dflash_bench cli_reject_dflash_no_draft_model cli_reject_dflash_spec_max
  cli_reject_dropped_architecture cli_reject_dropped_name cli_reject_flag_extra cli_reject_flag_kv_value
  cli_reject_flag_layers_zero cli_reject_flag_needs_value cli_reject_flag_no_model cli_reject_flag_parallel_pp_removed
  cli_reject_flag_parallel_value cli_reject_flag_u32_range cli_reject_flag_u32_text cli_reject_flag_unknown
  cli_reject_ids_without_n cli_reject_int8_kv_bf16 cli_reject_max_len_word cli_reject_max_len_zero
  cli_reject_missing_ids_file cli_reject_missing_snapshot cli_reject_mtp_value cli_reject_mtp_with_bench
  cli_reject_n_with_bench cli_reject_no_model cli_reject_oov_id cli_reject_pipeline_replica_decode
  cli_reject_pipeline_split_removed cli_reject_pipeline_value cli_reject_prefill_backend_value
  cli_reject_prefill_backend_with_ids cli_reject_prefill_chunk_word cli_reject_prefill_chunk_without_length cli_reject_prefill_length_and_depth
  cli_reject_prefill_length_without_bench cli_reject_prefill_length_zero cli_reject_prefill_without_ids
  cli_reject_profile_and_bench cli_reject_profile_and_ids cli_reject_qwen4exp_mtp cli_reject_flash_next_one
  cli_reject_flash_next_dump_taps cli_reject_flash_next_layers_auto cli_reject_repeats_with_bench
  cli_reject_repeats_zero cli_reject_serve_dflash_model_alone cli_reject_serve_dflash_no_draft_model
  cli_reject_serve_dflash_no_draft_model_hint cli_reject_serve_dflash_spec_max cli_reject_serve_dropped_architecture
  cli_reject_serve_dropped_name cli_reject_serve_flag_cache_gb cli_reject_serve_flag_disk_gb
  cli_reject_serve_flag_disk_gb_alone cli_reject_serve_flag_disk_gb_zero cli_reject_serve_flag_disk_missing
  cli_reject_serve_flag_disk_without_ram cli_reject_serve_flag_extra
  cli_reject_serve_flag_layers_zero cli_reject_serve_flag_needs_value cli_reject_serve_flag_no_model
  cli_reject_serve_flag_port cli_reject_serve_otlp_without_metrics cli_reject_serve_otlp_d1 cli_reject_serve_flag_seqs_zero cli_reject_serve_flag_u32 cli_reject_serve_flag_unknown
  cli_reject_serve_kolibri cli_reject_serve_layers_other cli_reject_serve_missing_snapshot
  cli_reject_serve_pipeline_split_removed cli_reject_serve_pp_removed cli_reject_serve_pp_value
  cli_reject_serve_qwen4exp_seqs_five cli_reject_serve_qwen4exp_seqs_one cli_reject_serve_qwen4exp_seqs_replica
  cli_reject_serve_qwen4exp_tokenizer cli_reject_serve_flash_next_one cli_reject_serve_flash_next_replica
  cli_reject_serve_flash_next_layers_auto cli_reject_serve_replica_no_architecture cli_reject_serve_replica_no_model
  cli_reject_serve_spec_value cli_reject_tg_with_ids cli_reject_tp_profile
  cli_reject_tp_spec cli_reject_turbo_unknown cli_reject_unknown_flag cli_serve_help
  contract_loop_lint contract_loop_test copy_chunks_test
  cpu_expert_q4_test cpu_expert_test ct_loader_test dequant_fixture_test dflash_accept_test
  dflash_engine_accept_oracle_test dflash_engine_host_test dflash_head_test dflash_loader_test
  dflash_lookup_server_test dflash_plan_test dflash_prefix_test dflash_ref_test dflash_rows_test dflash_scheduler_test
  dflash_tp_split_test drafter_origin_test dspark_desc_test dspark_loader_test dspark_plan_test engine_adapter_dflash_test
  engine_adapter_test expert_fp_test flash_next_dflash_desc_test flash_next_dflash_loader_test gemm_sm_names_test
  gemm_sm_ref_test gemv_kind_test gpu_state_test gpu_state_unannotated_test gpu_state_unplanned_test greedy_tie_test
  hardware_pair_test inkling2_dflash_desc_test inkling2_ops_test inkling2_variant_names_test inkling_server_test int4_test
  json_test
  kernel_dir_test kolibri1_repack_test kolibri1_rope_test kolibri1_test kolibri_pf_ref_test
  kolibri_pf_variant_names_test kolibri_plan_test kolibri_ref_test kolibri_server_test kolibri_session_test
  kolibri_spec_plan_test kolibri_variant_names_test kv8_sim_test kv8_test kv_elastic_test kv_pool_test lm_head_funnel_test lm_head_int8_test
  lookup_in_dflash_test lookup_server_test loop_guard_test memory_plan_test metrics_test minja_ext_test model_desc_test
  moe_ref_test mtp_lookup_server_test mtp_server_test no_truncation_test openai_test pcie_link_test pf_moe_ref_test
  pipeline_args_test pool_plan_test prefix_cache_size_test prefix_cache_test prefix_disk_test prefix_server_test
  probe_offload_kernel_drift_test prompt_lookup_test protocol_test quant_test qwen3_test qwen35_test qwen38_dspine_desc_test
  qwen4_moe_dflash_desc_test qwen4exp_f32_judge_test qwen4exp_pf_ref_test qwen4exp_plan_test qwen4exp_ple_reader_test
  qwen4exp_ple_test qwen4exp_pool_names_test qwen4exp_ref_test qwen4exp_repack_test qwen4exp_snapshot_test qwen4exp_test
  qwen4exp_variant_names_test readme_cells_test ready_limits_server_test reconfigure_server_test replica_engine_test
  replica_lookup_server_test
  replica_server_test safetensors_test sampling_test scheduler_test served_bench_test session_lookup_test
  session_record_test session_store_build_test session_store_test spec_accept_test spec_judge_test step_k_test
  structured_output_test
  tap_mean_test template_inkling2_test template_kolibri_test toolcall_inkling2_test toolcall_kolibri_test
  toolcall_test trace_test tp_crossing_protocol_test tp_desc_test tp_plan_test tp_protocol_test tp_shapes_test tp_slice_test
  tp_wire_bf16_test trained_context_test update_check_test variant_names_test verify_attn_test verify_m8_names_test
  vram_bars_test weights_cache_test
  dflash_variant_names_test dspark_names_test flash_next_dflash_names_test inkling2_dflash_names_test
  qwen38_tp_names_test qwen4_moe_dflash_names_test qwen4exp_mtp_names_test qwen4exp_pf_variant_names_test
  hostile_image_test hostile_image_test_no_webp parallel_for_test
  image_test images_server_test images_test inkling_image_test inkling_vision_plan_test qwen4_vision_plan_test
  qwen_vision_plan_test vision_side_test cli_reject_serve_d1_vision cli_reject_serve_d1_request_timeout
  cli_reject_serve_qwen4_moe_vision_missing
  cli_reject_serve_qwen4exp_vision_missing cli_reject_serve_qwen4exp_vision_no_tower
  cli_reject_serve_qwen4exp_vision_on_no_tower
  cli_reject_serve_vision_max_pixels_off cli_reject_serve_vision_max_pixels_off_inkling
  cli_reject_serve_vision_min_pixels_above_given_max
  cli_reject_serve_vision_min_pixels_above_max cli_reject_serve_vision_min_pixels_inkling
  cli_reject_serve_vision_min_pixels_off cli_reject_serve_vision_min_pixels_zero
  cli_reject_serve_vision_no_tower_inkling)
# The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): Qwen3.8's one-card and tp plans in
# both forms and the CPU reference of the rotation and quantisation; the plan tests again as *_fp32_operands twins
# (B70_TEST_FP32_OPERANDS=1, tests/fp32_operands_env.h) - every model, mode, KV form and context they cover planned
# with the fp32 forms' terms.
add_executable(fp32_operands_plan_test runtime/fp32_operands_plan_test.cc)
target_include_directories(fp32_operands_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(fp32_operands_plan_test PRIVATE b70_plan b70_model)
add_test(NAME fp32_operands_plan_test COMMAND fp32_operands_plan_test)
add_test(NAME tp_plan_test_fp32_operands COMMAND tp_plan_test)
add_test(NAME qwen4exp_plan_test_fp32_operands COMMAND qwen4exp_plan_test)
set_tests_properties(tp_plan_test_fp32_operands qwen4exp_plan_test_fp32_operands
                     PROPERTIES ENVIRONMENT B70_TEST_FP32_OPERANDS=1)
set_tests_properties(qwen4exp_plan_test_fp32_operands PROPERTIES LABELS qwen4exp)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_tp_plan_test_fp32_operands COMMAND inkling2_tp_plan_test "${B70_INKLING_SNAPSHOT}")
  set_tests_properties(inkling2_tp_plan_test_fp32_operands PROPERTIES ENVIRONMENT B70_TEST_FP32_OPERANDS=1)
endif()
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2)
  add_test(NAME inkling2_pool_plan_test_fp32_operands
           COMMAND inkling2_pool_plan_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_DFLASH2}")
  add_test(NAME inkling2_plan_test_fp32_operands
           COMMAND inkling2_plan_test "${B70_INKLING_SNAPSHOT}" ${B70_INKLING_DFLASH2})
  set_tests_properties(inkling2_pool_plan_test_fp32_operands inkling2_plan_test_fp32_operands
                       PROPERTIES ENVIRONMENT B70_TEST_FP32_OPERANDS=1 LABELS inkling)
endif()
# ... and with every operand from bf16 rows (B70_FP32_OPS=none): the default plans each model's and mode's own set
add_test(NAME qwen4exp_plan_test_fp32_ops_none COMMAND qwen4exp_plan_test)
add_test(NAME tp_plan_test_fp32_ops_none COMMAND tp_plan_test)
add_test(NAME memory_plan_test_fp32_ops_none COMMAND memory_plan_test)
set_tests_properties(tp_plan_test_fp32_ops_none memory_plan_test_fp32_ops_none PROPERTIES ENVIRONMENT B70_FP32_OPS=none)
set_tests_properties(qwen4exp_plan_test_fp32_ops_none PROPERTIES ENVIRONMENT B70_FP32_OPS=none LABELS qwen4exp)
if(B70_INKLING_SNAPSHOT)
  add_test(NAME inkling2_tp_plan_test_fp32_ops_none COMMAND inkling2_tp_plan_test "${B70_INKLING_SNAPSHOT}")
  set_tests_properties(inkling2_tp_plan_test_fp32_ops_none PROPERTIES ENVIRONMENT B70_FP32_OPS=none)
endif()
if(B70_INKLING_SNAPSHOT AND B70_INKLING_DFLASH2)
  add_test(NAME inkling2_pool_plan_test_fp32_ops_none
           COMMAND inkling2_pool_plan_test "${B70_INKLING_SNAPSHOT}" "${B70_INKLING_DFLASH2}")
  add_test(NAME inkling2_plan_test_fp32_ops_none
           COMMAND inkling2_plan_test "${B70_INKLING_SNAPSHOT}" ${B70_INKLING_DFLASH2})
  set_tests_properties(inkling2_pool_plan_test_fp32_ops_none inkling2_plan_test_fp32_ops_none
                       PROPERTIES ENVIRONMENT B70_FP32_OPS=none LABELS inkling)
endif()
list(APPEND B70_HOST_TESTS fp32_operands_plan_test tp_plan_test_fp32_operands qwen4exp_plan_test_fp32_operands
     qwen4exp_plan_test_fp32_ops_none tp_plan_test_fp32_ops_none memory_plan_test_fp32_ops_none)
list(APPEND B70_HOST_TESTS cli_reject_serve_vision_text_image_token cli_reject_serve_vision_text_mrope)
list(APPEND B70_HOST_TESTS flash_split_rule_test spin_wait_test)
list(APPEND B70_HOST_TESTS audio_decode_test hostile_audio_test log_mel_test)
set(host_targets)
foreach(t IN LISTS B70_HOST_TESTS)
  get_test_property(${t} LABELS labels)
  if(NOT labels)
    set(labels)
  endif()
  list(APPEND labels host)
  set_tests_properties(${t} PROPERTIES LABELS "${labels}")
  if(TARGET ${t})
    list(APPEND host_targets ${t})
  endif()
endforeach()
# What the tests named otherwise run: the cli_* tests drive the shipped binaries, template_<model>_test template_test.
list(APPEND host_targets b70-decode b70-serve)
if(TARGET template_test)
  list(APPEND host_targets template_test)
endif()
list(REMOVE_DUPLICATES host_targets)
add_custom_target(host_tests)
add_dependencies(host_tests ${host_targets} probe_fused_small)   # probe_fused_small_cli_test (tools/probe) is a host test too

# Only when CI is set at configure time (GitHub Actions sets it; the workflow passes it into the container): a test that
# opens a device on a runner with no Level Zero GPU is reported skipped, not failed or aborted. ctest reads the error the
# device open prints (an escaped l0::Error, or the message a test's own catch writes). Elsewhere, such as the box, a
# wedged card or an unloaded driver fails the GPU tests.
if(DEFINED ENV{CI})
  get_directory_property(all_tests TESTS)
  set_tests_properties(${all_tests} PROPERTIES SKIP_REGULAR_EXPRESSION
    "zeInit\\(ZE_INIT_FLAG_GPU_ONLY\\) -> ZE_RESULT_ERROR_UNINITIALIZED|no GPU on Level Zero|no Level Zero driver")
endif()

# LFM3 (d1-Omni-2B's text model): the prompt pass's kernels against their host twins (GPU).
if(B70_LFM3)
  list(TRANSFORM B70_LFM3_KERNELS PREPEND kernel_ OUTPUT_VARIABLE LFM3_KERNEL_TARGETS)
  set(LFM3_GEMM_TARGETS kernel_pf_gemm_T0 kernel_pf_gemm_T1 kernel_pf_gemm_T0_SILU kernel_pf_gemm_small_A2_B2_S4
      kernel_pf_gemm_small_A4_B2_S4 kernel_pf_gemm_small_A2_B2_S4_SILU kernel_pf_gemm_small_A4_B2_S4_SILU)
  add_executable(lfm3_kernels_test kernels/lfm3_kernels_test.cc)
  target_include_directories(lfm3_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(lfm3_kernels_test PRIVATE b70_prefill_host b70_lfm3_model b70_l0)
  b70_target_kernel_dir(lfm3_kernels_test)
  add_dependencies(lfm3_kernels_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias_silu)
  add_test(NAME lfm3_kernels_test COMMAND lfm3_kernels_test)
  set_tests_properties(lfm3_kernels_test PROPERTIES LABELS "lfm3;prefill" TIMEOUT 1800)
endif()
if(B70_LFM3)
  # host only: d1-Omni-2B's descriptor, layouts, spans and device bytes
  add_executable(lfm3_plan_test runtime/lfm3_plan_test.cc)
  target_include_directories(lfm3_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(lfm3_plan_test PRIVATE b70_lfm3_runtime)
  add_test(NAME lfm3_plan_test COMMAND lfm3_plan_test)
  set_tests_properties(lfm3_plan_test PROPERTIES LABELS "lfm3;host")
  add_dependencies(host_tests lfm3_plan_test)   # defined after B70_HOST_TESTS: host_tests is made above
  # host only: the decision routes' prompts, packing and answers against d1's own host code, per model (the fixture
  # from tools/oracle/d1_decide_fixture.py; the snapshot's tokenizer and calibration files, skipped when absent)
  add_executable(d1_decide_test runtime/d1_decide_test.cc)
  target_include_directories(d1_decide_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_decide_test PRIVATE b70_lfm3_runtime)
  b70_hf_snapshot(B70_D1_2B_SNAPSHOT models--LiquidAI--d1-2B 8d1a2371d74692795ed438fef5c425f2978c80f0 "" PATH
    "d1-2B's snapshot (d1_decide_test)")
  b70_hf_snapshot(B70_D1_OMNI_SNAPSHOT models--LiquidAI--d1-Omni-2B a0b7ef8eb06a45718a171cf08ac774a5d34432b8 "" PATH
    "d1-Omni-2B's snapshot (d1_decide_test)")
  foreach(_d1 "d1-2B;${B70_D1_2B_SNAPSHOT}" "d1-Omni-2B;${B70_D1_OMNI_SNAPSHOT}")
    list(GET _d1 0 _name)
    list(GET _d1 1 _snapshot)
    add_test(NAME d1_decide_test_${_name}
             COMMAND d1_decide_test ${CMAKE_CURRENT_SOURCE_DIR}/runtime/d1_decide_${_name}.json ${_snapshot})
    set_tests_properties(d1_decide_test_${_name} PROPERTIES LABELS "lfm3;host" SKIP_RETURN_CODE 77)
  endforeach()
  add_dependencies(host_tests d1_decide_test)
  # card: d1-Omni-2B's audio encoder - its chunks, a clip's rows whatever came before, and the CPU reference's taps
  # (tools/oracle/d1_ref.py audio) under oracle-out/d1-omni-2b/audio when present; SKIP 77 without the snapshot
  add_executable(d1_audio_encoder_test runtime/d1_audio_encoder_test.cc)
  target_include_directories(d1_audio_encoder_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_encoder_test PRIVATE b70_lfm3_runtime)
  add_dependencies(d1_audio_encoder_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias
                   kernel_vis_epi_gelu_erf kernel_vis_epi_bias_silu)
  add_test(NAME d1_audio_encoder_test
           COMMAND d1_audio_encoder_test ${B70_D1_OMNI_SNAPSHOT} ${B70_ORACLE}/d1-omni-2b/audio)
  set_tests_properties(d1_audio_encoder_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  # card: b70-serve's d1 routes with audio over HTTP (cli/d1_serve.h) - the clip forms, the slots route's runs, the
  # refusals, the body limit, the live audio budget, the metrics; d1-2B refusing audio; SKIP 77 without the snapshot
  add_executable(d1_audio_server_test server/d1_audio_server_test.cc)
  target_include_directories(d1_audio_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_server_test PRIVATE b70_lfm3_runtime b70_server)
  add_dependencies(d1_audio_server_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_vis_epi_bias
                   kernel_vis_epi_gelu_erf kernel_vis_epi_bias_silu)
  add_test(NAME d1_audio_server_test COMMAND d1_audio_server_test ${B70_D1_OMNI_SNAPSHOT} ${B70_D1_2B_SNAPSHOT}
           ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(d1_audio_server_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
# host: the shapes the vision towers' kernels and the M-RoPE builds bake in (16 heads, the 2 x 2 merge walk,
# MROPE_H_END / MROPE_W_END), read from src/kernels against kernels::vision's mirror of them, and the checkpoint
# configs vision_desc refuses for them.
add_executable(vision_kernel_shapes_test vision/kernel_shapes_test.cc)
target_include_directories(vision_kernel_shapes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_kernel_shapes_test PRIVATE b70_vision_tower b70_l0)
add_test(NAME vision_kernel_shapes_test COMMAND vision_kernel_shapes_test ${CMAKE_SOURCE_DIR}/src/kernels)
set_tests_properties(vision_kernel_shapes_test PROPERTIES LABELS "vision;host")
add_dependencies(host_tests vision_kernel_shapes_test)   # defined after B70_HOST_TESTS: host_tests is made above

# ==== the Qwen vision tower of Qwen3.8-27B and Qwen3.8-Flash-Next (label vision) ==== (begin) ====
# qwen4_vision_test on the two other checkpoints that ship the tower (merger widths 5,120 and 2,560, read from their
# config.json) against transformers' own vision model of each (Qwen3_5VisionModel, Qwen4ExpVisionModel), the cases
# tools/oracle/qwen4_vision_ref.py writes under $B70_DATA/oracle-out/<qwen38|flash-next>-vision. SKIP 77 without the
# snapshot, the cases or a card.
add_test(NAME qwen38_vision_test COMMAND qwen4_vision_test "${B70_TEST_SNAPSHOT}" ${B70_ORACLE}/qwen38-vision)
add_test(NAME flash_next_vision_test COMMAND qwen4_vision_test "${B70_Q4EXP_SNAPSHOT}" ${B70_ORACLE}/flash-next-vision)
set_tests_properties(qwen38_vision_test flash_next_vision_test PROPERTIES LABELS "vision;checkpoint"
  SKIP_RETURN_CODE 77 TIMEOUT 1800)
# ==== the Qwen vision tower of Qwen3.8-27B and Qwen3.8-Flash-Next ==== (end) ====

# ==== --limit-mm-per-prompt (vLLM's flag) ==== (begin) ====
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  # the tower off, a kind of input the server does not read (at 0 it is taken: the value after it is then what is
  # refused), and a value that is no number of images
  b70_serve_reject(cli_reject_serve_limit_mm_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off --parallel 1
    --limit-mm-per-prompt "{\"image\": 4}"
    EXPECT "--limit-mm-per-prompt caps a request's images, and the vision tower is off: add --vision on")
  b70_serve_reject(cli_reject_serve_limit_mm_video ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off --parallel 1
    --vision on --limit-mm-per-prompt "{\"image\": 4, \"video\": 1}"
    EXPECT "--limit-mm-per-prompt: this server reads images only, not video")
  b70_serve_reject(cli_reject_serve_limit_mm_video_zero ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision on --limit-mm-per-prompt "{\"video\": 0, \"image\": -1}"
    EXPECT "--limit-mm-per-prompt: \"image\" expects a whole number of images, got -1")
  b70_serve_reject(cli_reject_serve_limit_mm_count ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off --parallel 1
    --vision on --limit-mm-per-prompt "{\"image\": -1}"
    EXPECT "--limit-mm-per-prompt: \"image\" expects a whole number of images, got -1")
endif()
# ==== --limit-mm-per-prompt (vLLM's flag) ==== (end) ====

add_executable(chrome_trace_test chrome_trace_test.cc)
target_include_directories(chrome_trace_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(chrome_trace_test PRIVATE b70_common)
add_test(NAME chrome_trace_test COMMAND chrome_trace_test)
set_tests_properties(chrome_trace_test PROPERTIES LABELS "host")
add_dependencies(host_tests chrome_trace_test)

add_executable(nvme_uring_test loader/nvme_uring_test.cc)
target_include_directories(nvme_uring_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(nvme_uring_test PRIVATE b70_loader)
add_test(NAME nvme_uring_test COMMAND nvme_uring_test)
set_tests_properties(nvme_uring_test PROPERTIES LABELS "host")
add_dependencies(host_tests nvme_uring_test)

# ==== Mistral 5 (NemoChonk) host & GPU tests ====
add_executable(mistral5_test mistral5_test.cc)
target_include_directories(mistral5_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mistral5_test PRIVATE b70_mistral5_loader b70_mistral5_model b70_cpu b70_common)
add_test(NAME mistral5_test COMMAND mistral5_test)
set_tests_properties(mistral5_test PROPERTIES LABELS "host")
add_dependencies(host_tests mistral5_test)

add_executable(mistral5_gpu_test mistral5_gpu_test.cc)
target_include_directories(mistral5_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mistral5_gpu_test PRIVATE b70_cpu b70_l0 b70_common)
b70_target_kernel_dir(mistral5_gpu_test)
add_dependencies(mistral5_gpu_test kernel_m5_gdp kernel_m5_moe kernel_m5_linear)
add_test(NAME mistral5_gpu_test COMMAND mistral5_gpu_test)

if(TARGET b70_tokenizer)
  add_executable(mistral5_inference_test mistral5_inference_test.cc)
  target_link_libraries(mistral5_inference_test PRIVATE b70_mistral5_runtime b70_tokenizer)
  b70_target_kernel_dir(mistral5_inference_test)
  add_dependencies(mistral5_inference_test kernel_m5_wide_res kernel_m5_gdp kernel_m5_dsa kernel_m5_moe kernel_m5_linear
                   kernel_m5_funnel_q2_M1 kernel_m5_funnel_q2_M2 kernel_m5_funnel_q2_M3 kernel_m5_funnel_q2_M4)
  add_test(NAME mistral5_inference_test COMMAND mistral5_inference_test)
  set_tests_properties(mistral5_inference_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
