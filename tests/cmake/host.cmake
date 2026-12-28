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
  cli_reject_serve_spec_value cli_reject_serve_vision_device_alone cli_reject_serve_sidecar_without_vision
  cli_reject_tg_with_ids cli_reject_tp_profile
  cli_reject_tp_spec cli_reject_turbo_unknown cli_reject_unknown_flag cli_serve_help
  contract_loop_lint contract_loop_test copy_chunks_test
  cpu_expert_q4_test cpu_expert_test ct_loader_test dequant_fixture_test dflash_accept_test
  dflash_engine_accept_oracle_test dflash_engine_host_test dflash_head_test dflash_loader_test
  dflash_lookup_server_test dflash_plan_test dflash_prefix_test dflash_ref_test dflash_rows_test
  dflash_sampled_slots_rows_test dflash_sampled_slots_behind1_test dflash_sampled_slots_behind2_test
  dflash_sampled_slots_behind3_test dflash_sampled_slots_planned1_test dflash_sampled_slots_planned2_test
  dflash_sampled_slots_planned3_test dflash_sampled_slots_scheduler_tp_test dflash_sampled_slots_scheduler_one_test
  draft_pass_test
  dflash_scheduler_test
  dflash_tp_split_test drafter_origin_test dspark_desc_test dspark_loader_test dspark_plan_test engine_adapter_dflash_test
  engine_adapter_test engine_features_test prompt_calls_test round_planner_test round_ways_test
  expert_fp_test flash_next_dflash_desc_test flash_next_dflash_loader_test gemm_sm_names_test
  gemm_sm_ref_test gemv_kind_test gpu_state_test gpu_state_unannotated_test gpu_state_unplanned_test greedy_tie_test
  group_args_test
  hardware_pair_test ids_before_bench_test in_flight_test inkling2_dflash_desc_test inkling2_ops_test
  inkling2_slots_test inkling2_variant_names_test
  inkling_server_test int4_test json_test
  kernel_dir_test kolibri1_repack_test kolibri1_rope_test kolibri1_test kolibri_pf_ref_test
  kolibri_pf_variant_names_test kolibri_plan_test kolibri_ref_test kolibri_server_test kolibri_session_test
  kolibri_spec_plan_test kolibri_variant_names_test kv8_sim_test kv8_test kv_component_test kv_elastic_test
  kv_pool_model_test kv_pool_test lm_head_int8_test
  lookup_in_dflash_test lookup_server_test loop_guard_test memory_plan_test metrics_test minja_ext_test model_desc_test
  moe_ref_test mtp_lookup_server_test mtp_server_test muse15_repack_test muse15_test muse_fq4_fixture_test
  muse_plan_test muse_rounds_test muse_tree_reach_test muse_server_test muse15_tokenizer_test template_muse15_test
  no_truncation_test openai_test chat_history_test grammar_bounds_test
  pcie_link_test pf_moe_ref_test
  pipeline_args_test pool_plan_test prefix_cache_size_test prefix_cache_test prefix_disk_test prefix_server_test
  probe_offload_kernel_drift_test prompt_lookup_test protocol_test quant_test qwen3_test qwen35_test qwen38_dspine_desc_test
  qwen4_moe_dflash_desc_test qwen4exp_f32_judge_test qwen4exp_pf_ref_test qwen4exp_plan_test qwen4exp_ple_reader_test
  qwen4exp_ple_stage_test qwen4exp_ple_test qwen4exp_pool_names_test qwen4exp_ref_test qwen4exp_repack_test
  qwen4exp_snapshot_test qwen4exp_test
  qwen4exp_variant_names_test readme_cells_test ready_limits_server_test reconfigure_server_test replica_engine_test
  replica_lookup_server_test
  replica_server_test round_parts_test safetensors_test sampling_test scheduler_test served_bench_test session_lookup_test side_thread_test
  session_record_test session_store_build_test session_store_test spec_accept_test spec_judge_test step_k_test
  structured_output_test
  tap_mean_test tap_staging_test template_inkling2_test template_kolibri_test toolcall_inkling2_test toolcall_kolibri_test
  toolcall_test trace_test tp_crossing_protocol_test tp_desc_test tp_plan_test tp_protocol_test tp_shapes_test tp_slice_test
  tp_wire_bf16_test trained_context_test update_check_test variant_names_test verify_attn_test verify_m8_names_test
  vram_bars_test vision_protocol_test vision_sidecar_test vision_spawn_test weights_cache_test
  dflash_variant_names_test dspark_names_test flash_next_dflash_names_test inkling2_dflash_names_test
  qwen38_tp_names_test qwen4_moe_dflash_names_test qwen4exp_mtp_names_test qwen4exp_pf_variant_names_test
  hostile_image_test hostile_image_test_no_webp parallel_for_test
  image_test images_server_test images_test images_allocation_test inkling_image_test muse_image_test
  inkling_vision_plan_test muse_vision_plan_test qwen4_vision_plan_test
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
b70_unit_test(fp32_operands_plan_test runtime/fp32_operands_plan_test.cc b70_plan b70_model)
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
list(APPEND B70_HOST_TESTS flash_split_rule_test)
if(TARGET gdn_intra_names_test)
  list(APPEND B70_HOST_TESTS gdn_intra_names_test)
endif()
list(APPEND B70_HOST_TESTS audio_decode_test hostile_audio_test log_mel_test)
list(APPEND B70_HOST_TESTS spin_wait_test lm_head_funnel_test reasoning_memory_test chrome_trace_test nvme_uring_test
     benchy_n_test chrome_trace_analyze_test commit_range_test mistral5_test)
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
# What the tests named otherwise run: the cli_* tests drive the shipped binaries, template_<model>_test template_test,
# dflash_sampled_slots_<part>_test dflash_sampled_slots_test.
list(APPEND host_targets b70-decode b70-serve b70-visiond dflash_sampled_slots_test)
if(TARGET template_test)
  list(APPEND host_targets template_test)
endif()
list(APPEND host_targets vision_kernel_shapes_test)
if(B70_LFM3)
  list(APPEND host_targets lfm3_plan_test d1_decide_test)
endif()
list(REMOVE_DUPLICATES host_targets)
add_custom_target(host_tests)
add_dependencies(host_tests ${host_targets} probe_fused_small)   # probe_fused_small_cli_test (tools/probe) is a host test too
