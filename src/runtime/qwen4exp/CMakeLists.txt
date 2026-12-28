# Qwen3.8-Flash-Next's runtime, beside runtime::Engine and runtime/kolibri.
#
# b70_qwen4exp_plan: the weights' and the persistent state's sizes and the planner (--layers auto, --max-len auto)
# as device-free arithmetic (qwen4exp_sizes.cc) - host only, so
# tests/runtime/qwen4exp_plan_test.cc runs without a card. It reuses runtime::format_memory and the max_len grid
# from b70_plan, and the loader's byte formulas (header-only loader/qwen4exp_layout.h,
# loader/qwen4exp_ple_hash.h). The engine (b70_qwen4exp_runtime) is added here.
add_library(b70_qwen4exp_plan STATIC qwen4exp_sizes.cc)
target_include_directories(b70_qwen4exp_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
# the DFlash drafter's rows in the plan (runtime::dflash::sizes) beside the MTP head's.
target_link_libraries(b70_qwen4exp_plan PUBLIC b70_qwen4exp_model b70_plan b70_dflash_plan)

# b70_qwen4exp_runtime - the buffers, the capture and the decode loop on one or two devices (Level
# Zero). It links b70_runtime for pieces (runtime::CapturedStep, the tp links) and
# the loader (load_qwen4exp's parts, the PLE table in host USM).
add_library(b70_qwen4exp_runtime STATIC qwen4exp_buffers.cc qwen4exp_capture.cc qwen4exp_cpu_experts.cc qwen4exp_engine.cc
            qwen4exp_tp_engine.cc qwen4exp_ple_stage.cc)
target_include_directories(b70_qwen4exp_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_runtime PUBLIC b70_l0 b70_qwen4exp_loader b70_qwen4exp_plan b70_runtime b70_cpu)
b70_target_kernel_dir(b70_qwen4exp_runtime)

# Qwen3.8-Flash-Next's prefill (the chunk walk, gdn_chunk_q4, its scratch, and Qwen4ExpEngine::prefill's
# definitions) - its own archive. It runs the prefill path's Level Zero half (runtime::prefill::Context,
# KernelCache, gemm_l0, gdn.cc's scan selector).
add_library(b70_qwen4exp_prefill STATIC qwen4exp_prefill.cc qwen4exp_host_prefill.cc qwen4exp_prefill_gdn.cc qwen4exp_prefill_engine.cc
            qwen4exp_tp_prefill.cc)
target_include_directories(b70_qwen4exp_prefill PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_prefill PUBLIC b70_qwen4exp_runtime b70_prefill_host)
# The engine calls back into it (Qwen4ExpEngine::claim / lend_idle around every step, the drafter projection's
# profile timer), so every target that links the engine links both: CMake repeats a static cycle on the link line.
target_link_libraries(b70_qwen4exp_runtime PUBLIC b70_qwen4exp_prefill)
b70_target_kernel_dir(b70_qwen4exp_prefill)
