# Kolibri-1's runtime, beside runtime::Engine (KolibriEngine and
# its capture; the qwen3_5 path is untouched).
#
# b70_kolibri_plan: the allocations' sizes and the planner as device-free arithmetic (kolibri_sizes.cc) - host only,
# so tests/runtime/kolibri_plan_test.cc runs without a card. It reuses runtime::format_memory and the max_len grid from
# b70_plan, and the loader's byte formulas (header-only loader/kolibri1_layout.h).
add_library(b70_kolibri_plan STATIC kolibri_sizes.cc)
target_include_directories(b70_kolibri_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_kolibri_plan PUBLIC b70_kolibri_model b70_plan)

# b70_kolibri_runtime: the buffers, the capture and the decode loop on one card - Level Zero.
# It links b70_runtime for pieces (runtime::CapturedStep, PipelineOptions).
add_library(b70_kolibri_runtime STATIC kolibri_buffers.cc kolibri_capture.cc kolibri_engine.cc)
target_include_directories(b70_kolibri_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_kolibri_runtime PUBLIC b70_l0 b70_kolibri_loader b70_kolibri_plan b70_runtime)
b70_target_kernel_dir(b70_kolibri_runtime)

# Kolibri-1's prefill (the chunk walk, its scratch, and KolibriEngine::prefill's definitions) -
# its own archive beside b70_kolibri_runtime: a target that never prefills Kolibri links
# what it always linked. It runs the prefill path's Level Zero half (runtime::prefill::Context,
# KernelCache, gemm_l0).
add_library(b70_kolibri_prefill STATIC kolibri_prefill.cc kolibri_prefill_engine.cc)
target_include_directories(b70_kolibri_prefill PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_kolibri_prefill PUBLIC b70_kolibri_runtime b70_prefill_host)
b70_target_kernel_dir(b70_kolibri_prefill)
