# The decode step's runtime state: the shared control block and every device
# allocation the captured list touches besides the weights (buffers.cc), plus
# the capture itself (capture.cc) - the one place every kernel of the decode step is
# bound to those allocations and to weights, in order.
# It links b70_model because the buffer sizes and the capture's walk are the
# model table's shapes and constants, b70_loader because the capture binds
# `loader::LoadedModel`'s device weights, and b70_l0 because the allocations
# and the command list are Level Zero ones. b70_target_kernel_dir supplies
# B70_KERNEL_DIR, which kernels/kernels.h needs to name a variant's binary.
#
# engine.cc is the decode loop that owns a capture: ingestion, greedy
# generation, reset and the max_len precondition. It adds no dependency - the
# Engine is the three files above wired to a queue and a fence.
#
# max_len auto: every buffer size as device-free arithmetic
# (buffer_sizes.cc) and the planner that adds them up (memory_plan.cc), in their own
# archive with no Level Zero dependency - the allocations in buffers.cc and the plan
# are the same functions, and the planner's test runs on any host.
add_library(b70_plan STATIC buffer_sizes.cc memory_plan.cc pipeline_plan.cc
            tp_plan.cc                  # a tensor-parallel card's plan
            vram_bars.cc)               # the startup log's VRAM chart per card
target_include_directories(b70_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_plan PUBLIC b70_model)

# The moves of a draft tree's kept path, for every model's engine.
add_library(b70_row_moves STATIC row_moves.cc)
target_include_directories(b70_row_moves PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_row_moves PUBLIC b70_l0)
b70_target_kernel_dir(b70_row_moves)

add_library(b70_runtime STATIC buffers.cc capture.cc engine.cc
            kept_paths.cc tp_engine.cc tp_names.cc)   # tensor parallel decode
target_include_directories(b70_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_runtime PUBLIC b70_l0 b70_row_moves b70_model b70_loader b70_plan)
b70_target_kernel_dir(b70_runtime)

# The prefill path's host half - its own archive, so a decode-only target that links
# b70_runtime links nothing of the prefill walk.
add_subdirectory(prefill)

# The vision towers (the Qwen family's image encoder and Inkling 2 Mini's) - their own directory.
add_subdirectory(vision)

# Kolibri-1's runtime (KolibriEngine, its capture and its planner) - its own directory.
add_subdirectory(kolibri)

# Qwen3-8B's runtime (Qwen3Engine, its capture, prefill, and planner) - its own directory.
add_subdirectory(qwen3)

# Mistral 5 (NemoChonk) runtime (Mistral5Engine, hybrid GPU + AVX-512 MoE).
add_subdirectory(mistral5)

# Qwen3.8-Flash-Next's planner (its engine is in this directory too) - its own directory.
add_subdirectory(qwen4exp)

# Muse Glimmer 1.5's decode on one card (runtime::muse::MuseEngine) - its own directory.
add_subdirectory(muse)

# the DFlash drafter's buffers, planner term and its two captured lists (draft, projection) - its own
# directory, beside the engines it serves (runtime::Engine wires it in).
add_subdirectory(dflash)

# d1-Omni-2B's one pass (LFM3's text model) on one card: runtime::lfm3::Pass over the prompt pass's kernels, its audio
# encoder (runtime::lfm3::AudioEncoder), and the host side of the decision routes (runtime::lfm3::Decider: prompts,
# packing, readouts, written values, clips).
add_library(b70_lfm3_runtime STATIC lfm3/lfm3_pass.cc lfm3/audio_encoder.cc lfm3/decide.cc lfm3/written.cc)
target_include_directories(b70_lfm3_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_lfm3_runtime PUBLIC b70_lfm3_loader b70_prefill_host b70_l0 b70_tokenizer b70_third_party_json
                      b70_audio)
b70_target_kernel_dir(b70_lfm3_runtime)

add_library(b70_inkling2_plan STATIC inkling2/inkling2_sizes.cc inkling2/inkling2_prefill.cc
            inkling2/inkling2_tp_split.cc)
target_link_libraries(b70_inkling2_plan PUBLIC b70_plan b70_inkling2_loader b70_dflash_plan)

add_library(b70_inkling2_buffers STATIC inkling2/inkling2_buffers.cc)
target_link_libraries(b70_inkling2_buffers PUBLIC b70_inkling2_plan b70_l0)

add_library(b70_inkling2_runtime STATIC inkling2/inkling2_engine.cc inkling2/inkling2_prefill_engine.cc
            inkling2/inkling2_snapshot.cc inkling2/inkling2_tp_engine.cc
            inkling2/inkling2_tp_prefill.cc)
target_link_libraries(b70_inkling2_runtime PUBLIC b70_inkling2_buffers PRIVATE b70_dflash_loader)
b70_target_kernel_dir(b70_inkling2_runtime)
