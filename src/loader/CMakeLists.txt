# The loader turns a checkpoint into the canonical device buffers the
# kernels expect. It links b70_model because the model description (what linears
# exist, their fusion and shape) is the table it walks - docs/13-loader.md.
add_library(b70_loader STATIC snapshot.cc safetensors.cc quant.cc loader.cc lm_head_int8.cc lm_head_funnel.cc
            nvme_uring.cc
            trained_context.cc expert_fp.cc ab.cc weights_cache.cc)
find_package(Threads REQUIRED)
target_include_directories(b70_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_loader PUBLIC b70_l0 b70_model b70_cpu Threads::Threads)

# --- Kolibri-1 -------------------------------------------------------------------
# The Kolibri-1 loader, beside loader.cc (not touched): the host half
# (kolibri1_repack.cc, kolibri1_rope.cc - no Level Zero, run on any host by
# tests/loader/kolibri1_repack_test.cc) and the upload onto one or two devices (kolibri1_loader.cc).
add_library(b70_kolibri_loader STATIC kolibri1_repack.cc kolibri1_rope.cc kolibri1_loader.cc)
target_include_directories(b70_kolibri_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_kolibri_loader PUBLIC b70_loader b70_kolibri_model b70_l0)

# --- Qwen3.8-Flash-Next (qwen4_exp) -----------------------------------------------------
# The qwen4_exp loader, beside loader.cc and the Kolibri loader (neither touched): the host half
# (qwen4exp_repack.cc, qwen4exp_ple.cc - no Level Zero, run on any host by tests/loader/qwen4exp_repack_test.cc
# and qwen4exp_ple_test.cc), the PLE table's pinning into host USM (qwen4exp_ple_usm.cc, Level Zero: its own
# object so a host test that uses the hash or the file links no device call) and the upload onto one or two
# devices (qwen4exp_loader.cc). It links the host-only planner (b70_qwen4exp_plan): the load runs the plan and
# refuses what does not fit before the first allocation.
add_library(b70_qwen4exp_loader STATIC qwen4exp_repack.cc qwen4exp_tp_split.cc qwen4exp_ple.cc qwen4exp_ple_usm.cc
            qwen4exp_ple_reader.cc qwen4exp_loader.cc)
target_include_directories(b70_qwen4exp_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_loader PUBLIC b70_loader b70_qwen4exp_model b70_qwen4exp_plan b70_l0)
# the PLE row check's record names the engine version (qwen4exp_ple.cc)
target_compile_definitions(b70_qwen4exp_loader PRIVATE B70_VERSION="${PROJECT_VERSION}")

# --- the DFlash drafter ----------------------------------------------------------------
# Beside the target's loader (not touched): the host half (dflash_repack.cc - the checkpoint held to its config and
# names, every piece in its device form, no Level Zero: tests/loader/dflash_loader_test.cc runs it on any host) and
# the upload beside a loaded target (dflash_loader.cc: loader::load_drafter).
# + dflash_tp_split.cc - a TP card's half of every drafter linear, on the host.
add_library(b70_dflash_loader STATIC dflash_repack.cc dflash_loader.cc dflash_tp_split.cc flash_next_dflash.cc)
target_include_directories(b70_dflash_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_loader PUBLIC b70_loader b70_dflash_model b70_l0)


add_library(b70_inkling2_loader STATIC inkling2_loader.cc)
target_link_libraries(b70_inkling2_loader PUBLIC b70_loader b70_inkling2_model b70_dflash_loader)

# LFM3 (d1-Omni-2B's text model): the checkpoint's text tensors and their host layouts (lfm3_loader.h) - no Level Zero.
add_library(b70_lfm3_loader STATIC lfm3_loader.cc)
target_include_directories(b70_lfm3_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_lfm3_loader PUBLIC b70_loader b70_lfm3_model)

add_library(b70_qwen3_loader STATIC qwen3_repack.cc qwen3_loader.cc)
target_include_directories(b70_qwen3_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen3_loader PUBLIC b70_loader b70_qwen3_model b70_l0)

add_library(b70_mistral5_loader STATIC mistral5_loader.cc)
target_include_directories(b70_mistral5_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mistral5_loader PUBLIC b70_loader b70_mistral5_model b70_cpu b70_l0)
# --- Muse Glimmer 1.5 ---------------------------------------------------------------------
# The host half: the release's packed fractional_q4 tensors into the card's layouts (muse15_layout.h), no Level Zero,
# run on any host by tests/loader/muse15_repack_test.cc.
add_library(b70_muse_loader STATIC muse15_repack.cc)
target_include_directories(b70_muse_loader PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_muse_loader PUBLIC b70_loader b70_muse_model)
