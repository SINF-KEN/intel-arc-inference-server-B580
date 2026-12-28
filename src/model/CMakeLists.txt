# The model description as data - no device, no I/O, no library dependency.
# capture code walks this table. The one header it borrows is
# `loader/small_layout.h`, a code-free set of block offsets shared with the
# loader and the kernels so the small-tensor table's destination
# offsets have exactly one definition; it adds no link dependency.
add_library(b70_model STATIC qwen35.cc model_desc.cc)
target_include_directories(b70_model PUBLIC ${CMAKE_SOURCE_DIR}/src)

# --- Kolibri-1 -----------------------------------------------------------------
# Kolibri-1 as data, BESIDE qwen3_5: its own table, sharing GemvShape /
# WeightKind / Fuse from qwen35.h. Host only.
add_library(b70_kolibri_model STATIC kolibri1.cc)
target_include_directories(b70_kolibri_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_kolibri_model PUBLIC b70_model)

# --- Qwen3.8-Flash-Next (qwen4_exp) ----------------------------------------------------
# The family as data, BESIDE qwen3_5 and Kolibri: its own table, sharing GemvShape /
# WeightKind / Fuse from qwen35.h. Host only.
add_library(b70_qwen4exp_model STATIC qwen4exp.cc)
target_include_directories(b70_qwen4exp_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen4exp_model PUBLIC b70_model)

# --- the DFlash / DFlash 2 drafter -----------------------------------------
# The drafter's config as data and its checks against the target it drafts for (model/dflash.h). Host only.
add_library(b70_dflash_model STATIC dflash.cc)
target_include_directories(b70_dflash_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_model PUBLIC b70_model)

add_library(b70_inkling2_model STATIC inkling2.cc)
target_link_libraries(b70_inkling2_model PUBLIC b70_model)

add_library(b70_qwen3_model STATIC qwen3.cc)
target_include_directories(b70_qwen3_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_qwen3_model PUBLIC b70_model)

# --- Muse Glimmer 1.5 ------------------------------------------------------------
# The text model as data (model/muse15.h): the release's config.json and qat_quantization_spec.json held to it. Host only.
add_library(b70_muse_model STATIC muse15.cc)
target_include_directories(b70_muse_model PUBLIC ${CMAKE_SOURCE_DIR}/src)

# Static reflection (P2996, common/json_reflect.h): Qwen3.8, Kolibri, Flash-Next, Inkling 2 Mini and Muse Glimmer 1.5
# hold config.json to their descriptors, the DFlash drafter reads its widths into its own.
foreach(_t b70_model b70_kolibri_model b70_qwen4exp_model b70_inkling2_model b70_muse_model b70_dflash_model)
  target_compile_options(${_t} PRIVATE -freflection)
endforeach()

# --- LFM3 (d1-Omni-2B's text model) ------------------------------------------------
add_library(b70_lfm3_model STATIC lfm3.cc)
target_include_directories(b70_lfm3_model PUBLIC ${CMAKE_SOURCE_DIR}/src)

# --- Mistral 5 (NemoChonk) ---------------------------------------------------------
add_library(b70_mistral5_model STATIC mistral5.cc)
target_include_directories(b70_mistral5_model PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_mistral5_model PUBLIC b70_common)
