# The product binary: `b70-decode`. It is runtime::Engine plus
# argument parsing - no logic of its own - so it links exactly what the engine
# needs and nothing more.
#
# Unlike the tests, which name the handful of variants they bind so a missing
# .bin fails fast and legibly, the CLI depends on every compiled kernel
# (the pattern tools/probe/CMakeLists.txt uses for probe_gemv): it is the whole
# product, it must be rebuilt whenever any kernel changes, and a list here
# would be a third copy of runtime::build's variant set to keep in step.
#
# `--prefill-length` makes the CLI the one product binary that reaches
# `Engine::prefill`, which lives in b70_prefill_host (every prefill GEMM is on
# the Level Zero list). The decode list is untouched: nothing here
# changes runtime::build's 774 launches or its 19 modules.
add_executable(b70-decode b70_decode.cc)
target_include_directories(b70-decode PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70-decode PRIVATE b70_runtime b70_loader b70_model b70_l0 b70_prefill_host b70_inkling2_runtime b70_lfm3_runtime)
b70_target_kernel_dir(b70-decode)
get_property(ALL_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
# BUILDSYSTEM_TARGETS is per-directory and does not recurse, so the prefill
# kernels (a subdirectory) need naming as well - same rule as
# above, one line rather than a list to keep in step.
get_property(PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(b70-decode ${ALL_KERNELS} ${PF_KERNELS})

if(B70_TOKENIZER_ENABLED)
  add_executable(b70-serve b70_serve.cc)
  target_include_directories(b70-serve PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-serve PRIVATE b70_runtime b70_loader b70_model b70_l0 b70_tokenizer b70_server b70_prefill_host b70_lfm3_runtime)
  b70_target_kernel_dir(b70-serve)
  add_dependencies(b70-serve ${ALL_KERNELS} ${PF_KERNELS})
  # b70-lookup: the session store of one model (status, add-tree, drop-tree, rebuild, forget).
  add_executable(b70-lookup b70_lookup.cc)
  target_include_directories(b70-lookup PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-lookup PRIVATE b70_loader b70_tokenizer b70_server)
endif()

# --spec dflash (runtime::dflash::DFlashDrafter beside runtime::Engine).
target_link_libraries(b70-decode PRIVATE b70_dflash_runtime)
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_dflash_runtime)
endif()
# b70-decode --spec mtp runs b70-serve's per-request policy (server::AdaptiveK, host
# code in b70_server).
target_link_libraries(b70-decode PRIVATE b70_server)
# and Qwen3.8-Flash-Next's engine (runtime/qwen4exp, src/cli/qwen4exp_decode.h), dispatched on model_type;
# b70-serve refuses it before the device (b70-serve serves it now): the loader's model_type check only.
target_link_libraries(b70-decode PRIVATE b70_qwen4exp_runtime)
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_qwen4exp_loader)
endif()
# and Qwen3.8-Flash-Next's prefill (b70_qwen4exp_prefill: Qwen4ExpEngine::prefill, its walk and scratch).
target_link_libraries(b70-decode PRIVATE b70_qwen4exp_prefill)
# b70-serve serves Qwen3.8-Flash-Next (src/cli/qwen4exp_serve.h; runtime::qwen4exp::Qwen4ExpEngine behind
# cli::pp::PipelineEngineAdapterT, whose prefill every request runs). Appended, as the lines above.
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill)
endif()

# b70-serve serves Inkling 2 Mini (src/cli/inkling2_serve.h over runtime::inkling2::Engine).
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_inkling2_runtime)
endif()

# Qwen3-8B (Qwen3ForCausalLM, e.g. Goedel-Prover-V2-8B)
target_link_libraries(b70-decode PRIVATE b70_qwen3_runtime)
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_qwen3_runtime)
endif()

# Mistral 5 (NemoChonk)
target_link_libraries(b70-decode PRIVATE b70_mistral5_runtime)
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_mistral5_runtime)
  add_executable(b70-mistral5 b70_mistral5.cc)
  target_include_directories(b70-mistral5 PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(b70-mistral5 PRIVATE b70_mistral5_runtime b70_tokenizer b70_l0)
  b70_target_kernel_dir(b70-mistral5)
  add_dependencies(b70-mistral5 kernel_m5_wide_res kernel_m5_gdp kernel_m5_dsa kernel_m5_moe kernel_m5_linear
                   kernel_m5_funnel_q2_M1 kernel_m5_funnel_q2_M2 kernel_m5_funnel_q2_M3 kernel_m5_funnel_q2_M4)
endif()

# and image input (src/cli/vision_side.h, inkling_vision_side.h): the host preprocess (b70_vision) and the tower on
# card 0.
if(TARGET b70-serve)
  target_link_libraries(b70-serve PRIVATE b70_vision b70_vision_tower)
  add_dependencies(b70-serve ${B70_VISION_KERNELS})
endif()

# Static reflection (P2996 + P3394 annotations, cli/flags.h): each binary's flags are one struct.
target_compile_options(b70-decode PRIVATE -freflection)
if(TARGET b70-serve)
  target_compile_options(b70-serve PRIVATE -freflection)
endif()
