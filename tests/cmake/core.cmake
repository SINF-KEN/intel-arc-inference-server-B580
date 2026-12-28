# common::parallel_for: every index once, a thread the system cannot start done without (pthread_create stood in
# for), a ThreadBudget shared by several calls never exceeded. No device.
b70_unit_test(parallel_for_test common/parallel_for_test.cc ${CMAKE_DL_LIBS})

b70_unit_test(json_test common/json_test.cc)

# the int8 KV cache's rotkv arithmetic on the host (src/common/kv8.h) - the
# probe's signs, binary16 RNE, the rotation and the quantiser. No device.
b70_unit_test(kv8_test common/kv8_test.cc)
# ... and the f32 judges' simulation of it (tools/oracle/int8_sim.py kv8_*, qwen_forced.py --kv8) against kv8.h bit
# for bit on tools/oracle/kv8_sim_fixture.py's rows. No device.
add_executable(kv8_sim_test common/kv8_sim_test.cc)
target_include_directories(kv8_sim_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv8_sim_test PRIVATE b70_loader)
add_test(NAME kv8_sim_test COMMAND kv8_sim_test ${CMAKE_CURRENT_SOURCE_DIR}/loader/kv8_sim_fixture.safetensors)

# Fix round A: the pieces a large host <-> device copy is cut into (src/common/copy_chunks.h). No device.
b70_unit_test(copy_chunks_test common/copy_chunks_test.cc)

# GCC 16.2 drops a contract_assert that is a loop's whole body: the std::all_of form the tree uses dies on a bad
# element, and the lone form's behaviour is pinned per compiler (tests/common/contract_loop_test.cc). No device.
# TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form.
b70_unit_test(contract_loop_test common/contract_loop_test.cc)
# ... and the tree kept free of the pattern: no loop in src/, tests/ or tools/ whose body is one contract_assert.
# TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and drop the lint with the folds.
add_test(NAME contract_loop_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/contract_loop_lint.py
  ${CMAKE_SOURCE_DIR})

b70_unit_test(safetensors_test loader/safetensors_test.cc b70_loader)

# the int8 lm_head's host quantisation, on synthetic rows.
b70_unit_test(lm_head_int8_test loader/lm_head_int8_test.cc b70_loader)

# 2-bit Lloyd-Max funnel lm_head quantiser and CPU Stage-2 exact int8 rescorer.
b70_unit_test(lm_head_funnel_test loader/lm_head_funnel_test.cc b70_loader b70_cpu)

b70_unit_test(quant_test loader/quant_test.cc b70_loader)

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

# Muse Glimmer 1.5's numerics on the host (common/fq4.h) against tools/oracle/muse_fixture.py's own outputs: the
# packed fractional_q4 dequant, the per-token int8 activation codes and the 4-bit K/V round trip, bit for bit.
add_executable(muse_fq4_fixture_test loader/muse_fq4_fixture_test.cc)
target_include_directories(muse_fq4_fixture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_fq4_fixture_test PRIVATE b70_loader)
add_test(NAME muse_fq4_fixture_test COMMAND muse_fq4_fixture_test ${CMAKE_SOURCE_DIR}/tests/loader/muse_fq4_fixture.safetensors)
set_tests_properties(muse_fq4_fixture_test PROPERTIES LABELS muse)
# model::Muse15Desc against the release's config.json and qat_quantization_spec.json (tests/model/muse15/).
add_executable(muse15_test model/muse15_test.cc)
target_include_directories(muse15_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse15_test PRIVATE b70_muse_model)
add_test(NAME muse15_test COMMAND muse15_test ${CMAKE_SOURCE_DIR}/tests/model/muse15)
set_tests_properties(muse15_test PROPERTIES LABELS muse)
# The loader's host half on a synthetic checkpoint in the release's naming: both weight forms bit for bit.
b70_unit_test(muse15_repack_test loader/muse15_repack_test.cc b70_muse_loader)
set_tests_properties(muse15_repack_test PROPERTIES LABELS muse)

# the GDN a||b in the checkpoint's form (loader/ab.h) - the int4 checkpoint's
# a||b repacked exactly with its zero padding, its bf16 prefill copy, the bf16 row
# untouched - on a fixture the test writes at a 2048-wide a/b shape. Host only.
b70_unit_test(ab_int4_test loader/ab_int4_test.cc b70_loader)

# config.json's max_position_embeddings (text_config or top level), the
# bound of --max-len. Host only; inline JSON.
# b70-serve --prefix-cache-gb auto: host-only, the size rule over /proc/meminfo text.
# a drafter's origin on its startup line and the newer drafter named for an outdated one (cli/drafter_origin.h)
b70_unit_test(drafter_origin_test cli/drafter_origin_test.cc b70_loader)
b70_unit_test(prefix_cache_size_test cli/prefix_cache_size_test.cc)

b70_unit_test(trained_context_test loader/trained_context_test.cc b70_loader)

# --weights-cache keeps one entry a checkpoint and layout (host only).
b70_unit_test(weights_cache_test loader/weights_cache_test.cc b70_loader)

b70_unit_test(qwen35_test model/qwen35_test.cc b70_model)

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
b70_unit_test(buffers_test runtime/buffers_test.cc b70_runtime b70_l0 b70_model)

# max_len auto: the memory planner on the host - buffers_test's table
# from the size functions alone, the 128k line, max_len_that_fits's
# contract. No device, no checkpoint.
b70_unit_test(memory_plan_test runtime/memory_plan_test.cc b70_plan)
# The startup log's VRAM chart (runtime/vram_bars.h), host only: 64 cells, free stretches, shades, wrap, ASCII.
b70_unit_test(vram_bars_test runtime/vram_bars_test.cc b70_plan)
# the batching probe's row table, its rules and the layouts' memory (runtime/batch_rows.h), host only.
b70_unit_test(batch_rows_test runtime/batch_rows_test.cc b70_plan)

# the planner's sequences of one card (plan_pool, pool_that_fits), host only.
b70_unit_test(pool_plan_test runtime/pool_plan_test.cc b70_plan)
# the rows Qwen3.8's lists of draft trees read and write, worked out without a card
b70_unit_test(qwen38_tree_reach_test runtime/qwen38_tree_reach_test.cc b70_runtime b70_dflash_plan)
# the slots' KV page allocator (runtime/kv_pool.h), host only.
b70_unit_test(kv_pool_test runtime/kv_pool_test.cc b70_plan)
# the same allocator against a model of it: take, release with kept pages, share, make_private, grow and shrink in
# one random sequence.
b70_unit_test(kv_pool_model_test runtime/kv_pool_model_test.cc b70_plan)
# the KV page pool's growth into the expert cache (runtime/kv_elastic.h) over a mock of the driver's virtual memory.
b70_unit_test(kv_elastic_test runtime/kv_elastic_test.cc)

add_executable(chrome_trace_test common/chrome_trace_test.cc)
target_include_directories(chrome_trace_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(chrome_trace_test PRIVATE b70_common)
add_test(NAME chrome_trace_test COMMAND chrome_trace_test)

add_executable(nvme_uring_test loader/nvme_uring_test.cc)
target_include_directories(nvme_uring_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(nvme_uring_test PRIVATE b70_loader)
add_test(NAME nvme_uring_test COMMAND nvme_uring_test)
