# Each test is add_executable + b70_target_kernel_dir + add_test. No framework:
# tests/check.h exits non-zero on the first failed CHECK. The exception is the
# `b70_cli_reject` block at the bottom, which has no source file of its own: it
# drives the shipped `b70-decode` binary and asserts its exit code.

# no card: a command list goes to a queue again only once its last submission was waited for (l0/in_flight.h).
add_executable(in_flight_test l0/in_flight_test.cc)
target_include_directories(in_flight_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME in_flight_test COMMAND in_flight_test)
# no card: the Level Zero driver that is not there (l0/ze_null.h). Its objects define the Level Zero functions, so a
# test that links ze_null runs the engine's own code against it and reads back what was asked of the cards.
add_library(ze_null OBJECT l0/ze_null.cc)
target_include_directories(ze_null PUBLIC ${CMAKE_SOURCE_DIR}/tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(ze_null PUBLIC PkgConfig::ZE)
# the same functions as a shared library, for a program that runs on it unchanged (LD_PRELOAD, l0/ze_null.h)
add_library(ze_null_preload SHARED l0/ze_null.cc l0/ze_null_preload.cc)
target_include_directories(ze_null_preload PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(ze_null_preload PRIVATE ZE_NULL_PRELOAD)
# its libraries alone: the program it is loaded into brings the contract handler, whose object is no shared library's
set_target_properties(ze_null_preload PROPERTIES LINK_LIBRARIES PkgConfig::ZE)
add_executable(ze_null_test l0/ze_null_test.cc)
target_include_directories(ze_null_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ze_null_test PRIVATE ze_null b70_l0)
add_test(NAME ze_null_test COMMAND ze_null_test)
add_executable(ze_null_cards_test l0/ze_null_cards_test.cc)
target_include_directories(ze_null_cards_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ze_null_cards_test PRIVATE ze_null b70_l0)
add_test(NAME ze_null_cards_test COMMAND ze_null_cards_test)
# card memory that is written once, compared with what was written (l0/written_once.h)
add_executable(written_once_test l0/written_once_test.cc)
target_include_directories(written_once_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(written_once_test PRIVATE ze_null b70_mqb_experts b70_l0)
add_test(NAME written_once_test COMMAND written_once_test)

# the one loader (mqb/loader): every packer's form read back, and a small model's table on the driver that is not there
add_executable(loader_forms_test mqb/loader/forms_test.cc)
add_executable(loader_table_test mqb/loader/table_test.cc)
target_link_libraries(loader_table_test PRIVATE ze_null)
foreach(_t loader_forms_test loader_table_test)
  target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(${_t} PRIVATE b70_mqb_loader)
  add_test(NAME ${_t} COMMAND ${_t})
endforeach()
# no card: the fiber's Mailbox for copies of 1, 2, 4 and 8 cards: a landing for every ordered pair of cards,
# no two ends on the same bytes, the bytes the plan gives, a card's failure words reported, read and zeroed.
add_executable(ubers_meer_mailbox_test mqb/fiber/ubers_meer_mailbox_test.cc)
target_include_directories(ubers_meer_mailbox_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ubers_meer_mailbox_test PRIVATE ze_null b70_l0 b70_model)
add_test(NAME ubers_meer_mailbox_test COMMAND ubers_meer_mailbox_test)
# a small model that plugs into model::ModelFamily like a real one, on the driver that is not there: a component's test
# links small_family and finds it behind the registry (tests/model/small_family/small_family.h)
add_library(small_family OBJECT model/small_family/small_family.cc model/small_family/small_kernels.cc
            model/small_family/small_experts.cc
            model/small_family/small_media.cc model/small_family/small_registry.cc)
target_include_directories(small_family PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_family PUBLIC b70_l0 b70_model b70_mqb_chat b70_mqb_expert_layer)
add_executable(small_family_test model/small_family_test.cc)
target_include_directories(small_family_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_family_test PRIVATE small_family ze_null b70_mqb_engine_card)
add_test(NAME small_family_test COMMAND small_family_test)
add_executable(small_family_prompt_test model/small_family_prompt_test.cc)
target_include_directories(small_family_prompt_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_family_prompt_test PRIVATE small_family ze_null b70_mqb_engine_card b70_mqb_prefill)
add_test(NAME small_family_prompt_test COMMAND small_family_prompt_test)
# ... and through the card engine and the conductor, as the rounds drive them.
add_executable(small_family_conductor_test model/small_family_conductor_test.cc)
target_include_directories(small_family_conductor_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_family_conductor_test PRIVATE small_family ze_null b70_mqb_engine_sides)
add_test(NAME small_family_conductor_test COMMAND small_family_conductor_test)
# ... and when a copy compares its card memory that is written once
add_executable(memory_check_test mqb/engine/memory_check_test.cc)
target_include_directories(memory_check_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(memory_check_test PRIVATE small_family ze_null b70_mqb_engine_sides)
add_test(NAME memory_check_test COMMAND memory_check_test)
# the times of the models' settings as the rounds read them
add_executable(prices_test model/prices_test.cc)
target_include_directories(prices_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prices_test PRIVATE b70_mqb_engine_sides)
add_test(NAME prices_test COMMAND prices_test)
# media input: the flow of a file to rows of a prompt and what a start plans for its tower, over the small family's
foreach(_t engine start)
  add_executable(media_${_t}_test mqb/media_tower/media_${_t}_test.cc)
  target_include_directories(media_${_t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(media_${_t}_test PRIVATE small_family ze_null b70_mqb_media_tower b70_mqb_serve)
  add_test(NAME media_${_t}_test COMMAND media_${_t}_test)
endforeach()
# ... and served: requests through the scheduler and Berghain's rounds
foreach(_t served pages full_pool)
  add_executable(small_family_${_t}_test model/small_family_${_t}_test.cc model/small_family/small_drafter.cc)
  target_include_directories(small_family_${_t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(small_family_${_t}_test PRIVATE small_family ze_null b70_mqb_media_tower b70_mqb_serve b70_mqb_speculation_dflash)
  add_test(NAME small_family_${_t}_test COMMAND small_family_${_t}_test)
endforeach()
# a model that does not write (tests/model/small_family/small_reader.h), served on its own route over HTTP
add_library(small_reader OBJECT model/small_family/small_reader.cc)
target_include_directories(small_reader PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_reader PUBLIC small_family b70_mqb_media_tower b70_third_party_json)
add_executable(small_reader_test server/small_reader_test.cc)
target_include_directories(small_reader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_reader_test PRIVATE small_reader small_family ze_null b70_mqb_serve b70_server)
add_test(NAME small_reader_test COMMAND small_reader_test)
add_executable(small_family_drafter_test model/small_family_drafter_test.cc model/small_family/small_drafter.cc)
target_include_directories(small_family_drafter_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(small_family_drafter_test PRIVATE small_family ze_null b70_mqb_engine_sides b70_mqb_speculation_dflash)
add_test(NAME small_family_drafter_test COMMAND small_family_drafter_test)
# no card: SpeculationEngine over a test model's taps, a block kind and a step kind and a conductor that runs
# nothing, for 1, 2 and 4 cards: the passes of a draft, its stages and what the cards' join is handed, the draft
# behind a step held, let go, dropped and not taken, follows put off and settled, load and unload, a chat's pieces,
# the odds along a chain and a tree and what they learn.
add_executable(speculation_engine_test mqb/speculation/speculation_engine_test.cc)
target_include_directories(speculation_engine_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(speculation_engine_test PRIVATE ze_null b70_mqb_speculation)
add_test(NAME speculation_engine_test COMMAND speculation_engine_test)
# no card: the block drafter's flow (DFlash 2, DSpine) beside the small family as a whole copy, over a recorder whose
# kernels compute in host code, for 1, 2 and 4 cards.
add_executable(dflash_kind_test mqb/speculation/dflash_kind_test.cc)
target_include_directories(dflash_kind_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(dflash_kind_test PRIVATE B70_TEST_MODELS="${CMAKE_SOURCE_DIR}/tests/model")
target_link_libraries(dflash_kind_test PRIVATE small_family ze_null b70_mqb_engine_sides b70_mqb_speculation_kinds)
add_test(NAME dflash_kind_test COMMAND dflash_kind_test)
# ... and what a drafter with rings keeps of them at a snapshot point
add_executable(ring_aside_test mqb/speculation/ring_aside_test.cc)
target_include_directories(ring_aside_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ring_aside_test PRIVATE ze_null b70_mqb_speculation)
add_test(NAME ring_aside_test COMMAND ring_aside_test)
# ... and the kernels its lists name, for the drafters' checkpoints that are there: their headers alone are read
add_executable(dflash_forms_test mqb/speculation/dflash_forms_test.cc)
target_include_directories(dflash_forms_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_forms_test PRIVATE b70_mqb_engine_sides b70_mqb_speculation_kinds b70_mqb_chat)
add_test(NAME dflash_forms_test COMMAND dflash_forms_test)
set_tests_properties(dflash_forms_test PROPERTIES SKIP_RETURN_CODE 77)
# ... and MTP's over the small family's own drafting layer
add_executable(mtp_kind_test mqb/speculation/mtp_kind_test.cc)
target_include_directories(mtp_kind_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mtp_kind_test PRIVATE small_family ze_null b70_mqb_engine_sides b70_mqb_speculation_kinds)
add_test(NAME mtp_kind_test COMMAND mtp_kind_test)
# ... and DSpark's, a model's own block drafter
add_executable(dspark_kind_test mqb/speculation/dspark_kind_test.cc)
target_include_directories(dspark_kind_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_kind_test PRIVATE small_family ze_null b70_mqb_engine_sides b70_mqb_speculation_kinds)
add_test(NAME dspark_kind_test COMMAND dspark_kind_test)
# the tests of any model's copy (golden/family_copy_test.cc, family_copies_test.cc, family_answer_test.cc) on the small family: a checkpoint is a folder that names it
foreach(_t copy copies answer)
  add_executable(small_family_${_t}_test golden/family_${_t}_test.cc model/small_family/small_machine.cc)
  target_include_directories(small_family_${_t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(small_family_${_t}_test PRIVATE small_family ze_null b70_mqb_engine_sides b70_mqb_berghain
    b70_mqb_speculation_kinds b70_mqb_loader)
endforeach()
set(_s ${CMAKE_CURRENT_BINARY_DIR}/small_family)
file(WRITE ${_s}/a.ids "7 12 33 5 61 20 48 3 9 14 55 27 38 41 2 60 11 19 30 44 52 6 17 25 36 47 58 1 10 21 32 43 54 63 8 13 24 35 46 57 4 15 26 37")
file(WRITE ${_s}/b.ids "50 39 28 16 5 62 51 40 29 18 7 59 22 31 45 53 0 34 23 42 56 49")
set(_long)
foreach(_n RANGE 1 150)
  math(EXPR _id "(${_n} * 37 + ${_n} / 7) % 64")
  list(APPEND _long ${_id})
endforeach()
string(REPLACE ";" " " _long "${_long}")
file(WRITE ${_s}/long.ids "${_long}")
foreach(_m small small-defers small-last)
  file(WRITE ${_s}/${_m}/config.json "{\"model_type\": \"${_m}\", \"hidden_size\": 2}")
  foreach(_c 1 2)
    add_test(NAME ${_m}_copy_${_c}_test COMMAND small_family_copy_test ${_s}/${_m} ${_s}/a.ids ${_s}/b.ids --cards ${_c}
             --draft own)
    add_test(NAME ${_m}_copy_free_${_c}_test COMMAND small_family_copy_test ${_s}/${_m} ${_s}/a.ids ${_s}/b.ids
             --cards ${_c} --free)
    add_test(NAME ${_m}_copy_points_${_c}_test COMMAND small_family_copy_test ${_s}/${_m} ${_s}/a.ids ${_s}/b.ids
             --cards ${_c} --draft own --requests 1 --points 65)
    add_test(NAME ${_m}_copies_${_c}_test COMMAND small_family_copies_test ${_s}/${_m} ${_s}/a.ids --cards ${_c})
    add_test(NAME ${_m}_answer_${_c}_test COMMAND small_family_answer_test ${_s}/${_m} ${_s}/long.ids
             --answer ${_s}/a.ids --ask ${_s}/b.ids --most-ulp 0 --cards ${_c})
  endforeach()
endforeach()
add_executable(copy_test l0/copy_test.cc)
target_include_directories(copy_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(copy_test PRIVATE b70_l0)
add_test(NAME copy_test COMMAND copy_test)
add_executable(arrivals_test l0/arrivals_test.cc)
target_include_directories(arrivals_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(arrivals_test PRIVATE b70_l0)
add_test(NAME arrivals_test COMMAND arrivals_test)
set_tests_properties(arrivals_test PROPERTIES LABELS "tp" SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(launch_test l0/launch_test.cc)
target_include_directories(launch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(launch_test PRIVATE b70_l0)
b70_target_kernel_dir(launch_test)
add_dependencies(launch_test kernel_support_noop)
add_test(NAME launch_test COMMAND launch_test)

# The scratch buffer the driver keeps a card: brought to its final size by a context's first launch
# (l0::Context::reserve_scratch), and no kernel the engine launches needs more (read from the binaries, no card).
add_executable(scratch_reserve_test l0/scratch_reserve_test.cc)
target_include_directories(scratch_reserve_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(scratch_reserve_test PRIVATE b70_l0)
b70_target_kernel_dir(scratch_reserve_test)
add_dependencies(scratch_reserve_test kernel_support_noop kernel_linear_prompt_int8_G)
if(TARGET kernel_drafter_candidate_R7_N100032_U100032_K64)
  add_dependencies(scratch_reserve_test kernel_drafter_candidate_R7_N100032_U100032_K64)
  add_test(NAME scratch_reserve_test COMMAND scratch_reserve_test)
endif()
add_executable(scratch_size_test kernels/scratch_size_test.cc)
target_include_directories(scratch_size_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(scratch_size_test PRIVATE b70_l0)
b70_target_kernel_dir(scratch_size_test)
add_test(NAME scratch_size_test COMMAND scratch_size_test ${CMAKE_BINARY_DIR}/engine_kernels.txt)

add_executable(arg_capture_test l0/arg_capture_test.cc)
target_include_directories(arg_capture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(arg_capture_test PRIVATE b70_l0)
b70_target_kernel_dir(arg_capture_test)
add_dependencies(arg_capture_test kernel_support_noop)
add_test(NAME arg_capture_test COMMAND arg_capture_test)

# Kernel-timestamp events (profiler foundation): the device timer
# calibration and the signal parameter on launch, on a two-launch regular list.
# Same shape as launch_test - a GPU and the support_noop binary, no checkpoint - so it
# carries no label, like every other test in this l0 group.
add_executable(event_test l0/event_test.cc)
target_include_directories(event_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(event_test PRIVATE b70_l0)
b70_target_kernel_dir(event_test)
add_dependencies(event_test kernel_support_noop)
add_test(NAME event_test COMMAND event_test)

# l0::MemKind::Host (the prefix cache's and the n-gram table's memory): written and read by copies and read by a kernel
# through a pointer table, on every card. Two cards when visible.
add_executable(host_memory_test l0/host_memory_test.cc)
target_include_directories(host_memory_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(host_memory_test PRIVATE b70_l0)
b70_target_kernel_dir(host_memory_test)
add_dependencies(host_memory_test kernel_support_host_read)
add_test(NAME host_memory_test COMMAND host_memory_test)

# The prefill execution context: the Level Zero list, through
# b70_prefill_host.
add_executable(context_test mqb/prefill/context_test.cc)
target_include_directories(context_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(context_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(context_test)
add_dependencies(context_test kernel_support_noop kernel_support_chain_probe)
add_test(NAME context_test COMMAND context_test)

# The buffers a group of launches may not share (Context::group's check; host only).
add_executable(group_args_test mqb/prefill/group_args_test.cc)
target_include_directories(group_args_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME group_args_test COMMAND group_args_test)

# linear_prompt_bf16 at every prefill shape against a host fp64 reference (a cosine and a max-ulp bound:
# tests/kernels/prefill/pf_gemm_test.cc).
add_executable(pf_gemm_test kernels/prefill/pf_gemm_test.cc)
target_include_directories(pf_gemm_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_gemm_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(pf_gemm_test)
add_dependencies(pf_gemm_test kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_T1 kernel_linear_prompt_bf16_T0_SILU
                 kernel_residual_prompt_silu_mul)
foreach(_t A2_B2_S4 A4_B2_S4)   # gemm_l0's short-chunk tiles
  add_dependencies(pf_gemm_test kernel_linear_prompt_bf16_short_${_t} kernel_linear_prompt_bf16_short_${_t}_SILU)
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1 A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU)   # the int4 short-chunk tiles
  add_dependencies(pf_gemm_test kernel_linear_prompt_int4_${_t})
endforeach()
add_dependencies(pf_gemm_test kernel_linear_unpack_int4_1024_K5120_N34816_L0 kernel_linear_unpack_int4_1024_K5120_N16384_L1
                 kernel_linear_unpack_int4_1024_K17408_N5120_L0)
add_dependencies(pf_gemm_test kernel_linear_prompt_int4_A8_B1_S4_L0_SLM_SILU)
add_test(NAME pf_gemm_test COMMAND pf_gemm_test)
set_tests_properties(pf_gemm_test PROPERTIES TIMEOUT 1800)

# Unused setup, bitwise output and later slab fallback, without a checkpoint.
add_executable(linear_l0_lazy_test model/qwen38/linear_l0_lazy_test.cc)
target_include_directories(linear_l0_lazy_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_l0_lazy_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_l0_lazy_test)
foreach(_layout 0 1)
  add_ocloc_kernel(linear_unpack_int4_1024_K256_N2048_L${_layout}
    SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/linear/unpack_int4_1024.cl
    DEFINES K=256 N=2048 LAYOUT=${_layout})
  add_dependencies(linear_l0_lazy_test kernel_linear_unpack_int4_1024_K256_N2048_L${_layout})
endforeach()
foreach(_t A4_B1_S1_L0 A4_B1_S1_L1 A8_B1_S2_L0 A8_B1_S2_L1
           A1_B2_S4_L0_SILU A4_B2_S1_L0_SILU A8_B1_S4_L0_SLM_SILU)
  add_dependencies(linear_l0_lazy_test kernel_linear_prompt_int4_${_t})
endforeach()
add_dependencies(linear_l0_lazy_test kernel_linear_prompt_bf16_short_A2_B2_S4
                 kernel_linear_prompt_bf16_short_A2_B2_S4_SILU)
add_test(NAME linear_l0_lazy_test COMMAND linear_l0_lazy_test)
set_tests_properties(linear_l0_lazy_test PROPERTIES TIMEOUT 120)

add_executable(pf_int8_test kernels/prefill/pf_int8_test.cc)
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_int8_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_int8_test)
add_dependencies(pf_int8_test kernel_linear_prompt_int8_quant_K3072 kernel_linear_prompt_int8_quant_K8704
                 kernel_linear_prompt_int8_requant_L0_PAD kernel_linear_prompt_int8_requant_L1_PAD
                 kernel_linear_prompt_int8_quant_K5120 kernel_linear_prompt_int8_quant_K6144
                 kernel_linear_prompt_int8_quant_K17408 kernel_linear_prompt_int8_requant_L0 kernel_linear_prompt_int8_requant_L1
                 kernel_linear_prompt_int8 kernel_linear_prompt_int8_SILU kernel_linear_prompt_int8_RES kernel_linear_prompt_bf16_T0_SILU)
# the fp32 SwiGLU rows and down's quantiser over them (SILU_F32, QUANT_F32)
add_dependencies(pf_int8_test kernel_linear_prompt_int8_SILU_F32 kernel_linear_prompt_int8_M128_SILU_F32 kernel_linear_prompt_int8_M128_SILU
                 kernel_linear_prompt_int8_quant_K17408_F32 kernel_linear_prompt_int8_quant_K8704_F32)
foreach(_k linear_prompt_int8_quant_K2048_F32 linear_prompt_int8_quant_K2560_F32
           linear_prompt_int8_M128_RG8_B16 linear_prompt_int8_M128_RG8_SILU)
  if(TARGET kernel_${_k})
    add_dependencies(pf_int8_test kernel_${_k})
  endif()
endforeach()
target_include_directories(pf_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME pf_int8_test COMMAND pf_int8_test)

# the two cards' partial sums as int8 rows (cards/prompt_int8_rows.cl), every built width and form against a CPU reference
add_executable(pf_tp_i8_test kernels/pf_tp_i8_test.cc)
target_include_directories(pf_tp_i8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_tp_i8_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_tp_i8_test)
foreach(_k cards_prompt_int8_rows_K2048 cards_prompt_int8_rows_K2560 cards_prompt_int8_rows_K6656 cards_prompt_int8_rows_K5120_OF32
           cards_prompt_int8_rows_K2304_IF32_OF32 experts_prompt_int8_gate_up_K2048_N512
           experts_prompt_int8_gate_up_K2560_N640)
  if(TARGET kernel_${_k})
    add_dependencies(pf_tp_i8_test kernel_${_k})
  endif()
endforeach()
add_test(NAME pf_tp_i8_test COMMAND pf_tp_i8_test)

# attention_prompt against an fp64 reference.
add_executable(pf_flash_attn_test kernels/prefill/pf_flash_attn_test.cc)
target_include_directories(pf_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_flash_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_flash_attn_test)
add_dependencies(pf_flash_attn_test kernel_attention_prompt)
add_test(NAME pf_flash_attn_test COMMAND pf_flash_attn_test)
set_tests_properties(pf_flash_attn_test PROPERTIES TIMEOUT 1800)

add_executable(linear_i8_test mqb/prefill/linear_i8_test.cc)
target_include_directories(linear_i8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(linear_i8_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(linear_i8_test)
add_dependencies(linear_i8_test kernel_linear_prompt_int8_quant_K5120 kernel_linear_prompt_int8_quant_K6144
                 kernel_linear_prompt_int8_quant_K17408 kernel_linear_prompt_int8_requant_L0 kernel_linear_prompt_int8_requant_L1
                 kernel_linear_prompt_int8 kernel_linear_prompt_int8_SILU kernel_linear_prompt_bf16_T0_SILU kernel_linear_prompt_int8_M128
                 kernel_linear_prompt_int8_M128_B16 kernel_linear_prompt_int8_M128_RES kernel_linear_prompt_int8_M128_SILU)
add_test(NAME linear_i8_test COMMAND linear_i8_test)
add_test(NAME linear_i8_cap4096_test COMMAND linear_i8_test --chunk-cap 4096)   # the 4096-row scratch

# --- HTTP server (host-only mock tests) ---
add_executable(openai_test server/openai_test.cc)
target_include_directories(openai_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(openai_test PRIVATE b70_server b70_chat_formats)
add_test(NAME openai_test COMMAND openai_test)

# the Qwen XML tool-call parser over the golden tool-call outputs.
add_executable(toolcall_test mqb/chat/toolcall_test.cc)
target_include_directories(toolcall_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_test PRIVATE b70_server b70_chat_formats)
add_test(NAME toolcall_test COMMAND toolcall_test ${CMAKE_SOURCE_DIR}/tests/server/toolcall_expected.json
  ${CMAKE_SOURCE_DIR}/tests/golden/toolcall)

# the repetition-loop guard and the thinking budget: the detector and the server over scripted and batched mock engines.
add_executable(loop_guard_test mqb/chat/loop_guard_test.cc)
target_include_directories(loop_guard_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(loop_guard_test PRIVATE b70_server b70_chat_formats)
add_test(NAME loop_guard_test COMMAND loop_guard_test)

# the prefix cache store and plan, and the request path over a mock.
add_executable(prefix_cache_test mqb/mnemosyne/prefix_cache_test.cc)
target_include_directories(prefix_cache_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_cache_test PRIVATE b70_server)
add_test(NAME prefix_cache_test COMMAND prefix_cache_test)
# the prefix cache over the server's allocator of fixed pieces: an allocation that the budget holds costs one entry at
# most, and a served run's sizes over four rounds
add_executable(prefix_cache_holes_test mqb/mnemosyne/prefix_cache_holes_test.cc)
target_include_directories(prefix_cache_holes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_cache_holes_test PRIVATE b70_server)
add_test(NAME prefix_cache_holes_test COMMAND prefix_cache_holes_test)
add_executable(prefix_disk_test mqb/mnemosyne/prefix_disk_test.cc)
target_include_directories(prefix_disk_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_disk_test PRIVATE b70_server)
add_test(NAME prefix_disk_test COMMAND prefix_disk_test)
# host: an encoded prompt with its files' rows in place (mqb::media_tower::place) - the ids, the M-RoPE positions and delta against
# transformers' get_rope_index (tests/server/qwen4_mrope_cases.json), the prefix cache's keys, the files' rows.
add_executable(media_place_test mqb/media_tower/media_place_test.cc)
target_include_directories(media_place_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(media_place_test PRIVATE b70_mqb_media_tower b70_third_party_json)
add_test(NAME media_place_test COMMAND media_place_test ${CMAKE_SOURCE_DIR})
# host: chat requests with images over HTTP on the mock engines and a fake vision side - the serial server and the
# scheduler, the prefix cache on and off (restores past an unchanged image only), /tokenize, the refusals.
add_executable(images_server_test server/images_server_test.cc)
target_include_directories(images_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(images_server_test PRIVATE ze_null b70_server b70_chat_formats)
add_test(NAME images_server_test COMMAND images_server_test)

add_executable(prefix_server_test server/prefix_server_test.cc)
target_include_directories(prefix_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_server_test PRIVATE b70_server b70_chat_formats)
add_test(NAME prefix_server_test COMMAND prefix_server_test)

# the speculative acceptance rule, host only.
add_executable(spec_accept_test mqb/speculation/spec_accept_test.cc)
target_include_directories(spec_accept_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(spec_accept_test PRIVATE b70_server)
add_test(NAME spec_accept_test COMMAND spec_accept_test)

# the prompt-lookup matcher against a brute force, host only.
add_executable(prompt_lookup_test mqb/berghain/prompt_lookup_test.cc)
target_include_directories(prompt_lookup_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prompt_lookup_test PRIVATE b70_server)
add_test(NAME prompt_lookup_test COMMAND prompt_lookup_test)

# b70-serve's new-version check: the version comparison, host only.
add_executable(update_check_test server/update_check_test.cc)
target_include_directories(update_check_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(update_check_test PRIVATE b70_server)
add_test(NAME update_check_test COMMAND update_check_test)

# the golden tie rule for the speculative greedy gates (tests/server/greedy_tie.h).
add_executable(greedy_tie_test server/greedy_tie_test.cc)
target_include_directories(greedy_tie_test PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/server)
add_test(NAME greedy_tie_test COMMAND greedy_tie_test)

# b70-serve's reconfigure in place (POST /v1/control/reconfigure, cli/serve_reconfigure.h), host only.
add_executable(reconfigure_server_test server/reconfigure_server_test.cc)
target_include_directories(reconfigure_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(reconfigure_server_test PRIVATE b70_server)
add_test(NAME reconfigure_server_test COMMAND reconfigure_server_test)

# the rounds of all requests (src/mqb/berghain) over a made-up model whose clock the tests set (mqb/berghain/fake.h). Host only.
foreach(t book planner safeguard reader copy round)
  add_executable(berghain_${t}_test mqb/berghain/${t}_test.cc)
  target_include_directories(berghain_${t}_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(berghain_${t}_test PRIVATE b70_mqb_berghain)
  add_test(NAME berghain_${t}_test COMMAND berghain_${t}_test)
endforeach()

# --session-record (mqb::speculation::SessionRecord), host only.
add_executable(session_record_test mqb/speculation/session_record_test.cc)
target_include_directories(session_record_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(session_record_test PRIVATE b70_server)
add_test(NAME session_record_test COMMAND session_record_test)

# the session store builder (mqb::speculation::session_store_build) against the Python reference, host only.
add_executable(session_store_build_test mqb/speculation/session_store_build_test.cc)
target_include_directories(session_store_build_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(session_store_build_test PRIVATE B70_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(session_store_build_test PRIVATE b70_server)
add_test(NAME session_store_build_test COMMAND session_store_build_test)

add_executable(session_store_test mqb/speculation/session_store_test.cc)
target_include_directories(session_store_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(session_store_test PRIVATE B70_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(session_store_test PRIVATE b70_server)
add_test(NAME session_store_test COMMAND session_store_test)

add_executable(session_lookup_test mqb/speculation/session_lookup_test.cc)
target_include_directories(session_lookup_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(session_lookup_test PRIVATE b70_server)
add_test(NAME session_lookup_test COMMAND session_lookup_test)

# Both cards' work at once (mqb::engine::SideThread::both). Host only.
add_executable(side_thread_test mqb/engine/side_thread_test.cc)
target_include_directories(side_thread_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME side_thread_test COMMAND side_thread_test)

# the server's scheduler path over HTTP (cli::ReplicaEngine over two mock cards) against the serial
# server - replies equal alone and concurrent, streamed, split-last, a disconnect, the 503, the request log. Host only.
add_executable(replica_server_test server/replica_server_test.cc)
target_include_directories(replica_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replica_server_test PRIVATE b70_server)
add_test(NAME replica_server_test COMMAND replica_server_test)
# a lost card, work that never ends and a card that stays full under the server: every client's error, the reason on
# stderr, exit code 1 in bounded time - the driver's calls replaced in the test. Host only.
add_executable(lost_card_test server/lost_card_test.cc)
target_include_directories(lost_card_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lost_card_test PRIVATE b70_server b70_l0)
add_test(NAME lost_card_test COMMAND lost_card_test)
set_tests_properties(lost_card_test PROPERTIES TIMEOUT 120)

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

# host: two requests' prompts are encoded at the same moment, and the requests reach the engine in the order they
# arrived (a slow prompt first, a quick one behind it).
add_executable(arrival_order_test server/arrival_order_test.cc)
target_include_directories(arrival_order_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(arrival_order_test PRIVATE b70_server)
add_test(NAME arrival_order_test COMMAND arrival_order_test)

add_executable(thinking_sign_test server/thinking_sign_test.cc)
target_include_directories(thinking_sign_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(thinking_sign_test PRIVATE b70_server)
add_test(NAME thinking_sign_test COMMAND thinking_sign_test)

# The Messages API: the golden client requests of tests/golden/messages, the translation's rules and the routes over
# the mock engine.
add_executable(anthropic_test server/anthropic_test.cc)
target_include_directories(anthropic_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(anthropic_test PRIVATE b70_server b70_chat_formats)
add_test(NAME anthropic_test COMMAND anthropic_test ${CMAKE_SOURCE_DIR}/tests/golden/messages)

# A chat's history in the next prompt: numbers digit by digit, the typing of call arguments, roles and parts, the
# Messages API's assistant turn in the model's order, the shapes clients send, and two thinking blocks in one reply.
add_executable(chat_history_test mqb/chat/chat_history_test.cc)
target_include_directories(chat_history_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(chat_history_test PRIVATE b70_server b70_chat_formats)
add_test(NAME chat_history_test COMMAND chat_history_test ${CMAKE_SOURCE_DIR}/tests/golden/history)

# A schema from a client is bounded: references that lead back to themselves, schemas and JSON nested too deep, a
# grammar too large - each a refusal, never a crash or a run without end.
add_executable(grammar_bounds_test mqb/chat/grammar_bounds_test.cc)
target_include_directories(grammar_bounds_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(grammar_bounds_test PRIVATE b70_server b70_chat_formats)
add_test(NAME grammar_bounds_test COMMAND grammar_bounds_test)

# Structured output: JSON Schema to grammar, the mask, the output grammar, the constrained sampler and the 400s.
add_executable(structured_output_test mqb/chat/structured_output_test.cc)
target_include_directories(structured_output_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(structured_output_test PRIVATE b70_server b70_chat_formats)
add_test(NAME structured_output_test COMMAND structured_output_test)

# tool_choice without a grammar: each format's forced call where the answer starts, the banned ids, both APIs' forms,
# and the server's serial loop and scheduler over the mock engines.
add_executable(tool_choice_test mqb/chat/tool_choice_test.cc)
target_include_directories(tool_choice_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tool_choice_test PRIVATE b70_server b70_chat_formats)
add_test(NAME tool_choice_test COMMAND tool_choice_test)

# P3 is raw Level Zero/OpenCL C only: it requires a B70 and its kernels.
add_executable(dequant_test kernels/prefill/dequant_test.cc)
target_include_directories(dequant_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dequant_test PRIVATE b70_l0)
b70_target_kernel_dir(dequant_test)
add_dependencies(dequant_test
  kernel_linear_unpack_int4_tile_K256_N64_L0_T0
  kernel_linear_unpack_int4_tile_K256_N64_L0_T1
  kernel_linear_unpack_int4_tile_K256_N64_L1_T0
  kernel_linear_unpack_int4_tile_K256_N64_L1_T1)
add_test(NAME dequant_test COMMAND dequant_test)

# Inkling's weights, tiled for its steps, laid out for a prompt's products (linear_unpack_tiles_1024), and the tail's rows.
add_executable(pf_unpack_tiles_test kernels/prefill/pf_unpack_tiles_test.cc)
target_include_directories(pf_unpack_tiles_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_unpack_tiles_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_unpack_tiles_test)
add_dependencies(pf_unpack_tiles_test kernel_linear_unpack_tiles_1024)
add_test(NAME pf_unpack_tiles_test COMMAND pf_unpack_tiles_test)

# the slab dequant against the full one, every slab, production layouts.
add_executable(pf_dequant_slab_test kernels/prefill/pf_dequant_slab_test.cc)
target_include_directories(pf_dequant_slab_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pf_dequant_slab_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_dequant_slab_test)
add_dependencies(pf_dequant_slab_test
  kernel_linear_unpack_int4_1024_K5120_N16384_L1 kernel_linear_unpack_int4_1024_K6144_N5120_L0
  kernel_linear_unpack_int4_1024_K5120_N34816_L0 kernel_linear_unpack_int4_1024_K17408_N5120_L0
  kernel_linear_unpack_int4_1024_K5120_N14336_L0
  kernel_linear_unpack_int4_tile_K5120_N16384_L1_T0 kernel_linear_unpack_int4_tile_K6144_N5120_L0_T0
  kernel_linear_unpack_int4_tile_K5120_N34816_L0_T0 kernel_linear_unpack_int4_tile_K17408_N5120_L0_T0
  kernel_linear_unpack_int4_tile_K5120_N14336_L0_T0)
if(B70_TP AND "q4m" IN_LIST B70_Q4_SHAPES)   # the W8A16 export's layout-4 slabs on the tp card
  add_dependencies(pf_dequant_slab_test kernel_linear_unpack_int4_1024_K2048_N6144_L4 kernel_linear_unpack_int4_1024_K2048_N6144_L4_BS
    kernel_linear_unpack_int4_1024_K2048_N2048_L4 kernel_linear_unpack_int4_1024_K2048_N2048_L4_BS kernel_linear_unpack_int4_K2048_N4608_L4)
  target_compile_definitions(pf_dequant_slab_test PRIVATE B70_Q4M_TP=1)
endif()
add_test(NAME pf_dequant_slab_test COMMAND pf_dequant_slab_test)
set_tests_properties(pf_dequant_slab_test PROPERTIES TIMEOUT 900)

# The runtime-`M`, S = 1 small kernels. Like
# dequant_test these are raw Level Zero and OpenCL C: they need a B70 and their
# own binaries, and carry no label. Each also loads the DECODE binary it must be bit-identical to at M = 1,
# which is why the dependency lists below name both sides.
#
# `tests/kernels` is on the include path because the prefill references are
# mostly a redirection to the decode ones (tests/kernels/prefill/pf_ref.h says why).
add_executable(pf_prep_test kernels/prefill/pf_prep_test.cc)
target_include_directories(pf_prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_prep_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_prep_test)
add_dependencies(pf_prep_test
  kernel_embedding_prompt kernel_residual_prompt_fold_K5120_SP0_G20 kernel_residual_prompt_fold_K5120_SP1_G20
  kernel_residual_prompt_norm_K5120_G20_W20 kernel_residual_prompt_silu_mul
  kernel_embedding_step_M1 kernel_residual_step_fold_M1_K5120_SP0_G20
  kernel_residual_step_fold_M1_K5120_SP1_G20 kernel_residual_step_norm_M1_K5120_G20_W20
  kernel_residual_step_silu_mul_M1 kernel_linear_prompt_bf16_T0_SILU)
foreach(_k embedding_prompt_D2048 embedding_prompt_D2560)
  if(TARGET kernel_${_k})
    add_dependencies(pf_prep_test kernel_${_k})
  endif()
endforeach()
add_test(NAME pf_prep_test COMMAND pf_prep_test)

# The tensor-parallel prompt pass's residual fold and bf16 packing against the CPU, every byte.
add_executable(pf_tp_test kernels/prefill/pf_tp_test.cc)
target_include_directories(pf_tp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_tp_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_tp_test)
add_dependencies(pf_tp_test kernel_cards_prompt_fold_K5120_G20)
add_test(NAME pf_tp_test COMMAND pf_tp_test)

# The residual fold + RMSNorm in one launch against the pair, every byte (Qwen3.8's 5120).
add_executable(pf_norm_fused_test kernels/prefill/pf_norm_fused_test.cc)
target_include_directories(pf_norm_fused_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_norm_fused_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_norm_fused_test)
add_dependencies(pf_norm_fused_test kernel_residual_prompt_fold_K5120_SP0_G20 kernel_residual_prompt_fold_K5120_SP1_G20
                 kernel_residual_prompt_norm_K5120_G20_W20 kernel_residual_prompt_fold_norm_K5120_SP0_G20 kernel_residual_prompt_fold_norm_K5120_SP1_G20
                 kernel_linear_prompt_int8_quant_K5120 kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20 kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20
                 kernel_residual_prompt_norm_quant_K5120_G20)
# the fp32 forms (NORM_F32), their _DUMP binaries the byte checks read
add_dependencies(pf_norm_fused_test kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20_F32 kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20_F32
                 kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20_F32_X kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20_F32_X
                 kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20_F32_X_DUMP kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20_F32_X_DUMP
                 kernel_residual_prompt_norm_quant_K5120_G20_F32 kernel_residual_prompt_norm_quant_K5120_G20_F32_X
                 kernel_residual_prompt_norm_quant_K5120_G20_F32_X_DUMP)
add_test(NAME pf_norm_fused_qwen_test COMMAND pf_norm_fused_test 5120)
set_tests_properties(pf_norm_fused_qwen_test PROPERTIES LABELS "prefill")
if(B70_MTP)   # the MTP head's prompt-pass forms (_Z, residual_prompt_fused_front) against the launches they replace
  add_dependencies(pf_norm_fused_test kernel_residual_prompt_fold_K5120_SP1_G20_Z kernel_residual_prompt_fold_norm_K5120_SP1_G20_Z
                   kernel_embedding_prompt kernel_residual_prompt_norm_K5120_G20_W20_X10240 kernel_residual_prompt_fused_front_K5120_G20)
  add_test(NAME pf_norm_fused_mtp_qwen_test COMMAND pf_norm_fused_test 5120 mtp)
  set_tests_properties(pf_norm_fused_mtp_qwen_test PROPERTIES LABELS "prefill;mtp")
endif()

add_executable(pf_gemv_test kernels/prefill/pf_gemv_test.cc)
target_include_directories(pf_gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_gemv_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_gemv_test)
add_dependencies(pf_gemv_test kernel_linear_prompt_rows_bf16 kernel_linear_step_bf16_M1_K5120_N128_C16_S16)
add_test(NAME pf_gemv_test COMMAND pf_gemv_test)

add_executable(pf_attn_test kernels/prefill/pf_attn_test.cc)
target_include_directories(pf_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(pf_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(pf_attn_test)
add_dependencies(pf_attn_test kernel_delta_prompt_head kernel_attention_prompt_prep
  kernel_residual_step_gated_head_M1 kernel_attention_step_prep_M1)
add_test(NAME pf_attn_test COMMAND pf_attn_test)

# The prompt pass's K / V writers deep in the cache (chunks from 65,280 to 131,072): each named build, one sub-group a
# (head, row), against its work-group form - its own command line plus PREP_SG=0, built here as `<name>_SG0` - and both
# against the host chain, bitwise; a name no line builds (its option off) is left out. One test a head shape.
add_executable(pf_attn_prep_sg_test kernels/prefill/pf_attn_prep_sg_test.cc)
target_include_directories(pf_attn_prep_sg_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/kernels/prefill)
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
b70_prep_sg_test(pf_attn_prep_sg_qwen_test 24 4 attention_prompt_prep attention_prompt_prep_q16 attention_prompt_prep_q16_KVO attention_prompt_prep_q16${_pg}
                 attention_prompt_prep_kv8 attention_prompt_prep_kv8_I8S attention_prompt_prep_kv8${_pg} attention_prompt_prep_kv8_I8S${_pg}
                 attention_prompt_prep_q16_MR attention_prompt_prep_q16_MR${_pg} attention_prompt_prep_kv8_MR attention_prompt_prep_kv8_I8S_MR
                 attention_prompt_prep_kv8_MR${_pg} attention_prompt_prep_kv8_I8S_MR${_pg})
b70_prep_sg_test(pf_attn_prep_sg_q12kv2_test 12 2 attention_prompt_prep_q16_Q12KV2 attention_prompt_prep_kv8_Q12KV2
                 attention_prompt_prep_q16_Q12KV2_MR attention_prompt_prep_kv8_Q12KV2_MR)
# Qwen4-35B-A3B one card (every writer it binds) and its tp card
b70_prep_sg_test(pf_attn_prep_sg_q16kv2_test 16 2 attention_prompt_prep_q16_Q16KV2 attention_prompt_prep_q16_Q16KV2_KVO
                 attention_prompt_prep_q16_Q16KV2${_pg} attention_prompt_prep_q16_Q16KV2_KVO${_pg} attention_prompt_prep_kv8_Q16KV2
                 attention_prompt_prep_kv8_Q16KV2_I8S attention_prompt_prep_kv8_Q16KV2_KVO attention_prompt_prep_kv8_Q16KV2${_pg}
                 attention_prompt_prep_kv8_Q16KV2_I8S${_pg} attention_prompt_prep_kv8_Q16KV2_KVO${_pg} attention_prompt_prep_q16_Q16KV2_MR
                 attention_prompt_prep_q16_Q16KV2_MR${_pg} attention_prompt_prep_kv8_Q16KV2_MR attention_prompt_prep_kv8_Q16KV2_MR_I8S
                 attention_prompt_prep_kv8_Q16KV2_MR${_pg} attention_prompt_prep_kv8_Q16KV2_MR_I8S${_pg})
b70_prep_sg_test(pf_attn_prep_sg_q8kv1_test 8 1 attention_prompt_prep_q16_Q8KV1 attention_prompt_prep_kv8_Q8KV1 attention_prompt_prep_q16_Q8KV1_MR
                 attention_prompt_prep_kv8_Q8KV1_MR)
# Qwen3.8-Flash-Next two cards and its tp card
b70_prep_sg_test(pf_attn_prep_sg_q24kv2_test 24 2 attention_prompt_prep_q16_Q24KV2 attention_prompt_prep_kv8_Q24KV2
                 attention_prompt_prep_q16_Q24KV2_MR attention_prompt_prep_kv8_Q24KV2_MR)
b70_prep_sg_test(pf_attn_prep_sg_q12kv1_test 12 1 attention_prompt_prep_q16_Q12KV1 attention_prompt_prep_kv8_Q12KV1
                 attention_prompt_prep_q16_Q12KV1_MR attention_prompt_prep_kv8_Q12KV1_MR)

# gdn_chunk's kernels. These drive the prefill execution
# context. No checkpoint - one synthetic GDN layer.
add_executable(gdn_conv_test kernels/prefill/gdn_conv_test.cc)
target_include_directories(gdn_conv_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_conv_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_conv_test)
add_dependencies(gdn_conv_test kernel_delta_prompt_conv)
add_test(NAME gdn_conv_test COMMAND gdn_conv_test)
set_tests_properties(gdn_conv_test PROPERTIES TIMEOUT 1800)

add_executable(gdn_wy_test kernels/prefill/gdn_wy_test.cc)
target_include_directories(gdn_wy_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_wy_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_wy_test)
add_dependencies(gdn_wy_test kernel_delta_prompt_wy)
add_test(NAME gdn_wy_test COMMAND gdn_wy_test)
set_tests_properties(gdn_wy_test PROPERTIES TIMEOUT 1800)

# gdn_chunk end to end. It links b70_runtime for PrefillScratch (2.264 GB of
# device scratch, the production allocation) and drives decode's own
# delta_step_M1 / residual_step_gated_head_M1 as the self-consistency oracle.
add_executable(gdn_chunk_test model/qwen38/gdn_chunk_test.cc)
target_include_directories(gdn_chunk_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_chunk_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(gdn_chunk_test)
add_dependencies(gdn_chunk_test kernel_delta_prompt_conv kernel_delta_prompt_scan kernel_delta_prompt_front_PL kernel_delta_prompt_scan_OB kernel_delta_prompt_head_OB kernel_delta_prompt_intra
  kernel_delta_prompt_front_PB kernel_delta_prompt_head_PB
  kernel_delta_step_M1 kernel_residual_step_gated_head_M1)
add_test(NAME gdn_chunk_test COMMAND gdn_chunk_test)
set_tests_properties(gdn_chunk_test PROPERTIES TIMEOUT 1800)
# The walk binds the SPLIT scan: this row fails if another entry is bound.
add_test(NAME gdn_scan_default_dispatch_test COMMAND gdn_chunk_test --dispatch-split)
# the 4096-position bars as ONE call at chunk cap 4096 (--chunk-cap, tests/chunk_cap_arg.h).
add_test(NAME gdn_chunk_cap4096_test COMMAND gdn_chunk_test --chunk-cap 4096)
set_tests_properties(gdn_chunk_cap4096_test PROPERTIES TIMEOUT 1800)

# The composed attention, end to end against decode's own
# reference. No checkpoint -- one synthetic FA layer over a synthetic cache. The host
# reference is the expensive half (attn_ref::decode walks every block of a
# 4352-position cache twice, once per q dtype), hence the timeout.
add_executable(attn_chunk_test model/qwen38/attn_chunk_test.cc)
target_include_directories(attn_chunk_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(attn_chunk_test PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(attn_chunk_test)
add_dependencies(attn_chunk_test kernel_attention_prompt_composed kernel_attention_prompt_prep_q16 kernel_attention_prompt kernel_attention_prompt_pair_FOLD
                 kernel_attention_prompt_PG2048_FOLD kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_T1)
add_test(NAME attn_chunk_test COMMAND attn_chunk_test)
set_tests_properties(attn_chunk_test PROPERTIES TIMEOUT 3600)
if(B70_MTP)   # attention_step_prep over the kv heads only (the MTP head's prompt pass), bitwise the full grid's K / V
  add_executable(pf_attn_prep_kvo_test kernels/prefill/pf_attn_prep_kvo_test.cc)
  target_include_directories(pf_attn_prep_kvo_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                             ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/kernels/prefill)
  target_link_libraries(pf_attn_prep_kvo_test PRIVATE b70_l0)
  b70_target_kernel_dir(pf_attn_prep_kvo_test)
  add_dependencies(pf_attn_prep_kvo_test kernel_attention_prompt_prep_q16 kernel_attention_prompt_prep_q16_KVO)
  add_test(NAME pf_attn_prep_kvo_qwen_test COMMAND pf_attn_prep_kvo_test 24 4)
  set_tests_properties(pf_attn_prep_kvo_qwen_test PROPERTIES LABELS "prefill;mtp")
endif()

# The scan-only arithmetic discriminator is direct Level Zero/OpenCL C, so it
# must run in both configurations.  The fixtures make removal of either BF16
# low chain observable without re-implementing the scan.
add_executable(gdn_scan_split_test kernels/prefill/gdn_scan_split_test.cc)
target_include_directories(gdn_scan_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src
                           ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_scan_split_test PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(gdn_scan_split_test)
add_dependencies(gdn_scan_split_test kernel_delta_prompt_scan)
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

# the small-M GEMM's fp64 reference and linear_step_int4's fp32 host twin. Host only.
add_executable(gemm_sm_ref_test kernels/gemm_sm_ref_test.cc)
target_include_directories(gemm_sm_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME gemm_sm_ref_test COMMAND gemm_sm_ref_test)

# the production small-M GEMM. gemm_sm_names_test (host): kernels::linear::kSmallMTuning against the CMake
# block's binaries. gemm_sm_test (device): N2 against fp64 and linear_step_int4, N3 property R, every row at every built M.
get_property(B70_GEMM_SM_KERNELS GLOBAL PROPERTY B70_GEMM_SM_KERNELS)
get_property(B70_GEMM_SM_CONSUMERS GLOBAL PROPERTY B70_GEMM_SM_CONSUMERS)
get_property(B70_GEMM_SM_NX_KERNELS GLOBAL PROPERTY B70_GEMM_SM_NX_KERNELS)
if(B70_MTP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  add_executable(gemm_sm_names_test kernels/gemm_sm_names_test.cc)
  target_include_directories(gemm_sm_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(gemm_sm_names_test)
  add_test(NAME gemm_sm_names_test COMMAND gemm_sm_names_test ${B70_GEMM_SM_KERNELS} -- ${B70_GEMM_SM_CONSUMERS} --
           ${B70_GEMM_SM_NX_KERNELS})

  # The kernel a linear binds at M rows (kernels::linear::int4_linear_variant, int8_linear_variant).
  add_executable(linear_variant_test kernels/linear_variant_test.cc)
  target_include_directories(linear_variant_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(linear_variant_test PRIVATE b70_model)
  b70_target_kernel_dir(linear_variant_test)
  add_test(NAME linear_variant_test COMMAND linear_variant_test)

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
    add_dependencies(gemm_sm_norm_test kernel_residual_step_fold_M${MM}_K5120_SP4_G20 kernel_residual_step_norm_M${MM}_K5120_G20_W20)
  endforeach()
  add_test(NAME gemm_sm_norm_test COMMAND gemm_sm_norm_test)
  set_tests_properties(gemm_sm_norm_test PROPERTIES TIMEOUT 600)
endif()

# the verify attention's fp64 reference at M rows (bf16 and int8 KV) and
# v2's block view. Host only.
add_executable(attn_verify_ref_test kernels/attn_verify_ref_test.cc)
target_include_directories(attn_verify_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
add_test(NAME attn_verify_ref_test COMMAND attn_verify_ref_test)

# the verify-attention rule (model/qwen38/verify_attn.h), host only; the built
# attention_rows names are its arguments (every (M, KV form) the rule can bind must be on a CMake line).
set(_vattn_built)
foreach(MM 2 3 4 5 6 7 8 16 32 64)   # 16: wide list; 32 / 64: deep lists
  foreach(SFX "" _KV8 _Q12KV2 _Q12KV2_KV8 _Q16KV2)   # the per-card 12 / 2 builds; 16 / 2 (q4m)
    if(TARGET kernel_attention_rows_M${MM}_T32${SFX})
      list(APPEND _vattn_built attention_rows_M${MM}_T32${SFX})
    endif()
  endforeach()
endforeach()
# the 8-row lists' 8 key blocks (model::q38::verify_attn_blocks), unpaged and paged, with their reduce; a tp card's walk
# split over two work-groups (kernels::attention::attn_verify_slice_wgs, _SW2)
foreach(SFX "" _KV8 _Q12KV2 _Q12KV2_KV8 _Q12KV2_SW2 _Q12KV2_KV8_SW2 _PG${KV_PAGE} _KV8_PG${KV_PAGE})
  foreach(K attention_rows attention_step_walk)
    if(TARGET kernel_${K}_M8_T8${SFX})
      list(APPEND _vattn_built ${K}_M8_T8${SFX})
    endif()
  endforeach()
endforeach()
# one sequence's one form (model::q38::one_form_attn): the pool's key blocks at every M, unpaged
foreach(MM 1 2 3 4 5 6 7 8 16 32 64)
  foreach(SFX "" _KV8)
    foreach(K attention_rows attention_step_walk)
      if(TARGET kernel_${K}_M${MM}_T8${SFX})
        list(APPEND _vattn_built ${K}_M${MM}_T8${SFX})
      endif()
    endforeach()
  endforeach()
endforeach()
add_executable(verify_attn_test model/qwen38/verify_attn_test.cc)
target_include_directories(verify_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(verify_attn_test PRIVATE b70_model)
b70_target_kernel_dir(verify_attn_test)
add_test(NAME verify_attn_test COMMAND verify_attn_test ${_vattn_built})

# the production attention_rows binaries + v2's reduce on the card - N1, property R,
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
    list(APPEND _vdpas_deps kernel_attention_rows_M${MM}_T32 kernel_attention_step_walk_M${MM}_T32)
  endforeach()
  foreach(MM 2 3 4 5 6 7 8)
    list(APPEND _vdpas_deps kernel_attention_rows_M${MM}_T32_KV8 kernel_attention_step_walk_M${MM}_T32_KV8)
  endforeach()
  add_dependencies(attn_verify_dpas_test ${_vdpas_deps} kernel_attention_step_walk_M1_T32 kernel_attention_step_walk_M1_T32_KV8)
  add_test(NAME attn_verify_dpas_test COMMAND attn_verify_dpas_test ${B70_VERIFY_ATTN_DUMP})
  set_tests_properties(attn_verify_dpas_test PROPERTIES TIMEOUT 3600)
  add_test(NAME attn_verify_dpas_kv8_m8_test COMMAND attn_verify_dpas_test --kv8-m8)
  set_tests_properties(attn_verify_dpas_kv8_m8_test PROPERTIES LABELS "kv8;dflash" TIMEOUT 300)
endif()

# The production attention_rows[_kv8] against its frozen copy (kernels/attn_verify_control.cl:
# the source with its settings and options, hardcoded here so a change of one shows up as a mismatch), every partial and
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
      list(APPEND _vctl_deps kernel_attn_verify_control_M${MM}${_sfx} kernel_attention_rows_M${MM}_T32${_sfx}
                             kernel_attention_step_walk_M${MM}_T32${_sfx})
    endforeach()
  endforeach()
  if(B70_VERIFY_M8)   # the 16-row line (KS 1 DSPLIT 128) against the same frozen copy
    add_ocloc_kernel(attn_verify_control_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/attn_verify_control.cl
      DEFINES CTRL_POS=0 CTRL_NACT=1 M=16 TGT=32 KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1 KV8=0
      OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND _vctl_deps kernel_attn_verify_control_M16 kernel_attention_rows_M16_T32 kernel_attention_step_walk_M16_T32)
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
      list(APPEND _sw_deps kernel_attention_rows_M8_T8_Q12KV2${KV}${PG} kernel_attention_rows_M8_T8_Q12KV2${KV}_SW2${PG}
                           kernel_attention_step_walk_M8_T8_Q12KV2${KV}${PG})
    endforeach()
  endforeach()
  foreach(KV "" _KV8)   # the 5..7-row lists against the 8-row one
    foreach(MM 5 6 7 8)
      foreach(TT T8 T32)
        list(APPEND _sw_deps kernel_attention_rows_M${MM}_${TT}_Q12KV2${KV} kernel_attention_step_walk_M${MM}_${TT}_Q12KV2${KV})
      endforeach()
      list(APPEND _sw_deps kernel_attention_rows_M${MM}_T8_Q12KV2${KV}_PG${KV_PAGE} kernel_attention_step_walk_M${MM}_T8_Q12KV2${KV}_PG${KV_PAGE})
    endforeach()
  endforeach()
  add_dependencies(attn_slice_wg_test ${_sw_deps})
  add_test(NAME attn_slice_wg_test COMMAND attn_slice_wg_test)
  set_tests_properties(attn_slice_wg_test PROPERTIES LABELS "kv8;tp" TIMEOUT 900)
endif()

# the 16-row list's draft-tree attention (attention_step_prep_M16_TREE, attention_rows_M16_T8_TREE) against the one form's
# 16-row binaries: a chain bit for bit, a row's ancestors alone reach it, a row equal to its path's chain (ulps printed)
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8)
  add_executable(attn_tree_test kernels/attn_tree_test.cc)
  target_include_directories(attn_tree_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(attn_tree_test PRIVATE b70_l0 b70_row_moves)
  b70_target_kernel_dir(attn_tree_test)
  add_dependencies(attn_tree_test kernel_attention_rows_M16_T8 kernel_attention_rows_M16_T8_TREE
                   kernel_attention_step_walk_M16_T8 kernel_attention_step_walk_M16_T8_TREE kernel_attention_step_prep_M16 kernel_attention_step_prep_M16_TREE)
  add_test(NAME attn_tree_test COMMAND attn_tree_test)
  set_tests_properties(attn_tree_test PROPERTIES TIMEOUT 600)
endif()

add_executable(gemv_test kernels/gemv_test.cc)
target_include_directories(gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_test)
add_dependencies(gemv_test
  kernel_linear_step_int4_control_M1_K6144_N5120_S4_L0
  kernel_linear_step_int4_M1_K6144_N5120_S4_L0 kernel_linear_step_int4_M1_K5120_N14336_S2_L0
  kernel_linear_step_int4_M1_K5120_N16384_S1_L1 kernel_linear_step_int4_M1_K5120_N34816_S8_L0
  kernel_linear_step_int4_M1_K17408_N5120_S4_L0)
if(B70_TP AND B70_Q4EXP)   # the tp cards' qkv||z (_KS4)
  add_dependencies(gemv_test kernel_linear_step_int4_M1_K5120_N8192_S1_L1_KS4 kernel_linear_step_int4_M1_K2560_N8192_S1_L0_KS4)
endif()
add_test(NAME gemv_test COMMAND gemv_test)
# Muse Glimmer 1.5's decode linears in both weight forms on the card: checked against a double reference and timed.
add_executable(muse_gemv_test kernels/muse_gemv_test.cc)
target_include_directories(muse_gemv_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(muse_gemv_test PRIVATE b70_l0 b70_mqb_loader b70_muse_model)
b70_target_kernel_dir(muse_gemv_test)
add_dependencies(muse_gemv_test ${B70_MUSE_GEMV_KERNELS})
add_test(NAME muse_gemv_test COMMAND muse_gemv_test)
set_tests_properties(muse_gemv_test PROPERTIES LABELS muse_gpu)
# linear_rows_int4_offset (every decode, verify and drafter linear): a row's bits at every row count and in both binaries of a
# shape, and each row against a host reference of the format.
add_executable(muse_sm_fq4_test kernels/muse_sm_fq4_test.cc)
target_include_directories(muse_sm_fq4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_sm_fq4_test PRIVATE b70_l0 b70_mqb_loader b70_muse_model)
b70_target_kernel_dir(muse_sm_fq4_test)
add_dependencies(muse_sm_fq4_test kernel_linear_rows_int4_offset kernel_linear_rows_int4_offset_M8 kernel_linear_rows_int4_offset_KS3_M8
                 kernel_linear_rows_int4_offset_KS3_M16)
add_test(NAME muse_sm_fq4_test COMMAND muse_sm_fq4_test)
set_tests_properties(muse_sm_fq4_test PROPERTIES LABELS muse_gpu)
# residual/step_fp32.cl's kernels against their chains on the host, both layer kinds.
add_executable(muse_prep_test kernels/muse_prep_test.cc)
target_include_directories(muse_prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_prep_test PRIVATE b70_l0)
b70_target_kernel_dir(muse_prep_test)
add_dependencies(muse_prep_test kernel_residual_step_fp32_M1_W2048_R8192 kernel_residual_step_fp32_M1_W0
                 kernel_residual_step_fp32_M4096_I8 kernel_linear_prompt_int4_offset_A8_B1_S4 kernel_linear_prompt_int8_int4_offset_RG8
                 kernel_linear_prompt_bf16_T0_B16)
add_test(NAME muse_prep_test COMMAND muse_prep_test)
set_tests_properties(muse_prep_test PROPERTIES LABELS muse_gpu)
# Its decode attention (attention/step_fp32.cl at 32 / 2 heads) against a double softmax: the window wrapping the ring,
# not yet full, and a global layer.
add_executable(muse_attn_test kernels/muse_attn_test.cc)
target_include_directories(muse_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(muse_attn_test)
add_dependencies(muse_attn_test kernel_attention_step_fp32_M1_T34_Q32KV2_W2048_R8192 kernel_attention_step_fp32_M1_T128_Q32KV2_F
                 kernel_attention_step_fp32_M2_T128_Q32KV2_F kernel_attention_step_fp32_M4_T128_Q32KV2_F kernel_attention_step_fp32_M8_T128_Q32KV2_F
                 kernel_attention_step_fp32_M16_T128_Q32KV2_F kernel_attention_step_fp32_M1_T128_Q16KV1_F kernel_attention_step_fp32_M2_T128_Q16KV1_F
                 kernel_attention_step_fp32_M4_T128_Q16KV1_F kernel_attention_step_fp32_M8_T128_Q16KV1_F kernel_attention_step_fp32_M16_T128_Q16KV1_F
                 kernel_attention_prompt_fp32_Q32KV2_W2048_R8192
                 kernel_attention_prompt_fp32_Q32KV2_F kernel_attention_prompt_fp32_Q32KV2_F_SPLIT kernel_residual_step_fp32_M1_W2048_R8192)
add_test(NAME muse_attn_test COMMAND muse_attn_test)
set_tests_properties(muse_attn_test PROPERTIES LABELS muse_gpu)
# Muse Glimmer 1.5's kernels one at a time against the model's definition (kernels/muse_kref.h: tools/oracle/muse_ref.py's
# qat recipe and common/fq4.h on the host), on inputs whose result does not depend on a sum's order, so bit for bit:
# the row kernels of the step, the verify lists and the prompt pass; the linears; attention; the two cards' crossings
# with the host as the peer; the drafter's entries; the vision tower's. One card, no checkpoint.
set(_muse_exact_step_kernels)
foreach(_m 1 2 4 8 16)
  list(APPEND _muse_exact_step_kernels kernel_residual_step_fp32_M${_m}_W2048_R8192 kernel_residual_step_fp32_M${_m}_W0
       kernel_residual_step_fp32_M${_m}_W2048_R8192_TP kernel_residual_step_fp32_M${_m}_W0_TP)
endforeach()
set(_muse_exact_attn_kernels)
foreach(_m 1 2 4 8 16)
  list(APPEND _muse_exact_attn_kernels kernel_attention_step_fp32_M${_m}_T34_Q32KV2_W2048_R8192
       kernel_attention_step_fp32_M${_m}_T128_Q32KV2_F kernel_attention_step_fp32_M${_m}_T34_Q16KV1_W2048_R8192
       kernel_attention_step_fp32_M${_m}_T128_Q16KV1_F kernel_residual_step_fp32_M${_m}_W2048_R8192
       kernel_residual_step_fp32_M${_m}_W2048_R8192_TP)
endforeach()
set(_muse_exact_prompt_kernels kernel_residual_step_fp32_M4096_W2048_R8192 kernel_residual_step_fp32_M4096_W0 kernel_residual_step_fp32_M4096_I8
    kernel_residual_step_fp32_M4096_W2048_R8192_TP kernel_residual_step_fp32_M4096_W0_TP kernel_residual_step_fp32_M4096_I8_TP)
# The global layers' cache kernels, flat and on the pool, at the other register count too (test only): the attention
# ships at 256 registers a thread, the row kernels at 128.
set(_muse_exact_pool_kernels ${B70_MUSE_POOL_KERNELS})
function(_muse_regs_twin NAME REGS)
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(${NAME}_G${REGS} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES}
                   OPTIONS -cl-intel-${REGS}-GRF-per-thread)
endfunction()
foreach(_m 1 2 4 8 16 4096)
  foreach(_v residual_step_fp32_M${_m}_W0 residual_step_fp32_M${_m}_W0_TP)
    foreach(_p "" _PG${KV_PAGE})
      _muse_regs_twin(${_v}${_p} 256)
      list(APPEND _muse_exact_pool_kernels kernel_${_v}${_p}_G256)
    endforeach()
  endforeach()
  if(_m LESS_EQUAL 16)
    foreach(_v attention_step_fp32_M${_m}_T128_Q32KV2_F attention_step_fp32_M${_m}_T128_Q16KV1_F)
      foreach(_p "" _PG${KV_PAGE})
        _muse_regs_twin(${_v}${_p} 128)
        list(APPEND _muse_exact_pool_kernels kernel_${_v}${_p}_G128)
      endforeach()
    endforeach()
  endif()
endforeach()
foreach(_t rows linear attn tp df vis)
  add_executable(muse_${_t}_exact_test kernels/muse_${_t}_exact_test.cc)
  target_include_directories(muse_${_t}_exact_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse_${_t}_exact_test PRIVATE b70_l0)
  b70_target_kernel_dir(muse_${_t}_exact_test)
  add_test(NAME muse_${_t}_exact_test COMMAND muse_${_t}_exact_test)
  set_tests_properties(muse_${_t}_exact_test PROPERTIES LABELS muse_gpu)
endforeach()
add_dependencies(muse_rows_exact_test ${_muse_exact_step_kernels} ${_muse_exact_prompt_kernels}
                 ${_muse_exact_pool_kernels})
target_link_libraries(muse_linear_exact_test PRIVATE b70_mqb_loader b70_muse_model)
add_dependencies(muse_linear_exact_test kernel_linear_rows_int4_offset kernel_linear_rows_int4_offset_M8 kernel_linear_rows_int4_offset_KS3_M8
                 kernel_linear_rows_int4_offset_KS3_M16 kernel_linear_prompt_int4_offset_A8_B1_S4 kernel_linear_prompt_int8_int4_offset_RG8
                 kernel_residual_step_fp32_M4096_W2048_R8192 kernel_residual_step_fp32_M4096_W2048_R8192_TP)
add_dependencies(muse_attn_exact_test ${_muse_exact_attn_kernels} ${_muse_exact_pool_kernels} kernel_residual_step_fp32_M4096_W0
                 kernel_residual_step_fp32_M4096_W0_TP kernel_attention_prompt_fp32_Q32KV2_W2048_R8192 kernel_attention_prompt_fp32_Q32KV2_F
                 kernel_attention_prompt_fp32_Q32KV2_F_SPLIT kernel_attention_prompt_fp32_Q16KV1_W2048_R8192
                 kernel_attention_prompt_fp32_Q16KV1_F kernel_attention_prompt_fp32_Q16KV1_F_SPLIT)
add_dependencies(muse_tp_exact_test ${_muse_exact_step_kernels} kernel_residual_step_fp32_M1_W2048_R8192_TP kernel_residual_step_fp32_M2_W2048_R8192_TP
                 kernel_residual_step_fp32_M4_W2048_R8192_TP kernel_residual_step_fp32_M8_W2048_R8192_TP
                 kernel_residual_step_fp32_M16_W2048_R8192_TP kernel_residual_step_fp32_M4096_W2048_R8192_TP
                 kernel_residual_step_fp32_M4096_I8_TP kernel_cards_step_argmax_N101024_B0 kernel_cards_step_argmax_N101024_B101024
                 kernel_cards_step_argmax_N101024_W16_B0 kernel_cards_step_argmax_N101024_W16_B101024)
add_dependencies(muse_df_exact_test kernel_embedding_int4_offset kernel_embedding_int4_offset_TP kernel_drafter_topk
                 kernel_drafter_topk_B0 kernel_drafter_topk_B101024 kernel_drafter_select_H6656_M16
                 kernel_drafter_prep_H6656_M16 kernel_drafter_prep_H6656_M16_TP)
add_dependencies(muse_vis_exact_test kernel_media_tower_int4_int8 kernel_media_layer_norm_1536 kernel_media_epilogue_resid kernel_media_epilogue_gelu_erf
                 kernel_media_flash_attn_hd96 kernel_head_argmax_stage1_V202048_M1 kernel_head_argmax_stage2_V202048
                 kernel_head_argmax_stage2_V202048_W16 kernel_linear_prompt_bf16_T0_B16_RG8)

add_executable(gemv_bf16_test kernels/gemv_bf16_test.cc)
target_include_directories(gemv_bf16_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_bf16_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_bf16_test)
# Both a||b tilings: the test runs the `{64, 1}` build and the retiled one the
# runtime binds over one set of inputs, and holds each - and their difference -
# to the reference tolerance (the retiled a||b reorders the sum).
add_dependencies(gemv_bf16_test kernel_linear_step_bf16_M1_K5120_N128
  kernel_linear_step_bf16_M1_K5120_N128_C16_S16 kernel_linear_step_bf16_M1_K5120_N248320)
# The verify rows on the DPAS: the 2..8-row and ROWG builds against the one-row ones.
if(B70_MTP AND B70_VERIFY_M8)
  foreach(_kn K5120_N128_C16_S16 K10240_N5120 K5120_N14336)
    foreach(_m 1 2 3 4 5 6 7 8)
      add_dependencies(gemv_bf16_test kernel_linear_step_bf16_M${_m}_${_kn})
    endforeach()
    add_dependencies(gemv_bf16_test kernel_linear_step_bf16_M8_${_kn}_RG)
  endforeach()
endif()
# The Qwen4 family's 16-row builds and their ROWG groups (the scalar chain).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(_kn K2048_N128_C16_S16:2 K2048_N272_C16_S16:4 K2048_N640_C16_S16:8 K2048_N9216:8 K2560_N128_C16_S16:2
              K2560_N528_C16_S16:8 K2560_N640_C16_S16:8 K2560_N13312:8)
    string(REPLACE ":" ";" _kn ${_kn})
    list(GET _kn 0 _n)
    list(GET _kn 1 _g)
    add_dependencies(gemv_bf16_test kernel_linear_step_bf16_M16_${_n} kernel_linear_step_bf16_M${_g}_${_n}_RGS)
  endforeach()
endif()
# DSpine's code bridge (its 16-row builds and their ROWG groups)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_dependencies(gemv_bf16_test kernel_linear_step_bf16_M16_K5120_N1024_C16_S16 kernel_linear_step_bf16_M8_K5120_N1024_C16_S16_RGS
                   kernel_linear_step_bf16_M16_K512_N5120 kernel_linear_step_bf16_M4_K512_N5120_RGS)
endif()
add_test(NAME gemv_bf16_test COMMAND gemv_bf16_test)

# the int8 lm_head GEMV at its real shape, M = 1 and 4 (the row loop, at the size the head's bytes take: its build is the
# test's own), against an fp64 reference; prints the launch's GB/s.
i8_order_defs(248320 _i8w_km)
add_ocloc_kernel(pi8h_gemv_i8w_M4_K5120_N248320 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/linear/step_int8.cl
                 DEFINES M=4 K=5120 N=248320 ${_i8w_km})
add_executable(gemv_i8w_test kernels/gemv_i8w_test.cc)
target_include_directories(gemv_i8w_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gemv_i8w_test PRIVATE b70_l0)
b70_target_kernel_dir(gemv_i8w_test)
add_dependencies(gemv_i8w_test kernel_linear_step_int8_M1_K5120_N248320 kernel_pi8h_gemv_i8w_M4_K5120_N248320
                 kernel_pi8h_gemv_i8w_M1_K5120_N248320_NM kernel_pi8h_gemv_i8w_M4_K5120_N248320_NM)
add_test(NAME gemv_i8w_test COMMAND gemv_i8w_test)
set_tests_properties(gemv_i8w_test PROPERTIES TIMEOUT 900)

add_executable(prep_test kernels/prep_test.cc)
target_include_directories(prep_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(prep_test PRIVATE b70_l0)
b70_target_kernel_dir(prep_test)
# Both shapes of the residual norm: the single-work-group `residual_step_fold_norm` and
# the `residual_step_fold` + `residual_step_norm` pair the runtime binds. The test runs the pair against the single
# kernel's own
# reference (`resid` bit-identical, `x` to the ulp bar for the reordered
# Sigma), so both must exist. `_W1` is the single-work-group finish, run to
# prove the grid changes no bits.
add_dependencies(prep_test kernel_residual_step_fold_norm_M1_K5120_SP0 kernel_residual_step_fold_norm_M1_K5120_SP4
  kernel_residual_step_fold_M1_K5120_SP0_G20 kernel_residual_step_fold_M1_K5120_SP4_G20
  kernel_residual_step_norm_M1_K5120_G20_W20 kernel_residual_step_norm_M1_K5120_G20_W1
  kernel_residual_step_fold_M1_K2048_SP0_G20 kernel_residual_step_fold_M1_K2048_SP4_G20 kernel_residual_step_norm_M1_K2048_G20_W20
  kernel_residual_step_fold_M1_K2560_SP0_G20 kernel_residual_step_norm_M1_K2560_G20_W20
  kernel_residual_step_silu_mul_M1 kernel_residual_step_gated_head_M1)
add_test(NAME prep_test COMMAND prep_test)

# The GDN decode step. Its reference (gdn_ref.h) reproduces the kernel's tree
# orders exactly, so the bars are ulp-tight and the conv ring is bit-exact.
add_executable(gdn_step_test kernels/gdn_step_test.cc)
target_include_directories(gdn_step_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_step_test PRIVATE b70_l0)
b70_target_kernel_dir(gdn_step_test)
add_dependencies(gdn_step_test kernel_delta_step_M1 kernel_delta_step_M2)
add_test(NAME gdn_step_test COMMAND gdn_step_test)
# the SPEC_SLOTS build's per-row state against M = 1 steps.
if(B70_MTP)
  add_executable(gdn_step_slots_test kernels/gdn_step_slots_test.cc)
  target_include_directories(gdn_step_slots_test PRIVATE ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(gdn_step_slots_test PRIVATE b70_l0)
  b70_target_kernel_dir(gdn_step_slots_test)
  add_dependencies(gdn_step_slots_test kernel_delta_step_M1 kernel_delta_step_slots_M1
    kernel_delta_step_slots_M2 kernel_delta_step_slots_M3 kernel_delta_step_slots_M4)
  foreach(MM RANGE 1 8)   # DFlash's 8-slot builds too (B70_VERIFY_M8, on with MTP by default)
    add_dependencies(gdn_step_slots_test kernel_delta_step_slots_M${MM}_N8)
    if(B70_VERIFY_M8 AND B70_DFLASH)   # the deferred builds it checks (delta_step_defer_M<M>, B70_DFLASH's block)
      add_dependencies(gdn_step_slots_test kernel_delta_step_defer_M${MM})
    endif()
  endforeach()
  if(B70_VERIFY_M8 AND B70_DFLASH)   # and against their 64-column twins at 4, 8 and 16 rows
    foreach(MM 4 8 16)
      add_dependencies(gdn_step_slots_test kernel_delta_step_defer_M${MM} kernel_delta_step_defer_M${MM}_C64)
    endforeach()
    add_dependencies(gdn_step_slots_test kernel_delta_step_defer_M16_TREE kernel_delta_step_defer_M16_C64_TREE)
  endif()
  if(B70_TP AND B70_VERIFY_M8 AND B70_KV8)   # the row lists' deferred build (column form) and its band-tree twin
    foreach(_v M8 M8_W32 M8_GK8V24 M8_W32_GK8V24)
      add_dependencies(gdn_step_slots_test kernel_delta_step_rows_defer_${_v} kernel_delta_step_rows_defer_${_v}_BAND)
    endforeach()
    add_dependencies(gdn_step_slots_test kernel_delta_step_rows_defer_M8_C64 kernel_delta_step_rows_defer_M8_W32_C64)
    add_dependencies(gdn_step_slots_test kernel_delta_step_rows_defer_M8_W32_PREP kernel_delta_step_rows_defer_M8_W32_GK8V24_PREP)
  endif()
  foreach(MM 8 16)   # the 16-row deferred step against the 8-row one twice, at every head split
    foreach(_v "" _GK8V24 _G1 _GK8V24_G1 _GK16V32_G1 _GK8V16_G1)
      if(TARGET kernel_delta_step_defer_M${MM}${_v})
        add_dependencies(gdn_step_slots_test kernel_delta_step_defer_M${MM}${_v})
      endif()
    endforeach()
  endforeach()
  add_test(NAME gdn_step_slots_test COMMAND gdn_step_slots_test)
endif()
# every name the verify lists at M = 5..8 and the drafter's bf16 linears bind is built by src/kernels/CMakeLists.txt's B70_VERIFY_M8 block (or
# reused), and the block builds nothing they do not bind. Host only (names, no device).
if(B70_VERIFY_M8 AND B70_MTP)
  set(B70_VERIFY_M8_KERNELS)
  foreach(MM 5 6 7 8)
    list(APPEND B70_VERIFY_M8_KERNELS
      kernel_linear_step_bf16_M${MM}_K5120_N128_C16_S16 kernel_residual_step_fold_M${MM}_K5120_SP0_G20
      kernel_residual_step_fold_M${MM}_K5120_SP4_G20 kernel_residual_step_norm_M${MM}_K5120_G20_W20
      kernel_residual_step_silu_mul_M${MM} kernel_residual_step_gated_head_M${MM} kernel_embedding_step_M${MM}
      kernel_head_argmax_stage1_M${MM} kernel_attention_step_prep_M${MM} kernel_attention_step_walk_M${MM}_T${ATTN_V2_TGT}
      kernel_delta_step_slots_M${MM}_N8 kernel_linear_step_bf16_M${MM}_K10240_N5120
      kernel_linear_step_bf16_M${MM}_K5120_N14336 kernel_residual_step_norm_M${MM}_K5120_G20_W20_X10240_P2
      kernel_residual_step_fold_M${MM}_K5120_SP0_G20_P2 kernel_residual_step_fold_M${MM}_K5120_SP1_G20_Z kernel_attention_step_prep_M${MM}_S1)
  endforeach()
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048)
    list(APPEND B70_VERIFY_M8_KERNELS kernel_linear_step_bf16_M8_${KN})
  endforeach()
  foreach(KN K5120_N1280 K5120_N256)
    list(APPEND B70_VERIFY_M8_KERNELS kernel_linear_step_bf16_M8_${KN}_C16_S16)
  endforeach()
  set(_v19a_reused kernel_head_argmax_stage2)
  get_property(_v28b_gemm_sm GLOBAL PROPERTY B70_GEMM_SM_KERNELS)   # the verify lists' linear_rows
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
    ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(verify_m8_names_test PRIVATE b70_model)
  b70_target_kernel_dir(verify_m8_names_test)
  add_test(NAME verify_m8_names_test COMMAND verify_m8_names_test ${B70_VERIFY_M8_KERNELS} --
    ${_v19a_reused})
endif()

# The decode-attention trio (attention_step_prep, shared with v2; attention_step / attention_step_reduce, v1 - the
# test-only reference attn_v2_test grades v2 against). Its
# reference (attn_ref.h) reproduces the kernels'
# norm tree, score tree, wave order and block-merge order exactly, so the KV
# cache and the norm/RoPE outputs are held bit-exact and only the `exp`-carrying
# tensors have a tolerance. M = 2 is run, not just compiled: it is the only
# cover for per-m causal masking.
add_executable(attn_test kernels/attn_test.cc)
target_include_directories(attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(attn_test PRIVATE b70_l0)
b70_target_kernel_dir(attn_test)
add_dependencies(attn_test kernel_attention_step_prep_M1
  kernel_attention_step_M1_L4096_B${ATTN_BLOCK} kernel_attention_step_reduce_M1_L4096_B${ATTN_BLOCK}
  kernel_attention_step_prep_M2
  kernel_attention_step_M2_L4096_B${ATTN_BLOCK} kernel_attention_step_reduce_M2_L4096_B${ATTN_BLOCK})
add_test(NAME attn_test COMMAND attn_test)

# decode attention v2 against v1. Part S (synthetic)
# always; part D on a real capture when B70_ATTN_V2_DUMP names it (its default is under
# $B70_DATA/scratch; without B70_DATA part D skips).
set(B70_ATTN_V2_DUMP "" CACHE PATH "the decode-attention capture")
if(NOT B70_ATTN_V2_DUMP AND DEFINED ENV{B70_DATA})
  set(B70_ATTN_V2_DUMP "$ENV{B70_DATA}/scratch/spec10a-dump" CACHE PATH "the decode-attention capture" FORCE)
endif()
add_executable(attn_v2_test kernels/attn_v2_test.cc)
target_include_directories(attn_v2_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(attn_v2_test PRIVATE b70_l0)
b70_target_kernel_dir(attn_v2_test)
add_dependencies(attn_v2_test
  kernel_attention_step_M1_L4096_B${ATTN_BLOCK} kernel_attention_step_reduce_M1_L4096_B${ATTN_BLOCK}
  kernel_attention_step_M1_L131072_B${ATTN_BLOCK} kernel_attention_step_reduce_M1_L131072_B${ATTN_BLOCK}
  kernel_attention_step_walk_M1_T${ATTN_V2_TGT} kernel_attention_step_walk_M2_T${ATTN_V2_TGT}
  kernel_attention_step_walk_M3_T${ATTN_V2_TGT} kernel_attention_step_walk_M4_T${ATTN_V2_TGT})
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
add_dependencies(embed_gather_test kernel_embedding_step_M1)
add_test(NAME embed_gather_test COMMAND embed_gather_test)

add_executable(argmax_test kernels/argmax_test.cc)
target_include_directories(argmax_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(argmax_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(argmax_test)
add_dependencies(argmax_test kernel_head_argmax_stage1_M1 kernel_head_argmax_stage2)
add_test(NAME argmax_test COMMAND argmax_test)

# drafter/mtp_confidence.cl against a host reference (the whole row, a TP card's half, the halves merged).
if(B70_TP AND B70_MTP)
  add_executable(draft_prob_test kernels/draft_prob_test.cc)
  target_include_directories(draft_prob_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(draft_prob_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(draft_prob_test)
  add_dependencies(draft_prob_test kernel_drafter_mtp_confidence_N248320_U248077 kernel_drafter_mtp_confidence_N124160_U124160
                   kernel_drafter_mtp_confidence_N124160_U123917)
  add_test(NAME draft_prob_test COMMAND draft_prob_test)
endif()

# common::parallel_for: every index once, a thread the system cannot start done without (pthread_create stood in
# for), a ThreadBudget shared by several calls never exceeded. No device.
add_executable(parallel_for_test common/parallel_for_test.cc)
target_include_directories(parallel_for_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(parallel_for_test PRIVATE ${CMAKE_DL_LIBS})
add_test(NAME parallel_for_test COMMAND parallel_for_test)

# Where a round's time goes (common/round_parts.h), the parts of the step log's line. Host only.
add_executable(round_parts_test common/round_parts_test.cc)
target_include_directories(round_parts_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME round_parts_test COMMAND round_parts_test)

add_executable(json_test common/json_test.cc)
target_include_directories(json_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME json_test COMMAND json_test)

add_executable(reasoning_memory_test server/reasoning_memory_test.cc ${CMAKE_SOURCE_DIR}/src/server/reasoning_memory.cc)
target_include_directories(reasoning_memory_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(reasoning_memory_test PRIVATE b70_qwen4_chat)
add_test(NAME reasoning_memory_test COMMAND reasoning_memory_test)

add_executable(chrome_trace_test common/chrome_trace_test.cc)
target_include_directories(chrome_trace_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME chrome_trace_test COMMAND chrome_trace_test)

# A settings text read into a struct at compile time (common/jsonc_reflect.h): every check is a static_assert. Host only.
add_executable(jsonc_reflect_test common/jsonc_reflect_test.cc)
target_include_directories(jsonc_reflect_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME jsonc_reflect_test COMMAND jsonc_reflect_test)
# The models' settings files (model/settings.h): each model's values by split, and what each rests on. Host only.
add_executable(model_settings_test model/settings_test.cc)
target_include_directories(model_settings_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(model_settings_test PRIVATE b70_l0)
add_test(NAME model_settings_test COMMAND model_settings_test ${CMAKE_SOURCE_DIR}/src/model)
# Every #embed of src/ and tests/ has its file's hash in a header its source includes (cmake/embed_hashes.cmake).
add_test(NAME embed_hashes_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/embed_hashes_lint.py
         ${CMAKE_SOURCE_DIR} ${B70_GENERATED_DIR})
# A settings file with a misspelled field does not build: the compiler's message names the file, the line, the field
# and the reason. The test runs the compiler over tests/model/settings_bad.cc.
add_test(NAME model_settings_refusal_test
         COMMAND ${CMAKE_CXX_COMPILER} -std=c++26 -freflection -fsyntax-only -I${CMAKE_SOURCE_DIR}/src -I${B70_GENERATED_DIR}
                 ${CMAKE_CURRENT_SOURCE_DIR}/model/settings_bad.cc)
set_tests_properties(model_settings_refusal_test PROPERTIES PASS_REGULAR_EXPRESSION
  "tests/model/settings_bad.jsonc:7: field 'memory.compresion' is not a field of this object; its fields: compression")
# ... and neither do settings that ask for what the model's plug-in does not take (model/limits.h), or a field that names
# no holder (model/holders.h): tests/model/limits_bad.cc, a case a kind.
foreach(_case
    "1;prompt.cut.2.rows.1..rows asks for 16384, the plug-in takes 4096 .2 cards"
    "2;choices.draft_trees asks for true, the plug-in takes false .1 card"
    "3;prompt.exchange.2.sums_l0_int8 asks for int8, the plug-in takes bf16 .2 cards"
    "4;splits.2: the plug-in does not run on 2 cards"
    "5;limits_bad.cc: field 'Bare::rows' names no holder"
    "6;drafters.0..inter is not what the drafter.s kernels are compiled for"
    "7;experts.host is not what the plug-in is built for")
  list(GET _case 0 _n)
  list(GET _case 1 _says)
  add_test(NAME model_limits_refusal_${_n}_test
           COMMAND ${CMAKE_CXX_COMPILER} -std=c++26 -freflection -fcontracts -fsyntax-only -DCASE=${_n}
                   -I${CMAKE_SOURCE_DIR}/src -I${B70_GENERATED_DIR} -isystem ${ZE_INCLUDE_DIRS}
                   ${CMAKE_CURRENT_SOURCE_DIR}/model/limits_bad.cc)
  set_tests_properties(model_limits_refusal_${_n}_test PROPERTIES PASS_REGULAR_EXPRESSION "${_says}")
endforeach()

# What each model's plug-in takes on one card and on two, written out (model/limits.h). Host only.
add_executable(limits_test model/limits_test.cc)
target_include_directories(limits_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(limits_test PRIVATE b70_model)
add_test(NAME limits_test COMMAND limits_test)

# the int8 KV cache's rotkv arithmetic on the host (src/common/kv8.h) - the
# probe's signs, binary16 RNE, the rotation and the quantiser. No device.
add_executable(kv8_test common/kv8_test.cc)
target_include_directories(kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kv8_test COMMAND kv8_test)
# ... and the f32 judges' simulation of it (tools/oracle/int8_sim.py kv8_*, qwen_forced.py --kv8) against kv8.h bit
# for bit on tools/oracle/kv8_sim_fixture.py's rows. No device.
add_executable(kv8_sim_test common/kv8_sim_test.cc)
target_include_directories(kv8_sim_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv8_sim_test PRIVATE b70_mqb_loader)
add_test(NAME kv8_sim_test COMMAND kv8_sim_test ${CMAKE_CURRENT_SOURCE_DIR}/common/kv8_sim_fixture.safetensors)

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
# src/mqb/mnemosyne's one door: everything outside the folder includes mqb_mnemosyne.h alone, and the folder includes
# nothing of the server's or the CLI's.
add_test(NAME kv_mnemosyne_door_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/kv_mnemosyne_door_lint.py
  ${CMAKE_SOURCE_DIR})
# no model and no drafter tells one request from several in its own code: the settings, the list tables and
# model::pages_of do.
add_test(NAME requests_as_data_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/requests_as_data_lint.py
  ${CMAKE_SOURCE_DIR})
# every request's KV in its copy's page pool: no engine names a KV of a request's own.
add_test(NAME kv_one_memory_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/kv_one_memory_lint.py
  ${CMAKE_SOURCE_DIR})
# the prompt pass's rows between cards cross through UbersMeerFiber alone: no model's file signals, waits for or
# copies another card's rows itself.
add_test(NAME ubers_meer_exchange_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/ubers_meer_exchange_lint.py
  ${CMAKE_SOURCE_DIR})
# no plug-in orders the chunks of a prompt: it states facts of its units, XMXCaesar finds the order (mqb/prefill/order.h).
add_test(NAME plugin_order_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/plugin_order_lint.py ${CMAKE_SOURCE_DIR})
# every function of the plug-ins' interfaces stands in common/plugin_interface.txt with the fact it asks for.
add_test(NAME plugin_interface_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/plugin_interface_lint.py ${CMAKE_SOURCE_DIR})
# every copy of a chat between a card and host memory is the copier's (mqb/mnemosyne/mqb_copier.h): no engine and no
# adapter appends one, makes a list for it or waits for one.
add_test(NAME kv_copier_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/kv_copier_lint.py ${CMAKE_SOURCE_DIR})
# No file outside src/model/ names a model: the rest asks the plug-in (model/model_family.h).
add_test(NAME model_names_lint COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/common/model_names_lint.py ${CMAKE_SOURCE_DIR})
set_tests_properties(model_names_lint PROPERTIES LABELS "host")

add_executable(safetensors_test mqb/loader/safetensors_test.cc)
target_include_directories(safetensors_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(safetensors_test PRIVATE b70_mqb_loader)
add_test(NAME safetensors_test COMMAND safetensors_test)

# the int8 lm_head's host quantisation, on synthetic rows.
add_executable(lm_head_int8_test mqb/loader/lm_head_int8_test.cc)
target_include_directories(lm_head_int8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(lm_head_int8_test PRIVATE b70_mqb_loader b70_model)
add_test(NAME lm_head_int8_test COMMAND lm_head_int8_test)

add_executable(quant_test mqb/loader/quant_test.cc)
target_include_directories(quant_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(quant_test PRIVATE b70_mqb_loader)
add_test(NAME quant_test COMMAND quant_test)


add_executable(dequant_fixture_test mqb/loader/dequant_fixture_test.cc)
target_include_directories(dequant_fixture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dequant_fixture_test PRIVATE b70_mqb_loader)
add_test(NAME dequant_fixture_test COMMAND dequant_fixture_test ${CMAKE_SOURCE_DIR}/tests/golden/dequant_fixture.safetensors)

# Muse Glimmer 1.5's numerics on the host (common/fq4.h) against tools/oracle/muse_fixture.py's own outputs: the
# packed fractional_q4 dequant, the per-token int8 activation codes and the 4-bit K/V round trip, bit for bit.
add_executable(muse_fq4_fixture_test model/muse15/muse_fq4_fixture_test.cc)
target_include_directories(muse_fq4_fixture_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_fq4_fixture_test PRIVATE b70_mqb_loader)
add_test(NAME muse_fq4_fixture_test COMMAND muse_fq4_fixture_test ${CMAKE_SOURCE_DIR}/tests/model/muse15/muse_fq4_fixture.safetensors)
set_tests_properties(muse_fq4_fixture_test PROPERTIES LABELS muse)
# model::Muse15Desc against the release's config.json and qat_quantization_spec.json (tests/model/muse15/).
add_executable(muse15_test model/muse15/muse15_test.cc)
target_include_directories(muse15_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse15_test PRIVATE b70_muse_model)
add_test(NAME muse15_test COMMAND muse15_test ${CMAKE_SOURCE_DIR}/tests/model/muse15)
set_tests_properties(muse15_test PROPERTIES LABELS muse)
# Mistral 5's descriptor against the release's params.json. Host only.
add_executable(mistral5_test model/mistral5/mistral5_test.cc)
target_include_directories(mistral5_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mistral5_test PRIVATE b70_mistral5_model)
add_test(NAME mistral5_test COMMAND mistral5_test ${CMAKE_SOURCE_DIR}/tests/model/mistral5)
# Its table of weights over the release's files: skips (77) without them.
add_executable(row_lists_test mqb/blocks/row_lists_test.cc)
target_include_directories(row_lists_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(row_lists_test PRIVATE b70_row_lists)
add_test(NAME row_lists_test COMMAND row_lists_test)
add_executable(mistral5_tensors_test model/mistral5/mistral5_tensors_test.cc)
target_include_directories(mistral5_tensors_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mistral5_tensors_test PRIVATE b70_mistral5_tensors)
add_test(NAME mistral5_tensors_test COMMAND mistral5_tensors_test mistralai/NemoChonk-Nano-95B-A7B-Preview)
set_tests_properties(mistral5_tensors_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(cpu_expert_latent_test mqb/experts/cpu_expert_latent_test.cc)
target_include_directories(cpu_expert_latent_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_options(cpu_expert_latent_test PRIVATE -ffp-contract=off)
target_link_libraries(cpu_expert_latent_test PRIVATE b70_mistral5_cpu_expert)
add_test(NAME cpu_expert_latent_test COMMAND cpu_expert_latent_test)
set_tests_properties(cpu_expert_latent_test PROPERTIES LABELS cpu TIMEOUT 600)

# the kernels that take any number of rows, on a card against the host
add_executable(any_rows_test kernels/any_rows_test.cc)
target_include_directories(any_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_options(any_rows_test PRIVATE -ffp-contract=off)
target_link_libraries(any_rows_test PRIVATE b70_prefill_host b70_mistral5_cpu_expert b70_l0)
b70_target_kernel_dir(any_rows_test)
add_dependencies(any_rows_test kernel_experts_latent_E512_T10_L768_I2048_CPU kernel_experts_latent_E512_T10_L768_I4096_CPU)
add_test(NAME any_rows_test COMMAND any_rows_test)
set_tests_properties(any_rows_test PROPERTIES TIMEOUT 1800)


# config.json's max_position_embeddings (text_config or top level), the
# bound of --max-len. Host only; inline JSON.
# b70-serve --prefix-cache-gb auto: host-only, the size rule over /proc/meminfo text.
# a drafter's origin on its startup line and the newer drafter named for an outdated one (cli/drafter_origin.h)
add_executable(drafter_origin_test cli/drafter_origin_test.cc)
target_include_directories(drafter_origin_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(drafter_origin_test PRIVATE b70_mqb_loader)
add_test(NAME drafter_origin_test COMMAND drafter_origin_test)
add_executable(prefix_cache_size_test cli/prefix_cache_size_test.cc)
target_include_directories(prefix_cache_size_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefix_cache_size_test PRIVATE b70_mqb_serve)
add_test(NAME prefix_cache_size_test COMMAND prefix_cache_size_test)

add_executable(trained_context_test mqb/loader/trained_context_test.cc)
target_include_directories(trained_context_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(trained_context_test PRIVATE b70_mqb_loader)
add_test(NAME trained_context_test COMMAND trained_context_test)

add_executable(qwen35_test model/qwen38/qwen35_test.cc)
target_include_directories(qwen35_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen35_test PRIVATE b70_model)
add_test(NAME qwen35_test COMMAND qwen35_test)

# the model descriptor (host-only).
add_executable(model_desc_test model/model_desc_test.cc)
target_include_directories(model_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(model_desc_test PRIVATE b70_model)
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
  kernel_linear_step_int4_M1_K5120_N16384_S1_L1 kernel_linear_step_int4_M1_K6144_N5120_S4_L0
  kernel_linear_step_int4_M1_K5120_N34816_S8_L0 kernel_linear_step_int4_M1_K17408_N5120_S4_L0
  kernel_linear_step_int4_M1_K5120_N14336_S2_L0 kernel_linear_step_int4_M1_K5120_N248320_S1_L1
  kernel_linear_step_bf16_M1_K5120_N128_C16_S16 kernel_linear_step_bf16_M1_K5120_N248320
  kernel_linear_step_int8_M1_K5120_N248320)
add_test(NAME kernel_table_test COMMAND kernel_table_test)

# Every decode allocation, sized from the model constants: the two byte totals
# are pinned so a size change has to be argued for in the test's arithmetic.
add_executable(buffers_test model/qwen38/buffers_test.cc)
target_include_directories(buffers_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(buffers_test PRIVATE b70_runtime b70_l0 b70_model)
add_test(NAME buffers_test COMMAND buffers_test)

# Qwen3.8's buffer sizes from the size functions alone: buffers_test's table. No device, no checkpoint.
add_executable(memory_plan_test model/qwen38/memory_plan_test.cc)
target_include_directories(memory_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(memory_plan_test PRIVATE b70_plan)
add_test(NAME memory_plan_test COMMAND memory_plan_test)
# The startup log's VRAM chart (mqb/serve/vram_bars.h), host only: 64 cells, free stretches, shades, wrap, ASCII.
add_executable(vram_bars_test mqb/serve/vram_bars_test.cc)
target_include_directories(vram_bars_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vram_bars_test PRIVATE b70_plan)
add_test(NAME vram_bars_test COMMAND vram_bars_test)
# the batching probe's row table, its rules and the layouts' memory (mqb/blocks/batch_rows.h), host only.
add_executable(batch_rows_test mqb/blocks/batch_rows_test.cc)
target_include_directories(batch_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(batch_rows_test PRIVATE b70_plan)
add_test(NAME batch_rows_test COMMAND batch_rows_test)

# the rows Qwen3.8's lists of draft trees read and write, worked out without a card
add_executable(qwen38_tree_reach_test model/qwen38/qwen38_tree_reach_test.cc)
target_include_directories(qwen38_tree_reach_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen38_tree_reach_test PRIVATE b70_family_qwen38 b70_dflash_plan)
add_test(NAME qwen38_tree_reach_test COMMAND qwen38_tree_reach_test)
# the slots' KV page allocator (mqb/mnemosyne/kv_pool.h), host only.
add_executable(kv_pool_test mqb/mnemosyne/kv_pool_test.cc)
target_include_directories(kv_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv_pool_test PRIVATE b70_plan)
add_test(NAME kv_pool_test COMMAND kv_pool_test)
# the same allocator against a model of it: take, release with kept pages, share, make_private, grow and shrink in
# one random sequence.
add_executable(kv_pool_model_test mqb/mnemosyne/kv_pool_model_test.cc)
target_include_directories(kv_pool_model_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kv_pool_model_test PRIVATE b70_plan)
add_test(NAME kv_pool_model_test COMMAND kv_pool_model_test)
# the KV page pool's growth into the expert cache (mqb/mnemosyne/kv_elastic.h) over a mock of the driver's virtual memory.
add_executable(kv_elastic_test mqb/mnemosyne/kv_elastic_test.cc)
target_include_directories(kv_elastic_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME kv_elastic_test COMMAND kv_elastic_test)
# the copier of chats between the cards and host memory (mqb/mnemosyne/mqb_copier.h) over lists that record their copies.
add_executable(mqb_copier_test mqb/mnemosyne/mqb_copier_test.cc)
target_include_directories(mqb_copier_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME mqb_copier_test COMMAND mqb_copier_test)
# what a block of K/V rows costs the copier on Qwen3.8, one card and two (model/qwen38/qwen38_pieces.h): commands, counted.
add_executable(qwen38_pieces_test model/qwen38/qwen38_pieces_test.cc)
target_include_directories(qwen38_pieces_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen38_pieces_test PRIVATE b70_plan)
add_test(NAME qwen38_pieces_test COMMAND qwen38_pieces_test)

# The five checkpoint-labelled tests below (loader::load, argv[1] or [3])
# default with no argument to the HF repo id
# "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ", which mqb::loader::resolve_snapshot
# (src/mqb/loader/snapshot.cc) follows through the cache's refs/main pointer -
# whatever revision was downloaded last, not necessarily one this
# loader accepts: refs/main can point at a snapshot whose config.json carries
# a non-exclusion dynamic-quant rule, which src/mqb/loader/encodings/gptq.cc
# refuses. A bare `ctest` must not depend on that pointer,
# so every add_test below for these five passes a snapshot directory
# explicitly - resolve_snapshot takes a directory verbatim, bypassing
# refs/main entirely. An overridable default rather than a hardcoded path: a
# CMake cache variable (B70_TEST_SNAPSHOT), defaulted to the gate checkpoint's
# known-good snapshot, resolved against $HF_HOME (or ~/.cache/huggingface) the
# same way the loader itself does. Override with -DB70_TEST_SNAPSHOT=<dir> at
# configure time when the cache holds another snapshot; this never
# mutates the HF cache itself.
#
# The gate checkpoint is urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ at snapshot 84575a1 (GPTQ g64
# sym, bf16 lm_head, exclusion-only dynamic rules). A golden set belongs to one checkpoint's weights: the
# golden registrations below take B70_TEST_ORACLE_DIR, one golden set per
# checkpoint (tools/oracle/README.md), and SKIP (77) until it is there.
if(DEFINED ENV{HF_HOME})
  set(_b70_hf_home "$ENV{HF_HOME}")
else()
  set(_b70_hf_home "$ENV{HOME}/.cache/huggingface")
endif()
# b70_hf_snapshot(VAR REPO_DIR PINNED SUFFIX TYPE DOC): VAR = REPO_DIR's snapshot in the HF cache - the one refs/main
# names (what is downloaded), PINNED when the cache has no refs/main - plus SUFFIX (a file inside, or empty). A cached
# value that no longer exists (the snapshot moved on: a re-download, a new upstream revision) is replaced; one that
# exists - an override with -D - is kept.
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
# Without B70_DATA the root does not exist and those tests skip (77). Cached in-tree paths
# (<source>/oracle-out-<name>) are dropped, so the defaults below apply.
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


# The kernels of Qwen3.8's plain step, by name, for the tests below that run it. (src/cli/b70-decode depends on all
# kernels instead: src/cli/CMakeLists.txt.)
set(B70_DECODE_LIST_KERNELS
  kernel_embedding_step_M1 kernel_head_argmax_stage1_M1 kernel_head_argmax_stage2
  kernel_residual_step_fold_M1_K5120_SP0_G20 kernel_residual_step_fold_M1_K5120_SP4_G20
  kernel_residual_step_norm_M1_K5120_G20_W20
  kernel_residual_step_silu_mul_M1 kernel_residual_step_gated_head_M1 kernel_delta_step_M1
  kernel_attention_step_prep_M1 kernel_attention_step_walk_M1_T${ATTN_V2_TGT}
  kernel_linear_step_int4_M1_K5120_N16384_S1_L1 kernel_linear_step_int4_M1_K5120_N14336_S2_L0
  kernel_linear_step_int4_M1_K6144_N5120_S4_L0 kernel_linear_step_int4_M1_K5120_N34816_S8_L0
  kernel_linear_step_int4_M1_K17408_N5120_S4_L0 kernel_linear_step_int4_M1_K5120_N248320_S1_L1
  kernel_linear_step_bf16_M1_K5120_N128_C16_S16 kernel_linear_step_bf16_M1_K5120_N248320
  kernel_linear_step_int8_M1_K5120_N248320)

# A recorded step, replayed, gives the same bits. Needs the real checkpoint and a card (label `checkpoint`).
add_executable(replay_determinism_test mqb/engine/replay_determinism_test.cc)
target_include_directories(replay_determinism_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(replay_determinism_test PRIVATE b70_mqb_engine_sides b70_model_registry b70_mqb_loader b70_l0)
add_dependencies(replay_determinism_test ${B70_DECODE_LIST_KERNELS})
add_test(NAME replay_determinism_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT})
set_tests_properties(replay_determinism_test PROPERTIES LABELS checkpoint TIMEOUT 900)

# --- the prompt pass's kernels ---------------------------
# Every binary the prefill walk opens. The decode list is part of it because
# `step_head`'s lm_head and its two argmax stages ARE decode's own M = 1
# binaries -- the prefill path re-uses them rather than compiling a second
# copy, which is also why the module count below is not a new number. The L0
# backend's own binaries are in the list too: linear_prompt_bf16 IS
# its linears' and its attention's GEMM, and the slab dequants feed them.
set(B70_PREFILL_KERNELS
  kernel_linear_prompt_bf16_short_A2_B2_S4 kernel_linear_prompt_bf16_short_A4_B2_S4
  kernel_linear_prompt_bf16_short_A2_B2_S4_SILU kernel_linear_prompt_bf16_short_A4_B2_S4_SILU
  kernel_linear_prompt_int4_A4_B1_S1_L0 kernel_linear_prompt_int4_A4_B1_S1_L1
  kernel_linear_prompt_int4_A8_B1_S2_L0 kernel_linear_prompt_int4_A8_B1_S2_L1
  kernel_linear_prompt_int4_A1_B2_S4_L0_SILU kernel_linear_prompt_int4_A4_B2_S1_L0_SILU
  kernel_linear_prompt_int4_A8_B1_S4_L0_SLM_SILU
  kernel_embedding_prompt kernel_residual_prompt_fold_K5120_SP0_G20
  kernel_residual_prompt_fold_K5120_SP1_G20 kernel_residual_prompt_norm_K5120_G20_W20
  kernel_residual_prompt_silu_mul kernel_delta_prompt_head kernel_linear_prompt_rows_bf16 kernel_linear_prompt_rows_bf16_wide_slab_K5120_N128_P256 kernel_delta_prompt_conv_AB256
  kernel_attention_prompt_prep_q16 kernel_attention_prompt_composed kernel_attention_prompt kernel_attention_prompt_pair kernel_attention_prompt_split kernel_attention_prompt_merge
  kernel_delta_prompt_conv kernel_delta_prompt_wy kernel_delta_prompt_scan
  kernel_delta_prompt_front_PL kernel_delta_prompt_scan_OB kernel_delta_prompt_head_OB kernel_delta_prompt_wy_WB kernel_delta_prompt_intra
  kernel_delta_prompt_front_PB kernel_delta_prompt_head_PB kernel_linear_prompt_bf16_T0_B16 kernel_linear_prompt_bf16_T0_B16_R kernel_linear_prompt_int8_B16
  kernel_linear_unpack_int4_tile_K5120_N16384_L1_T0
  kernel_linear_unpack_int4_tile_K6144_N5120_L0_T0
  kernel_linear_unpack_int4_tile_K5120_N34816_L0_T0
  kernel_linear_unpack_int4_tile_K17408_N5120_L0_T0
  kernel_linear_unpack_int4_tile_K5120_N14336_L0_T0
  kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_T1 kernel_linear_prompt_bf16_T0_SILU
  kernel_linear_unpack_int4_1024_K5120_N16384_L1 kernel_linear_unpack_int4_1024_K6144_N5120_L0
  kernel_linear_unpack_int4_1024_K5120_N34816_L0 kernel_linear_unpack_int4_1024_K17408_N5120_L0
  kernel_linear_unpack_int4_1024_K5120_N14336_L0
  # the walk of a chunk wider than 2048 rows.
  kernel_linear_prompt_bf16_T0_R kernel_linear_prompt_bf16_T0_SILU_R
  kernel_linear_unpack_int4_1024_K5120_N16384_L1_BS kernel_linear_unpack_int4_1024_K6144_N5120_L0_BS
  kernel_linear_unpack_int4_1024_K5120_N34816_L0_BS kernel_linear_unpack_int4_1024_K17408_N5120_L0_BS
  kernel_linear_unpack_int4_1024_K5120_N14336_L0_BS
  # h8 path, which `--prefill-backend l0-int8` runs (linear_prompt_int8_colmax is in the
  # linear_prompt_int8_requant binaries).
  kernel_linear_prompt_int8_quant_K5120 kernel_linear_prompt_int8_quant_K6144 kernel_linear_prompt_int8_quant_K17408
  kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20 kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20
  kernel_linear_prompt_int8_requant_L0 kernel_linear_prompt_int8_requant_L1 kernel_linear_prompt_int8 kernel_linear_prompt_int8_SILU
  # out_proj / o_proj / down folding into the residual in the int8 GEMM's store.
  kernel_linear_prompt_int8_RES
  # the int8 GEMM's 128-row work-groups (kernels::linear::pf_gemm_i8_wg_m)
  kernel_linear_prompt_int8_M128 kernel_linear_prompt_int8_M128_B16 kernel_linear_prompt_int8_M128_RES kernel_linear_prompt_int8_M128_SILU
  # the operands rotated and quantised from fp32 in their producers (mqb/prefill/fp32_operands.h)
  kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20_F32 kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20_F32
  kernel_residual_prompt_fold_norm_quant_K5120_SP0_G20_F32_X kernel_residual_prompt_fold_norm_quant_K5120_SP1_G20_F32_X
  kernel_delta_prompt_head_OB_F32 kernel_delta_prompt_head_PB_F32 kernel_attention_prompt_composed_F32
  ${B70_DECODE_LIST_KERNELS})
if(B70_KV8)
  list(APPEND B70_PREFILL_KERNELS kernel_attention_prompt_gate_kv8_F32)
endif()
if(B70_TP)   # a tp card's
  list(APPEND B70_PREFILL_KERNELS kernel_residual_prompt_norm_quant_K5120_G20_F32 kernel_residual_prompt_norm_quant_K5120_G20_F32_X
       kernel_delta_prompt_head_GK8V24_OB_F32 kernel_attention_prompt_composed_Q12KV2_F32)
  if(B70_KV8)
    list(APPEND B70_PREFILL_KERNELS kernel_attention_prompt_gate_kv8_Q12KV2_F32)
  endif()
endif()

# The prompt pass's kernels need no scratch: the walk's pf_* binaries, every entry (its immediate list keeps the
# scratch it first got, which a decode list's larger scratch frees).
add_executable(prefill_scratch_test kernels/prefill/prefill_scratch_test.cc)
target_include_directories(prefill_scratch_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(prefill_scratch_test PRIVATE b70_l0)
b70_target_kernel_dir(prefill_scratch_test)
add_dependencies(prefill_scratch_test ${B70_PREFILL_KERNELS})
list(TRANSFORM B70_PREFILL_KERNELS REPLACE "^kernel_" "" OUTPUT_VARIABLE _prefill_bins)
add_test(NAME prefill_scratch_test COMMAND prefill_scratch_test ${_prefill_bins})
# down's fp32-operand forms (B70_FP32_OPERANDS; the fused ones are in B70_PREFILL_KERNELS above)
set(_fp32_operand_bins linear_prompt_int8_SILU_F32 linear_prompt_int8_M128_SILU_F32 linear_prompt_int8_quant_K17408_F32 linear_prompt_int8_quant_K8704_F32)
list(TRANSFORM _fp32_operand_bins PREPEND kernel_ OUTPUT_VARIABLE _fp32_operand_targets)
add_dependencies(prefill_scratch_test ${_fp32_operand_targets})
add_test(NAME prefill_scratch_fp32_operands_test COMMAND prefill_scratch_test ${_fp32_operand_bins})

# --- b70-decode's host-side rejections ---------------------------------------
# These argument rejections
# short-circuit BEFORE `l0::Context` is constructed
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
# which `usage()`'s own "b70-decode <snapshot-or-repo>" lines do not match).
# HF_HOME names no folder: what a refusal says never hangs on the checkpoints this machine has downloaded.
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
    ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1;HF_HOME=${CMAKE_BINARY_DIR}/no-hf-cache" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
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
# legitimate; beyond kVocab embedding_step would read past the allocation).
set(B70_OOV_IDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/oov.ids)

# The flag parser's own refusals, and every flag accepted (the run gets past the parser to the model, which does not
# exist).
b70_cli_reject(cli_reject_flag_needs_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n EXPECT "--n needs a value")
b70_cli_reject(cli_reject_flag_u32_text ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n x
  EXPECT "--n expects a non-negative integer, got 'x'")
b70_cli_reject(cli_reject_flag_u32_range ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4294967296
  EXPECT "--n is out of range: 4294967296")
b70_cli_reject(cli_reject_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
b70_cli_reject(cli_reject_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
b70_cli_reject(cli_reject_flag_no_model --ids ${B70_OK_IDS} --n 4 EXPECT "a snapshot directory or HF repo id is required")
b70_cli_reject(cli_reject_flag_kv_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --kv-cache fp8
  EXPECT "--kv-cache / B70_KV_CACHE fp8: expected bf16 or int8")
b70_cli_reject(cli_reject_flag_parallel_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel 3
  EXPECT "--parallel expects auto, 1, tp, replica or replica-tp, got '3'")
b70_cli_reject(cli_reject_flag_parallel_pp_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel pp
  EXPECT "--parallel pp is not supported - use tp, replica or replica-tp")
b70_cli_reject(cli_accept_flags_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --max-len auto --kv-cache bf16
  --parallel 1 --spec off --prefill-chunk 256 --prefill-backend l0 EXPECT "not a directory and not an <org>/<name> repo id")
b70_cli_reject(cli_accept_flags_bench ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64 --prefill-chunk 64
  --prefill-backend l0-int8 --max-len 4096 EXPECT "not a directory and not an <org>/<name> repo id")
# a --prefill-length list passes every check before the model is read.
b70_cli_reject(cli_accept_prefill_length_list ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64,128 --max-len 4096
  EXPECT "not a directory and not an <org>/<name> repo id")
b70_cli_reject(cli_accept_flags_profile ${B70_NO_MODEL} --profile --depth 64 --steps 2
  EXPECT "not a directory and not an <org>/<name> repo id")
b70_cli_reject(cli_reject_pipeline_split_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --pipeline-split 32
  EXPECT "unknown option '--pipeline-split'")
# --help: exit 0, every flag named.
add_test(NAME cli_decode_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_decode_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_decode_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_decode_help $<TARGET_FILE:b70-decode> --ids --n --spec --spec-max --draft-model --max-len --parallel
  --bench --depth --tg --prefill-length --prefill-chunk --profile --steps --dump-taps --kv-cache
  --prefill-backend)

# --ids beside --bench is one run of each on one load: accepted (the run gets past the parser to the model).
b70_cli_reject(cli_accept_ids_and_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --bench --tg 8 --prefill-length 64
  EXPECT "not a directory and not an <org>/<name> repo id")
# "--n belongs to --ids" - --bench sizes its run with --depth and --tg.
b70_cli_reject(cli_reject_n_with_bench ${B70_NO_MODEL} --bench --n 4)
# "--depth and --tg belong to --bench" - the mirror of the case above.
b70_cli_reject(cli_reject_depth_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --depth 64)
b70_cli_reject(cli_reject_tg_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --tg 8)
# "--prefill-backend expects l0 or l0-int8".
b70_cli_reject(cli_reject_prefill_backend_value ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend cuda EXPECT "--prefill-backend expects l0 or l0-int8")
b70_cli_reject(cli_reject_turbo_unknown ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend l0-int8 --turbo EXPECT "unknown option")
# the int8 prompt pass's startup notice - printed with l0-int8 on the dense model, not with l0. A real load (the
# checkpoint names the model), so `checkpoint`; each run must reach its card's memory line.
function(b70_int8_notice name want snapshot backend)
  add_test(NAME ${name} COMMAND sh -c [==[
want=$1
shift
out=$("$@" 2>&1)
printf '%s
' "$out" >&2
printf '%s
' "$out" | grep -q ', card 0 of 1: weights ' || { echo "b70_int8_notice: the run never loaded" >&2; exit 1; }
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
b70_cli_reject(cli_reject_oov_id ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OOV_IDS} --n 4
  EXPECT "outside the vocabulary")
# a dropped model refused at startup by its config.json's architecture (tests/cli/config_qwen35_moe) and by its
# name (a repo id that is not on the machine: nothing is resolved or downloaded first).
set(B70_DROPPED_REFUSAL "Ornith 1.5 35B-A3B is not supported")
b70_cli_reject(cli_reject_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe --ids ${B70_OK_IDS}
  --n 4 EXPECT "${B70_DROPPED_REFUSAL}")
b70_cli_reject(cli_reject_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ --ids ${B70_OK_IDS} --n 4
  EXPECT "${B70_DROPPED_REFUSAL}")
# --profile is a third mode, exclusive with the other two: each launch signals
# an event of its own, so it can never produce a bench row, and it sizes its own run with --depth and --steps rather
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
# `--prefill-length` / `--prefill-chunk`.
# These four are host-side argument validation. Each names its message: "exit 1 before the device" is
# also what an unknown flag does, and without EXPECT these cases would pass on a
# binary that had never heard of the flag.
b70_cli_reject(cli_reject_prefill_length_without_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  --prefill-length 64 EXPECT "--prefill-length belongs to --bench")
b70_cli_reject(cli_reject_prefill_length_and_depth ${B70_NO_MODEL} --bench --prefill-length 64
  --depth 64 EXPECT "--prefill-length and --depth are exclusive")
b70_cli_reject(cli_reject_prefill_length_zero ${B70_NO_MODEL} --bench --prefill-length 0
  EXPECT "--prefill-length 0 would prefill nothing")
b70_cli_reject(cli_reject_prefill_chunk_word ${B70_NO_MODEL} --bench --prefill-length 64 --prefill-chunk wide
  EXPECT "--prefill-chunk expects auto, 4k, 8k, 16k or a number of rows, got 'wide'")
# --max-len is `auto` or a positive integer, parsed host-side, before the snapshot or
# the device is touched.
b70_cli_reject(cli_reject_max_len_zero ${B70_NO_MODEL} --bench --max-len 0
  EXPECT "--max-len 0 is not a model length")
b70_cli_reject(cli_reject_max_len_word ${B70_NO_MODEL} --bench --max-len big
  EXPECT "--max-len expects auto or a positive integer")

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
  add_executable(grammar_mask_test mqb/chat/grammar_mask_test.cc)
  target_include_directories(grammar_mask_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(grammar_mask_test PRIVATE b70_server b70_tokenizer b70_mqb_loader)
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
  add_executable(prompt_order_test mqb/chat/prompt_order_test.cc)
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
  set_tests_properties(golden_server_test PROPERTIES TIMEOUT 600 LABELS checkpoint)   # its server opens a card

  # Host sampling: the sampler function alone, over
  # synthetic logits rows -- no device, no checkpoint, no Engine instantiated.
  add_executable(sampling_test mqb/scheduler/sampling_test.cc)
  target_include_directories(sampling_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(sampling_test PRIVATE b70_server b70_tokenizer b70_runtime b70_mqb_loader
    b70_model b70_l0 b70_prefill_host)
  add_test(NAME sampling_test COMMAND sampling_test)

endif()

# The prompt pass's split rule on the host (model/qwen38/attn.h): the span count, the span taken at Qwen3.8's heads
# and a tp card's by depth and width, the int8 forms, and where the passes cut at the grid. Host only.
add_executable(flash_split_rule_test model/qwen38/flash_split_rule_test.cc)
target_include_directories(flash_split_rule_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(flash_split_rule_test PRIVATE b70_prefill_host b70_model)
b70_target_kernel_dir(flash_split_rule_test)
add_test(NAME flash_split_rule_test COMMAND flash_split_rule_test)

# --- the int8 KV cache (`--kv-cache int8`, src/kernels/attention/cache_int8.cl) ----------------
# `kv8` labels all of them: `ctest -L kv8`.
if(B70_KV8)
  set(B70_KV8_KERNELS
    kernel_attention_step_prep_M1_KV8 kernel_attention_step_prep_M2_KV8 kernel_attention_step_prep_M3_KV8 kernel_attention_step_prep_M4_KV8
    kernel_attention_step_walk_M1_T${ATTN_V2_TGT}_KV8 kernel_attention_step_walk_M2_T${ATTN_V2_TGT}_KV8
    kernel_attention_step_walk_M3_T${ATTN_V2_TGT}_KV8 kernel_attention_step_walk_M4_T${ATTN_V2_TGT}_KV8
    kernel_attention_prompt_prep_kv8 kernel_attention_prompt_kv8 kernel_attention_prompt_kv8_raw kernel_attention_prompt_kv8_raw_pair
    kernel_attention_prompt_gate_kv8 kernel_attention_prompt_kv8_split kernel_attention_prompt_kv8_raw_split
    kernel_attention_prompt_prep_kv8_I8S kernel_attention_prompt_kv8_raw_pair_I8S)   # (the int8 pass's scores)
  if(B70_MTP)
    list(APPEND B70_KV8_KERNELS kernel_attention_step_prep_M1_S1_KV8 kernel_attention_step_prep_M2_S1_KV8
      kernel_attention_step_prep_M3_S1_KV8 kernel_attention_step_prep_M4_S1_KV8)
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
      add_dependencies(kv8_kernels_test kernel_attention_step_prep_M${MM}_KV8 kernel_attention_step_walk_M${MM}_T${ATTN_V2_TGT}_KV8)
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
    kernel_attention_prompt_kv8 kernel_attention_prompt_kv8_raw kernel_attention_prompt_kv8_raw_pair kernel_attention_prompt_gate_kv8)
  # The split-K short-chunk attention (both KV forms) against the single-pass kernels and fp64.
  add_executable(flash_split_test kernels/prefill/flash_split_test.cc)
  target_include_directories(flash_split_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels/prefill)
  target_link_libraries(flash_split_test PRIVATE b70_l0)
  b70_target_kernel_dir(flash_split_test)
  add_dependencies(flash_split_test kernel_attention_prompt kernel_attention_prompt_split kernel_attention_prompt_merge
    kernel_attention_prompt_kv8_raw kernel_attention_prompt_kv8_raw_split kernel_attention_prompt_kv8_split)
  add_test(NAME flash_split_test COMMAND flash_split_test)
  set_tests_properties(flash_split_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # The span-fold builds: a row's pf_o words bitwise the same in a 2048-row chunk's walk and in a short chunk's split
  # (bf16 and int8 cache, bf16 and int8 scores, one card's and a tp card's heads, contiguous and paged).
  set(_fold attention_prompt_pair attention_prompt_split attention_prompt_merge attention_prompt_kv8_raw_pair attention_prompt_kv8_split
      attention_prompt_kv8_raw_split attention_prompt_kv8_raw_pair_I8S attention_prompt_kv8_split_I8S
      attention_prompt_kv8_raw_split_I8S)
  set(_fold_today attention_prompt_pair attention_prompt_kv8_raw_pair attention_prompt_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(n attention_prompt attention_prompt_split attention_prompt_kv8_raw attention_prompt_kv8_split
            attention_prompt_kv8_raw_split attention_prompt_kv8_raw_pair_I8S attention_prompt_kv8_split_I8S
            attention_prompt_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_PG${KV_PAGE})
    endforeach()
    list(APPEND _fold_today attention_prompt_PG${KV_PAGE} attention_prompt_kv8_raw_PG${KV_PAGE}
         attention_prompt_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    foreach(n attention_prompt attention_prompt_split attention_prompt_merge attention_prompt_kv8_raw attention_prompt_kv8_split
            attention_prompt_kv8_raw_split attention_prompt_kv8_raw_pair_I8S attention_prompt_kv8_split_I8S
            attention_prompt_kv8_raw_split_I8S)
      list(APPEND _fold ${n}_Q12KV2)
      if(B70_MTP AND B70_VERIFY_M8 AND NOT n STREQUAL "attention_prompt_merge")
        list(APPEND _fold ${n}_Q12KV2_PG${KV_PAGE})
      endif()
    endforeach()
    list(APPEND _fold_today attention_prompt_Q12KV2 attention_prompt_kv8_raw_Q12KV2 attention_prompt_kv8_raw_pair_I8S_Q12KV2)
    if(B70_MTP AND B70_VERIFY_M8)
      list(APPEND _fold_today attention_prompt_Q12KV2_PG${KV_PAGE} attention_prompt_kv8_raw_Q12KV2_PG${KV_PAGE}
           attention_prompt_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE})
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
    ${B70_KERNEL_DIR}/attention_prompt_kv8_raw.bin --raw)
  set_tests_properties(kv8_flash_raw_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  add_test(NAME kv8_flash_raw_pair_bitwise_test COMMAND kv8_flash_bitwise_test
    ${B70_KERNEL_DIR}/attention_prompt_kv8_raw_pair.bin --raw --pair)
  set_tests_properties(kv8_flash_raw_pair_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 1800)
  # the int8 prompt pass: the int8-score writer and pair (attention/cache_int8.cl KV8_I8S) - the writer bitwise its host twin, the pair
  # bitwise the bf16 pair on power-of-two q scales (and paged bitwise contiguous), real scales against the CPU twin.
  add_executable(kv8_i8s_test kernels/kv8_i8s_test.cc)
  target_include_directories(kv8_i8s_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
    ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(kv8_i8s_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_i8s_test)
  add_dependencies(kv8_i8s_test kernel_attention_prompt_prep_kv8_I8S kernel_attention_prompt_kv8_raw_pair
    kernel_attention_prompt_kv8_raw_pair_I8S)
  if(B70_MTP AND B70_VERIFY_M8)
    add_dependencies(kv8_i8s_test kernel_attention_prompt_kv8_raw_pair_I8S_PG${KV_PAGE})
  endif()
  if(B70_TP)
    add_dependencies(kv8_i8s_test kernel_attention_prompt_kv8_raw_Q12KV2 kernel_attention_prompt_kv8_raw_pair_I8S_Q12KV2)
  endif()
  add_test(NAME kv8_i8s_test COMMAND kv8_i8s_test)
  set_tests_properties(kv8_i8s_test PROPERTIES LABELS kv8 SKIP_RETURN_CODE 77 TIMEOUT 1800)

  add_ocloc_kernel(kv8_scale_test SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_scale_test.cl
    DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
    DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/attention/cache_int8.cl OPTIONS -cl-intel-256-GRF-per-thread)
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
    DEFINES CTRL_POS=0 CTRL_NACT=1 KV8_DEC=1 M=1 TGT=32 DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/attention/cache_int8.cl)
  add_executable(kv8_decode_bitwise_test kernels/kv8_decode_bitwise_test.cc)
  target_include_directories(kv8_decode_bitwise_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(kv8_decode_bitwise_test PRIVATE b70_l0)
  b70_target_kernel_dir(kv8_decode_bitwise_test)
  add_dependencies(kv8_decode_bitwise_test ${KV8_DECODE_PROBE_KERNELS} kernel_kv8_decode_scale_prod
    kernel_attention_step_walk_M1_T32_KV8 kernel_attention_step_walk_M2_T32_KV8 kernel_attention_step_walk_M3_T32_KV8
    kernel_attention_step_walk_M4_T32_KV8)
  if(TARGET kernel_attention_step_walk_M8_T32_KV8_ROWS)
    target_compile_definitions(kv8_decode_bitwise_test PRIVATE B70_KV8_TEST_ROWS=1)
    add_dependencies(kv8_decode_bitwise_test kernel_attention_step_walk_M8_T32_KV8_ROWS)
    # The production row reader at M = 2..7 too, each against the frozen reader's BATCH_ROWS build.
    foreach(_m 2 3 4 5 6 7)
      add_ocloc_kernel(kv8_decode_probe0_M${_m}_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kernels/kv8_decode_control.cl
        DEFINES CTRL_POS=0 CTRL_NACT=1 M=${_m} TGT=32 KV8_PROBE_KIND=0
                BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4
        DEPENDS ${CMAKE_SOURCE_DIR}/tools/probe/kv8_decode_loads.cl)
      add_dependencies(kv8_decode_bitwise_test kernel_kv8_decode_probe0_M${_m}_ROWS kernel_attention_step_walk_M${_m}_T32_KV8_ROWS)
    endforeach()
  endif()
  add_test(NAME kv8_decode_bitwise_test COMMAND kv8_decode_bitwise_test)
  set_tests_properties(kv8_decode_bitwise_test PROPERTIES LABELS kv8 TIMEOUT 600)

  # The same over the int8 cache: B70_KV_CACHE=int8 (mqb::mnemosyne::default_kv_cache)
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

  foreach(exe replay_determinism_test
              )
    if(TARGET ${exe})
      add_dependencies(${exe} ${B70_KV8_KERNELS})
    endif()
  endforeach()

  add_test(NAME replay_determinism_kv8_test COMMAND replay_determinism_test ${B70_TEST_SNAPSHOT})
  b70_kv8_twin(replay_determinism)
endif()

# The MoE prompt pass's host reference (tests/kernels/pf_moe_ref.h): the sort's invariants and tile bound, row
# independence, the combine == decode's, the whole chunk against decode's chain. Host only.
add_executable(pf_moe_ref_test kernels/pf_moe_ref_test.cc)
target_include_directories(pf_moe_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME pf_moe_ref_test COMMAND pf_moe_ref_test)

# delta_prompt_front (the GDN front's conv1d + SiLU and l2norm in one launch) against the two launches it replaces.
add_executable(gdn_front_test kernels/prefill/gdn_front_test.cc)
target_include_directories(gdn_front_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(gdn_front_test PRIVATE b70_l0)
b70_target_kernel_dir(gdn_front_test)
add_dependencies(gdn_front_test kernel_delta_prompt_conv kernel_delta_prompt_conv_AB256 kernel_delta_prompt_front_PL kernel_delta_prompt_front_PB)
add_test(NAME gdn_front_test COMMAND gdn_front_test)
set_tests_properties(gdn_front_test PROPERTIES LABELS "prefill")
# the q4m heads' (16 / 2) prompt-pass attention prep with the MTP head's KV out.
if(B70_MTP AND TARGET pf_attn_prep_kvo_test AND B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  add_dependencies(pf_attn_prep_kvo_test kernel_attention_prompt_prep_q16_Q16KV2 kernel_attention_prompt_prep_q16_Q16KV2_KVO)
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
      ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1;HF_HOME=${CMAKE_BINARY_DIR}/no-hf-cache" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
  endfunction()
  # The flag parser's own refusals, and every flag accepted.
  b70_serve_reject(cli_reject_serve_flag_needs_value ${B70_NO_MODEL} --port EXPECT "--port needs a value")
  b70_serve_reject(cli_reject_serve_flag_u32 ${B70_NO_MODEL} --port x EXPECT "--port expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_port ${B70_NO_MODEL} --port 65536 EXPECT "--port is out of range")
  b70_serve_reject(cli_reject_serve_otlp_without_metrics ${B70_NO_MODEL} --otlp-traces-endpoint http://127.0.0.1:4318
    EXPECT "--otlp-traces-endpoint exports request traces, which run only with --metrics")
  b70_serve_reject(cli_reject_serve_flag_seqs_zero ${B70_NO_MODEL} --max-num-seqs 0
    EXPECT "--max-num-seqs 0 would serve no request")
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
    EXPECT "--vision: d1 reads no images")
  b70_serve_reject(cli_reject_serve_d1_request_timeout ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --request-timeout 30
    EXPECT "--request-timeout: d1 writes no text")
  b70_serve_reject(cli_reject_serve_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
  b70_serve_reject(cli_reject_serve_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
  b70_serve_reject(cli_reject_serve_flag_no_model --port 1 EXPECT "a snapshot directory or HF repo id is required")
  b70_serve_reject(cli_reject_serve_missing_snapshot ${B70_NO_MODEL} --port 0
    EXPECT "not a directory and not an <org>/<name> repo id")
  b70_serve_reject(cli_accept_serve_flags ${B70_NO_MODEL} --host 127.0.0.1 --port 8001 --max-len 8192 --max-num-seqs 1
    --log-requests /nonexistent/log --prefix-cache-gb 0 --prefix-split-last --spec mtp --spec-max 2 --prefill-backend l0
    --kv-cache bf16 --parallel 1 EXPECT "not a directory and not an <org>/<name> repo id")
  b70_serve_reject(cli_accept_serve_flags_draft ${B70_NO_MODEL} --spec dflash --draft-model /nonexistent/drafter
    --prefix-cache-gb auto --parallel auto --max-len auto
    EXPECT "not a directory and not an <org>/<name> repo id")
  b70_serve_reject(cli_reject_serve_vision_device_alone ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off --vision-device 1
    EXPECT "--vision-device belongs to a sidecar started here")
  b70_serve_reject(cli_reject_serve_sidecar_without_vision ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off --vision-sidecar on
    EXPECT "--vision-sidecar requires --vision on|RELEASE")
  add_test(NAME cli_serve_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_serve_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_serve_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_serve_help $<TARGET_FILE:b70-serve> --spec --spec-max --draft-model --max-num-seqs --max-len --parallel
    --host --port --log-requests --metrics --otlp-traces-endpoint --prefix-cache-gb --prefix-cache-disk --prefix-cache-disk-gb --prefix-split-last
    --kv-cache
    --prefill-backend --vision --vision-max-pixels --vision-min-pixels --vision-sidecar --vision-device --limit-mm-per-prompt)
  # The flag tables (README.md: b70-serve, docs/18-development.md: b70-decode) against both binaries' generated --help:
  # the same flags, the same defaults.
  add_test(NAME cli_readme_flags COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cli/readme_flags_test.py
    ${CMAKE_SOURCE_DIR}/docs/17-running-models.md ${CMAKE_SOURCE_DIR}/docs/18-development.md $<TARGET_FILE:b70-serve> $<TARGET_FILE:b70-decode>)
endif()

# ==== the --parallel flag and the two-card hardware checks ================================
# Host, no device: b70-decode's and b70-serve's --parallel parsing (cli/pipeline_args.h), the pair check, the link.
find_package(Threads REQUIRED)
# the TP all-reduce's crossing protocol (tools/probe/tp_protocol.h, the host mirror of
# probe_tp.cl's cards_step_send / tp_wait and probe_tp's CPU-sum thread) on host threads - every route, stamps, the two-slot
# landing, the fixed-order sum bitwise on both "cards", a skipped data write caught, a dropped write timed out.
add_executable(tp_crossing_protocol_test mqb/fiber/tp_crossing_protocol_test.cc)
target_include_directories(tp_crossing_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tools/probe)
target_link_libraries(tp_crossing_protocol_test PRIVATE Threads::Threads)
add_test(NAME tp_crossing_protocol_test COMMAND tp_crossing_protocol_test)
add_executable(pipeline_args_test cli/pipeline_args_test.cc)
target_include_directories(pipeline_args_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(pipeline_args_test PRIVATE b70_plan)
add_test(NAME pipeline_args_test COMMAND pipeline_args_test)
# b70-serve's start: a card's share of the requests and what the resolved --parallel mode decides about the disk
# tier's key (cli/serve_memory.h), host only.
add_executable(serve_memory_test cli/serve_memory_test.cc)
target_include_directories(serve_memory_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(serve_memory_test PRIVATE b70_plan)
add_test(NAME serve_memory_test COMMAND serve_memory_test)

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

# Which rows of a two-card prompt chunk each card computes itself and which cross, every model's rule (host).
add_executable(ubers_meer_fiber_test mqb/fiber/ubers_meer_fiber_test.cc)
target_include_directories(ubers_meer_fiber_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ubers_meer_fiber_test PRIVATE b70_plan b70_model b70_muse_model
  b70_qwen4exp_model)
add_test(NAME ubers_meer_fiber_test COMMAND ubers_meer_fiber_test)
# ... and its recorder of the exchange between the cards, against lists that write down what they are given: no row
# read before it arrived, none written before its last reader, at 1, 2, 4 and 8 cards (host).
add_executable(ubers_meer_exchange_test mqb/fiber/ubers_meer_exchange_test.cc)
target_include_directories(ubers_meer_exchange_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ubers_meer_exchange_test PRIVATE b70_mqb_prefill b70_qwen4exp_plan b70_inkling2_model b70_muse_model)
b70_target_kernel_dir(ubers_meer_exchange_test)
add_test(NAME ubers_meer_exchange_test COMMAND ubers_meer_exchange_test)

# The order of the chunks in flight from the units' facts alone: it keeps them, and every crossing has work beside it where
# the units leave room for it, at one to four lanes (host).
add_executable(order_test mqb/prefill/order_test.cc)
target_include_directories(order_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(order_test PRIVATE b70_mqb_prefill)
add_test(NAME order_test COMMAND order_test)

# XMXCaesar with a model of three units a chunk on lists that run nothing: a call's plan against the engines' cutting
# rules, and the walk's order, snapshot calls, taps, stop, failure and head at 1, 2 and 4 cards (host).
add_executable(xmx_caesar_test mqb/prefill/xmx_caesar_test.cc)
target_include_directories(xmx_caesar_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(xmx_caesar_test PRIVATE b70_mqb_prefill)
add_test(NAME xmx_caesar_test COMMAND xmx_caesar_test)
# The sums between the cards that share a copy, on the stand-in driver with the kernels in host code.
add_executable(ubers_meer_sums_test mqb/fiber/ubers_meer_sums_test.cc)
target_include_directories(ubers_meer_sums_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(ubers_meer_sums_test PRIVATE ze_null b70_l0 b70_model)
b70_target_kernel_dir(ubers_meer_sums_test)
add_test(NAME ubers_meer_sums_test COMMAND ubers_meer_sums_test)
# ... and the models' values of its cut: each changes a plan or what the rounds are told.
add_executable(cut_settings_test mqb/prefill/cut_settings_test.cc)
target_include_directories(cut_settings_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(cut_settings_test PRIVATE b70_mqb_prefill)
add_test(NAME cut_settings_test COMMAND cut_settings_test)
add_executable(xmx_caesar_cut_test mqb/prefill/cut_test.cc)
target_include_directories(xmx_caesar_cut_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(xmx_caesar_cut_test PRIVATE b70_mqb_prefill b70_plan b70_qwen4exp_plan
                      b70_muse_model b70_dflash_model)
add_test(NAME xmx_caesar_cut_test COMMAND xmx_caesar_cut_test)

add_executable(blocks_linear_test mqb/blocks/linear_test.cc)
target_include_directories(blocks_linear_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(blocks_linear_test PRIVATE ze_null b70_prefill_host b70_runtime b70_l0)
add_test(NAME blocks_linear_test COMMAND blocks_linear_test)
# whether a binary holds an entry (mqb/blocks/kernel_set.h): asked of the binary, and one that is not there is an error
add_executable(kernel_set_test mqb/blocks/kernel_set_test.cc)
target_include_directories(kernel_set_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(kernel_set_test PRIVATE ze_null b70_l0)
b70_target_kernel_dir(kernel_set_test)
add_dependencies(kernel_set_test kernel_support_noop kernel_support_scratch_reserve)
add_test(NAME kernel_set_test COMMAND kernel_set_test)
set_tests_properties(kernel_set_test PROPERTIES SKIP_RETURN_CODE 77)   # a build with no device binary
# the embedding, the gated attention and the recurrent layer (mqb/blocks/embedding.h, attention.h, gated_delta.h): the launches
# of Qwen3.8's prompt walks and of a step, on the stand-in driver
add_executable(blocks_layers_test mqb/blocks/layers_test.cc)
target_include_directories(blocks_layers_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(blocks_layers_test PRIVATE ze_null b70_prefill_host b70_runtime b70_l0)
add_test(NAME blocks_layers_test COMMAND blocks_layers_test)
# the attention over chosen keys (mqb/blocks/sparse_attention.h), its kernels in host code
add_executable(sparse_attention_test mqb/blocks/sparse_attention_test.cc)
target_link_libraries(sparse_attention_test PRIVATE small_family ze_null)
add_test(NAME sparse_attention_test COMMAND sparse_attention_test)
# the order of a step through the routed experts (mqb/blocks/expert_layer.h)
add_executable(expert_layer_test mqb/blocks/expert_layer_test.cc)
target_link_libraries(expert_layer_test PRIVATE small_family ze_null)
add_test(NAME expert_layer_test COMMAND expert_layer_test)

add_executable(tp_desc_test model/tp_desc_test.cc)
target_include_directories(tp_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_desc_test PRIVATE b70_plan b70_model)
b70_target_kernel_dir(tp_desc_test)
add_test(NAME tp_desc_test COMMAND tp_desc_test)
add_executable(tp_protocol_test mqb/fiber/tp_protocol_test.cc)
target_include_directories(tp_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_protocol_test PRIVATE b70_model Threads::Threads)
add_test(NAME tp_protocol_test COMMAND tp_protocol_test)
set_tests_properties(tp_protocol_test PROPERTIES TIMEOUT 300)
add_executable(tp_wire_bf16_test mqb/fiber/tp_wire_bf16_test.cc)
target_include_directories(tp_wire_bf16_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_wire_bf16_test PRIVATE b70_model Threads::Threads)
add_test(NAME tp_wire_bf16_test COMMAND tp_wire_bf16_test)
set_tests_properties(tp_wire_bf16_test PROPERTIES TIMEOUT 300)

# Every binary Qwen3.8's tp lists bind (model::q38::tp_decode_names, tp_prefill_names) is compiled, and every tp build is
# bound or a named exception. Host only (names, no device).
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8 AND B70_VERIFY_DPAS)
  add_executable(qwen38_tp_names_test kernels/qwen38_tp_names_test.cc)
  target_include_directories(qwen38_tp_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen38_tp_names_test PRIVATE b70_runtime)
  b70_target_kernel_dir(qwen38_tp_names_test)
  add_test(NAME qwen38_tp_names_test COMMAND qwen38_tp_names_test)
  set_tests_properties(qwen38_tp_names_test PROPERTIES LABELS tp)
endif()

# Which binary the prompt pass's intra-chunk GDN launch takes, by model, pass and mode. Host only (names, no device).
if(B70_TP AND B70_Q4EXP)
  add_executable(gdn_intra_names_test mqb/prefill/gdn_intra_names_test.cc)
  target_include_directories(gdn_intra_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(gdn_intra_names_test PRIVATE b70_prefill_host b70_runtime b70_qwen4exp_model b70_model)
  b70_target_kernel_dir(gdn_intra_names_test)
  add_test(NAME gdn_intra_names_test COMMAND gdn_intra_names_test)
endif()

# Both cards; SKIP (77) with fewer than two GPUs or without peer access both ways.
# tp_kernels_test (no checkpoint): the crossing against the host's sum, 300 replays.
list(TRANSFORM B70_TP_KERNELS PREPEND kernel_ OUTPUT_VARIABLE TP_TARGETS)   # the tp kernel table's builds
add_dependencies(gdn_chunk_test ${B70_PREFILL_KERNELS} ${TP_TARGETS})   # --slices: one card's and a tp card's walk
add_executable(tp_kernels_test kernels/tp_kernels_test.cc)
target_include_directories(tp_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tp_kernels_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(tp_kernels_test)
add_dependencies(tp_kernels_test ${TP_TARGETS})
# its draft case and bench-draft: the drafter's crossing at 16 and 32 rows (a flag a chunk, cards/step.cl TP_CHUNK_FLAG)
# against its twin with a flag a row (_RF, test-only: the same sums, the send's grid (FOLD_G, M))
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(MM 16 32)
    foreach(R 0 1)
      add_ocloc_kernel(cards_step_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/cards/step.cl
                       DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4 TP_MROWS=32)
      add_dependencies(tp_kernels_test kernel_cards_step_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32_RF
                       kernel_cards_step_M${MM}_K5120_G20_S4_F_R${R}_sum_MR32)
    endforeach()
  endforeach()
endif()
add_test(NAME tp_kernels_test COMMAND tp_kernels_test)
# the folded crossing's cards_step_send as the linear's tail against the plain linear + cards_step_send, both sides on ONE card
# (no checkpoint; ctest -R tp_fold_send_test): bitwise at M 1 and the verify rows built (linear_rows, the capture's rows).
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
      add_dependencies(tp_fold_send_test kernel_cards_step_M${MM}_K5120_G20_S4_F_R0 kernel_cards_step_M${MM}_K5120_G20_S4_F_R1)
    endif()
  endforeach()
endif()
foreach(MM ${_tfs_m})
  add_dependencies(tp_fold_send_test kernel_linear_rows_M${MM}_K3072_N5120_S4_L0_mg_b2d
                   kernel_linear_rows_M${MM}_K8704_N5120_S4_L0_mg_b2d)
endforeach()
add_test(NAME tp_fold_send_test COMMAND tp_fold_send_test ${_tfs_m})
set_tests_properties(tp_fold_send_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
set_tests_properties(tp_kernels_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)

# Qwen3.8's plug-in on the Level Zero driver that is not there, with its real checkpoint: a share's memory against the
# plan, every list, keeps, prompts and a chat's bytes, on one card and on two
add_executable(qwen38_card_test model/qwen38/qwen38_card_test.cc)
target_include_directories(qwen38_card_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen38_card_test PRIVATE ze_null b70_mqb_engine_sides b70_model_registry b70_mqb_loader)
if(B70_TEST_SNAPSHOT)
  add_test(NAME qwen38_card_test COMMAND qwen38_card_test ${B70_TEST_SNAPSHOT})
  set_tests_properties(qwen38_card_test PROPERTIES LABELS "checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

# ==== tensor parallel decode across two B70s (`--parallel tp`) ==== (end) ====

# ==== b70-serve's --parallel refusals ====
# Before the device and before the snapshot is resolved (the model path does not exist).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_pp_value ${B70_NO_MODEL} --parallel 4096
    EXPECT "--parallel expects auto, 1, tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pp_removed ${B70_NO_MODEL} --parallel replica-pp
    EXPECT "--parallel replica-pp is not supported - use tp, replica or replica-tp")
  b70_serve_reject(cli_reject_serve_pipeline_split_removed ${B70_NO_MODEL} --pipeline-split 20
    EXPECT "unknown option '--pipeline-split'")
  # Models the engine does not run, by name or config.json.
  b70_serve_reject(cli_reject_serve_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe
    EXPECT "${B70_DROPPED_REFUSAL}")
  b70_serve_reject(cli_reject_serve_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ
    EXPECT "${B70_DROPPED_REFUSAL}")
  # A config.json that reads but names no architecture is not "no readable config.json".
  b70_serve_reject(cli_reject_serve_replica_no_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_no_architecture
    --parallel replica EXPECT "this build serves no model of its kind")
endif()
# ==== b70-serve's --parallel refusals ==== (end) ====


# ==== Qwen3.8-Flash-Next descriptor and loader (label qwen4exp) ==== (begin) ====
# One delimited block for every descriptor and loader registration. Host tests first (they need no card:
# the host checks), then the card's (GPU only): the loads SKIP (77)
# until the synthetic checkpoints (the quantizer repo's tools/quantize/qwen4exp/make_synth.py + ple_int8.py) or
# our export and its PLE file are on the GPU machine.
# the model table (the configs are built in code: the original's config.json is not vendored).
add_executable(qwen4exp_test model/qwen4/qwen4exp_test.cc)
target_include_directories(qwen4exp_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_test PRIVATE b70_qwen4exp_model)
add_test(NAME qwen4exp_test COMMAND qwen4exp_test)
set_tests_properties(qwen4exp_test PROPERTIES LABELS qwen4exp)
# the family's lists as data, held to what the card engine takes from the table (model/qwen4/lists.h).
add_executable(qwen4_lists_test model/qwen4/qwen4_lists_test.cc)
target_include_directories(qwen4_lists_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(qwen4_lists_test PRIVATE b70_qwen4_lists)
add_test(NAME qwen4_lists_test COMMAND qwen4_lists_test)
# the PLE table's host half - the hash against transformers' (tests/model/flash_next/ngram_fixture.h,
# tools/oracle/qwen4exp_ple_fixture.py), the int8 file per head, the refusals by name.
add_executable(qwen4exp_ple_test model/flash_next/ngram_table_test.cc)
target_include_directories(qwen4exp_ple_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/mqb/loader)
target_link_libraries(qwen4exp_ple_test PRIVATE b70_qwen4_weights)
add_test(NAME qwen4exp_ple_test COMMAND qwen4exp_ple_test)
set_tests_properties(qwen4exp_ple_test PROPERTIES LABELS qwen4exp)
# the memory plan - N per card, the split by bytes, the full model refused. Host only.
add_executable(qwen4exp_plan_test model/qwen4/qwen4exp_plan_test.cc)
target_include_directories(qwen4exp_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_plan_test PRIVATE b70_qwen4_family b70_qwen_vision b70_third_party_json)
add_test(NAME qwen4exp_plan_test COMMAND qwen4exp_plan_test)
# every model's staging for the rows its drafter reads of a prompt (mqb/speculation/tapped_rows.h) against the calls its prompt
# pass makes: one request and several, one card and two, up to the largest context. Host only.
add_executable(tapped_rows_test mqb/speculation/tapped_rows_test.cc)
target_include_directories(tapped_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(tapped_rows_test PRIVATE b70_mqb_speculation)
add_test(NAME tapped_rows_test COMMAND tapped_rows_test)
set_tests_properties(qwen4exp_plan_test PROPERTIES LABELS qwen4exp)
# the loader on the card - the synthetic checkpoint (with the MTP head) and its PLE int8 file beside it
# (<ckpt>-ple-int8/); our int3-experts export's tests are its tp ones below. SKIP 77 without the data.
set(B70_Q4EXP_SYNTH_DIR "${B70_ORACLE}/flash-next/synth" CACHE PATH
  "The synthetic checkpoint: <dir>/ours/ckpt and ckpt-ple-int8 (validation: r31.synth)")
set(B70_FLASH_NEXT_SNAPSHOT "urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ" CACHE STRING
  "Our Qwen3.8-Flash-Next int3-experts export, the one the engine runs (its PLE file in <snapshot>/ple-int8/); it loads under tp only")
# the PLE table read from the drive on demand (--n-gram-location ssd): rows byte-equal to the file, synthetic and real.
add_executable(qwen4exp_ple_reader_test model/flash_next/ngram_reader_test.cc)
target_include_directories(qwen4exp_ple_reader_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/mqb/loader)
target_link_libraries(qwen4exp_ple_reader_test PRIVATE b70_qwen4_weights)
add_test(NAME qwen4exp_ple_reader_test COMMAND qwen4exp_ple_reader_test ${B70_FLASH_NEXT_SNAPSHOT})
set_tests_properties(qwen4exp_ple_reader_test PROPERTIES LABELS qwen4exp TIMEOUT 600)
# a verify step's rows in the staging: the step does not wait for a read before its lists are submitted. Host only.
add_executable(qwen4exp_ple_stage_test model/flash_next/qwen4exp_ple_stage_test.cc)
target_include_directories(qwen4exp_ple_stage_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/mqb/loader)
target_link_libraries(qwen4exp_ple_stage_test PRIVATE b70_qwen4_share)
add_test(NAME qwen4exp_ple_stage_test COMMAND qwen4exp_ple_stage_test)
set_tests_properties(qwen4exp_ple_stage_test PROPERTIES LABELS qwen4exp)
# the family through the card engine, the conductor and XMXCaesar on the driver that is not there (l0/ze_null.h).
add_executable(qwen4_family_test model/qwen4/qwen4_family_test.cc)
target_include_directories(qwen4_family_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_family_test PRIVATE ze_null b70_mqb_engine_sides b70_model_registry)
add_test(NAME qwen4_family_test COMMAND qwen4_family_test ${B70_Q4EXP_SYNTH_DIR}/ours/ckpt)
set_tests_properties(qwen4_family_test PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the K/V pool of a start with several requests, beside the experts; no card
add_executable(qwen4_pool_test model/qwen4/qwen4_pool_test.cc)
target_include_directories(qwen4_pool_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_pool_test PRIVATE b70_mqb_engine_sides b70_mqb_berghain b70_mqb_speculation_kinds b70_model_registry b70_mqb_loader
  b70_runtime)
# ==== Qwen3.8-Flash-Next descriptor and loader ==== (end) ====

# ==== Qwen3.8-Flash-Next decode (label qwen4exp) ==== (begin) ====
# One delimited block for every decode registration, after the descriptor and loader block's. Host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets (tools/oracle/qwen4exp_ref.py synth) exist.
# the kernels' host twin (tests/kernels/qwen4exp_ref.h) against qwen4exp_ref.py's restated ops and
# transformers' modules (tests/kernels/qwen4exp_fixture.h) and the semantics' properties. Host only; the loader's
# host half for the RoPE table (q4_rope_table) and the PLE hash.
add_executable(qwen4exp_ref_test kernels/qwen4exp_ref_test.cc)
target_include_directories(qwen4exp_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_ref_test PRIVATE b70_qwen4_weights)
add_test(NAME qwen4exp_ref_test COMMAND qwen4exp_ref_test)
set_tests_properties(qwen4exp_ref_test PROPERTIES LABELS qwen4exp TIMEOUT 600)
add_executable(qwen4exp_f32_judge_test model/qwen4/qwen4exp_f32_judge_test.cc)
target_include_directories(qwen4exp_f32_judge_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME qwen4exp_f32_judge_test COMMAND qwen4exp_f32_judge_test)
set_tests_properties(qwen4exp_f32_judge_test PROPERTIES LABELS qwen4exp)
if(B70_Q4EXP)
  # every binary a Qwen3.8-Flash-Next decode list binds, any head / attention / PLE scale form
  # (src/kernels/CMakeLists.txt's block; the reused binaries other blocks build - Qwen3.8's delta_step_M1 and
  # argmax - are bound by name and listed too). The MTP head's M = 1 bf16 binaries are B70_Q4EXP_MTP_KERNELS'.
  set(B70_Q4EXP_DECODE_KERNELS
    kernel_embedding_step_M1_D2560 kernel_residual_hyper_combine_norm_M1_E
    kernel_residual_hyper_combine_norm_M1_S8 kernel_residual_hyper_combine_norm_M1_Y kernel_residual_hyper_combine_norm_M1_Y_NN
    kernel_residual_hyper_combine_norm_M1_X
    kernel_residual_hyper_up_mix_M1_I_Q8_B_A kernel_residual_hyper_up_mix_M1_Q8_B kernel_residual_hyper_down_i8_M1_N336_KS32_A
    kernel_residual_hyper_down_i8_M1_N320_KS32
    kernel_linear_step_int4_M1_K2560_N16384_S1_L0 kernel_linear_step_bf16_M1_K2560_N128_C16_S16
    kernel_delta_step_M1 kernel_residual_step_gated_head_M1_SIG kernel_linear_step_int4_M1_K6144_N2560_S8_L0
    kernel_linear_step_int4_M1_K2560_N13312_S2_L0 kernel_linear_step_bf16_M1_K2560_N640_C16_S16
    kernel_attention_step_prep_M1_Q24KV2 kernel_sparse_attention_select_M1_T512_W1024_I4H kernel_sparse_attention_step_M1_T32
    kernel_linear_step_bf16_M1_K2560_N528_C16_S16 kernel_experts_step_table_route_M1_E512_T10_N528_L256
    kernel_experts_step_table_M1_E512_T10_D2560_I640_SH4
    kernel_experts_step_table_M1_E512_T10_D2560_I640_SH4_TBL kernel_experts_load_check
    kernel_embedding_ngram_step_gather_M1_BF16
    kernel_embedding_ngram_step_gather_M1_BF16_ST
    kernel_embedding_ngram_step_gather_M1_F32 kernel_embedding_ngram_step_block_M1 kernel_linear_step_bf16_M1_K2560_N12800
    kernel_linear_step_bf16_M1_K2560_N248320 kernel_linear_step_int8_M1_K2560_N248320 kernel_head_argmax_stage1_M1 kernel_head_argmax_stage2)
  # Host: the names the capture binds (kernels::decode_variants) are exactly this list.
  add_executable(qwen4exp_variant_names_test kernels/qwen4exp_variant_names_test.cc)
  target_include_directories(qwen4exp_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_variant_names_test PRIVATE b70_qwen4exp_model)
  b70_target_kernel_dir(qwen4exp_variant_names_test)
  # Flash-Next's M-RoPE twins (src/kernels/CMakeLists.txt: every `_MR` binary at its heads, the one card's 24 / 2 and a
  # tp card's 12 / 1, and the sparse_attention_select twins the q4m set shares; the pool block's paged ones are in
  # qwen4exp_pool_names_test)
  get_property(_q4_kernel_targets DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  set(_q4_mr "")
  foreach(_t IN LISTS _q4_kernel_targets)
    if(_t MATCHES "^kernel_(attention_step_prep_M[0-9]+_Q(24KV2|12KV1)|attention_prompt_prep_(q16|kv8)_Q(24KV2|12KV1)|\
sparse_attention_select_M[0-9]+_T512_W(1024|256))_MR"
       AND NOT _t MATCHES "_PG[0-9]+$")
      list(APPEND _q4_mr ${_t})
    endif()
  endforeach()
  # The shape sets' binaries (src/kernels/CMakeLists.txt's B70_Q4_SET_<set>: missing_<name> where no target builds
  # one) and the small-M block's (the sets' linear_rows rows).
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
  # Host: the paged binaries the pool-form lists bind (kernels::pool_variants) are exactly the pool block's.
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
  # --bench-attn (evidence: attention_step_walk at 24 / 2 against the sparse kernel) and --ple-rate opt-in.
  add_executable(qwen4exp_kernels_test kernels/qwen4exp_kernels_test.cc)
  target_include_directories(qwen4exp_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_kernels_test PRIVATE b70_l0 b70_qwen4_weights)
  b70_target_kernel_dir(qwen4exp_kernels_test)
  get_property(_moe_ks GLOBAL PROPERTY B70_Q4_MOE_KS_KERNELS)   # --bench-moe's K splits
  if(_moe_ks)
    add_dependencies(qwen4exp_kernels_test ${_moe_ks})
  endif()
  add_dependencies(qwen4exp_kernels_test kernel_experts_step_table_M1_E512_T10_D2560_I640_SH4_X3 kernel_experts_rotate_int3_x_D2560
                   kernel_experts_rotate_int3_h_M1_I640)
  if(B70_TP AND B70_MTP AND "q4m" IN_LIST B70_Q4_SHAPES)   # the W8A16 forms (int8_tests, --shapes q4m)
    add_dependencies(qwen4exp_kernels_test kernel_experts_step_table_M1_E256_T8_D2048_I512_SHB_X8 kernel_linear_step_int4_M1_K2048_N6144_S1_L4)
  endif()
  add_dependencies(qwen4exp_kernels_test ${B70_Q4EXP_DECODE_KERNELS} kernel_residual_hyper_up_mix_M1_I_Q8_B
    kernel_residual_hyper_down_i8_M1_N336_KS32 kernel_embedding_ngram_step_gather_M4_BF16 kernel_embedding_ngram_step_gather_M4_BF16_ST kernel_attention_step_walk_M1_T${ATTN_V2_TGT}_Q24KV2
    kernel_experts_step_table_M1_E512_T10_D2560_I640_SHB kernel_residual_hyper_combine_norm_M1_S1   # the MTP head's bf16 shared expert, S 1
    kernel_residual_hyper_up_mix_M2048_I_D512_R4C64_Q8 kernel_residual_hyper_slab_i8_N336    # prefill forms (test 8)
    kernel_sparse_attention_select_M1_T512_W1024 kernel_sparse_attention_select_M2048_T512_W256_PF)   # test 9, --bench-qsa-i4: the bf16 reference forms
  foreach(MM 1 2 3 4)   # --bench-hc8: lead 4's pair (the down _A, the up-mix _A; _R<M>C16 at M >= 2)
    # the bf16 mixer form no list binds: test 8's and the bench's comparison for the int8 one, test 7 / 8 (e)'s twins
    add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_up_mix_M${MM}_I_B kernel_residual_hyper_up_mix_M${MM}_B
      kernel_linear_step_bf16_M${MM}_K10240_N336_C16_S16 kernel_linear_step_bf16_M${MM}_K10240_N320_C16_S16)
    if(MM GREATER 1)
      add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_up_mix_M${MM}_I_R${MM}C16_Q8_B_A)
    else()
      add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_up_mix_M1_I_Q8_B_A)
    endif()
    add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_down_i8_M${MM}_N336_KS32_A)
  endforeach()
  add_dependencies(qwen4exp_kernels_test kernel_experts_prompt_table_E512_T10_D2560_I640_L256)
  foreach(_w 2048 4096 8192 16384)
    add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_combine_norm_M${_w}_Y kernel_residual_hyper_combine_norm_M${_w}_Y_MOE)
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
    add_dependencies(qwen4exp_kernels_test kernel_sparse_attention_select_M1_T512_W1024_H16D256 kernel_sparse_attention_select_M2048_T512_W256_H16D256_PF
      kernel_residual_hyper_up_mix_M1_I_B_D5120L640 kernel_residual_hyper_up_mix_M1_B_D5120L640)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_dependencies(qwen4exp_kernels_test kernel_residual_hyper_up_mix_M1_I_B_D2048L256 kernel_residual_hyper_up_mix_M1_B_D2048L256)
    # q4m's indexer scores and selection past 64k positions (--long-pos): the one-row step, the 4-, 8- and 16-row
    # verify lists and the prompt pass's 2048- and 4096-row builds (one the build leaves out is reported missing)
    foreach(_k sparse_attention_select_M1_T512_W1024_I4H sparse_attention_select_M4_T512_W1024_I4H sparse_attention_select_M8_T512_W1024_PF_I4H_LD640
               sparse_attention_select_M16_T512_W1024_PF_I4H_LD640 sparse_attention_select_M2048_T512_W256_PF_I4H sparse_attention_select_M4096_T512_W256_PF_I4H)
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
endif()
# b70-decode's model_type dispatch and this family's refusals, before the device: tests/model/qwen4exp/ holds only a
# model_type stub config.json (the checkpoint's own config is not vendored), which is all the
# dispatch and the refusals read.
set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
# Qwen3.8-Flash-Next runs on two cards only: one card is refused before any device
b70_cli_reject(cli_reject_flash_next_one ${_q4_cfg} --ids ${B70_OK_IDS} --n 4 --parallel 1
  EXPECT "--parallel 1 puts a copy of the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
# ==== Qwen3.8-Flash-Next decode ==== (end) ====

# ==== Qwen3.8-Flash-Next prefill (labels qwen4exp;prefill) ==== (begin) ====
# One delimited block for every prefill registration, after the decode block's. Host
# tests first (the host checks run them), then the card's (GPU only); the checkpoint ones SKIP (77) until the
# synthetic golden sets or our export and its fp32 judges exist.
# the prefill kernels' host twin (tests/kernels/qwen4exp_pf_ref.h) - the 512-expert sort and its adversaries,
# the combine == decode chain, dense / sparse rows, the sparse attention over row lists in fp64 and eager, the
# indexer and PLE over a chunk == decode's M = 1 chains with their rings. Headers only (+ the PLE hash header).
add_executable(qwen4exp_pf_ref_test kernels/qwen4exp_pf_ref_test.cc)
target_include_directories(qwen4exp_pf_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_pf_ref_test PRIVATE b70_qwen4_weights)
add_test(NAME qwen4exp_pf_ref_test COMMAND qwen4exp_pf_ref_test)
set_tests_properties(qwen4exp_pf_ref_test PROPERTIES LABELS "qwen4exp;prefill" TIMEOUT 900)
if(B70_Q4EXP)
  # every binary a prefill chunk binds, both attention forms / PLE scale forms
  # (src/kernels/CMakeLists.txt's block; the reused binaries other blocks build - linear_prompt_bf16_T0, Qwen3.8's
  # delta_prompt_*, experts_step_table_route_M1 - are bound by name and listed too).
  set(B70_Q4EXP_PREFILL_KERNELS
    kernel_embedding_prompt_D2560 kernel_residual_hyper_combine_norm_M2048_E kernel_residual_hyper_combine_norm_M2048_S1
    kernel_residual_hyper_combine_norm_M2048_Y kernel_residual_hyper_combine_norm_M2048_Y_MOE kernel_residual_hyper_combine_norm_M2048_X kernel_residual_hyper_combine_norm_M2048_Y_NN
    kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_short_A2_B2_S4 kernel_linear_prompt_bf16_short_A4_B2_S4 kernel_linear_prompt_rows_bf16_D2560 kernel_residual_hyper_up_gemm_M2048_D512
    kernel_linear_prompt_int4_A4_B1_S1_L0 kernel_linear_prompt_int4_A8_B1_S2_L0   # chunks of at most 192 rows
    kernel_linear_prompt_bf16_T0_R_M64
    kernel_residual_hyper_slab_i8_N336 kernel_delta_prompt_conv kernel_delta_prompt_intra kernel_delta_prompt_scan_OB kernel_delta_prompt_front_PL
    kernel_delta_prompt_front_PL_PB
    kernel_linear_prompt_bf16_T0_B16 kernel_linear_prompt_bf16_T0_HCFIN kernel_delta_prompt_head_SIG_OB_PB
    kernel_linear_prompt_rows_bf16_wide_slab_K2560_N528_P768 kernel_linear_prompt_rows_bf16_wide_slab_K2560_N128_P256
    kernel_experts_step_table_route_M1_E512_T10_N528_L256_P768 kernel_delta_prompt_conv_AB256
    kernel_experts_prompt_sort_E512_T10 kernel_experts_prompt_int4_K2560_N1280_SILU_SHX kernel_experts_prompt_int4_K640_N2560
    kernel_linear_prompt_bf16_T0_SILU
    kernel_experts_prompt_int4_K2560_N1280_SILU_TBL_SHX kernel_experts_prompt_int4_K640_N2560_TBL
    kernel_experts_prompt_int4_K2560_N1280_SILU_AIX kernel_experts_prompt_int4_K2560_N1280_SILU_TBL_AIX
    kernel_delta_prompt_head_SIG_OB kernel_linear_unpack_bf16_K2560_N640
    kernel_attention_prompt_prep_q16_Q24KV2 kernel_sparse_attention_select_M2048_T512_W256_PF_I4H kernel_attention_prompt_Q24KV2
    kernel_sparse_attention_prompt_Q24KV2 kernel_attention_prompt_composed_Q24KV2
    kernel_linear_prompt_rows_bf16_K2560_N528 kernel_experts_step_table_route_M1_E512_T10_N528_L256 kernel_experts_prompt_table_E512_T10_D2560_I640_L256
    kernel_embedding_ngram_step_gather_M2048_BF16_PF
    kernel_embedding_ngram_step_gather_M2048_F32_PF kernel_linear_unpack_bf16_K2560_N12800 kernel_embedding_ngram_prompt_C2048
    kernel_linear_unpack_int4_1024_K2560_N16384_L0 kernel_linear_unpack_int4_1024_K2560_N13312_L0 kernel_linear_unpack_int4_K6144_N2560
    # the 4096-row chunk's builds (M = 4096, the block-store slabs, linear_prompt_bf16_T0_R)
    kernel_residual_hyper_combine_norm_M4096_E kernel_residual_hyper_combine_norm_M4096_S1 kernel_residual_hyper_combine_norm_M4096_Y
    kernel_residual_hyper_combine_norm_M4096_Y_MOE
    kernel_residual_hyper_combine_norm_M4096_X kernel_residual_hyper_combine_norm_M4096_Y_NN kernel_residual_hyper_up_gemm_M4096_D512
    kernel_sparse_attention_select_M4096_T512_W256_PF_I4H kernel_embedding_ngram_step_gather_M4096_BF16_PF kernel_embedding_ngram_step_gather_M4096_F32_PF
    kernel_embedding_ngram_prompt_C4096 kernel_linear_unpack_int4_1024_K2560_N16384_L0_BS kernel_linear_unpack_int4_1024_K2560_N13312_L0_BS
    kernel_linear_prompt_bf16_T0_R kernel_linear_prompt_bf16_T0_B16_R kernel_linear_prompt_bf16_T0_HCFIN_R)
  # Host: the names the walk binds (kernels::prefill_variants) are exactly this list.
  add_executable(qwen4exp_pf_variant_names_test kernels/qwen4exp_pf_variant_names_test.cc)
  target_include_directories(qwen4exp_pf_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_variant_names_test PRIVATE b70_qwen4exp_model)
  b70_target_kernel_dir(qwen4exp_pf_variant_names_test)
  add_test(NAME qwen4exp_pf_variant_names_test COMMAND qwen4exp_pf_variant_names_test ${B70_Q4EXP_PREFILL_KERNELS})
  set_tests_properties(qwen4exp_pf_variant_names_test PROPERTIES LABELS "qwen4exp;prefill")
  # F2 for the prefill on the card, no checkpoint: every prefill kernel at the real shapes against qwen4exp_pf_ref.h,
  # grouped == dense (linear_prompt_bf16_T0_SILU / linear_prompt_bf16_T0), the dense and the sparse flash against fp64, the eager chain.
  add_executable(qwen4exp_pf_kernels_test kernels/qwen4exp_pf_kernels_test.cc)
  target_include_directories(qwen4exp_pf_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_kernels_test PRIVATE b70_prefill_host b70_qwen4_weights b70_l0)
  b70_target_kernel_dir(qwen4exp_pf_kernels_test)
  add_dependencies(qwen4exp_pf_kernels_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_DECODE_KERNELS} kernel_linear_prompt_bf16_T0_SILU
    kernel_sparse_attention_select_M2048_T512_W256_PF   # the bf16 reference form
    kernel_linear_unpack_bf16_K10240_N336 kernel_residual_hyper_up_mix_M2048_I_D512_R4C64   # the bf16 mixer form (tests 1, 2)
    kernel_experts_prompt_bf16_K2560_N1280_SILU kernel_experts_prompt_bf16_K640_N2560   # the batch walk (test 6's reference)
    kernel_linear_prompt_int8 kernel_linear_prompt_int8_G kernel_linear_prompt_int8_GN kernel_linear_prompt_bf16_T0_R_M128 kernel_linear_prompt_bf16_T0_R_M128_T2
    kernel_linear_prompt_bf16_T0_R_M64_T2)   # --bench-hc
  if(TARGET kernel_linear_prompt_bf16_T0_HCFIN_R_D2048L256)   # --bench-hc at q4m's widths
    add_dependencies(qwen4exp_pf_kernels_test kernel_linear_prompt_bf16_T0_HCFIN_R_D2048L256 kernel_residual_hyper_slab_i8_N272_D2048L256
      kernel_residual_hyper_up_gemm_M4096_D512_D2048L256 kernel_residual_hyper_combine_norm_M4096_Y_D2048L256
      kernel_residual_hyper_combine_norm_M4096_Y_D2048L256_MOE kernel_residual_hyper_combine_norm_M4096_S1_D2048L256
      kernel_residual_hyper_combine_norm_M4096_Y_D2048L256_RS kernel_residual_hyper_combine_norm_M4096_Y_D2048L256_MOE_RS
      kernel_residual_hyper_combine_norm_M4096_Y_RS kernel_residual_hyper_combine_norm_M4096_Y_MOE_RS
      kernel_linear_prompt_bf16_T0_R_M128_T2_NA2048 kernel_linear_prompt_bf16_T0_R_M64_T2_NA2048 kernel_linear_prompt_bf16_T0_R_NA2560
      kernel_linear_prompt_bf16_T0_HCFIN_R_NA2048 kernel_linear_prompt_bf16_T0_HCFIN_R_NA2560
      kernel_residual_hyper_combine_norm_M8192_Y_D2048L256 kernel_residual_hyper_combine_norm_M8192_Y_D2048L256_MOE
      kernel_residual_hyper_combine_norm_M8192_Y_D2048L256_RS kernel_residual_hyper_combine_norm_M8192_Y_D2048L256_MOE_RS
      kernel_residual_hyper_up_gemm_M8192_D512_D2048L256)   # --bench-hc-seq at 8192 rows
  endif()
  # --fp32-fin: the hyper-connection fin's fp32-operand forms against the plain ones
  foreach(_k linear_prompt_int8_HCFIN_D2048 linear_prompt_int8_HCFIN_D2560 linear_prompt_bf16_T0_HCFIN_R linear_prompt_bf16_T0_HCFIN_R_D2048L256
             linear_prompt_bf16_T0_HCFIN_R_NA2048 linear_prompt_bf16_T0_HCFIN_R_NA2560 residual_hyper_up_gemm_M2048_D512 residual_hyper_up_gemm_M2048_D512_D2048L256)
    foreach(_s "" _F32 _F32_Q64)
      if(TARGET kernel_${_k}${_s})
        add_dependencies(qwen4exp_pf_kernels_test kernel_${_k}${_s})
      endif()
    endforeach()
  endforeach()
  # the int4 slabs past out / o, the combines, tp's folds and the n-gram kernels at every chunk width, the 1..8-row
  # gathers, and the fin at every width (each where the build makes it)
  set(_pf_widths linear_unpack_int4_K2560_N6656 linear_unpack_int4_K3072_N2560 linear_unpack_int4_K2048_N4608
      linear_prompt_int8_HCFIN_D5120 linear_prompt_int8_HCFIN_D5120_F32 linear_prompt_int8_HCFIN_D5120_F32_Q64
      linear_prompt_bf16_T0_HCFIN_R_D5120L640 linear_prompt_bf16_T0_HCFIN_R_D5120L640_F32 linear_prompt_bf16_T0_HCFIN_R_D5120L640_F32_Q64)
  foreach(_c 2048 4096 8192 16384)
    foreach(_h "" _D2048L256 _D5120L640)
      foreach(_f E S1 X Y S2 B2 Y_NN S2_NN B2_NN)
        list(APPEND _pf_widths residual_hyper_combine_norm_M${_c}_${_f}${_h} residual_hyper_combine_norm_M${_c}_${_f}${_h}_RS)
      endforeach()
      foreach(_f "" _F32 _F32_Q64)
        list(APPEND _pf_widths residual_hyper_up_gemm_M${_c}_D512${_h}${_f} residual_hyper_up_gemm_M${_c}_D768${_h}${_f})
      endforeach()
    endforeach()
    foreach(_p "" _D2048P16x128)
      list(APPEND _pf_widths embedding_ngram_prompt_C${_c}${_p} embedding_ngram_step_gather_M${_c}_BF16_PF${_p} embedding_ngram_step_gather_M${_c}_BF16_PF_ST${_p})
    endforeach()
  endforeach()
  foreach(_p "" _D2048P16x128)
    foreach(_m 1 2 3 4)
      list(APPEND _pf_widths embedding_ngram_step_gather_M${_m}_BF16${_p} embedding_ngram_step_gather_M${_m}_BF16_ST${_p})
    endforeach()
    foreach(_m 5 6 7 8)
      list(APPEND _pf_widths embedding_ngram_step_gather_M${_m}_BF16_PF${_p} embedding_ngram_step_gather_M${_m}_BF16_PF_ST${_p})
    endforeach()
  endforeach()
  foreach(_k IN LISTS _pf_widths)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_pf_kernels_test kernel_${_k})
    endif()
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
    add_dependencies(qwen4exp_kv8_test kernel_attention_step_prep_M1_Q24KV2 kernel_attention_step_prep_M1_Q24KV2_KV8
      kernel_attention_prompt_prep_q16_Q24KV2 kernel_attention_prompt_prep_kv8_Q24KV2 kernel_attention_prompt_prep_kv8_Q24KV2_KVO
      kernel_sparse_attention_step_M1_T32_KV8 kernel_attention_prompt_kv8_Q24KV2 kernel_sparse_attention_prompt_Q24KV2_KV8
      kernel_attention_prompt_gate_kv8_Q24KV2 kernel_sparse_attention_step_M1_T32_Q16KV2_KV8_DP kernel_sparse_attention_step_M8_T32_Q16KV2_KV8_DP
      kernel_sparse_attention_step_M8_T32_Q8KV1_KV8_DP)
    # every M-RoPE KV writer (`_MR`) the build makes at the rows the test runs - decode (M 1..8, 16, 32; bf16,
    # int8, paged) and the prompt pass (bf16, int8, int8 q, paged) - and its plain twin, named to the test
    # (--mr): one of them not built, or not covered by a run, fails it
    get_property(_kv8_kernel_targets DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    set(_kv8_mr "")
    foreach(_t IN LISTS _kv8_kernel_targets)
      if(_t MATCHES "^kernel_attention_step_prep_M([1-8]|16|32)(_Q[0-9]+KV[0-9]+)?_MR(_KV8)?(_PG[0-9]+)?$" OR
         _t MATCHES "^kernel_attention_prompt_prep_(q16|kv8)(_I8S)?(_Q[0-9]+KV[0-9]+)?_MR(_I8S)?(_PG[0-9]+)?$")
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
    # the sparse rows' int8 scores on q quantised in the kernel (sparse_attention/prompt.cl KV8_I8S_QIN) bitwise the writer's q8
    # form, its paged twin, cosine against the bf16 scores; --bench the three at one 4k launch - every head form built
    # (tests/kernels/qwen4exp_kv8_i8sq_test.cc, GPU only).
    add_executable(qwen4exp_kv8_i8sq_test kernels/qwen4exp_kv8_i8sq_test.cc)
    target_include_directories(qwen4exp_kv8_i8sq_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_kv8_i8sq_test PRIVATE b70_l0)
    b70_target_kernel_dir(qwen4exp_kv8_i8sq_test)
    add_dependencies(qwen4exp_kv8_i8sq_test kernel_sparse_attention_prompt_Q24KV2_KV8 kernel_sparse_attention_prompt_Q24KV2_KV8_I8S
      kernel_sparse_attention_prompt_Q24KV2_KV8_I8SQ)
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
  add_dependencies(qwen4exp_pf_sparse_test kernel_sparse_attention_prompt_Q24KV2)
  add_test(NAME qwen4exp_pf_sparse_test COMMAND qwen4exp_pf_sparse_test)
  set_tests_properties(qwen4exp_pf_sparse_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# b70-decode's Qwen3.8-Flash-Next prefill backends and chunk, before the device (tests/model/qwen4exp: the
# model_type stub).
set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
# ==== Qwen3.8-Flash-Next prefill ==== (end) ====
# the tensor-parallel prefill against one card at --layers 18 on our export, every expert resident: one card (`one`
# mode) writes its prefill's rows, tp reads them (ctest -R qwen4exp_tp_prefill_, in this order). An export with int3
# experts runs on two cards only: `one` skips, and tp runs without those rows.
if(B70_Q4EXP AND B70_TP)
  set(B70_Q4EXP_TP_KERNELS kernel_linear_rows_M1_K2560_N8192_S1_L0_ko_mg_b2d kernel_linear_rows_M1_K2560_N6656_S2_L0_mg_g256
    kernel_linear_rows_M1_K3072_N2560_S1_L0_wg_mg_tp kernel_linear_rows_int8_M1_K2560_N124160_wg kernel_linear_step_int8_M1_K2560_N124160
    kernel_residual_step_gated_head_M1_GK8V24_SIG
    kernel_delta_step_M1_GK8V24 kernel_attention_step_prep_M1_Q12KV1 kernel_sparse_attention_step_M1_T32_Q12KV1
    kernel_experts_step_table_M1_E512_T10_D2560_I320_SH4_TP_L kernel_experts_step_table_M1_E512_T10_D2560_I320_SH4_TBL_TP_L
    kernel_cards_step_M1_K2560_G20_S1_X_R0_sum_W32 kernel_cards_step_M1_K2560_G20_S1_X_R1_sum_W32
    kernel_cards_step_argmax_M1_N124160_U124160_B0 kernel_cards_step_argmax_M1_N124160_U123917_B124160)
  set(B70_Q4EXP_TP_PREFILL_KERNELS kernel_linear_unpack_int4_1024_K2560_N8192_L0 kernel_linear_unpack_int4_K2560_N6656
    kernel_linear_unpack_int4_K3072_N2560 kernel_delta_prompt_front_GK8V24_PL kernel_delta_prompt_conv_GK8V24_AB256
    kernel_delta_prompt_head_GK8V24_SIG_OB kernel_delta_prompt_conv_GK8V24 kernel_delta_prompt_intra_GK8V24 kernel_delta_prompt_scan_GK8V24_OB kernel_delta_prompt_scan_GK8V24_OB_V16
    kernel_delta_prompt_front_GK8V24_PL_PB kernel_delta_prompt_head_GK8V24_SIG_OB_PB
    kernel_attention_prompt_prep_q16_Q12KV1 kernel_attention_prompt_composed_Q12KV1 kernel_attention_prompt_Q12KV1 kernel_sparse_attention_prompt_Q12KV1
    kernel_experts_prompt_int4_K2560_N640_SILU_SHX kernel_experts_prompt_int4_K2560_N640_SILU_TBL_SHX kernel_experts_prompt_int4_K320_N2560
    kernel_experts_prompt_int4_K320_N2560_TBL kernel_experts_prompt_table_combine_tp_E512_T10_D2560
    kernel_residual_hyper_combine_norm_M2048_S2 kernel_residual_hyper_combine_norm_M2048_S2_NN kernel_residual_hyper_combine_norm_M1_B2
    kernel_residual_hyper_combine_norm_M2048_B2 kernel_residual_hyper_combine_norm_M2048_B2_NN
    kernel_residual_hyper_combine_norm_M4096_S2 kernel_residual_hyper_combine_norm_M4096_S2_NN
    kernel_residual_hyper_combine_norm_M4096_B2 kernel_residual_hyper_combine_norm_M4096_B2_NN kernel_linear_unpack_int4_1024_K2560_N8192_L0_BS)
  # the MoE prompt-pass glue against the forms it replaced, no checkpoint - the prefill's one-sub-group
  # experts_step_table_route against decode's (every word, random and tied logits), experts_prompt_table_gather_routed + the _SHX gate||up against
  # experts_prompt_table_gather + the plain binary (one card's 2560 x 1280 and a tp card's 2560 x 640, direct and _TBL), the
  # 16-byte combines against the one-column ones (_C1); the four direct expert GEMMs against their _DB twins
  # (the register plan they replaced). `--time` adds the kernel times and the builds' spills.
  add_executable(qwen4exp_pf_glue_test kernels/qwen4exp_pf_glue_test.cc)
  target_include_directories(qwen4exp_pf_glue_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_glue_test PRIVATE b70_l0 b70_qwen4_weights)
  b70_target_kernel_dir(qwen4exp_pf_glue_test)
  add_dependencies(qwen4exp_pf_glue_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS}
    kernel_experts_step_table_route_M1_E512_T10_N528_L256 kernel_experts_prompt_int4_K2560_N1280_SILU kernel_experts_prompt_int4_K2560_N1280_SILU_TBL
    kernel_experts_prompt_int4_K2560_N640_SILU kernel_experts_prompt_int4_K2560_N640_SILU_TBL
    kernel_experts_prompt_table_E512_T10_D2560_I640_L256_C1 kernel_experts_prompt_table_combine_tp_E512_T10_D2560_C1
    kernel_experts_prompt_int4_K2560_N1280_SILU_AIX kernel_experts_prompt_int4_K2560_N1280_SILU_TBL_AIX
    kernel_experts_prompt_int4_K2560_N1280_SILU_SHX_DB kernel_experts_prompt_int4_K640_N2560_DB
    kernel_experts_prompt_int4_K2560_N640_SILU_SHX_DB kernel_experts_prompt_int4_K320_N2560_DB kernel_linear_prompt_bf16_T0_SILU
    kernel_experts_prompt_int4_K320_N2560_CMB)
  # --moe-i8: the int8 pass's experts on the int8 DPAS (experts/prompt_int8.cl) against the bf16 pass's
  add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int8_gate_up_K2560_N1280_TBL kernel_experts_prompt_int8_down_K640_N2560_TBL
                   kernel_experts_prompt_int8_gate_up_K2560_N640_TBL kernel_experts_prompt_int8_down_K320_N2560_TBL)
  # --moe-i8-x3: an int3 layer's int8 experts (experts/prompt_int8.cl EXP_BITS 3) against the int4 forms, bitwise
  add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int8_gate_up_K2560_N640 kernel_experts_prompt_int8_down_K320_N2560
                   kernel_experts_prompt_int8_gate_up_K2560_N640_X3 kernel_experts_prompt_int8_down_K320_N2560_X3
                   kernel_experts_prompt_int8_gate_up_K2560_N640_TBL_X3 kernel_experts_prompt_int8_down_K320_N2560_TBL_X3)
  # --x3-against q4gemm: the l0 pass's _X3 expert GEMMs (with their extra forms where kernels-extra/ builds them)
  add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int4_K2560_N640_SILU_SHX_X3
                   kernel_experts_prompt_int4_K2560_N640_SILU_TBL_SHX_X3 kernel_experts_prompt_int4_K320_N2560_X3
                   kernel_experts_prompt_int4_K320_N2560_TBL_X3)
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int8_gate_up_K2048_N1024_TBL kernel_experts_prompt_int8_down_K512_N2048_TBL
                     kernel_experts_prompt_int8_gate_up_K2048_N512_TBL kernel_experts_prompt_int8_down_K256_N2048_TBL
                     kernel_experts_prompt_int4_K2048_N1024_SILU_TBL_AIX
                     kernel_experts_prompt_int4_K2048_N512_SILU_TBL_AIX kernel_experts_prompt_int4_K2048_N1024_SILU_TBL_SHX
                     kernel_experts_prompt_int4_K2048_N512_SILU_TBL_SHX kernel_experts_prompt_int4_K512_N2048_TBL
                     kernel_experts_prompt_int4_K256_N2048_TBL)
  endif()
  # --q4m: the one-card expert GEMMs (_AIX gate||up, down) at a 4096-row chunk against their _CVT0 builds (the int4
  # conversion they replaced, experts/prompt_int4.cl Q4_CVT 0) - Flash-Next's, and Qwen4-35B-A3B's where its set is built
  set(_cvt0 "K2560_N1280_SILU_AIX K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=8"
            "K640_N2560 K=640 N=2560 EXPERTS=512")
  if("q4m" IN_LIST B70_Q4_SHAPES)
    list(APPEND _cvt0 "K2048_N1024_SILU_AIX K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=32"
                      "K512_N2048 K=512 N=2048 EXPERTS=256")
    # --tp-aix: a tp card's _AIX gate||up against the gather + _SHX
    add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int4_K2048_N512_SILU_AIX kernel_experts_prompt_int4_K2048_N512_SILU_SHX
                     kernel_experts_prompt_table_E256_T8_D2048_I512_L128 kernel_experts_prompt_int4_K256_N2048_CMB)
  endif()
  foreach(row ${_cvt0})
    separate_arguments(f UNIX_COMMAND "${row}")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(experts_prompt_int4_${_tag}_CVT0 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/experts/prompt_int4.cl
                     DEFINES ${f} NODB=1 PF_W=2 PF_A=1 AK16=1 Q4_CVT=0 OPTIONS -cl-intel-256-GRF-per-thread)
    add_dependencies(qwen4exp_pf_glue_test kernel_experts_prompt_int4_${_tag}_CVT0 kernel_experts_prompt_int4_${_tag})
  endforeach()
  add_test(NAME qwen4exp_pf_glue_test COMMAND qwen4exp_pf_glue_test)
  # Qwen3.8's head and gates in the fp32-operand forms (--had-f32): its bf16 binaries and their _F32 / _F32_DUMP twins
  add_dependencies(qwen4exp_pf_glue_test kernel_delta_prompt_head_OB kernel_delta_prompt_head_PB kernel_delta_prompt_head_GK8V24_OB
                   kernel_attention_prompt_composed kernel_attention_prompt_composed_Q12KV2 kernel_attention_prompt_gate_kv8 kernel_attention_prompt_gate_kv8_Q12KV2
                   kernel_linear_prompt_int8_quant_K6144 kernel_linear_prompt_int8_quant_K3072
                   kernel_delta_prompt_head_OB_F32 kernel_delta_prompt_head_PB_F32 kernel_delta_prompt_head_GK8V24_OB_F32
                   kernel_delta_prompt_head_OB_F32_DUMP kernel_delta_prompt_head_PB_F32_DUMP
                   kernel_delta_prompt_head_GK8V24_OB_F32_DUMP kernel_attention_prompt_composed_F32 kernel_attention_prompt_composed_F32_DUMP
                   kernel_attention_prompt_composed_Q12KV2_F32 kernel_attention_prompt_composed_Q12KV2_F32_DUMP kernel_attention_prompt_gate_kv8_F32
                   kernel_attention_prompt_gate_kv8_F32_DUMP kernel_attention_prompt_gate_kv8_Q12KV2_F32
                   kernel_attention_prompt_gate_kv8_Q12KV2_F32_DUMP)
  add_test(NAME qwen4exp_pf_glue_had_f32_test COMMAND qwen4exp_pf_glue_test --had-f32)
  set_tests_properties(qwen4exp_pf_glue_had_f32_test PROPERTIES LABELS "prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  set_tests_properties(qwen4exp_pf_glue_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the experts', the GDN head's and the attention gate's operands from fp32 (--fp32-ops) at the Qwen4 sets' shapes
  foreach(_k experts_prompt_int8_gate_up_K2048_N1024 experts_prompt_int8_gate_up_K2048_N512 experts_prompt_int8_gate_up_K2560_N1280 experts_prompt_int8_gate_up_K2560_N640
             experts_prompt_int8_gate_up_K2560_N640_X3)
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
  foreach(_k experts_rotate_int3_x_quant_D2048 experts_rotate_int3_x_quant_D2560
             delta_prompt_head_GK16V32_SIG_OB delta_prompt_head_SIG_OB delta_prompt_head_GK8V16_SIG_OB delta_prompt_head_GK8V24_SIG_OB
             attention_prompt_composed_Q16KV2 attention_prompt_composed_Q8KV1 attention_prompt_composed attention_prompt_composed_Q12KV1 attention_prompt_gate_kv8_Q16KV2 attention_prompt_gate_kv8_Q8KV1
             attention_prompt_gate_kv8 attention_prompt_gate_kv8_Q12KV1)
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
  # the extra forms of the _X3 experts against the plain ones, bitwise (SKIP where kernels-extra/ has none)
  foreach(_f i8 q4gemm)
    add_test(NAME qwen4exp_pf_glue_x3_${_f}_against_test COMMAND qwen4exp_pf_glue_test --x3-against ${_f})
    set_tests_properties(qwen4exp_pf_glue_x3_${_f}_against_test PROPERTIES LABELS "qwen4exp;prefill"
                         SKIP_RETURN_CODE 77 TIMEOUT 1800)
  endforeach()
  # the extra forms of the MoE glue (the sort's scatter, the routed gather, a tp card's combine) against the plain
  # binaries, bitwise at a block's edges (SKIP where kernels-extra/ has none); without --rows also 2048 and 4096, timed
  foreach(_k experts_prompt_sort_E512_T10 experts_prompt_table_E512_T10_D2560_I640_L256 experts_prompt_table_combine_tp_E512_T10_D2560
             experts_prompt_sort_E256_T8 experts_prompt_table_E256_T8_D2048_I512_L128 experts_prompt_table_combine_tp_E256_T8_D2048)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_pf_glue_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME qwen4exp_pf_glue_form_against_test COMMAND qwen4exp_pf_glue_test --glue-form-against --rows 1,37,63,64,65)
  set_tests_properties(qwen4exp_pf_glue_form_against_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77
                       TIMEOUT 1800)
  # the GDN walk (mqb::blocks::PromptDelta: front _PL, scan _OB, head _SIG_OB) against the plain forms, no checkpoint - state,
  # ring and y bitwise at one card's 16 / 48 heads and a tp card's 8 / 24, and the
  # walk on bf16 partials (_PB) against fp32 ones; `--time`
  # adds both forms' times for the three kernels at C 2048 and the builds' spills.
  add_executable(qwen4exp_pf_gdn_bundle_test kernels/qwen4exp_pf_gdn_bundle_test.cc)
  target_include_directories(qwen4exp_pf_gdn_bundle_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_pf_gdn_bundle_test PRIVATE b70_qwen4_share b70_l0)
  b70_target_kernel_dir(qwen4exp_pf_gdn_bundle_test)
  add_dependencies(qwen4exp_pf_gdn_bundle_test ${B70_Q4EXP_PREFILL_KERNELS} ${B70_Q4EXP_TP_PREFILL_KERNELS}
    kernel_delta_prompt_front kernel_delta_prompt_scan kernel_delta_prompt_head_SIG kernel_delta_prompt_front_GK8V24 kernel_delta_prompt_scan_GK8V24
    kernel_delta_prompt_head_GK8V24_SIG)
  add_test(NAME qwen4exp_pf_gdn_bundle_test COMMAND qwen4exp_pf_gdn_bundle_test)
  set_tests_properties(qwen4exp_pf_gdn_bundle_test PROPERTIES LABELS "qwen4exp;prefill" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # two cards, no checkpoint: cards_step_sum with the next combine and norm bitwise the pair it replaces, behind out_proj's
  # linear_rows with the send, in Qwen4-35B-A3B's and Flash-Next's lists
  add_executable(qwen4exp_tp_wire_test kernels/qwen4exp_tp_wire_test.cc)
  target_include_directories(qwen4exp_tp_wire_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tp_wire_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(qwen4exp_tp_wire_test)
  foreach(_mm 5 6 7 8 16)
    foreach(_k linear_rows_M${_mm}_K2048_N2048_S1_L0_wg_mg_tp linear_rows_M${_mm}_K3072_N2560_S1_L0_wg_mg_tp
               cards_step_M${_mm}_K2048_G16_S1_X_R0_sum_W32 cards_step_M${_mm}_K2048_G16_S1_X_R1_sum_W32
               cards_step_M${_mm}_K2048_G16_S1_X_R0_sum_W32_HCT cards_step_M${_mm}_K2048_G16_S1_X_R1_sum_W32_HCT
               cards_step_M${_mm}_K2560_G20_S1_X_R0_sum_W32 cards_step_M${_mm}_K2560_G20_S1_X_R1_sum_W32
               cards_step_M${_mm}_K2560_G20_S1_X_R0_sum_W32_HCT cards_step_M${_mm}_K2560_G20_S1_X_R1_sum_W32_HCT
               residual_hyper_combine_norm_M${_mm}_S1_D2048 residual_hyper_combine_norm_M${_mm}_S1)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_tp_wire_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  add_test(NAME qwen4exp_tp_wire_test COMMAND qwen4exp_tp_wire_test flash-next)
  add_test(NAME qwen4_moe_tp_wire_test COMMAND qwen4exp_tp_wire_test q4m)
  set_tests_properties(qwen4exp_tp_wire_test qwen4_moe_tp_wire_test PROPERTIES LABELS "qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 600)
  # two cards, no checkpoint: the wide-form lists' MoE crossing as one launch (experts_step_table_finish_mail) bitwise the
  # finish_part + cards_step_send + cards_step_sum + finish_sum it replaces, at q4m's and Flash-Next's widths (--bench: their timing;
# --stress <s>: the mailbox lists replayed for s seconds beside copies)
  add_executable(qwen4exp_tp_mail_test kernels/qwen4exp_tp_mail_test.cc)
  target_include_directories(qwen4exp_tp_mail_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tp_mail_test PRIVATE b70_l0 b70_model)
  b70_target_kernel_dir(qwen4exp_tp_mail_test)
  foreach(_mm 5 8 16)
    foreach(_k experts_step_table_M${_mm}_E256_T8_D2048_I256_SH4_U_PL experts_step_table_M${_mm}_E512_T10_D2560_I320_SH4_U_PL
               cards_step_M${_mm}_K4096_G32_S1_X_R0_sum cards_step_M${_mm}_K4096_G32_S1_X_R1_sum
               cards_step_M${_mm}_K5120_G40_S1_X_R0_sum cards_step_M${_mm}_K5120_G40_S1_X_R1_sum)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  foreach(_mm 1 4)
    foreach(_k experts_step_table_M${_mm}_E256_T8_D2048_I256_SH4_TP_L experts_step_table_M${_mm}_E512_T10_D2560_I320_SH4_TP_L)
      if(TARGET kernel_${_k})
        add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
      endif()
    endforeach()
  endforeach()
  # the int3 rotation across the cut against the one-card rotation
  foreach(_k experts_rotate_int3_h_M1_I640 experts_rotate_int3_h_M1_I320_TP experts_rotate_int3_h_M4_I320_TP experts_rotate_int3_h_M16_I320_TP experts_rotate_int3_h_I320_TP_P
             experts_rotate_int3_h_quant_I320_TP_P)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
    endif()
  endforeach()
  # Inkling's crossing and the convolution behind it, for one request's list and for the rows of several
  foreach(_k residual_conv_mix_H2304 residual_conv_mix_H2304_ROWS)
    if(TARGET kernel_${_k})
      add_dependencies(qwen4exp_tp_mail_test kernel_${_k})
    endif()
  endforeach()
  foreach(_mm RANGE 1 8)
    foreach(_r 0 1)
      if(TARGET kernel_cards_step_M${_mm}_K2304_G9_S1_X_R${_r}_sum)
        add_dependencies(qwen4exp_tp_mail_test kernel_cards_step_M${_mm}_K2304_G9_S1_X_R${_r}_sum)
      endif()
    endforeach()
  endforeach()
  add_test(NAME qwen4exp_tp_mail_test COMMAND qwen4exp_tp_mail_test)
  set_tests_properties(qwen4exp_tp_mail_test PROPERTIES LABELS "qwen4exp;tp" SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
# ==== Qwen3.8-Flash-Next served (label qwen4exp) ==== (begin) ====
# host: the tokens and the template. The original's tokenizer.json is NOT Qwen3.8's (the split regex
# adds \p{M}), so qwen4exp_tokenizer_test holds the engine's tokenizer to
# tools/tokenizer/dump_qwen4exp.py's fixture (tests/tokenizer/qwen4exp_tokenizer.json: 24 texts, the added tokens
# both ways, corpus.txt's digests, three renders' ids) and the template to its hash (c3cf9e34... = Qwen3.8's)
# and the agnes_template_* renders (Qwen3.8's template). Nothing of the release is vendored: the original's small
# files are the synthetic checkpoint's (make_synth.py copies them), or
# -DB70_Q4EXP_TOKENIZER_JSON / the environment variable of the same name (a directory holding the original's
# tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json). Absent: disabled in a
# host-only build, SKIP (77) elsewhere.
if(B70_TOKENIZER_ENABLED)
  set(B70_Q4EXP_TOKENIZER_JSON "${B70_Q4EXP_SYNTH_DIR}/ours/ckpt/tokenizer.json"
    CACHE FILEPATH "Qwen3.8-Flash-Next's (the original's) tokenizer.json for qwen4exp_tokenizer_test, its small files beside it")
  get_filename_component(_q4_tok_dir "${B70_Q4EXP_TOKENIZER_JSON}" DIRECTORY)
  add_executable(qwen4exp_tokenizer_test tokenizer/qwen4exp_tokenizer_test.cc)
  target_include_directories(qwen4exp_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME qwen4exp_tokenizer_test COMMAND qwen4exp_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${B70_Q4EXP_TOKENIZER_JSON})
  # ... and the server over that template (mock engine and tokenizer): ChatFormat Qwen, the prompt = transformers' render, two parallel Qwen XML calls back as
  # OpenAI tool calls (buffered and streamed), reasoning on / off, both EOS ids stop, generation_config.json's
  # sampling without sampling fields and greedy at temperature 0.
  add_executable(qwen4exp_server_test server/qwen4exp_server_test.cc)
  target_include_directories(qwen4exp_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_server_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME qwen4exp_server_test COMMAND qwen4exp_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer ${_q4_tok_dir})
  set_tests_properties(qwen4exp_tokenizer_test qwen4exp_server_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77
    TIMEOUT 300)
endif()
# host: the Qwen4 chat format (model/qwen4/chat_qwen4.h: the release's encoder, encoding_qwen4.py, in C++) - every case of
# tests/tokenizer/qwen4_chat_cases.json (tools/tokenizer/dump_qwen4.py: each reasoning effort with and without tools,
# the conflicts refused, protocol tokens inside content as plain text, preserve_thinking, the golden and tool-call sets)
# through POST /tokenize equal to the encoder's ids, and the output parser after "<think>" / "<think></think>".
# tokenizer.json is not vendored: the release's tokenizer-compat/ copy in the HF cache (an export carries the same
# file at its top level), or -DB70_QWEN4_TOKENIZER_JSON. Absent: disabled on a host-only build, SKIP (77) elsewhere.
if(B70_TOKENIZER_ENABLED)
  b70_hf_snapshot(B70_QWEN4_TOKENIZER_JSON models--Qwen--Qwen4-35B-A3B c06f0c19d9411aba77f8d5948f69ae825c7161cb
    /tokenizer-compat/tokenizer.json FILEPATH "Qwen4's tokenizer.json for qwen4_chat_test (-D or the HF cache)")
  add_executable(qwen4_chat_test mqb/chat/qwen4_chat_test.cc)
  target_include_directories(qwen4_chat_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4_chat_test PRIVATE b70_server b70_tokenizer b70_chat_formats)
  add_test(NAME qwen4_chat_test COMMAND qwen4_chat_test ${CMAKE_SOURCE_DIR} ${B70_QWEN4_TOKENIZER_JSON})
  set_tests_properties(qwen4_chat_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77)
endif()
# the prefix cache's snapshots. Host: the layouts (state_runs / kv_runs) over simulated devices - the bytes,
# one host layout whatever the placement (every split of --layers 4 and 8), round trips across placements, the
# history before position 0 (EOS ids, zero conv rows), the open block's raw keys at 2049..2052 and the head's.
add_executable(qwen4exp_snapshot_test model/qwen4/qwen4exp_snapshot_test.cc)
target_include_directories(qwen4exp_snapshot_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4exp_snapshot_test PRIVATE b70_qwen4exp_plan)
add_test(NAME qwen4exp_snapshot_test COMMAND qwen4exp_snapshot_test)
set_tests_properties(qwen4exp_snapshot_test PROPERTIES LABELS qwen4exp TIMEOUT 300)
# mqb/blocks/gpu_state.h - the rules and walks on a fixture, Flash-Next's reflected sums against the
# hand-written ones. Host only. Then the two builds that must fail (excluded from all; each test builds its target and
# passes on the refusal's text): a sizes member without an annotation, a buffer without a sizes member.
add_executable(gpu_state_test mqb/blocks/gpu_state_test.cc)
target_include_directories(gpu_state_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(gpu_state_test PRIVATE b70_qwen4exp_plan b70_muse_model)
add_test(NAME gpu_state_test COMMAND gpu_state_test)
set_tests_properties(gpu_state_test PROPERTIES LABELS qwen4exp)
foreach(_case unannotated unplanned)
  string(TOUPPER ${_case} _CASE)
  add_library(gpu_state_fail_${_case} OBJECT EXCLUDE_FROM_ALL mqb/blocks/gpu_state_fail.cc)
  target_include_directories(gpu_state_fail_${_case} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(gpu_state_fail_${_case} PRIVATE GPU_STATE_FAIL_${_CASE})
  add_test(NAME gpu_state_${_case}_test
           COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target gpu_state_fail_${_case})
endforeach()
set_tests_properties(gpu_state_unannotated_test PROPERTIES LABELS qwen4exp
                     PASS_REGULAR_EXPRESSION "Sizes::idx_q4 has no GPU state annotation")
set_tests_properties(gpu_state_unplanned_test PROPERTIES LABELS qwen4exp
                     PASS_REGULAR_EXPRESSION "Bufs::idx_q4 is a buffer without exactly one sizes member")
# the MTP head and lists. B70_Q4EXP_MTP_KERNELS is src/kernels/CMakeLists.txt's block (the
# verify lists' M = 2..4 binaries, delta_step_defer_M<1..4>_G1, embedding_ngram_prompt_C4, drafter_mtp_fuse at M = 1..4 and _PF, the fc's);
# the lists also bind decode binaries, prefill binaries and Qwen3.8's head_argmax_stage1_M<2..4> by name,
# and the draft steps Qwen3.8's drafter_mtp_confidence over the whole row.
if(B70_Q4EXP AND B70_MTP)
  set(_q4moe_per_row "")
  set(B70_Q4EXP_MTP_KERNELS kernel_embedding_ngram_prompt_C4 kernel_drafter_mtp_fuse_M2048_SINGLE_PF
    kernel_drafter_mtp_fuse_M4096_SINGLE_PF kernel_linear_unpack_bf16_K2560_N2560
    kernel_attention_prompt_prep_q16_Q24KV2_KVO
    # the head's bf16 layer: its q||gate||k||v slab (the prefill pass); the draft step's M = 1 binaries
    kernel_linear_unpack_bf16_K2560_N13312 kernel_residual_hyper_combine_norm_M1_S1 kernel_linear_step_bf16_M1_K6144_N2560
    kernel_linear_step_bf16_M1_K2560_N13312 kernel_attention_step_prep_M1_Q24KV2_S1 kernel_experts_step_table_M1_E512_T10_D2560_I640_SHB)
  foreach(MM 1 2 3 4)
    list(APPEND B70_Q4EXP_MTP_KERNELS kernel_delta_step_defer_M${MM}_G1 kernel_linear_step_bf16_M${MM}_K2560_N2560
      kernel_drafter_mtp_fuse_M${MM}_SINGLE)
    # the down GEMVs' rows split (kernels::residual::hc_down_i8_mr); a||b as row groups of two (ab_m_variant: the
    # 4-row build is only qwen4exp_kernels_test's reference)
    if(MM EQUAL 4)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_residual_hyper_down_i8_M4_N336_KS32_R2 kernel_residual_hyper_down_i8_M4_N320_KS32_R2
        kernel_delta_step_defer_M4_G1_RUNS4 kernel_linear_step_bf16_M2_K2560_N128_C16_S16_RGS)
    elseif(NOT MM EQUAL 1)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_residual_hyper_down_i8_M${MM}_N336_KS32 kernel_residual_hyper_down_i8_M${MM}_N320_KS32
        kernel_linear_step_bf16_M${MM}_K2560_N128_C16_S16)
    endif()
    if(NOT MM EQUAL 1)   # one draft step over several requests: the head's MoE at a row each
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_SHB)
    endif()
    if(NOT MM EQUAL 1)
      list(APPEND B70_Q4EXP_MTP_KERNELS kernel_linear_step_bf16_M${MM}_K6144_N2560 kernel_linear_step_bf16_M${MM}_K2560_N13312
        kernel_linear_step_bf16_M${MM}_K2560_N640_C16_S16 kernel_linear_step_bf16_M${MM}_K2560_N528_C16_S16
        kernel_linear_step_bf16_M${MM}_K2560_N12800 kernel_linear_step_bf16_M${MM}_K2560_N248320 kernel_linear_step_int8_M${MM}_K2560_N248320
        kernel_embedding_step_M${MM}_D2560 kernel_residual_step_gated_head_M${MM}_SIG kernel_attention_step_prep_M${MM}_Q24KV2
        kernel_attention_step_prep_M${MM}_Q24KV2_S1 kernel_residual_hyper_combine_norm_M${MM}_E
        kernel_residual_hyper_combine_norm_M${MM}_S8 kernel_residual_hyper_combine_norm_M${MM}_Y kernel_residual_hyper_combine_norm_M${MM}_Y_NN
        kernel_residual_hyper_combine_norm_M${MM}_X kernel_residual_hyper_up_mix_M${MM}_I_Q8_B kernel_residual_hyper_up_mix_M${MM}_Q8_B
        kernel_embedding_ngram_step_gather_M${MM}_BF16 kernel_embedding_ngram_step_gather_M${MM}_BF16_ST kernel_embedding_ngram_step_gather_M${MM}_F32
        kernel_sparse_attention_select_M${MM}_T512_W1024_I4H
        kernel_sparse_attention_step_M${MM}_T32 kernel_experts_step_table_route_M${MM}_E512_T10_N528_L256
        kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_U kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL_U)
      # the per-row MoE at M rows: the union's reference (qwen4exp_moe_union_test), no list binds it; the combine's S 1
      # at M rows: tp's verify fold (its own lists)
      list(APPEND _q4moe_per_row kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_SH4
        kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL kernel_residual_hyper_combine_norm_M${MM}_S1)
    endif()
  endforeach()
  # the verify lists' dense int4 projections and int8 head at M 2..4 on linear_rows (block builds
  # them, kSmallMTuning's Flash-Next rows) - in this list so every MTP test depends on them.
  foreach(MM 2 3 4)
    list(APPEND B70_Q4EXP_MTP_KERNELS kernel_linear_rows_M${MM}_K2560_N16384_S1_L0_mg_g256 kernel_linear_rows_M${MM}_K2560_N13312_S2_L0_mg
      kernel_linear_rows_M${MM}_K6144_N2560_S8_L0_mg kernel_linear_rows_int8_M${MM}_K2560_N248320_wg)
  endforeach()
  set(_q4mtp_reused ${B70_Q4EXP_DECODE_KERNELS} ${B70_Q4EXP_PREFILL_KERNELS} kernel_head_argmax_stage1_M2
    kernel_head_argmax_stage1_M3 kernel_head_argmax_stage1_M4 kernel_drafter_mtp_confidence_N248320_U248077 ${_q4moe_per_row}
    kernel_residual_hyper_up_mix_M2048_I_D512_R4C64_Q8 kernel_residual_hyper_up_mix_M4096_I_D512_R4C64_Q8)   # the head's pass up-mix
  # Host: the names the lists bind (kernels::qwen4exp verify / draft / mtp_prefill_variants) are built, the block's
  # binaries are all bound; the launch counts of every list (model::qwen4's).
  add_executable(qwen4exp_mtp_names_test kernels/qwen4exp_mtp_names_test.cc)
  target_include_directories(qwen4exp_mtp_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(qwen4exp_mtp_names_test PRIVATE b70_qwen4exp_plan)
  b70_target_kernel_dir(qwen4exp_mtp_names_test)
  add_test(NAME qwen4exp_mtp_names_test COMMAND qwen4exp_mtp_names_test ${B70_Q4EXP_MTP_KERNELS} --reused ${_q4mtp_reused})
  set_tests_properties(qwen4exp_mtp_names_test PROPERTIES LABELS qwen4exp)
  # the head's attention_step_prep over the kv heads only, every K / V word against the full grid of the same source at
  # 24 / 2 (the executable is the MTP block's above when that builds it - Qwen3.8's and q4m's heads)
  if(NOT TARGET pf_attn_prep_kvo_test)
    add_executable(pf_attn_prep_kvo_test kernels/prefill/pf_attn_prep_kvo_test.cc)
    target_include_directories(pf_attn_prep_kvo_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                               ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_SOURCE_DIR}/tests/kernels/prefill)
    target_link_libraries(pf_attn_prep_kvo_test PRIVATE b70_l0)
    b70_target_kernel_dir(pf_attn_prep_kvo_test)
  endif()
  add_dependencies(pf_attn_prep_kvo_test kernel_attention_prompt_prep_q16_Q24KV2 kernel_attention_prompt_prep_q16_Q24KV2_KVO)
  add_test(NAME pf_attn_prep_kvo_fn_test COMMAND pf_attn_prep_kvo_test 24 2)
  set_tests_properties(pf_attn_prep_kvo_fn_test PROPERTIES LABELS "qwen4exp;prefill;mtp")
  if(B70_VERIFY_M8)   # the 16-row verify list (src/kernels/CMakeLists.txt's 16-row block, kernels::wide_variants)
    set(B70_Q4EXP_WIDE_KERNELS kernel_embedding_step_M16_D2560 kernel_delta_step_defer_M16_G1 kernel_residual_step_gated_head_M16_SIG
      kernel_attention_step_prep_M16_Q24KV2 kernel_attention_step_prep_M16_Q24KV2_S1 kernel_sparse_attention_select_M16_T512_W1024_PF_I4H_LD640
      kernel_sparse_attention_step_M16_T32 kernel_experts_step_table_route_M16_E512_T10_N528_L256 kernel_experts_step_table_M16_E512_T10_D2560_I640_SH4_U_PL
      kernel_experts_step_table_M16_E512_T10_D2560_I640_SH4_TBL_U_PL kernel_experts_step_table_M16_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU
      kernel_experts_step_table_M16_E512_T10_D2560_I640_SH4_U_PLR kernel_experts_step_table_M16_E512_T10_D2560_I640_SH4_TBL_U_PLR
      kernel_embedding_ngram_step_gather_M16_BF16_PF kernel_embedding_ngram_step_gather_M16_F32_PF
      kernel_embedding_ngram_prompt_C16 kernel_drafter_mtp_fuse_M16_SINGLE kernel_residual_hyper_combine_norm_M16_E kernel_residual_hyper_combine_norm_M16_S8
      kernel_residual_hyper_combine_norm_M16_S1 kernel_residual_hyper_combine_norm_M16_Y kernel_residual_hyper_combine_norm_M16_Y_NN
      kernel_residual_hyper_combine_norm_M16_X kernel_residual_hyper_up_mix_M16_I_Q8_B kernel_residual_hyper_up_mix_M16_Q8_B
      kernel_residual_hyper_down_i8_M16_N336_KS32_R2 kernel_residual_hyper_down_i8_M16_N320_KS32_R2 kernel_linear_step_bf16_M16_K2560_N128_C16_S16
      kernel_linear_step_bf16_M16_K2560_N640_C16_S16 kernel_linear_step_bf16_M16_K2560_N528_C16_S16 kernel_linear_step_bf16_M16_K2560_N12800
      kernel_linear_step_bf16_M16_K2560_N2560 kernel_linear_step_bf16_M16_K2560_N13312 kernel_linear_step_bf16_M16_K2560_N248320 kernel_head_argmax_stage1_M16 kernel_head_argmax_stage2_W16
      kernel_linear_rows_M16_K2560_N16384_S1_L0_mg_g256 kernel_linear_rows_M16_K2560_N13312_S2_L0_mg
      kernel_linear_rows_M16_K6144_N2560_S8_L0_mg kernel_linear_rows_int8_M16_K2560_N248320_wg)
    if(B70_KV8)
      list(APPEND B70_Q4EXP_WIDE_KERNELS kernel_attention_step_prep_M16_Q24KV2_KV8 kernel_attention_step_prep_M16_Q24KV2_S1_KV8
        kernel_sparse_attention_step_M16_T32_KV8)
    endif()
    get_property(_q4e GLOBAL PROPERTY B70_Q4EXP_EIGHT_KERNELS)   # the 8-row lists (src/kernels/CMakeLists.txt)
  endif()
  # The union-read MoE (experts/rows_once.cl) bitwise the per-row experts_step_table at M = 2..4, one card's I 640
  # (_SH4, direct / table with host-memory experts) and tp's I 320 halves; the counting builds (each chosen
  # expert read once a verify); --time opt-in. Needs a B70, no checkpoint.
  if(B70_TP)
    set(_q4u_kernels kernel_experts_step_table_M4_E512_T10_D2560_I640_SH4_TBL_U_CNT kernel_experts_step_table_M4_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CNT)
    foreach(MM 2 3 4)
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_${F} kernel_experts_step_table_M${MM}_E512_T10_D2560_I640_${F}_U)
      endforeach()
      foreach(F TP_L TBL_TP_L)
        list(APPEND _q4u_kernels kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_${F} kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_${F}_U
             kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_${F}_X3 kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_${F}_U_X3)
      endforeach()
    endforeach()
    # the int3 planned lists (_U_PL_X3) against the int4 ones, 16 and 8 rows (built with the 8-row lists)
    set(_q4u_pl "")
    if(B70_MTP AND B70_VERIFY_M8)
      set(_q4u_pl 8 16)
    endif()
    foreach(MM ${_q4u_pl})
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_${F}_U_PL kernel_experts_step_table_M${MM}_E512_T10_D2560_I320_${F}_U_PL_X3)
      endforeach()
    endforeach()
    if(B70_MTP AND B70_VERIFY_M8)   # the 32-row list's (two groups of requests) against the 16-row one's rows
      foreach(F SH4 SH4_TBL)
        list(APPEND _q4u_kernels kernel_experts_step_table_M32_E512_T10_D2560_I320_${F}_U_PLR
                                 kernel_experts_step_table_M32_E512_T10_D2560_I320_${F}_U_PLR_X3)
      endforeach()
    endif()
    add_executable(qwen4exp_moe_union_test kernels/qwen4exp_moe_union_test.cc)
    target_include_directories(qwen4exp_moe_union_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(qwen4exp_moe_union_test PRIVATE b70_l0 b70_qwen4_weights)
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
    target_link_libraries(qwen4exp_moe_plan_test PRIVATE b70_l0)
    b70_target_kernel_dir(qwen4exp_moe_plan_test)
    foreach(_set flash-next q4m)
      if(_set STREQUAL "flash-next")
        set(_w E512_T10_D2560)
        set(_i 640)
        set(_ti 320)
      elseif("q4m" IN_LIST B70_Q4_SHAPES)
        set(_w E256_T8_D2048)
        set(_i 512)
        set(_ti 256)
      else()
        continue()
      endif()
      foreach(MM 5 6 7 8 16)
        foreach(F "" _TBL)
          add_dependencies(qwen4exp_moe_plan_test kernel_experts_step_table_M${MM}_${_w}_I${_i}_SH4${F}_U_PL
                           kernel_experts_step_table_M${MM}_${_w}_I${_ti}_SH4${F}_U_PL)
        endforeach()
        if(_set STREQUAL "flash-next")   # --ref's CPU-route plans
          add_dependencies(qwen4exp_moe_plan_test kernel_experts_step_table_M${MM}_${_w}_I${_i}_SH4_TBL_U_PL_CPU
                           kernel_experts_step_table_M${MM}_${_w}_I${_ti}_SH4_TBL_U_PL_CPU)
        endif()
      endforeach()
      add_dependencies(qwen4exp_moe_plan_test kernel_experts_step_table_M16_${_w}_I${_i}_SH4_U_PLR
                       kernel_experts_step_table_M16_${_w}_I${_i}_SH4_TBL_U_PLR)
      if(_set STREQUAL "q4m")   # the tp card's 32-row list
        add_dependencies(qwen4exp_moe_plan_test kernel_experts_step_table_M32_${_w}_I${_ti}_SH4_U_PLR
                         kernel_experts_step_table_M32_${_w}_I${_ti}_SH4_TBL_U_PLR kernel_experts_step_table_M16_${_w}_I${_ti}_SH4_TBL_U_PLR)
      endif()
      add_test(NAME qwen4exp_moe_plan_${_set}_test COMMAND qwen4exp_moe_plan_test --set ${_set})
      set_tests_properties(qwen4exp_moe_plan_${_set}_test PROPERTIES LABELS qwen4exp SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
  endif()
endif()
# The refusals before the device, each by name (tests/model/qwen4exp: the model_type stub).
if(TARGET b70-serve)
  set(_q4_cfg ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp)
  b70_serve_reject(cli_reject_serve_qwen4exp_seqs_replica ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --max-num-seqs 17
    --parallel replica EXPECT "--max-num-seqs 17: --parallel replica runs at most 16 requests of Qwen4-35B-A3B at once")
  # Qwen3.8-Flash-Next runs on two cards only: one card and replica (the model on each card) are refused before any
  # device
  b70_serve_reject(cli_reject_serve_flash_next_one ${_q4_cfg} --parallel 1
    EXPECT "--parallel 1 puts a copy of the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
  b70_serve_reject(cli_reject_serve_flash_next_replica ${_q4_cfg} --parallel replica
    EXPECT "--parallel replica puts a copy of the model on one card - Qwen3.8-Flash-Next runs on two cards: use --parallel tp")
  # --vision: a named checkpoint that resolves (tests/model/qwen4-moe: Qwen4-35B-A3B's model_type stub)
  b70_serve_reject(cli_reject_serve_qwen4_moe_vision_missing ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision /nonexistent/vision EXPECT "--vision /nonexistent/vision: not a directory")
  # Flash-Next takes the same flags: a named checkpoint that does not resolve, and one without a tower (the stub)
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_missing ${_q4_cfg} --parallel tp
    --vision /nonexistent/vision EXPECT "--vision /nonexistent/vision: not a directory")
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_no_tower ${_q4_cfg} --parallel tp --vision ${_q4_cfg}
    EXPECT "holds no image tower of")
  # off by default: --vision on asks for the served checkpoint's own tower, and --vision-max-pixels needs a tower on
  b70_serve_reject(cli_reject_serve_qwen4exp_vision_on_no_tower ${_q4_cfg} --parallel tp --vision on
    EXPECT "holds no image tower of")
  b70_serve_reject(cli_reject_serve_vision_max_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision-max-pixels 1000000 EXPECT "--vision-max-pixels is the largest image, and images are off")
  # --vision-min-pixels: the tower off, a value that is no size, above the largest image
  b70_serve_reject(cli_reject_serve_vision_min_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision-min-pixels 524288
    EXPECT "--vision-min-pixels is the smallest image, and images are off")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_zero ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision on --vision-min-pixels 0 EXPECT "--vision-min-pixels 0 is no image size")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_above_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --spec off
    --parallel 1 --vision on --vision-min-pixels 4194305
    EXPECT "--vision-min-pixels 4194305 is above --vision-max-pixels 4194304, the largest image")
  b70_serve_reject(cli_reject_serve_vision_min_pixels_above_given_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe
    --spec off --parallel 1 --vision on --vision-max-pixels 1000000 --vision-min-pixels 2000000
    EXPECT "--vision-min-pixels 2000000 is above --vision-max-pixels 1000000")
  # Inkling 2 Mini's own: --vision on with no tower in the checkpoint (the stub), --vision-max-pixels with the tower off
  b70_serve_reject(cli_reject_serve_vision_no_tower_inkling ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --vision on
    EXPECT "holds no image tower of")
  b70_serve_reject(cli_reject_serve_vision_max_pixels_off_inkling ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2
    --vision-max-pixels 1000000 EXPECT "--vision-max-pixels is the largest image, and images are off")
  set_tests_properties(
    cli_reject_serve_vision_min_pixels_off cli_reject_serve_vision_min_pixels_zero cli_reject_serve_vision_min_pixels_above_max
    cli_reject_serve_vision_min_pixels_above_given_max
    cli_reject_serve_vision_no_tower_inkling cli_reject_serve_vision_max_pixels_off_inkling
    PROPERTIES LABELS qwen4exp)
  set_tests_properties(
    cli_reject_serve_qwen4exp_vision_missing cli_reject_serve_qwen4exp_vision_no_tower
    cli_reject_serve_qwen4exp_vision_on_no_tower cli_reject_serve_vision_max_pixels_off
    cli_reject_serve_qwen4_moe_vision_missing
    cli_reject_serve_qwen4exp_seqs_replica cli_reject_serve_flash_next_one cli_reject_serve_flash_next_replica
    PROPERTIES LABELS qwen4exp)
  # --vision P beside a text-only export (tests/model/qwen38-text: no text_config, no image_token_id), refused before
  # the load: no config names the image token (the tower's stub, qwen38-tower, names none either), and the served
  # model's own M-RoPE sections - not the tower checkpoint's - are the ones checked
  b70_serve_reject(cli_reject_serve_vision_text_image_token ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text
    --vision ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-tower EXPECT "config.json gives image_token_id, the token")
  b70_serve_reject(cli_reject_serve_vision_text_mrope ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text-mrope
    --vision ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-tower
    EXPECT "rope_parameters.mrope_section is [16, 24, 24], the M-RoPE kernels are built for [11, 11, 10]")
  set_tests_properties(cli_reject_serve_vision_text_image_token cli_reject_serve_vision_text_mrope
    PROPERTIES LABELS vision)
endif()
# ==== Qwen3.8-Flash-Next served ==== (end) ====

# ==== the expert-offload probe ==== (begin) ====
# tools/probe/probe_offload_moe.cl is experts/step_table.cl with its two expert-address lines as a pointer-table read
# (tools/probe/mk_offload_kernel.py); the drift test reruns the generator in --check mode. Host only.
add_executable(probe_offload_kernel_drift_test kernels/probe_offload_kernel_drift_test.cc)
add_test(NAME probe_offload_kernel_drift_test COMMAND probe_offload_kernel_drift_test ${CMAKE_SOURCE_DIR})
# ==== the expert-offload probe ==== (end) ====

# ==== the DFlash drafter (label dflash) ==== (begin) ====
# The DFlash drafter: a repo id (resolved in the HF cache) or a directory.
set(B70_DFLASH_SNAPSHOT "z-lab/Qwen3.8-27B-DFlash2" CACHE STRING
  "The DFlash drafter the dflash-labelled checkpoint tests load")
# The int4 DSpine drafter (an export of tencent/Qwen3.8-27B-DSpine-b16 with its serial tables, B70_DSPINE_PACKED_SNAPSHOT)
set(_dspine_hf "urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound")
set(B70_DSPINE_PACKED_SNAPSHOT "${_dspine_hf}" CACHE STRING
  "The AutoRound int4 DSpine drafter the packed checkpoint tests load")
# a cached local path that is gone (stored by an earlier configure) goes back to the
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
# (tests/kernels/dflash_ref_fixture.safetensors, tools/oracle/dflash_fixture.py). Host only.
add_executable(dflash_ref_test kernels/dflash_ref_test.cc)
target_include_directories(dflash_ref_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_ref_test PRIVATE b70_mqb_loader b70_dflash_model)
add_test(NAME dflash_ref_test COMMAND dflash_ref_test ${CMAKE_CURRENT_SOURCE_DIR}/kernels/dflash_ref_fixture.safetensors)
set_tests_properties(dflash_ref_test PROPERTIES LABELS dflash)
# every binary the draft / projection lists bind (kernels::drafter::draft_variants) is built - by the DFlash drafter
# block (B70_DFLASH_KERNELS) or reused (B70_VERIFY_M8's drafter bf16 GEMVs) - and the block builds nothing
# unbound. Host only (names, no device).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  list(TRANSFORM B70_DFLASH_KERNELS PREPEND kernel_ OUTPUT_VARIABLE DFLASH_TARGETS)
  set(_v19b_reused)
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048)
    list(APPEND _v19b_reused kernel_linear_step_bf16_M8_${KN})
  endforeach()
  foreach(KN K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_linear_step_bf16_M8_${KN}_C16_S16)
  endforeach()
  # the int8 linears and heads on linear_rows_int8 (block builds them).
  foreach(KN K5120_N6144 K4096_N5120 K5120_N34816 K17408_N5120 K25600_N5120 K5120_N2048 K5120_N1280 K5120_N256)
    list(APPEND _v19b_reused kernel_linear_rows_int8_M8_${KN}_wg)
    list(APPEND _v19b_reused kernel_linear_rows_M8_${KN}_S1_L1_mg)
  endforeach()
  list(APPEND _v19b_reused kernel_linear_rows_M8_K5120_N6144_S4_L1_mg_c2_t2_pf_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K4096_N5120_S4_L1_mg_c2_pf_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K5120_N34816_S8_L1_mg_c2_pf_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K17408_N5120_S4_L1_mg_c2_t2_pf_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K25600_N5120_S8_L1_mg_c2_t2_pf_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K5120_N2048_S8_L1_mg_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K5120_N1280_S16_L1_mg_xa)
  list(APPEND _v19b_reused kernel_linear_rows_M8_K5120_N256_S16_L1_mg_xa)
  list(APPEND _v19b_reused kernel_linear_rows_int8_M7_K5120_N248320_wg)
  list(APPEND _v19b_reused kernel_linear_rows_M7_K5120_N248320_S1_L1_mg
       kernel_linear_rows_M7_K5120_N248320_S1_L3_mg_xa)   # the 2-bit candidate head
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
  add_dependencies(dflash_kernels_test ${DFLASH_TARGETS})
  add_executable(dflash_head_kernels_test kernels/dflash_head_kernels_test.cc)
  target_include_directories(dflash_head_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(dflash_head_kernels_test PRIVATE b70_l0 b70_dflash_plan)
  b70_target_kernel_dir(dflash_head_kernels_test)
  add_dependencies(dflash_head_kernels_test kernel_drafter_candidate_R7_N248320_U248077_K64
                   kernel_drafter_candidate_R7_N248320_U248077_K80
                   kernel_drafter_rerank_R7_K5120_U248077_C64_Q4 kernel_drafter_attn_M16_Q32KV8_D128_R8192_W8192_P64_H1_B4_C
                   kernel_drafter_attn_M16_Q32KV8_D128_R8192_W8192_P64_H4_B4_C)
  # its candidate readback check on a tp card's half, and on Muse Glimmer 1.5's rows
  foreach(_k drafter_candidate_R7_N124160_U123917_K64 drafter_candidate_K64 drafter_candidate_K64_TP)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # the rerank in the n-major order, test-only twins - its output must be the production build's
  foreach(CC 64 80)
    add_ocloc_kernel(drafter_rerank_R7_K5120_U248077_C${CC}_Q4_NM SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/drafter/rerank.cl
                     DEFINES K=5120 USED=248077 C=${CC} N=248320 GEMV_KMAJOR=0)
    add_dependencies(dflash_head_kernels_test kernel_drafter_rerank_R7_K5120_U248077_C${CC}_Q4_NM)
  endforeach()
  # its RB2 check and --bench-spine-rb2: DSpine's DPAS part, grid z and RB2, with its reduce - one card and a tp card
  foreach(_k drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk
             drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_H1_B4_C
             drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk
             drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
             drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  # its draft attention check and --bench-draft-attn: the drafters' batched draft attention at every list
  foreach(_k drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  foreach(_m 8 16 32 64)
    foreach(_h Q16KV2 Q32KV8 Q16KV4)
      foreach(_k drafter_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS drafter_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 drafter_attn_M${_m}_${_h}_D128_R2048_W2048_P64_dpas_SEQS16
                 drafter_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_C_SEQS drafter_attn_M${_m}_${_h}_D128_R2048_W2048_P64_H1_B4_SEQS)
        if(TARGET kernel_${_k})
          add_dependencies(dflash_head_kernels_test kernel_${_k})
        endif()
      endforeach()
    endforeach()
  endforeach()
  # its selector walk over sixteen Controls against the eight-Control one
  foreach(_k drafter_select_M64_K16_Q16_RK256_V248320_SEQS16 drafter_select_M32_K16_Q16_RK256_V248320_SEQS8)
    if(TARGET kernel_${_k})
      add_dependencies(dflash_head_kernels_test kernel_${_k})
    endif()
  endforeach()
  add_test(NAME dflash_head_kernels_test COMMAND dflash_head_kernels_test)
  set_tests_properties(dflash_head_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
  add_test(NAME dflash_kernels_test COMMAND dflash_kernels_test)
  set_tests_properties(dflash_kernels_test PROPERTIES LABELS dflash TIMEOUT 900)
endif()
# the drafter's buffers through the planner (sizes, DrafterPlan, the memory line, max_len auto), the RoPE
# table against the twin, the launch formulas. Host only.
add_executable(dflash_rows_test mqb/speculation/dflash_rows_test.cc)
target_include_directories(dflash_rows_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_rows_test PRIVATE b70_dflash_plan)
add_test(NAME dflash_rows_test COMMAND dflash_rows_test)
set_tests_properties(dflash_rows_test PROPERTIES LABELS dflash)
# the draft pass of several requests (mqb/speculation/draft_pass.h) and every model's table of lists. Host only.
add_executable(draft_pass_test mqb/speculation/draft_pass_test.cc)
target_include_directories(draft_pass_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(draft_pass_test PRIVATE b70_dflash_plan b70_muse_model)
add_test(NAME draft_pass_test COMMAND draft_pass_test)
set_tests_properties(draft_pass_test PROPERTIES LABELS dflash)
add_executable(dflash_plan_test mqb/speculation/dflash_plan_test.cc)
target_include_directories(dflash_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_plan_test PRIVATE b70_dflash_plan b70_dflash_model)
add_test(NAME dflash_plan_test COMMAND dflash_plan_test)
set_tests_properties(dflash_plan_test PROPERTIES LABELS dflash)
# ==== the DFlash drafter (label dflash) ==== (end) ====

# ==== DFlash in the decode loop ==== (begin) ====
# The binaries the Engine's tap verify lists add (src/kernels/CMakeLists.txt's block): checked to exist as
# targets, as DFlash's block does.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(B70_DFLASH_VERIFY_KERNELS)
  foreach(MM 1 2 3 4)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_delta_step_slots_M${MM}_N8)
  endforeach()
  foreach(MM 5 6 8)
    list(APPEND B70_DFLASH_VERIFY_KERNELS kernel_linear_step_bf16_M${MM}_K5120_N248320)
  endforeach()
  foreach(t ${B70_DFLASH_VERIFY_KERNELS})
    if(NOT TARGET ${t})
      message(FATAL_ERROR "${t} is not built (src/kernels/CMakeLists.txt)")
    endif()
  endforeach()
endif()
# Host: the arithmetic the loop rests on
# (the tap sites, the verify slots, the planner's terms, the cost table, the sparse-q acceptance).
# lossless sampling with the drafter's sparse q (server::accept_sparse), 10^6 seeded draws. Host only.
add_executable(dflash_accept_test server/dflash_accept_test.cc)
target_include_directories(dflash_accept_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_accept_test PRIVATE b70_server)
add_test(NAME dflash_accept_test COMMAND dflash_accept_test)
set_tests_properties(dflash_accept_test PROPERTIES LABELS dflash TIMEOUT 600)
# the recurrent layers' visiting order of a draft tree (host only)
add_executable(tree_schedule_test mqb/draft_tree/schedule_test.cc)
target_include_directories(tree_schedule_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME tree_schedule_test COMMAND tree_schedule_test)
set_tests_properties(tree_schedule_test PROPERTIES LABELS dflash)
# a draft tree from a drafter's odds, its list tables, the path that stands and its commit's moves (host only)
add_executable(draft_tree_test mqb/draft_tree/draft_tree_test.cc)
target_include_directories(draft_tree_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME draft_tree_test COMMAND draft_tree_test)
set_tests_properties(draft_tree_test PROPERTIES LABELS dflash)
add_executable(dflash_engine_host_test model/qwen38/dflash_engine_host_test.cc)
target_include_directories(dflash_engine_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dflash_engine_host_test PRIVATE b70_plan b70_server PkgConfig::ZE)
add_test(NAME dflash_engine_host_test COMMAND dflash_engine_host_test)
set_tests_properties(dflash_engine_host_test PROPERTIES LABELS dflash)
add_test(NAME dflash_engine_accept_oracle_test COMMAND python3
  ${CMAKE_SOURCE_DIR}/tools/oracle/test_dflash_engine_accept.py)
set_tests_properties(dflash_engine_accept_oracle_test PROPERTIES LABELS dflash)
# b70-serve --spec's refusals before the device.
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_spec_value ${B70_NO_MODEL} --spec lookup
    EXPECT "--spec expects auto, off, mtp or dflash, got 'lookup'")
  set_tests_properties(cli_reject_serve_spec_value PROPERTIES LABELS dflash)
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
add_executable(mistral5_dflash_desc_test model/mistral5/mistral5_dflash_desc_test.cc)
target_include_directories(mistral5_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mistral5_dflash_desc_test PRIVATE b70_dflash_model)
add_test(NAME mistral5_dflash_desc_test COMMAND mistral5_dflash_desc_test)
set_tests_properties(mistral5_dflash_desc_test PROPERTIES LABELS "host;mistral5;dflash")
add_executable(flash_next_dflash_desc_test model/flash_next/flash_next_dflash_desc_test.cc)
target_include_directories(flash_next_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(flash_next_dflash_desc_test PRIVATE b70_dflash_model b70_qwen4exp_model)
add_test(NAME flash_next_dflash_desc_test
         COMMAND flash_next_dflash_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/flash_next_dflash/config.json)
set_tests_properties(flash_next_dflash_desc_test PROPERTIES LABELS "qwen4exp;dflash")
# Every binary the drafter's lists name is compiled (src/kernels/CMakeLists.txt's block and the DFlash drafter block's). Host
# only (reads the kernel directory).
if(B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(flash_next_dflash_names_test kernels/flash_next_dflash_names_test.cc)
  target_include_directories(flash_next_dflash_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(flash_next_dflash_names_test)
  add_test(NAME flash_next_dflash_names_test COMMAND flash_next_dflash_names_test)
  set_tests_properties(flash_next_dflash_names_test PROPERTIES LABELS "qwen4exp;dflash")
  if(B70_TP)
    add_executable(drafter_kernels_test kernels/drafter_kernels_test.cc)
    target_include_directories(drafter_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    b70_target_kernel_dir(drafter_kernels_test)
    add_test(NAME drafter_kernels_test COMMAND drafter_kernels_test ${CMAKE_SOURCE_DIR}/docs/17-running-models.md
             ${CMAKE_SOURCE_DIR}/README.md)
    set_tests_properties(drafter_kernels_test PROPERTIES LABELS dflash)
  endif()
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
    get_property(_q4df_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    set(_q4df_cache "")
    if(DEFINED ENV{B70_DATA})
      set(_q4df_cache "$ENV{B70_DATA}/cache/weights")
    endif()
    # floor 8 %: request 0 keeps 16.1 % of its drafts alone (27 of 168)
    # one card's submit refused in the split drafts and in the verify over two requests; a verify that outlasts its wait
    # a request paused in its answer and resumed: the ids it writes without the pause
    # n-gram rows the drive holds back too long: the requests computed again, the same ids
    # a prompt read in cut calls beside a decoding request is the prompt alone, both prompt passes
    foreach(_pass bf16 int8)
      string(REPLACE "bf16" "" _arg ${_pass})
    endforeach()
  endif()
endif()
# ==== Qwen3.8-Flash-Next's DFlash 2 drafter ==== (end) ====

# ==== Qwen3.8-27B's DSpine drafter (label dflash) ==== (begin) ====
# The descriptor: the published config (tencent/Qwen3.8-27B-DSpine-b16) held to its kernels and to Qwen3.8-27B; the
# Qwen3.8 DFlash 2 config is refused as not DSpine. Host only.
add_executable(qwen38_dspine_desc_test model/qwen38/qwen38_dspine_desc_test.cc)
target_include_directories(qwen38_dspine_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen38_dspine_desc_test PRIVATE b70_dflash_model)
add_test(NAME qwen38_dspine_desc_test
         COMMAND qwen38_dspine_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38_dspine/config.json
                 ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json)
set_tests_properties(qwen38_dspine_desc_test PROPERTIES LABELS "dflash")
# ==== Qwen3.8-27B's DSpine drafter ==== (end) ====

# ==== Qwen4-35B-A3B's DFlash 2 drafter (labels qwen4exp;dflash) ==== (begin) ====
# The descriptor: the published config (RadixArk/Qwen4-35B-A3B-Dflash2) held to its kernels and to Qwen4-35B-A3B. Host only.
add_executable(qwen4_moe_dflash_desc_test model/qwen4/qwen4_moe_dflash_desc_test.cc)
target_include_directories(qwen4_moe_dflash_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_moe_dflash_desc_test PRIVATE b70_dflash_model b70_qwen4exp_model)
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
  # the family's host test at Qwen4-35B-A3B's own shapes: every list of a binary that is built
  add_test(NAME qwen4_moe_family_test COMMAND qwen4_family_test "${B70_QWEN4_MOE_SNAPSHOT}")
  set_tests_properties(qwen4_moe_family_test PROPERTIES LABELS "checkpoint;qwen4exp" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # Host: a request's images as the qwen4exp walks read them (model/qwen_vision/chunk_rows.h): each token's (t, h, w),
  # every chunk start's lead rows and staged rows, where a decode list may run, set_media's refusals.
  add_executable(qwen4exp_media_host_test model/qwen_vision/qwen4exp_media_host_test.cc)
  target_include_directories(qwen4exp_media_host_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  add_test(NAME qwen4exp_media_host_test COMMAND qwen4exp_media_host_test)
  set_tests_properties(qwen4exp_media_host_test PROPERTIES LABELS "qwen4exp;vision")
  # the same with our int4 export of the drafter (one card, tp; two requests too)
  set(_q4_packed_drafter urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound)
  set(_q4_dflash_modes one)
  if(B70_TP)
    list(APPEND _q4_dflash_modes tp)
  endif()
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
endif()
# ==== Qwen4-35B-A3B's DFlash 2 drafter ==== (end) ====

# ==== the DSpark drafter ==== (begin) ====
# Every binary the drafter's lists name is compiled (src/kernels/CMakeLists.txt's DSpark block). Host only (reads the
# kernel directory).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dspark_names_test kernels/dspark_names_test.cc)
  target_include_directories(dspark_names_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  b70_target_kernel_dir(dspark_names_test)
  add_test(NAME dspark_names_test COMMAND dspark_names_test)
  set_tests_properties(dspark_names_test PROPERTIES LABELS dflash)
endif()
# ==== the DSpark drafter ==== (end) ====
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
# served stop with Inkling's own tower on: one request, SIGTERM, exit 0 (tools/serve/stop_exit.py)
if(TARGET b70-serve)
  add_test(NAME inkling_served_stop_vision_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/serve/stop_exit.py
    $<TARGET_FILE:b70-serve> "${B70_INKLING_SNAPSHOT}" -- --parallel 1 --vision on)
  set_tests_properties(inkling_served_stop_vision_test PROPERTIES LABELS "checkpoint;inkling2"
    SKIP_RETURN_CODE 77 TIMEOUT 1200)
endif()

add_executable(expert_fp_gpu_test kernels/expert_fp_gpu_test.cc)
target_include_directories(expert_fp_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(expert_fp_gpu_test PRIVATE b70_mqb_loader b70_l0)
b70_target_kernel_dir(expert_fp_gpu_test)
add_dependencies(expert_fp_gpu_test kernel_expert_fp_bytes_NVFP4 kernel_expert_fp_bytes_MXFP8)
foreach(fmt NVFP4 MXFP8)
  add_dependencies(expert_fp_gpu_test kernel_experts_step_fp4_E128_T8_D2304_I1152_${fmt}
                   kernel_experts_prompt_int4_K2304_N2304_SILU_${fmt} kernel_experts_prompt_int4_K1152_N2304_${fmt})
endforeach()
add_test(NAME expert_fp_gpu_test COMMAND expert_fp_gpu_test)

add_executable(inkling2_pf_moe_test kernels/inkling2_pf_moe_test.cc)
target_include_directories(inkling2_pf_moe_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pf_moe_test PRIVATE b70_mqb_loader b70_l0)
b70_target_kernel_dir(inkling2_pf_moe_test)
add_dependencies(inkling2_pf_moe_test kernel_experts_step_fp4_route_E128_T8_N128_L128_RENORM
                 kernel_experts_prompt_sort_E128_T8 kernel_experts_prompt_fp4_E128_T8_D2304_I1152_BF16)
foreach(fmt NVFP4 MXFP8)
  add_dependencies(inkling2_pf_moe_test kernel_experts_prompt_int4_K2304_N2304_BF16_${fmt}
                   kernel_experts_prompt_int4_K1152_N2304_BF16_${fmt} kernel_experts_prompt_int4_K576_N2304_BF16_${fmt})
endforeach()
add_dependencies(inkling2_pf_moe_test kernel_linear_prompt_int8_rot256_K2304 kernel_experts_prompt_int4_K2304_N1152_BF16_NVFP4
                 kernel_experts_prompt_int4_K2304_N1152_BF16_MXFP8)
foreach(n 2304 1152)
  add_dependencies(inkling2_pf_moe_test kernel_experts_prompt_int8_shared_K2304_N${n}_S4)
endforeach()
add_dependencies(inkling2_pf_moe_test kernel_experts_prompt_int8_gate_up_K2304_N1152_S4)
add_test(NAME inkling2_pf_moe_test COMMAND inkling2_pf_moe_test)

# the int8 prompt pass's linears (rotation, quantiser, linear_prompt_int8) against the fp32 product.
add_executable(inkling2_int8_linear_test kernels/inkling2_int8_linear_test.cc)
target_include_directories(inkling2_int8_linear_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_int8_linear_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_int8_linear_test)
add_dependencies(inkling2_int8_linear_test kernel_linear_prompt_int8_rot256_K2304 kernel_linear_prompt_int8_rot256_K3072 kernel_linear_prompt_int8)
add_test(NAME inkling2_int8_linear_test COMMAND inkling2_int8_linear_test)

# the int8 prompt pass's operands from fp32 (ink_mix, ink_ctrl, ink_wo): the `_F32` quantisers, the glue's `_Q` /
# `_Q64` builds and the flash's `_F32` forms against tests/kernels/rotq_ref.h and the bf16 forms.
add_executable(inkling2_fp32_ops_test kernels/inkling2_fp32_ops_test.cc)
target_include_directories(inkling2_fp32_ops_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels)
target_link_libraries(inkling2_fp32_ops_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_fp32_ops_test)
foreach(_k linear_prompt_int8_rot256_K1536 linear_prompt_int8_rot256_K2304 linear_prompt_int8_rot256_K3072)
  add_dependencies(inkling2_fp32_ops_test kernel_${_k} kernel_${_k}_F32)
endforeach()
foreach(_g residual_conv_mix_H2304_PREFILL_BF16 residual_conv_mix_H2304_PREFILL_BF16_TP)
  foreach(_s "" _Q _Q_DUMP _Q64 _Q64_DUMP)
    add_dependencies(inkling2_fp32_ops_test kernel_${_g}${_s})
  endforeach()
endforeach()
foreach(_h Q24KV8 Q12KV4)
  foreach(_f W1024_R4096_PAIR F_PAIR F_KV8_I8S_PAIR)
    add_dependencies(inkling2_fp32_ops_test kernel_attention_prompt_window_${_h}_REL16_SINK_GATE_${_f}
                     kernel_attention_prompt_window_${_h}_REL16_SINK_GATE_${_f}_F32)
  endforeach()
endforeach()
add_test(NAME inkling2_fp32_ops_test COMMAND inkling2_fp32_ops_test)

add_executable(inkling2_pf_attn_test kernels/inkling2_pf_attn_test.cc)
target_include_directories(inkling2_pf_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pf_attn_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_pf_attn_test)
add_dependencies(inkling2_pf_attn_test kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_W1024_R4096
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_F kernel_attention_prep_relative_Q24KV8_D128_REL16_PREFILL
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_W1024_R4096_PAIR
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_PAIR)
add_test(NAME inkling2_pf_attn_test COMMAND inkling2_pf_attn_test)

# the int8 cache's writer bitwise kv8.h at head_dim 128, its decode and prompt readers against a
# double twin.
add_executable(inkling2_kv8_test kernels/inkling2_kv8_test.cc)
target_include_directories(inkling2_kv8_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_kv8_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_kv8_test)
add_dependencies(inkling2_kv8_test kernel_attention_prep_relative_Q24KV8_D128_REL16_FUSED kernel_attention_prep_relative_Q24KV8_D128_REL16_FUSED_KV8
                 kernel_attention_step_window_M1_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
                 kernel_attention_step_window_M8_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR
                 kernel_attention_prompt_window_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR)
add_test(NAME inkling2_kv8_test COMMAND inkling2_kv8_test)

# card 0: the kernels of several requests on the KV page pool against their one-request builds, bitwise - a request's
# own forms (its page table, identity and scattered) and the row step's (the rows of three requests at once).
add_executable(inkling2_pool_kernels_test kernels/inkling2_pool_kernels_test.cc)
target_include_directories(inkling2_pool_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_pool_kernels_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_pool_kernels_test)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  if(name MATCHES "_PAGED$|_ROWS$|_CONV$|^attention_step_window_M[1-8]_T32_Q(24KV8|12KV4)|^experts_step_fp4_M[1-8]_E128|^attention_prep_relative_Q(24KV8|12KV4)_D128_REL16_(FUSED|PREFILL)|^residual_conv_mix_H2304(_TP)?$|^attention_prompt_window_Q(24KV8|12KV4)_REL16_SINK_GATE_F_")
    add_dependencies(inkling2_pool_kernels_test kernel_${name})
  endif()
endforeach()
add_test(NAME inkling2_pool_kernels_test COMMAND inkling2_pool_kernels_test)

# no card: Inkling 2 Mini's plug-in on the driver that is not there: its lists, its plan against what a share
# allocates, a chat's bytes between one card and two, its prompt chunks' order. Only the checkpoint's headers are read.
add_executable(inkling2_family_test model/inkling2/inkling2_family_test.cc)
target_include_directories(inkling2_family_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_family_test PRIVATE ze_null b70_inkling2_family b70_mqb_engine_sides)
add_test(NAME inkling2_family_test COMMAND inkling2_family_test ${B70_INKLING_SNAPSHOT})
set_tests_properties(inkling2_family_test PROPERTIES SKIP_RETURN_CODE 77)

# no card, no checkpoint: every model's table of decode lists for what a start can ask of it (--print writes them out)
add_executable(list_tables_test model/list_tables_test.cc)
target_include_directories(list_tables_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(list_tables_test PRIVATE ze_null b70_qwen4_lists b70_family_qwen38 b70_inkling2_family b70_family_muse15_host
                      b70_row_lists)
add_test(NAME list_tables_test COMMAND list_tables_test)

add_executable(inkling2_variant_names_test kernels/inkling2_variant_names_test.cc)
target_include_directories(inkling2_variant_names_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_variant_names_test PRIVATE b70_inkling2_model)
add_test(NAME inkling2_variant_names_test COMMAND inkling2_variant_names_test)

# ==== Inkling 2 Mini's DFlash 2 drafter (label inkling) ==== (begin) ====
# The descriptor: the published config held to its kernels and to Inkling. Host only.
add_executable(inkling2_dflash_desc_test model/inkling2/inkling2_dflash_desc_test.cc)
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
# ==== Inkling 2 Mini's DFlash 2 drafter ==== (end) ====

add_executable(inkling2_ops_test kernels/inkling2_ops_test.cc)
target_include_directories(inkling2_ops_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME inkling2_ops_test COMMAND inkling2_ops_test)

# the taps kernel's host twin (tests/kernels/tap_mean_ref.h, the same arithmetic as
# kernels/drafter/tap_mean.cl) on random data. Host only; the card test comes with the lists.
add_executable(tap_mean_test kernels/tap_mean_test.cc)
target_include_directories(tap_mean_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME tap_mean_test COMMAND tap_mean_test)
set_tests_properties(tap_mean_test PROPERTIES LABELS "qwen4exp;dflash")

add_executable(inkling2_golden_test golden/inkling2_golden_test.cc)
target_include_directories(inkling2_golden_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_golden_test PRIVATE b70_inkling2_model b70_mqb_loader)
set(B70_INKLING_GOLDEN "" CACHE FILEPATH "Inkling FP32 CPU golden for the judge's self-check")
if(B70_INKLING_GOLDEN)
  add_test(NAME inkling2_golden_file_test COMMAND inkling2_golden_test "${B70_INKLING_GOLDEN}")
endif()

add_executable(inkling2_ops_gpu_test kernels/inkling2_ops_gpu_test.cc)
target_include_directories(inkling2_ops_gpu_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling2_ops_gpu_test PRIVATE b70_l0)
b70_target_kernel_dir(inkling2_ops_gpu_test)
add_dependencies(inkling2_ops_gpu_test kernel_residual_conv_mix_H2304 kernel_residual_conv_mix_H2304_CTRL kernel_residual_conv_mix_H2304_CTRL_SPLIT
                 kernel_attention_prep_relative_Q24KV8_D128_REL16
                 kernel_experts_step_fp4_route_E128_T8_N128_L128_RENORM kernel_experts_step_fp4_route_E128_T8_N128_L128_RENORM_M1_FUSED
                 kernel_attention_step_window_M1_T32_Q24KV8_REL16E1024_SINK_GATE_F
                 kernel_experts_step_fp4_M2_E128_T8_D2304_I1152_CAP_NVFP4
                 kernel_experts_step_fp4_M2_E128_T8_D2304_I1152_CAP_MXFP8)
foreach(M RANGE 1 16)   # the controllers' two projections at every row count
  add_dependencies(inkling2_ops_gpu_test kernel_linear_step_bf16_M${M}_K4608_N64_C16_S16_CTRL
                   kernel_linear_step_bf16_M${M}_K64_N2304_CTRL)
endforeach()
add_test(NAME inkling2_ops_gpu_test COMMAND inkling2_ops_gpu_test)

# A model of the registry, any model, with its checkpoint, a drafter's and a reference as arguments. On the cards: several
# requests on one copy, every list, its memory and its drafters; the logits against the CPU reference; image rows. On
# none: what every start takes of the cards.
foreach(_t family_answer_test family_copies_test family_copy_test family_drafts_test family_judge_test family_media_test)
  add_executable(${_t} golden/${_t}.cc)
  target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(${_t} PRIVATE b70_mqb_engine_sides b70_mqb_berghain b70_mqb_speculation_kinds b70_model_registry b70_mqb_loader b70_runtime)
endforeach()
# ... and three of them on the driver that is not there; family_load_sums is no test: it prints a sum a loaded buffer
foreach(_t family_start_test family_load_sums family_kernels_test)
  add_executable(${_t} golden/${_t}.cc)
  target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(${_t} PRIVATE ze_null b70_mqb_engine_sides b70_mqb_berghain b70_mqb_speculation_kinds b70_model_registry
                        b70_mqb_loader b70_runtime)
endforeach()
if(B70_TOKENIZER_ENABLED)   # ... and those over b70-serve's image tower
  foreach(_t family_picture_test family_plan_test)
    add_executable(${_t} golden/${_t}.cc)
    target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
    target_link_libraries(${_t} PRIVATE b70_mqb_engine_sides b70_mqb_berghain b70_mqb_speculation_kinds b70_model_registry b70_mqb_loader
      b70_runtime b70_mqb_media_tower b70_mqb_media_image)
    target_compile_options(${_t} PRIVATE -freflection)
  endforeach()
endif()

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
# host: Mistral's tekken.json tokenizer (src/tokenizer/rs/src/tekken.rs) and chat format (model/mistral5/chat.h) against
# mistral-common (tools/oracle/nemochonk_tok_fixture.py, nemochonk_chat_fixture.py): on the cut-down
# tests/tokenizer/mistral5_tekken.json, and SKIP (77) for what needs the release's own file (the HF cache, or
# -DB70_MISTRAL5_TEKKEN_JSON) and the calibration prompts under B70_DATA.
if(B70_TOKENIZER_ENABLED)
  b70_hf_snapshot(B70_MISTRAL5_TEKKEN_JSON models--mistralai--NemoChonk-Nano-95B-A7B-Preview
    734979ee6f2e51b194a223139ce58b00f7a6dde2 /tekken.json FILEPATH
    "Mistral 5 Nano's tekken.json for tekken_test and mistral_chat_test (-D or the HF cache)")
  add_executable(tekken_test tokenizer/tekken_test.cc)
  target_include_directories(tekken_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tekken_test PRIVATE b70_tokenizer)
  add_test(NAME tekken_test COMMAND tekken_test ${CMAKE_SOURCE_DIR}/tests/tokenizer ${B70_MISTRAL5_TEKKEN_JSON})
  add_executable(mistral_chat_test mqb/chat/mistral_chat_test.cc)
  target_include_directories(mistral_chat_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(mistral_chat_test PRIVATE b70_server b70_tokenizer b70_model_registry b70_chat_formats)
  add_test(NAME mistral_chat_test COMMAND mistral_chat_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${B70_MISTRAL5_TEKKEN_JSON} "$ENV{B70_DATA}/quant/nemochonk-gdn-int4/calib")
  set_tests_properties(tekken_test mistral_chat_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
# The serial server's prompt encode (tok::Tokenizer::encode_extending: the ids of the previous prompt's shared start
# kept) equals encode on growing, edited, cut and unrelated conversations - Qwen3.8's and Inkling's
# tokenizers; each one absent is skipped.
if(B70_TOKENIZER_ENABLED)
  add_executable(tokenizer_extend_test tokenizer/tokenizer_extend_test.cc)
  target_include_directories(tokenizer_extend_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tokenizer_extend_test PRIVATE b70_tokenizer)
  add_test(NAME tokenizer_extend_test COMMAND tokenizer_extend_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    default=template_ ${B70_INKLING2_TOKENIZER_JSON}=inkling2_template_)
  set_tests_properties(tokenizer_extend_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
# A long text's encode in pieces on several threads equals the encode on one (encode, encode_plain, encode_extending)
# on the corpus, a ~32k-id chat prompt and the golden prompts - Qwen3.8's, Qwen4-35B-A3B's, Flash-Next's and Inkling's
# tokenizers; each one absent is skipped.
if(B70_TOKENIZER_ENABLED)
  add_executable(tokenizer_pieces_test tokenizer/tokenizer_pieces_test.cc)
  target_include_directories(tokenizer_pieces_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tokenizer_pieces_test PRIVATE b70_tokenizer)
  add_test(NAME tokenizer_pieces_test COMMAND tokenizer_pieces_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts default ${B70_QWEN4_TOKENIZER_JSON} ${B70_Q4EXP_TOKENIZER_JSON}
    ${B70_INKLING2_TOKENIZER_JSON})
  set_tests_properties(tokenizer_pieces_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
# host: Inkling's reasoning, text and JSON call blocks (model/inkling2/chat_output.h) - the template's
# round trip, drift, refusals, cuts and a 1000-output fuzz, every parse split-invariant.
add_executable(toolcall_inkling2_test mqb/chat/toolcall_inkling2_test.cc)
target_include_directories(toolcall_inkling2_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(toolcall_inkling2_test PRIVATE b70_server b70_chat_formats)
add_test(NAME toolcall_inkling2_test COMMAND toolcall_inkling2_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
set_tests_properties(toolcall_inkling2_test PROPERTIES LABELS inkling)
# host: the server's Inkling chat path with the real template over a mock engine - thinking off ends the prompt in an open
# text block and the reply is the answer; thinking on comes back as reasoning_content; no block marker
# reaches a client, body or stream.
if(B70_TOKENIZER_ENABLED)
  add_executable(inkling_server_test server/inkling_server_test.cc)
  target_include_directories(inkling_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(inkling_server_test PRIVATE b70_server b70_tokenizer b70_chat_formats)
  add_test(NAME inkling_server_test COMMAND inkling_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/inkling2)
  set_tests_properties(inkling_server_test PROPERTIES LABELS inkling)
  add_test(NAME template_muse15_test COMMAND template_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15 muse15_template_cases.json muse15)
  b70_hf_snapshot(B70_MUSE15_TOKENIZER_JSON models--meta-models--Muse-Glimmer-1.5-30B-INT4
    a40eef960bfbb0afd41ced4ba1fc168f46d968bf /tokenizer.json FILEPATH
    "Muse Glimmer 1.5 tokenizer.json for muse15_tokenizer_test (-D or the environment variable)")
  add_executable(muse15_tokenizer_test tokenizer/muse15_tokenizer_test.cc)
  target_include_directories(muse15_tokenizer_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse15_tokenizer_test PRIVATE b70_tokenizer)
  add_test(NAME muse15_tokenizer_test COMMAND muse15_tokenizer_test ${CMAKE_SOURCE_DIR}/tests/tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15 ${B70_MUSE15_TOKENIZER_JSON})
  set_tests_properties(template_muse15_test muse15_tokenizer_test PROPERTIES LABELS muse SKIP_RETURN_CODE 77)
  add_executable(muse_server_test server/muse_server_test.cc)
  target_include_directories(muse_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(muse_server_test PRIVATE b70_server b70_tokenizer b70_chat_formats)
  add_test(NAME muse_server_test COMMAND muse_server_test ${CMAKE_SOURCE_DIR}/tests/tokenizer/muse15)
endif()

add_executable(muse15_lists_test model/muse15/muse15_lists_test.cc)
target_include_directories(muse15_lists_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse15_lists_test PRIVATE b70_family_muse15_host b70_muse_model)
add_test(NAME muse15_lists_test COMMAND muse15_lists_test)

add_executable(muse15_card_test model/muse15/muse15_card_test.cc)
target_include_directories(muse15_card_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse15_card_test PRIVATE ze_null b70_family_muse15 b70_mqb_engine_sides b70_mqb_speculation_kinds
                      b70_mqb_loader b70_muse_model)
add_test(NAME muse15_card_test COMMAND muse15_card_test)
set_tests_properties(muse15_card_test PROPERTIES SKIP_RETURN_CODE 77)

add_executable(mistral5_card_test model/mistral5/mistral5_card_test.cc)
target_include_directories(mistral5_card_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(mistral5_card_test PRIVATE ze_null b70_family_mistral5 b70_mqb_engine_sides b70_mqb_speculation_kinds)
set(_mistral5_kernels kernel_linear_rows_tiles_bf16 kernel_linear_rows_tiles_fp8 kernel_linear_rows_tiles_int8
                 kernel_residual_streams_D3072 kernel_delta_product_H12_KD128_VD64_U3 kernel_delta_product_H24_KD128_VD64_U3
                 kernel_sparse_attention_tokens_fp8 kernel_sparse_attention_tokens_bf16 kernel_experts_prompt_sort_E512_T10
                 kernel_experts_latent_E512_T10_L768_I2048 kernel_experts_latent_E512_T10_L768_I4096
                 kernel_experts_latent_prompt_E512_T10_L768_I2048 kernel_experts_latent_prompt_E512_T10_L768_I4096
                 kernel_head_rows_best_V131072 kernel_head_rows_best_V262144
                 kernel_drafter_candidate_R7_N131072_U131072_K64 kernel_drafter_candidate_R7_N262144_U262144_K64)
add_dependencies(any_rows_test ${_mistral5_kernels})
add_dependencies(mistral5_card_test ${_mistral5_kernels}
                 kernel_linear_prompt_bf16_short_A2_B2_S4 kernel_linear_prompt_bf16_T0_B16 kernel_linear_prompt_bf16_T0)
add_test(NAME mistral5_card_test COMMAND mistral5_card_test)
set_tests_properties(mistral5_card_test PROPERTIES SKIP_RETURN_CODE 77)

b70_hf_snapshot(B70_MUSE15_SNAPSHOT models--meta-models--Muse-Glimmer-1.5-30B-INT4
  a40eef960bfbb0afd41ced4ba1fc168f46d968bf "" PATH
  "Muse Glimmer 1.5 INT4 snapshot for muse_vision_test and the tests of any model")

# The image path against transformers on the CPU: the oracle's cases under $B70_DATA/oracle-out/muse-vision
# (tools/oracle/muse_vision_ref.py writes them) and the release's snapshot. SKIP 77 without a card, the snapshot or the
# cases.
add_executable(muse_vision_test model/muse15/muse_vision_test.cc)
target_include_directories(muse_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_vision_test PRIVATE b70_muse15_media b70_mqb_media_image b70_l0)
b70_target_kernel_dir(muse_vision_test)
add_dependencies(muse_vision_test kernel_media_layer_norm_1536 kernel_media_flash_attn_hd96 kernel_media_tower_int4_int8
                 kernel_media_epilogue_bias kernel_media_epilogue_resid kernel_media_epilogue_gelu_erf kernel_linear_prompt_bf16_T0
                 kernel_linear_prompt_bf16_short_A2_B2_S4 kernel_linear_prompt_bf16_short_A4_B2_S4)
add_test(NAME muse_vision_test COMMAND muse_vision_test "${B70_MUSE15_SNAPSHOT}" ${B70_ORACLE}/muse-vision)
set_tests_properties(muse_vision_test PROPERTIES LABELS "muse_gpu;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)

# the next round's draft submitted behind the running row step

# Which routed experts lie on a card (src/mqb/experts/tier.h). Host only.
add_executable(experts_tier_test mqb/experts/tier_test.cc)
target_include_directories(experts_tier_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(experts_tier_test PRIVATE b70_mqb_experts_plan)
add_test(NAME experts_tier_test COMMAND experts_tier_test)
# the host-RAM expert on the CPU (src/mqb/experts/cpu): AVX2 (and AVX-512 where present) against the scalar fp32 twin. Host only.
add_executable(cpu_expert_q4_test mqb/experts/cpu_expert_q4_test.cc)
target_include_directories(cpu_expert_q4_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(cpu_expert_q4_test PRIVATE b70_flash_next_cpu_expert b70_qwen4_weights)
add_test(NAME cpu_expert_q4_test COMMAND cpu_expert_q4_test)
set_tests_properties(cpu_expert_q4_test PROPERTIES LABELS cpu TIMEOUT 600)
# tools/bench/served_bench.py (the README's code / prose / tool-call speeds): its stream and server-record timing and
# its table on canned responses. Host only.
add_test(NAME served_bench_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/bench/test_served_bench.py)
add_test(NAME readme_cells_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/docs/test_readme_cells.py)
# host: image decoding and preprocessing for the vision tower (src/mqb/media_tower/image) against transformers' Qwen2VLImageProcessor,
# from the fixtures tools/oracle/qwen4_image_fixtures.py wrote: smart_resize sweep, every fixture bit-exact (JPEG decode
# within a few levels), digest, data URLs, refusals, truncated and garbled inputs.
add_executable(image_test mqb/media_tower/image/image_test.cc)
target_include_directories(image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(image_test PRIVATE b70_qwen_vision b70_inkling2_media b70_mqb_media_image)
add_test(NAME image_test COMMAND image_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)
set_tests_properties(image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# host: the hostile image files tools/oracle/hostile_image_corpus.py wrote (tests/mqb/media_tower/image/hostile): each decodes or is
# refused as cases.json says (a deflate bomb, lying headers, huge dimensions, CMYK, 16-bit, palette, animated GIF and
# WebP), none crashes; every decode path's peak resident memory is within what the server charges for it.
add_executable(hostile_image_test mqb/media_tower/image/hostile_image_test.cc)
target_include_directories(hostile_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_image_test PRIVATE b70_qwen_vision b70_mqb_media_image)
add_test(NAME hostile_image_test COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/hostile
         ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)
set_tests_properties(hostile_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# the same files on a server without libwebp7: a libwebp.so.7 that holds none of its symbols first on the library path
# (b70-serve opens libwebp at run time) - every WebP refused with a 400 naming libwebp7, every other file as before.
# (Built by the compiler alone: every CMake target links the contract handler's object, which is not position
# independent.)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                   COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/webp_stub
                   COMMAND ${CMAKE_CXX_COMPILER} -shared -fPIC -o ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                           ${CMAKE_CURRENT_SOURCE_DIR}/mqb/media_tower/image/webp_stub.cc
                   DEPENDS mqb/media_tower/image/webp_stub.cc)
add_custom_target(webp_stub DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7)
add_dependencies(hostile_image_test webp_stub)
add_test(NAME hostile_image_test_no_webp COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/hostile
         ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures no-webp)
set_tests_properties(hostile_image_test_no_webp PROPERTIES
                     ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/webp_stub")

# host: audio clip decoding (src/mqb/media_tower/audio: WAV, MP3, FLAC) and d1's resampler against d1's media.resampled (the fixtures
# tools/oracle/audio_fixtures.py wrote); with B70_DATA, d1-Omni-2B's golden audio clips against ffmpeg's decode
add_executable(audio_decode_test mqb/media_tower/audio/audio_decode_test.cc)
target_include_directories(audio_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(audio_decode_test PRIVATE b70_mqb_media_audio b70_third_party_json)
add_test(NAME audio_decode_test COMMAND audio_decode_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/audio/fixtures
         ${B70_ORACLE}/d1-omni-2b/audio/clips)
# host: hostile audio bytes (truncated, flipped, endless, lying headers) decode or are refused, never crash
add_executable(hostile_audio_test mqb/media_tower/audio/hostile_audio_test.cc)
target_include_directories(hostile_audio_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_audio_test PRIVATE b70_mqb_media_audio)
add_test(NAME hostile_audio_test COMMAND hostile_audio_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/audio/fixtures)
# host: d1-Omni-2B's log-mel front end against d1's feature extractor (filters bitwise, counts, features)
add_executable(log_mel_test mqb/media_tower/audio/log_mel_test.cc)
target_include_directories(log_mel_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(log_mel_test PRIVATE b70_mqb_media_audio b70_third_party_json)
add_test(NAME log_mel_test COMMAND log_mel_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/audio/fixtures)

# host: a model's side of pictures as a start asks for it (mqb::media_tower::Units): the sizes --vision-min-pixels and
# --vision-max-pixels ask for against the processor's own, and what a stored chat with pictures is keyed by
add_executable(picture_units_test model/picture_units_test.cc)
target_include_directories(picture_units_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(picture_units_test PRIVATE b70_qwen_vision)
add_test(NAME picture_units_test COMMAND picture_units_test ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)

# host: Inkling 2 Mini's image preprocessing (src/model/inkling2/picture.h) against transformers' Inkling2ImageProcessor, from
# the fixtures tools/oracle/inkling2_image_fixtures.py wrote (its inputs are image_test's, plus Inkling's own pictures).
add_executable(inkling_image_test model/inkling2/inkling_image_test.cc)
target_include_directories(inkling_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_image_test PRIVATE b70_inkling2_media b70_mqb_media_image)
add_test(NAME inkling_image_test COMMAND inkling_image_test ${CMAKE_SOURCE_DIR}/tests/model/inkling2/inkling_fixtures
         ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)
set_tests_properties(inkling_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7

# host: Muse Glimmer 1.5's image preprocessing (src/model/muse15/picture.h) against transformers' MuseGlimmerImageProcessor,
# from the fixtures tools/oracle/muse_image_fixtures.py wrote (its inputs are image_test's and pictures it computes).
add_executable(muse_image_test model/muse15/muse_image_test.cc)
target_include_directories(muse_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_image_test PRIVATE b70_muse15_media b70_mqb_media_image)
add_test(NAME muse_image_test COMMAND muse_image_test ${CMAKE_SOURCE_DIR}/tests/model/muse15/muse_fixtures
         ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)
set_tests_properties(muse_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# ==== Qwen4-35B-A3B's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Qwen4MoeVisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/qwen4-vision (tools/oracle/qwen4_vision_ref.py writes them) and the export's snapshot. SKIP 77
# without a card, the snapshot (B70_QWEN4_MOE_SNAPSHOT) or the cases.
set(B70_QWEN4_MOE_SNAPSHOT "" CACHE STRING "Our Qwen4-35B-A3B W4A16 g64 export (its PLE file beside it)")
add_executable(qwen4_vision_test model/qwen_vision/qwen4_vision_test.cc)
target_include_directories(qwen4_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_vision_test PRIVATE b70_qwen_vision b70_l0)
b70_target_kernel_dir(qwen4_vision_test)
add_dependencies(qwen4_vision_test ${B70_VISION_KERNELS} kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_short_A2_B2_S4
  kernel_linear_prompt_bf16_short_A4_B2_S4)
add_test(NAME qwen4_vision_test COMMAND qwen4_vision_test "${B70_QWEN4_MOE_SNAPSHOT}" ${B70_ORACLE}/qwen4-vision)
set_tests_properties(qwen4_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# media_flash_attn against media_attn on seeded random q, k, v at several frame sizes, and the device time of both; the same
# for Inkling's head size (media_flash_attn_hd64 against media_attn_hd64). No model data: it needs a card (SKIP 77 without).
add_executable(vis_flash_attn_test kernels/vis_flash_attn_test.cc)
target_include_directories(vis_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vis_flash_attn_test PRIVATE b70_mqb_media_image_tower b70_l0)
b70_target_kernel_dir(vis_flash_attn_test)
add_dependencies(vis_flash_attn_test kernel_media_attn kernel_media_flash_attn kernel_media_attn_hd64
  kernel_media_flash_attn_hd64)
add_test(NAME vis_flash_attn_test COMMAND vis_flash_attn_test)
set_tests_properties(vis_flash_attn_test PROPERTIES LABELS vision SKIP_RETURN_CODE 77 TIMEOUT 600)
# the sizes and the description, host only
add_executable(qwen4_vision_plan_test model/qwen_vision/qwen4_vision_plan_test.cc)
target_include_directories(qwen4_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_vision_plan_test PRIVATE b70_qwen_vision b70_l0)
add_test(NAME qwen4_vision_plan_test COMMAND qwen4_vision_plan_test)
set_tests_properties(qwen4_vision_plan_test PROPERTIES LABELS vision)
# ==== Qwen4-35B-A3B's vision tower ==== (end) ====

# ==== Inkling 2 Mini's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Inkling2VisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/inkling2-vision (tools/oracle/inkling2_vision_ref.py writes them) and the Inkling 2 Mini
# snapshot.
# SKIP 77 without a card, the snapshot (B70_INKLING_SNAPSHOT) or the cases.
add_executable(inkling_vision_test model/inkling2/inkling_vision_test.cc)
target_include_directories(inkling_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_vision_test PRIVATE b70_inkling2_media b70_l0)
b70_target_kernel_dir(inkling_vision_test)
add_dependencies(inkling_vision_test ${B70_VISION_KERNELS} kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_short_A2_B2_S4
  kernel_linear_prompt_bf16_short_A4_B2_S4)
add_test(NAME inkling_vision_test COMMAND inkling_vision_test "${B70_INKLING_SNAPSHOT}" ${B70_ORACLE}/inkling2-vision)
set_tests_properties(inkling_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the sizes and the description, host only
add_executable(inkling_vision_plan_test model/inkling2/inkling_vision_plan_test.cc)
target_include_directories(inkling_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_include_directories(inkling_vision_plan_test SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/json)
target_link_libraries(inkling_vision_plan_test PRIVATE b70_inkling2_media b70_mqb_media_image b70_l0)
add_test(NAME inkling_vision_plan_test COMMAND inkling_vision_plan_test)
set_tests_properties(inkling_vision_plan_test PROPERTIES LABELS vision)
add_executable(muse_vision_plan_test model/muse15/muse_vision_plan_test.cc)
target_include_directories(muse_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_include_directories(muse_vision_plan_test SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/json)
target_link_libraries(muse_vision_plan_test PRIVATE b70_muse15_media b70_mqb_media_image b70_l0)
add_test(NAME muse_vision_plan_test COMMAND muse_vision_plan_test)
set_tests_properties(muse_vision_plan_test PROPERTIES LABELS vision)
# ==== Inkling 2 Mini's vision tower ==== (end) ====

# The towers in a process of their own (docs/20-vision-sidecar.md): the framing on a socketpair, the daemon's round trips and
# the rules of starting it over b70-visiond with the small test family in the registry's place and the driver that is not
# there, and a start that encodes through it. That daemon lies beside the tests' programs under the name of the real one.
set(_visiond ${CMAKE_CURRENT_BINARY_DIR}/visiond)
add_executable(b70_visiond_small ${CMAKE_SOURCE_DIR}/src/cli/b70_visiond.cc)
target_link_libraries(b70_visiond_small PRIVATE small_family ze_null b70_mqb_media_tower b70_mqb_loader)
b70_target_kernel_dir(b70_visiond_small)
add_executable(media_protocol_test mqb/media_tower/remote/protocol_test.cc)
target_include_directories(media_protocol_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(media_protocol_test PRIVATE b70_mqb_media_tower)
add_test(NAME media_protocol_test COMMAND media_protocol_test)
foreach(_t daemon process remote)
  add_executable(media_${_t}_test mqb/media_tower/remote/${_t}_test.cc)
  target_link_libraries(media_${_t}_test PRIVATE small_family ze_null b70_mqb_media_tower)
  add_dependencies(media_${_t}_test b70_visiond_small)
endforeach()
set_target_properties(b70_visiond_small media_remote_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${_visiond})
set_target_properties(b70_visiond_small PROPERTIES OUTPUT_NAME b70-visiond)
add_test(NAME media_daemon_test COMMAND media_daemon_test $<TARGET_FILE:b70_visiond_small> ${_s}/small)
add_test(NAME media_process_test COMMAND media_process_test $<TARGET_FILE:b70_visiond_small> ${_s}/small)
add_test(NAME media_remote_test COMMAND media_remote_test ${_s}/small)

# Any model's side of pictures and its tower, on the stand-in driver: the header's rows against the preparation's, the
# memory planned against the memory held, and a run that records into the list it is handed and does nothing else. The
# checkpoints' weights are read: SKIP 77 without them.
add_executable(family_tower_test model/family_tower_test.cc)
target_include_directories(family_tower_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(family_tower_test PRIVATE ze_null b70_mqb_engine_sides b70_model_registry b70_mqb_loader b70_l0)
foreach(_m MUSE15 INKLING QWEN4_MOE)
  string(TOLOWER ${_m} _n)
  add_test(NAME family_tower_${_n}_test COMMAND family_tower_test "${B70_${_m}_SNAPSHOT}"
           ${CMAKE_SOURCE_DIR}/tests/mqb/media_tower/image/fixtures)
  set_tests_properties(family_tower_${_n}_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 600)
endforeach()


# Host tests: the tests that pass on a machine with no GPU and no B70_DATA, from a build with B70_DEVICE_KERNELS=OFF
# (no device binary exists there). They carry the `host` label, by this list or where they are added; the target
# host_tests builds what they run (cmake/host_tests.cmake).
set(B70_HOST_TESTS
  api_key_server_test attn_verify_ref_test batch_rows_test cli_accept_flags_bench cli_accept_flags_ids
  cli_accept_flags_profile cli_accept_ids_and_bench cli_accept_prefill_length_list cli_accept_serve_flags_draft
  cli_decode_help cli_readme_flags cli_reject_depth_with_ids cli_reject_depth_zero_bench
  cli_reject_depth_zero_profile
  cli_reject_dropped_architecture cli_reject_dropped_name cli_reject_flag_extra cli_reject_flag_kv_value
  cli_reject_flag_needs_value cli_reject_flag_no_model cli_reject_flag_parallel_pp_removed
  cli_reject_flag_parallel_value cli_reject_flag_u32_range cli_reject_flag_u32_text cli_reject_flag_unknown
  cli_reject_ids_without_n cli_reject_max_len_word cli_reject_max_len_zero
  cli_reject_missing_ids_file cli_reject_missing_snapshot
  cli_reject_n_with_bench cli_reject_no_model cli_reject_oov_id cli_reject_pipeline_replica_decode
  cli_reject_pipeline_split_removed cli_reject_pipeline_value cli_reject_prefill_backend_value
  cli_reject_prefill_chunk_word cli_reject_prefill_length_and_depth
  cli_reject_prefill_length_without_bench cli_reject_prefill_length_zero
  cli_reject_profile_and_bench cli_reject_profile_and_ids cli_reject_flash_next_one
  cli_reject_serve_dropped_architecture
  cli_reject_serve_dropped_name cli_reject_serve_flag_cache_gb cli_reject_serve_flag_disk_gb
  cli_reject_serve_flag_disk_gb_alone cli_reject_serve_flag_disk_gb_zero cli_reject_serve_flag_disk_missing
  cli_reject_serve_flag_disk_without_ram cli_reject_serve_flag_extra
  cli_reject_serve_flag_needs_value cli_reject_serve_flag_no_model
  cli_reject_serve_flag_port cli_reject_serve_otlp_without_metrics cli_reject_serve_flag_seqs_zero cli_reject_serve_flag_u32 cli_reject_serve_flag_unknown
  cli_reject_serve_missing_snapshot
  cli_reject_serve_pipeline_split_removed cli_reject_serve_pp_removed cli_reject_serve_pp_value
  cli_reject_serve_qwen4exp_seqs_replica
  cli_reject_serve_flash_next_one cli_reject_serve_flash_next_replica
  cli_reject_serve_replica_no_architecture
  cli_reject_serve_spec_value cli_reject_serve_vision_device_alone cli_reject_serve_sidecar_without_vision
  cli_reject_tg_with_ids
  cli_reject_turbo_unknown cli_reject_unknown_flag cli_serve_help
  contract_loop_lint contract_loop_test copy_chunks_test embed_hashes_lint
  cpu_expert_latent_test cpu_expert_q4_test dequant_fixture_test dflash_accept_test
  dflash_engine_accept_oracle_test dflash_engine_host_test
  dflash_plan_test dflash_ref_test dflash_rows_test
  draft_pass_test
  drafter_origin_test
  flash_next_dflash_desc_test gemm_sm_names_test
  gemm_sm_ref_test gpu_state_test gpu_state_unannotated_test gpu_state_unplanned_test greedy_tie_test
  group_args_test
  hardware_pair_test in_flight_test inkling2_dflash_desc_test inkling2_ops_test
  jsonc_reflect_test model_settings_test model_settings_refusal_test
  inkling2_variant_names_test
  inkling_server_test int4_test json_test chrome_trace_test reasoning_memory_test
  kernel_dir_test kv8_sim_test kv8_test kv_elastic_test
  requests_as_data_lint
  list_tables_test
  kv_copier_lint kv_mnemosyne_door_lint kv_one_memory_lint ubers_meer_exchange_lint plugin_order_lint plugin_interface_lint kv_pool_model_test kv_pool_test linear_variant_test
  lm_head_int8_test
  loop_guard_test memory_plan_test metrics_test minja_ext_test mistral_chat_test model_desc_test
  moe_ref_test mqb_copier_test mistral5_card_test muse15_card_test muse15_lists_test muse15_test muse_fq4_fixture_test muse_server_test muse15_tokenizer_test template_muse15_test
  no_truncation_test openai_test chat_history_test grammar_bounds_test
  pcie_link_test pf_moe_ref_test
  pipeline_args_test prefix_cache_size_test qwen38_pieces_test prefix_cache_test prefix_cache_holes_test prefix_disk_test prefix_server_test
  berghain_book_test berghain_planner_test berghain_safeguard_test berghain_reader_test berghain_copy_test berghain_round_test
  experts_tier_test written_once_test probe_offload_kernel_drift_test prompt_lookup_test protocol_test quant_test qwen35_test qwen38_dspine_desc_test
  qwen4_moe_dflash_desc_test qwen4exp_f32_judge_test qwen4exp_pf_ref_test qwen4exp_plan_test qwen4exp_ple_reader_test
  qwen4exp_ple_stage_test qwen4exp_ple_test qwen4exp_pool_names_test qwen4exp_ref_test
  qwen4exp_snapshot_test qwen4exp_test
  qwen4exp_variant_names_test readme_cells_test ready_limits_server_test reconfigure_server_test
  replica_server_test round_parts_test safetensors_test sampling_test served_bench_test session_lookup_test side_thread_test
  session_record_test session_store_build_test session_store_test spec_accept_test
  structured_output_test
  tap_mean_test tapped_rows_test tekken_test template_inkling2_test toolcall_inkling2_test
  toolcall_test trace_test tp_crossing_protocol_test tp_desc_test ubers_meer_fiber_test ubers_meer_exchange_test order_test limits_test xmx_caesar_test cut_settings_test xmx_caesar_cut_test blocks_linear_test blocks_layers_test tp_protocol_test tp_shapes_test
  tp_wire_bf16_test trained_context_test update_check_test variant_names_test verify_attn_test verify_m8_names_test
  vram_bars_test media_protocol_test media_daemon_test media_process_test media_remote_test
  dflash_variant_names_test drafter_kernels_test dspark_names_test flash_next_dflash_names_test inkling2_dflash_names_test
  qwen38_tp_names_test qwen4_moe_dflash_names_test qwen4exp_mtp_names_test qwen4exp_pf_variant_names_test
  hostile_image_test hostile_image_test_no_webp parallel_for_test
  image_test images_server_test media_place_test inkling_image_test muse_image_test
  inkling_vision_plan_test muse_vision_plan_test qwen4_vision_plan_test
  picture_units_test cli_reject_serve_d1_vision cli_reject_serve_d1_request_timeout
  cli_reject_serve_qwen4_moe_vision_missing
  cli_reject_serve_qwen4exp_vision_missing cli_reject_serve_qwen4exp_vision_no_tower
  cli_reject_serve_qwen4exp_vision_on_no_tower
  cli_reject_serve_vision_max_pixels_off cli_reject_serve_vision_max_pixels_off_inkling
  cli_reject_serve_vision_min_pixels_above_given_max
  cli_reject_serve_vision_min_pixels_above_max
  cli_reject_serve_vision_min_pixels_off cli_reject_serve_vision_min_pixels_zero
  cli_reject_serve_vision_no_tower_inkling)
# The int8 prompt pass's operands from fp32 (mqb/prefill/fp32_operands.h): the CPU reference of the
# rotation and quantisation; the plan tests again as *_fp32_operands twins
# (B70_TEST_FP32_OPERANDS=1, tests/fp32_operands_env.h) - every model, mode, KV form and context they cover planned
# with the fp32 forms' terms.
add_executable(fp32_operands_plan_test mqb/prefill/fp32_operands_plan_test.cc)
target_include_directories(fp32_operands_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(fp32_operands_plan_test PRIVATE b70_plan b70_model)
add_test(NAME fp32_operands_plan_test COMMAND fp32_operands_plan_test)
add_test(NAME qwen4exp_plan_test_fp32_operands COMMAND qwen4exp_plan_test)
set_tests_properties(qwen4exp_plan_test_fp32_operands
                     PROPERTIES ENVIRONMENT B70_TEST_FP32_OPERANDS=1)
set_tests_properties(qwen4exp_plan_test_fp32_operands PROPERTIES LABELS qwen4exp)
# ... and with every operand from bf16 rows (B70_FP32_OPS=none): the default plans each model's and mode's own set
add_test(NAME qwen4exp_plan_test_fp32_ops_none COMMAND qwen4exp_plan_test)
set_tests_properties(qwen4exp_plan_test_fp32_ops_none PROPERTIES ENVIRONMENT B70_FP32_OPS=none LABELS qwen4exp)
list(APPEND B70_HOST_TESTS fp32_operands_plan_test qwen4exp_plan_test_fp32_operands
     qwen4exp_plan_test_fp32_ops_none)
list(APPEND B70_HOST_TESTS cli_reject_serve_vision_text_image_token cli_reject_serve_vision_text_mrope)
# b70-serve's refusals before a card is opened, one a rule, and for two rules at once which one answers: the order
# of the checks, for every model (--port 0: no listener while the flags are read).
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  set(_serve_refusals)
  b70_serve_reject(cli_reject_serve_flag_max_len_text ${B70_NO_MODEL} --port 0 --max-len abc
    EXPECT "--max-len expects auto or a positive integer, got 'abc'")
  list(APPEND _serve_refusals cli_reject_serve_flag_max_len_text)
  b70_serve_reject(cli_reject_serve_flag_max_len_zero ${B70_NO_MODEL} --port 0 --max-len 0
    EXPECT "--max-len 0 is not a model length")
  list(APPEND _serve_refusals cli_reject_serve_flag_max_len_zero)
  b70_serve_reject(cli_reject_serve_flag_kv_cache_value ${B70_NO_MODEL} --port 0 --kv-cache int4
    EXPECT "--kv-cache / B70_KV_CACHE int4: expected bf16 or int8")
  list(APPEND _serve_refusals cli_reject_serve_flag_kv_cache_value)
  b70_serve_reject(cli_reject_serve_flag_prefill_chunk_text ${B70_NO_MODEL} --port 0 --prefill-chunk wide
    EXPECT "--prefill-chunk expects auto, 4k, 8k, 16k or a number of rows, got 'wide'")
  list(APPEND _serve_refusals cli_reject_serve_flag_prefill_chunk_text)
  b70_serve_reject(cli_reject_serve_flag_prefill_chunk_zero ${B70_NO_MODEL} --port 0 --prefill-chunk 0
    EXPECT "--prefill-chunk 0 is not a chunk width")
  list(APPEND _serve_refusals cli_reject_serve_flag_prefill_chunk_zero)
  b70_serve_reject(cli_reject_serve_flag_reasoning_budget ${B70_NO_MODEL} --port 0 --reasoning-budget x
    EXPECT "--reasoning-budget expects -1 or a non-negative integer, got 'x'")
  list(APPEND _serve_refusals cli_reject_serve_flag_reasoning_budget)
  b70_serve_reject(cli_reject_serve_flag_limit_mm_text ${B70_NO_MODEL} --port 0 --vision on --limit-mm-per-prompt images
    EXPECT "--limit-mm-per-prompt expects a JSON object such as")
  list(APPEND _serve_refusals cli_reject_serve_flag_limit_mm_text)
  b70_serve_reject(cli_reject_serve_flag_thinking_key ${B70_NO_MODEL} --port 0 --thinking-key-file /nonexistent/b70-key
    EXPECT "--thinking-key-file /nonexistent/b70-key: cannot be read")
  list(APPEND _serve_refusals cli_reject_serve_flag_thinking_key)
  b70_serve_reject(cli_reject_serve_flag_spec_off_max ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --spec off --spec-max 2
    EXPECT "--spec off has none")
  list(APPEND _serve_refusals cli_reject_serve_flag_spec_off_max)
  b70_serve_reject(cli_reject_serve_replica_one_request ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --parallel replica --max-num-seqs 1
    EXPECT "--parallel replica runs a request on each card: --max-num-seqs 2 at least")
  list(APPEND _serve_refusals cli_reject_serve_replica_one_request)
  b70_serve_reject(cli_reject_serve_order_port_before_device ${B70_NO_MODEL} --port 0 --port 65536 --vision-device 1
    EXPECT "--port is out of range")
  list(APPEND _serve_refusals cli_reject_serve_order_port_before_device)
  b70_serve_reject(cli_reject_serve_order_otlp_before_budget ${B70_NO_MODEL} --port 0 --otlp-traces-endpoint http://127.0.0.1:4318 --reasoning-budget x
    EXPECT "--otlp-traces-endpoint exports request traces")
  list(APPEND _serve_refusals cli_reject_serve_order_otlp_before_budget)
  b70_serve_reject(cli_reject_serve_order_budget_before_limit_mm ${B70_NO_MODEL} --port 0 --reasoning-budget x --limit-mm-per-prompt "{\"image\": 4}"
    EXPECT "--reasoning-budget expects -1")
  list(APPEND _serve_refusals cli_reject_serve_order_budget_before_limit_mm)
  b70_serve_reject(cli_reject_serve_order_max_len_before_kv ${B70_NO_MODEL} --port 0 --max-len abc --kv-cache int4
    EXPECT "--max-len expects auto")
  list(APPEND _serve_refusals cli_reject_serve_order_max_len_before_kv)
  b70_serve_reject(cli_reject_serve_order_cache_gb_before_spec ${B70_NO_MODEL} --port 0 --prefix-cache-gb x --spec lookup
    EXPECT "--prefix-cache-gb expects a non-negative integer")
  list(APPEND _serve_refusals cli_reject_serve_order_cache_gb_before_spec)
  b70_serve_reject(cli_reject_serve_order_spec_before_seqs ${B70_NO_MODEL} --port 0 --spec lookup --max-num-seqs 0
    EXPECT "--spec expects auto, off, mtp or dflash")
  list(APPEND _serve_refusals cli_reject_serve_order_spec_before_seqs)
  b70_serve_reject(cli_reject_serve_d1_deterministic ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --port 0 --deterministic
    EXPECT "--deterministic: d1 writes no text")
  list(APPEND _serve_refusals cli_reject_serve_d1_deterministic)
  b70_serve_reject(cli_reject_serve_d1_vision_max_pixels ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --port 0 --vision-max-pixels 1000000
    EXPECT "--vision-max-pixels: d1 reads no images")
  list(APPEND _serve_refusals cli_reject_serve_d1_vision_max_pixels)
  b70_serve_reject(cli_reject_serve_d1_order_timeout_before_vision ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --port 0 --request-timeout 30 --vision on
    EXPECT "--request-timeout: d1 writes no text")
  list(APPEND _serve_refusals cli_reject_serve_d1_order_timeout_before_vision)
  b70_serve_reject(cli_reject_serve_muse_draft_model ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --spec off --draft-model x
    EXPECT "--draft-model names a drafter's checkpoint: use it with --spec dflash or auto")
  list(APPEND _serve_refusals cli_reject_serve_muse_draft_model)
  b70_serve_reject(cli_reject_serve_muse_host_experts ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --host-experts cpu
    EXPECT "--host-experts has no effect on Muse Glimmer 1.5 (it keeps every weight on the cards)")
  list(APPEND _serve_refusals cli_reject_serve_muse_host_experts)
  b70_serve_reject(cli_reject_serve_muse_seqs_one_card ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --parallel 1 --max-num-seqs 9
    EXPECT "--max-num-seqs 9: --parallel 1 runs at most 8 requests of Muse Glimmer 1.5 at once")
  list(APPEND _serve_refusals cli_reject_serve_muse_seqs_one_card)
  b70_serve_reject(cli_reject_serve_muse_vision_max_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --vision-max-pixels 1000000
    EXPECT "--vision-max-pixels is the largest image, and images are off")
  list(APPEND _serve_refusals cli_reject_serve_muse_vision_max_pixels_off)
  b70_serve_reject(cli_reject_serve_muse_seqs_replica ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --parallel replica --max-num-seqs 17
    EXPECT "--max-num-seqs 17: --parallel replica runs at most 16 requests of Muse Glimmer 1.5 at once")
  list(APPEND _serve_refusals cli_reject_serve_muse_seqs_replica)
  b70_serve_reject(cli_reject_serve_inkling_host_experts ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --port 0 --host-experts cpu
    EXPECT "--host-experts has no effect on Inkling 2 Mini (it keeps every weight on the cards)")
  list(APPEND _serve_refusals cli_reject_serve_inkling_host_experts)
  b70_serve_reject(cli_reject_serve_inkling_int8_pass_bf16 ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --port 0 --prefill-backend l0-int8 --kv-cache bf16
    EXPECT "--prefill-backend l0-int8 does not run on the bf16 K/V cache")
  list(APPEND _serve_refusals cli_reject_serve_inkling_int8_pass_bf16)
  b70_serve_reject(cli_reject_serve_inkling_draft_model_missing ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --port 0 --spec dflash --draft-model /nonexistent/drafter
    EXPECT "not a directory and not an <org>/<name> repo id: /nonexistent/drafter")
  list(APPEND _serve_refusals cli_reject_serve_inkling_draft_model_missing)
  b70_serve_reject(cli_reject_serve_qwen38_host_experts ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --host-experts cpu
    EXPECT "--host-experts has no effect on Qwen3.8-27B (it keeps every weight on the cards)")
  list(APPEND _serve_refusals cli_reject_serve_qwen38_host_experts)
  b70_serve_reject(cli_reject_serve_qwen4_host_experts ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --port 0 --host-experts cpu
    EXPECT "--host-experts cpu: the CPU computes no experts of Qwen4-35B-A3B")
  list(APPEND _serve_refusals cli_reject_serve_qwen4_host_experts)
  b70_serve_reject(cli_reject_serve_flash_next_host_experts_goes_on ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp --port 0 --host-experts cpu --max-num-seqs 33
    EXPECT "--max-num-seqs 33")
  list(APPEND _serve_refusals cli_reject_serve_flash_next_host_experts_goes_on)
  b70_serve_reject(cli_reject_serve_qwen38_n_gram ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --n-gram-location ram
    EXPECT "--n-gram-location has no effect on Qwen3.8-27B (it has no n-gram table)")
  list(APPEND _serve_refusals cli_reject_serve_qwen38_n_gram)
  b70_serve_reject(cli_reject_serve_qwen38_seqs_tp ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --parallel tp --max-num-seqs 33
    EXPECT "--max-num-seqs 33: --parallel tp runs at most 16 requests of Qwen3.8-27B at once")
  list(APPEND _serve_refusals cli_reject_serve_qwen38_seqs_tp)
  b70_serve_reject(cli_reject_serve_muse_seqs_auto ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --max-num-seqs 33
    EXPECT "--max-num-seqs 33: --parallel auto runs at most 32 requests of Muse Glimmer 1.5 at once (8 a card: 16 on two cards, 32 on four)")
  list(APPEND _serve_refusals cli_reject_serve_muse_seqs_auto)
  b70_serve_reject(cli_reject_serve_muse_seqs_pairs ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --parallel replica-tp --max-num-seqs 33
    EXPECT "--max-num-seqs 33: --parallel replica-tp runs at most 32 requests of Muse Glimmer 1.5 at once")
  list(APPEND _serve_refusals cli_reject_serve_muse_seqs_pairs)
  b70_serve_reject(cli_reject_serve_muse_spec_max ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --spec dflash --spec-max 16
    --draft-model ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15-dflash2 EXPECT "--spec-max 16: DFlash 2 drafts at most 15 ids")
  list(APPEND _serve_refusals cli_reject_serve_muse_spec_max)
  b70_serve_reject(cli_reject_serve_muse_spec_max_zero ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --port 0 --spec-max 0
    EXPECT "--spec-max 0 leaves a drafter no draft: give 1 or more, or --spec off for none")
  list(APPEND _serve_refusals cli_reject_serve_muse_spec_max_zero)
  b70_serve_reject(cli_reject_serve_qwen38_spec_mtp_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --spec mtp --spec-max 4
    EXPECT "--spec-max 4: MTP drafts at most 3 ids")
  list(APPEND _serve_refusals cli_reject_serve_qwen38_spec_mtp_max)
  b70_serve_reject(cli_reject_serve_qwen4_spec_mtp_max ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4-moe --port 0 --spec mtp --spec-max 16
    EXPECT "--spec-max 16: MTP drafts at most 3 ids")
  list(APPEND _serve_refusals cli_reject_serve_qwen4_spec_mtp_max)
  b70_serve_reject(cli_reject_serve_inkling_vision_min_pixels ${CMAKE_CURRENT_SOURCE_DIR}/model/inkling2 --port 0 --vision-min-pixels 524288
    EXPECT "--vision-min-pixels is the smallest image, and images are off")
  list(APPEND _serve_refusals cli_reject_serve_inkling_vision_min_pixels)
  b70_serve_reject(cli_reject_serve_qwen38_vision_min_pixels_off ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --vision-min-pixels 524288
    EXPECT "--vision-min-pixels is the smallest image, and images are off")
  list(APPEND _serve_refusals cli_reject_serve_qwen38_vision_min_pixels_off)
  b70_serve_reject(cli_reject_serve_flash_next_tokenizer ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen4exp-q38tok --port 0
    EXPECT "is not Qwen3.8-Flash-Next's tokenizer.json")
  list(APPEND _serve_refusals cli_reject_serve_flash_next_tokenizer)
  b70_serve_reject(cli_reject_serve_no_effect_goes_on ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38-text --port 0 --host-experts cpu --max-num-seqs 33
    EXPECT "--max-num-seqs 33: --parallel auto runs at most 32 requests of Qwen3.8-27B at once")
  list(APPEND _serve_refusals cli_reject_serve_no_effect_goes_on)
  list(APPEND B70_HOST_TESTS ${_serve_refusals})
endif()
list(APPEND B70_HOST_TESTS flash_split_rule_test)
list(APPEND B70_HOST_TESTS serve_memory_test)
# b70-serve's lines (cli/serve_lines.h): the pool line, the mode's text, the listening line and the round costs' line
# from one struct, for one engine and several, with and without a drafter; host only.
add_executable(serve_lines_test cli/serve_lines_test.cc ${CMAKE_SOURCE_DIR}/src/cli/serve_lines.cc)
target_include_directories(serve_lines_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(serve_lines_test PRIVATE b70_server b70_plan)
add_test(NAME serve_lines_test COMMAND serve_lines_test ${CMAKE_SOURCE_DIR}/src)
# What a snapshot says of itself in the two layouts, config.json's and params.json's. Host only.
add_executable(checkpoint_test cli/checkpoint_test.cc)
target_include_directories(checkpoint_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(checkpoint_test PRIVATE b70_mqb_loader b70_server)
add_test(NAME checkpoint_test COMMAND checkpoint_test)
# --help of b70-serve and b70-decode: the flags' texts name no model, the table has a row for every model. Host only.
add_executable(help_test cli/help_test.cc)
target_include_directories(help_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_compile_options(help_test PRIVATE -freflection)
target_link_libraries(help_test PRIVATE ze_null b70_model_registry)
add_test(NAME help_test COMMAND help_test)
list(APPEND B70_HOST_TESTS serve_lines_test help_test)
# b70-serve's flags by model (cli/serve_flag_table.h): a flag a model does not take is one line or a refusal, a
# model's own word wins; host only.
add_executable(serve_flag_table_test cli/serve_flag_table_test.cc ${CMAKE_SOURCE_DIR}/src/cli/serve_flag_table.cc)
target_include_directories(serve_flag_table_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME serve_flag_table_test COMMAND serve_flag_table_test)
list(APPEND B70_HOST_TESTS serve_flag_table_test)
# host: the prompts' encode memos kept by chat (server/memo_table.h): a chat goes on in its own memo, another with the
# same start begins from a copy, the memo used longest ago is replaced, one in use is not handed out twice.
add_executable(memo_table_test server/memo_table_test.cc)
target_include_directories(memo_table_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME memo_table_test COMMAND memo_table_test)
list(APPEND B70_HOST_TESTS memo_table_test arrival_order_test)
# b70-serve's tokenizer adapter: several chats' prompts encoded at the same moment give the ids of one after the
# other, rendered and in pieces, and each chat's next prompt goes on in its own memo. Qwen3.8's tokenizer; absent: SKIP.
if(B70_TOKENIZER_ENABLED)
  add_executable(tok_adapter_test cli/tok_adapter_test.cc)
  target_include_directories(tok_adapter_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(tok_adapter_test PRIVATE b70_server b70_tokenizer)
  add_test(NAME tok_adapter_test COMMAND tok_adapter_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
  set_tests_properties(tok_adapter_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(TARGET gdn_intra_names_test)
  list(APPEND B70_HOST_TESTS gdn_intra_names_test)
endif()
list(APPEND B70_HOST_TESTS mtp_kind_test dspark_kind_test dflash_forms_test ring_aside_test)
list(APPEND B70_HOST_TESTS checkpoint_test mistral5_test row_lists_test mistral5_tensors_test expert_layer_test sparse_attention_test loader_forms_test loader_table_test audio_decode_test hostile_audio_test log_mel_test ze_null_test ze_null_cards_test speculation_engine_test dflash_kind_test ubers_meer_mailbox_test ubers_meer_sums_test small_family_test small_family_conductor_test memory_check_test small_family_drafter_test small_family_prompt_test small_family_served_test small_family_pages_test small_family_full_pool_test small_reader_test media_engine_test media_start_test prices_test qwen4_lists_test)
list(APPEND B70_HOST_TESTS inkling2_family_test kernel_set_test)
# no card and no checkpoint: every weight a model or a tower computes while it loads reads only what its line names
add_executable(computed_weights_test model/computed_weights_test.cc)
target_include_directories(computed_weights_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/model)
target_link_libraries(computed_weights_test PRIVATE b70_family_qwen38 b70_qwen4_weights b70_mqb_experts_plan b70_qwen_vision
                      b70_family_muse15 b70_muse15_media b70_inkling2_family b70_mistral5_tensors)
if(B70_LFM3)
  target_compile_definitions(computed_weights_test PRIVATE B70_LFM3)
  target_link_libraries(computed_weights_test PRIVATE b70_family_d1)
endif()
add_test(NAME computed_weights_test COMMAND computed_weights_test ${CMAKE_SOURCE_DIR}/tests/model/mistral5/params.json)
list(APPEND B70_HOST_TESTS computed_weights_test)
# A host test opens no card. The machine's card lock is asked for and not held, so one that would open a card fails; the
# stand-in driver (l0/ze_null.h) needs no lock and lifts the question where a program runs on it.
foreach(t IN LISTS B70_HOST_TESTS)
  set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT_MODIFICATION
               "B70_REQUIRE_GPU_LOCK=set:1" "B70_GPU_LOCK_HELD=unset:")
  get_test_property(${t} LABELS labels)
  if(NOT labels)
    set(labels)
  endif()
  list(APPEND labels host)
  set_tests_properties(${t} PROPERTIES LABELS "${labels}")
endforeach()

# Only when CI is set at configure time (GitHub Actions sets it; the workflow passes it into the container): a test that
# opens a device on a runner with no Level Zero GPU is reported skipped, not failed or aborted. ctest reads the error the
# device open prints (an escaped l0::Error, or the message a test's own catch writes). Elsewhere a
# wedged card or an unloaded driver fails the GPU tests.
if(DEFINED ENV{CI})
  get_directory_property(all_tests TESTS)
  set_tests_properties(${all_tests} PROPERTIES SKIP_REGULAR_EXPRESSION
    "zeInit\\(ZE_INIT_FLAG_GPU_ONLY\\) -> ZE_RESULT_ERROR_UNINITIALIZED|no GPU on Level Zero|no Level Zero driver")
endif()

# LFM3 (d1-Omni-2B's text model): the prompt pass's kernels against their host twins (GPU).
if(B70_LFM3)
  list(TRANSFORM B70_LFM3_KERNELS PREPEND kernel_ OUTPUT_VARIABLE LFM3_KERNEL_TARGETS)
  set(LFM3_GEMM_TARGETS kernel_linear_prompt_bf16_T0 kernel_linear_prompt_bf16_T1 kernel_linear_prompt_bf16_T0_SILU kernel_linear_prompt_bf16_short_A2_B2_S4
      kernel_linear_prompt_bf16_short_A4_B2_S4 kernel_linear_prompt_bf16_short_A2_B2_S4_SILU kernel_linear_prompt_bf16_short_A4_B2_S4_SILU)
  add_executable(lfm3_kernels_test kernels/lfm3_kernels_test.cc)
  target_include_directories(lfm3_kernels_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(lfm3_kernels_test PRIVATE b70_prefill_host b70_lfm3_model b70_l0)
  b70_target_kernel_dir(lfm3_kernels_test)
  add_dependencies(lfm3_kernels_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_media_epilogue_bias_silu)
  add_test(NAME lfm3_kernels_test COMMAND lfm3_kernels_test)
  set_tests_properties(lfm3_kernels_test PROPERTIES LABELS "lfm3;prefill" TIMEOUT 1800)
endif()
if(B70_LFM3)
  # host only: d1-Omni-2B's descriptor, layouts, spans and device bytes
  add_executable(lfm3_plan_test model/d1/lfm3_plan_test.cc)
  target_include_directories(lfm3_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(lfm3_plan_test PRIVATE b70_family_d1)
  add_test(NAME lfm3_plan_test COMMAND lfm3_plan_test)
  set_tests_properties(lfm3_plan_test PROPERTIES LABELS "lfm3;host")
  # host only: the decision routes' prompts, packing and answers against d1's own host code, per model (the fixture
  # from tools/oracle/d1_decide_fixture.py; the snapshot's tokenizer and calibration files, skipped when absent)
  add_executable(d1_decide_test model/d1/d1_decide_test.cc)
  target_include_directories(d1_decide_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_decide_test PRIVATE b70_family_d1)
  b70_hf_snapshot(B70_D1_2B_SNAPSHOT models--LiquidAI--d1-2B 8d1a2371d74692795ed438fef5c425f2978c80f0 "" PATH
    "d1-2B's snapshot (d1_decide_test)")
  b70_hf_snapshot(B70_D1_OMNI_SNAPSHOT models--LiquidAI--d1-Omni-2B a0b7ef8eb06a45718a171cf08ac774a5d34432b8 "" PATH
    "d1-Omni-2B's snapshot (d1_decide_test)")
  foreach(_d1 "d1-2B;${B70_D1_2B_SNAPSHOT}" "d1-Omni-2B;${B70_D1_OMNI_SNAPSHOT}")
    list(GET _d1 0 _name)
    list(GET _d1 1 _snapshot)
    add_test(NAME d1_decide_test_${_name}
             COMMAND d1_decide_test ${CMAKE_CURRENT_SOURCE_DIR}/model/d1/d1_decide_${_name}.json ${_snapshot})
    set_tests_properties(d1_decide_test_${_name} PROPERTIES LABELS "lfm3;host" SKIP_RETURN_CODE 77)
  endforeach()
  # card: d1-Omni-2B's audio encoder - its chunks, a clip's rows whatever came before, and the CPU reference's taps
  # (tools/oracle/d1_ref.py audio) under oracle-out/d1-omni-2b/audio when present; SKIP 77 without the snapshot
  add_executable(d1_audio_encoder_test model/d1/d1_audio_encoder_test.cc)
  target_include_directories(d1_audio_encoder_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_encoder_test PRIVATE b70_family_d1)
  add_dependencies(d1_audio_encoder_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_media_epilogue_bias
                   kernel_media_epilogue_gelu_erf kernel_media_epilogue_bias_silu)
  add_test(NAME d1_audio_encoder_test
           COMMAND d1_audio_encoder_test ${B70_D1_OMNI_SNAPSHOT} ${B70_ORACLE}/d1-omni-2b/audio)
  set_tests_properties(d1_audio_encoder_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  # card: several sequences in one pass, each bitwise its own pass, at the bf16 and the W8A8 pass; SKIP 77 without the
  # snapshot (w8a8: without the export)
  add_executable(d1_pass_packed_test model/d1/d1_pass_packed_test.cc)
  target_include_directories(d1_pass_packed_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_pass_packed_test PRIVATE b70_family_d1 b70_mqb_serve)
  add_dependencies(d1_pass_packed_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_media_epilogue_bias_silu)
  foreach(_m bf16 w8a8)
    add_test(NAME d1_pass_packed_${_m}_test COMMAND d1_pass_packed_test ${B70_D1_OMNI_SNAPSHOT} ${_m})
    set_tests_properties(d1_pass_packed_${_m}_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
  endforeach()
  # card: d1's routes with audio over HTTP (model/d1/routes.h) - the clip forms, the slots route's runs, the
  # refusals, the body limit, the bytes of files held at once, the metrics; d1-2B refusing audio; SKIP 77 without the snapshot
  add_executable(d1_audio_server_test server/d1_audio_server_test.cc)
  target_include_directories(d1_audio_server_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(d1_audio_server_test PRIVATE b70_family_d1 b70_mqb_serve b70_mqb_media_tower b70_server)
  add_dependencies(d1_audio_server_test ${LFM3_KERNEL_TARGETS} ${LFM3_GEMM_TARGETS} kernel_media_epilogue_bias
                   kernel_media_epilogue_gelu_erf kernel_media_epilogue_bias_silu)
  add_test(NAME d1_audio_server_test COMMAND d1_audio_server_test ${B70_D1_OMNI_SNAPSHOT} ${B70_D1_2B_SNAPSHOT}
           ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(d1_audio_server_test PROPERTIES LABELS "lfm3;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()
# host: the shapes the vision towers' kernels and the M-RoPE builds bake in (16 heads, the 2 x 2 merge walk,
# MROPE_H_END / MROPE_W_END), read from src/kernels against kernels::vision's mirror of them, and the checkpoint
# configs vision_desc refuses for them.
add_executable(vision_kernel_shapes_test kernels/kernel_shapes_test.cc)
target_include_directories(vision_kernel_shapes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_kernel_shapes_test PRIVATE b70_qwen_vision b70_l0)
add_test(NAME vision_kernel_shapes_test COMMAND vision_kernel_shapes_test ${CMAKE_SOURCE_DIR}/src/kernels)
set_tests_properties(vision_kernel_shapes_test PROPERTIES LABELS "vision;host")

# ==== the Qwen vision tower of Qwen3.8-27B and Qwen3.8-Flash-Next (label vision) ==== (begin) ====
# qwen4_vision_test on the two other checkpoints that ship the tower (merger widths 5,120 and 2,560, read from their
# config.json) against transformers' own vision model of each (Qwen3_5VisionModel, Qwen4ExpVisionModel), the cases
# tools/oracle/qwen4_vision_ref.py writes under $B70_DATA/oracle-out/<qwen38|flash-next>-vision. SKIP 77 without the
# snapshot, the cases or a card.
add_test(NAME qwen38_vision_test COMMAND qwen4_vision_test "${B70_TEST_SNAPSHOT}" ${B70_ORACLE}/qwen38-vision)
add_test(NAME flash_next_vision_test COMMAND qwen4_vision_test "${B70_FLASH_NEXT_SNAPSHOT}" ${B70_ORACLE}/flash-next-vision)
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
  # Muse Glimmer 1.5 CLI refusals (host-only, before opening a device)
  b70_serve_reject(cli_reject_serve_muse_spec ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --spec mtp
    EXPECT "--spec mtp: Muse Glimmer 1.5 has no head that drafts")
  b70_serve_reject(cli_reject_serve_muse_parallel ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --parallel tp --max-num-seqs 17
    EXPECT "--max-num-seqs 17: --parallel tp runs at most 16 requests of Muse Glimmer 1.5 at once")
  b70_serve_reject(cli_reject_serve_muse_kv ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --kv-cache int8
    EXPECT "Muse Glimmer 1.5 has no int8 K/V cache")
  set_tests_properties(cli_reject_serve_muse_spec cli_reject_serve_muse_parallel
    cli_reject_serve_muse_kv  PROPERTIES LABELS "muse;host")
endif()
if(TARGET b70-decode AND COMMAND b70_cli_reject)
  b70_cli_reject(cli_reject_decode_muse_spec ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --spec mtp
    EXPECT "--spec mtp: Muse Glimmer 1.5 has no head that drafts")
  b70_cli_reject(cli_reject_decode_muse_parallel ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --parallel replica
    EXPECT "--parallel replica is b70-serve's")
  b70_cli_reject(cli_reject_decode_muse_kv ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --kv-cache int8
    EXPECT "Muse Glimmer 1.5 has no int8 K/V cache")
  set_tests_properties(cli_reject_decode_muse_spec cli_reject_decode_muse_parallel
    cli_reject_decode_muse_kv PROPERTIES LABELS "muse;host")
endif()
# ==== --limit-mm-per-prompt (vLLM's flag) ==== (end) ====

# one card, no checkpoint: every kernel that waits for the other card, alone, so its wait ends by its count - the
# microseconds a round against mqb::fiber::tp::round_us, the table the engines take their rounds from; --names, no card:
# every such kernel in the kernel directory is one the test launches
add_executable(wait_rounds_test kernels/wait_rounds_test.cc)
target_include_directories(wait_rounds_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(wait_rounds_test PRIVATE b70_l0 b70_model)
b70_target_kernel_dir(wait_rounds_test)
set(_wait_kernels cards_step_M16_K5120_G20_S4_F_R0_sum_MR32 cards_step_M32_K5120_G20_S4_F_R0_sum_MR32 experts_rotate_int3_h_I320_TP_P
                  embedding_int4_offset_TP)
foreach(_m 1 8 16 32 64)
  list(APPEND _wait_kernels cards_step_M${_m}_K5120_G20_S4_F_R0 cards_step_M${_m}_K5120_G20_S4_F_R0_MR32_BF16
              experts_rotate_int3_h_M${_m}_I320_TP residual_step_fp32_M${_m}_W2048_R8192_TP residual_step_fp32_post_row_M${_m}_TP
              cards_step_M${_m}_K2304_G9_S1_X_R0_sum cards_step_M${_m}_K2304_G9_S1_X_R0_sum_BF16_W16)
endforeach()
foreach(_k ${_wait_kernels})
  if(TARGET kernel_${_k})
    add_dependencies(wait_rounds_test kernel_${_k})
  endif()
endforeach()
if(TARGET qwen4exp_tp_mail_test)   # its MoE mailbox kernels
  add_dependencies(wait_rounds_test qwen4exp_tp_mail_test qwen4exp_tp_wire_test)
endif()
add_test(NAME wait_rounds_test COMMAND wait_rounds_test)
set_tests_properties(wait_rounds_test PROPERTIES LABELS tp SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME wait_rounds_names_test COMMAND wait_rounds_test --names)
set_tests_properties(wait_rounds_names_test PROPERTIES LABELS "tp;host")

# The tests of any model (golden/family_*_test.cc) on the checkpoints of the registry: a model is a row here. Its two
# prompts, a short one and one of thousands of ids, and its references, an ids file and `fp32[,bf16[,second fp32]]` each: _2 where two
# cards round otherwise, _int8 on the int8 K/V cache where the model has such a set. _cards_: where not one and two; _passes_:
# where not both prompt passes;
# _judged_: another checkpoint its references are of; _picture_: a folder of pictures' references, its cases and form.
set(_p "${CMAKE_CURRENT_SOURCE_DIR}/golden/prompts")
set(_family_qwen38 "${B70_TEST_SNAPSHOT}" "${_p}/prose.ids" "${_p}/long.ids")
set(_family_muse15 "${B70_MUSE15_SNAPSHOT}" "${_p}/muse_prose.ids" "${_p}/muse_long.ids")
set(_i "${B70_ORACLE}/inkling")
set(_family_inkling2 "${B70_INKLING_SNAPSHOT}" "${_i}/golden/code.ids" "${_i}/prose/prose-4096.ids")
foreach(_n prose code cjk long)
  list(APPEND _judge_qwen38 "${_p}/${_n}.ids" "${B70_ORACLE}/qwen38/golden/${_n}.golden.safetensors")
endforeach()
set(_m "${B70_ORACLE}/muse")
foreach(_n prose code cjk long 4k agentic)
  set(_own "${_m}/qat-bf16/${_n}.golden.safetensors,${_m}/qat-f32-reorder/${_n}.golden.safetensors")
  list(APPEND _judge_muse15 "${_p}/muse_${_n}.ids" "${_m}/qat-f32/${_n}.golden.safetensors,${_own}")
  list(APPEND _judge_muse15_2 "${_p}/muse_${_n}.ids" "${_m}/qat-f32-split2/${_n}.golden.safetensors,${_own}")
endforeach()
foreach(_n golden/chat golden/code golden/agentic)
  list(APPEND _judge_inkling2 "${_i}/${_n}.ids" "${_i}/${_n}.fp32.golden.safetensors,${_i}/${_n}.bf16.golden.safetensors")
  list(APPEND _judge_inkling2_int8 "${_i}/${_n}.ids"
       "${_i}/${_n}.fp32-kv8.golden.safetensors,${_i}/${_n}.bf16-kv8.golden.safetensors")
endforeach()
set(_bar_inkling2 --most-ulp 10)   # how far below fp32's top another id may lie (else golden::kKeepUlp)
set(_rows_muse15 --unit-rows 1e-5)   # how an id's embedding becomes its first layer's row
set(_free_qwen38 --draft own)   # its lists for more than 8 requests are a copy's with a drafter
set(_free_qwen38_int8 --by-chunk)   # its int8 pass takes bf16 products in a chunk of up to 640 rows
set(_ties_muse15_2 --tied-drafts)   # its drafter's lists over several requests round otherwise than a request's own there
set(_draft_inkling2 --draft own)   # the copy's test with the checkpoint's own drafter beside it
set(_family_qwen4 "${B70_QWEN4_MOE_SNAPSHOT}" "${_p}/q4exp_short.ids" "${_p}/q4exp_4k.ids")
set(_family_flash_next "${B70_FLASH_NEXT_SNAPSHOT}" "${_p}/q4exp_short.ids" "${_p}/q4exp_4k.ids")
set(_cards_flash_next 2)
set(_q "${B70_ORACLE}/qwen4")
set(_n4 "${B70_ORACLE}/flash-next/synth/ours")   # a made-up checkpoint: four layers of the real widths
# its judge rows are of that one, not of the real model
set(_judged_flash_next "${_n4}/ckpt")
foreach(_n q4exp_short q4exp_4k q4exp_agentic)
  list(APPEND _judge_qwen4 "${_q}/tuned35b/${_n}.ids"
       "${_q}/tuned35b-f32-hc8/${_n}.golden.safetensors,${_q}/tuned35b/${_n}.golden.safetensors")
  list(APPEND _judge_flash_next "${_n4}/${_n}.ids" "${_n4}/${_n}.golden.safetensors")
endforeach()
# a text decode wrote against the same text read by the prompt pass, both against fp32: a prompt and its reference
set(_answer_qwen4 "${_q}/tuned35b/q4exp_4k.ids" "${_q}/tuned35b-f32-hc8/q4exp_4k.golden.safetensors")
set(_picture_qwen4 "${_q}/image" wide long --judge fp32hc8headint8)
set(_n "${B70_ORACLE}/nemochonk")
set(_family_mistral5 mistralai/NemoChonk-Nano-95B-A7B-Preview "${_n}/prompts/code.ids" "${_n}/prompts/4k.ids")
set(_passes_mistral5 l0)
foreach(_t code cjk 4k agentic)
  list(APPEND _judge_mistral5 "${_n}/prompts/${_t}.ids"
       "${_n}/golden/fp32/${_t}.golden.safetensors,${_n}/golden/bf16/${_t}.golden.safetensors")
endforeach()
set(_starts_mistral5 own)
# the drafters a start is held for (family_start_test)
set(_starts_qwen38 "${B70_DFLASH_SNAPSHOT}" urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound "${B70_DSPINE_PACKED_SNAPSHOT}")
set(_starts_muse15 "${B70_MUSE15_DFLASH_SNAPSHOT}")
set(_starts_inkling2 "${B70_INKLING_DFLASH2}" own)
set(_starts_qwen4 urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound)
# the chunk widths past 2,048 rows that read a prompt to the same bytes
set(_wide_qwen4 4096 16384)
set(_wide_flash_next 4096 16384)
# the drafters whose drafts have references: the drafter, then the references
set(_drafts_qwen38 "${B70_DFLASH_SNAPSHOT}")
set(_drafts_inkling2 "${B70_INKLING_DFLASH2}" "${_i}/df2-drafts/code.txt" "${_i}/df2-drafts/chat.txt")
foreach(_n own/code own/prose own/cjk agentic)   # own: over the rows the engine's own model leaves (--dump-taps)
  list(APPEND _drafts_qwen38 "${B70_ORACLE}/qwen38/df2-drafts/${_n}.txt")
endforeach()
foreach(_f qwen38 muse15 inkling2 qwen4 flash_next mistral5)
  list(GET _family_${_f} 0 _snapshot)
  if(NOT _snapshot)
    continue()
  endif()
  list(GET _family_${_f} 1 _one)
  list(GET _family_${_f} 2 _long)
  if(TARGET family_plan_test)
    add_test(NAME family_plan_${_f}_test COMMAND family_plan_test "${_snapshot}")
    set_tests_properties(family_plan_${_f}_test PROPERTIES LABELS "host;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  if(_f STREQUAL qwen4 OR _f STREQUAL flash_next)
    add_test(NAME ${_f}_pool_test COMMAND qwen4_pool_test "${_snapshot}")
    set_tests_properties(${_f}_pool_test PROPERTIES LABELS "host;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  if(NOT DEFINED _cards_${_f})
    set(_cards_${_f} 1 2)
  endif()
  if(NOT DEFINED _passes_${_f})
    set(_passes_${_f} l0 int8)
  endif()
  if(NOT DEFINED _judged_${_f})
    set(_judged_${_f} "${_snapshot}")
  endif()
  # what a start counts for the drafters, without a card; Flash-Next's experts would fill the host's memory
  if(NOT _f STREQUAL flash_next)
    foreach(_c ${_cards_${_f}})
      set(_n 0)
      foreach(_d ${_starts_${_f}})
        math(EXPR _n "${_n} + 1")
        add_test(NAME family_start_${_f}_${_n}_${_c}_test COMMAND family_start_test "${_snapshot}" --draft "${_d}" --cards ${_c})
        set_tests_properties(family_start_${_f}_${_n}_${_c}_test PROPERTIES LABELS "checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 900)
      endforeach()
    endforeach()
  endif()
  # two copies in one process: a card each, or two each where the machine has four (else they share the two, which have
  # no room for two of Flash-Next or Mistral 5 Nano)
  foreach(_c ${_cards_${_f}})
    if(_f STREQUAL flash_next OR _f STREQUAL mistral5)
      continue()
    endif()
    add_test(NAME family_copies_${_f}_${_c}_test COMMAND family_copies_test "${_snapshot}" "${_one}" --cards ${_c})
    set_tests_properties(family_copies_${_f}_${_c}_test PROPERTIES LABELS "checkpoint;two_cards" SKIP_RETURN_CODE 77
                         TIMEOUT 1200)
  endforeach()
  foreach(_c ${_cards_${_f}})
    set(_labels "checkpoint")
    if(_c EQUAL 2)
      set(_labels "checkpoint;two_cards")
    endif()
    if(_drafts_${_f})
      list(GET _drafts_${_f} 0 _drafter)
      list(SUBLIST _drafts_${_f} 1 -1 _refs)
      if(_drafter)
        add_test(NAME family_drafts_${_f}_${_c}_test COMMAND family_drafts_test "${_snapshot}" --draft "${_drafter}" ${_refs}
                 --cards ${_c})
        set_tests_properties(family_drafts_${_f}_${_c}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endif()
    # the lists beside each drafter: of draft trees, and of a draft for several requests
    set(_n 0)
    foreach(_d ${_starts_${_f}})
      math(EXPR _n "${_n} + 1")
      add_test(NAME family_copy_drafts_${_f}_${_n}_${_c}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
               --cards ${_c} --draft "${_d}" --trees --lists ${_ties_${_f}_${_c}})
      set_tests_properties(family_copy_drafts_${_f}_${_n}_${_c}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
    endforeach()
    # chunks of more than 2,048 rows, whose kernels are builds of their own
    foreach(_rows ${_wide_${_f}})
      add_test(NAME family_copy_wide_${_f}_${_c}_${_rows}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
               --cards ${_c} --chunk ${_rows} --wide)
      set_tests_properties(family_copy_wide_${_f}_${_c}_${_rows}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
    endforeach()
    foreach(_pass ${_passes_${_f}})
      set(_x "")
      if(_pass STREQUAL int8)
        set(_x --int8-pass)
      endif()
      # the states a prompt's call keeps while it reads on, a drafter's with them
      set(_beside "")
      if(_starts_${_f})
        list(GET _starts_${_f} 0 _drafter)
        set(_beside --draft "${_drafter}")
      endif()
      add_test(NAME family_copy_points_${_f}_${_c}_${_pass}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
               --cards ${_c} ${_x} ${_beside} --requests 1 --points 8193)
      set_tests_properties(family_copy_points_${_f}_${_c}_${_pass}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
      add_test(NAME family_copy_${_f}_${_c}_${_pass}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
               --cards ${_c} ${_x} ${_draft_${_f}})
      add_test(NAME family_copy_free_${_f}_${_c}_${_pass}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
               --cards ${_c} ${_x} --free ${_free_${_f}} ${_free_${_f}_${_pass}})
      set(_refs ${_judge_${_f}})
      foreach(_o ${_c} ${_pass})
        if(DEFINED _judge_${_f}_${_o})
          set(_refs ${_judge_${_f}_${_o}})
        endif()
      endforeach()
      add_test(NAME family_judge_${_f}_${_c}_${_pass}_test COMMAND family_judge_test "${_judged_${_f}}" ${_refs}
               --cards ${_c} ${_x} ${_bar_${_f}})
      if(DEFINED _answer_${_f})
        add_test(NAME family_answer_${_f}_${_c}_${_pass}_test COMMAND family_answer_test "${_judged_${_f}}" ${_answer_${_f}}
                 --cards ${_c} ${_x} --free ${_bar_${_f}})
        set_tests_properties(family_answer_${_f}_${_c}_${_pass}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77
                             TIMEOUT 900)
      endif()
      if(_f STREQUAL qwen38 AND _pass STREQUAL l0)   # the bf16 pass over the int8 cache too
        add_test(NAME family_judge_${_f}_${_c}_kv8_test COMMAND family_judge_test "${_judged_${_f}}" ${_refs}
                 --cards ${_c} --int8-kv)
        set_tests_properties(family_judge_${_f}_${_c}_kv8_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77
                             TIMEOUT 900)
      endif()
      if((_f STREQUAL qwen4 OR _f STREQUAL flash_next OR _f STREQUAL mistral5) AND _pass STREQUAL l0)
        # the list of 16 rows of one request is a copy's with the drafting head
        add_test(NAME family_copy_kept_${_f}_${_c}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
                 --cards ${_c} --free --draft own --kept)
        set_tests_properties(family_copy_kept_${_f}_${_c}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
        # the lists over several requests beside the drafting head, and its drafts for all of them in one pass
        add_test(NAME family_copy_head_${_f}_${_c}_test COMMAND family_copy_test "${_snapshot}" "${_one}" "${_long}"
                 --cards ${_c} --free --draft own --lists)
        set_tests_properties(family_copy_head_${_f}_${_c}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
        # half the experts in host memory
        add_test(NAME family_judge_${_f}_${_c}_host_experts_test COMMAND family_judge_test "${_judged_${_f}}" ${_refs}
                 --cards ${_c})
        set_tests_properties(family_judge_${_f}_${_c}_host_experts_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77
                             TIMEOUT 900 ENVIRONMENT "B70_EXPERTS_RESIDENT=random:0.5:7")
      endif()
      add_test(NAME family_media_${_f}_${_c}_${_pass}_test COMMAND family_media_test "${_snapshot}" "${_long}"
               --cards ${_c} ${_x} ${_rows_${_f}})
      set_tests_properties(family_copy_${_f}_${_c}_${_pass}_test family_copy_free_${_f}_${_c}_${_pass}_test
        family_judge_${_f}_${_c}_${_pass}_test family_media_${_f}_${_c}_${_pass}_test PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77 TIMEOUT 900)
      if(DEFINED _picture_${_f} AND TARGET family_picture_test)
        add_test(NAME family_picture_${_f}_${_c}_${_pass}_test COMMAND family_picture_test "${_snapshot}" ${_picture_${_f}}
                 --cards ${_c} ${_x})
        set_tests_properties(family_picture_${_f}_${_c}_${_pass}_test PROPERTIES LABELS "${_labels};vision"
                             SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endforeach()
  endforeach()
endforeach()

# ==== every binary a model asks for is in the build ==== (begin) ====
# golden/family_kernels_test.cc on the driver that is not there, for every model of the list below with its checkpoint:
# on one card and two, both prompt passes, both K/V forms, without a drafter and with each. A form the model has not
# skips. A new model is a name in the list and its rows above (_family_*, _starts_*). A checkpoint that is not there skips
# too. The whole walk (label kernels) takes hours and runs at night; a short set of it is host tests (kernels_short):
# every model on each number of cards, one walk (--once) of the lossless pass with the first drafter of its _starts_*, and
# one of the int8 pass with its drafting head where it has one, both on its default K/V form; one more over the int8 K/V
# cache with a drafting head that lies in the checkpoint beside other drafters.
# What a build's options leave out it does not offer: two cards without the tensor-parallel binaries, a K/V form, a
# drafter or a model without theirs.
set(_kernels_models qwen38 muse15 inkling2 mistral5)
if(B70_Q4EXP)
  list(APPEND _kernels_models qwen4)
  if(B70_TP)
    list(APPEND _kernels_models flash_next)   # it starts on two cards only
  endif()
endif()
if(B70_LFM3)
  list(APPEND _kernels_models d1_2b d1_omni)
endif()
set(_kernels_forms lossless int8_pass)
if(B70_KV8)
  list(APPEND _kernels_forms int8_kv int8_pass_int8_kv)
endif()
set(_family_d1_2b "${B70_D1_2B_SNAPSHOT}")
set(_family_d1_omni "${B70_D1_OMNI_SNAPSHOT}")
foreach(_f d1_2b d1_omni)
  set(_cards_${_f} 1)
  set(_judged_${_f} "${_family_${_f}}")
  if(TARGET family_plan_test AND _family_${_f})
    add_test(NAME family_plan_${_f}_test COMMAND family_plan_test "${_family_${_f}}")
    set_tests_properties(family_plan_${_f}_test PROPERTIES LABELS "host;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
endforeach()
set(_own_qwen38 own)   # a drafting head of the checkpoint's own, beside _starts_*
set(_own_qwen4 own)
set(_own_flash_next own)
set(_media ${CMAKE_CURRENT_SOURCE_DIR}/mqb/media_tower)
foreach(_f ${_kernels_models})
  list(GET _family_${_f} 0 _snapshot)
  if(_judged_${_f})
    set(_snapshot "${_judged_${_f}}")
  endif()
  if(NOT _snapshot)   # listed all the same: it skips, and says so
    set(_snapshot "no-checkpoint-of-${_f}")
  endif()
  set(_files --picture ${_media}/image/fixtures/bmp24.bmp --sound ${_media}/audio/fixtures/tone_16k.wav)
  if(_f STREQUAL flash_next)   # its made-up checkpoint has no tower
    set(_files)
  elseif(_f MATCHES "^d1_")   # they read no pictures
    set(_files --sound ${_media}/audio/fixtures/tone_16k.wav)
  endif()
  set(_drafters none)
  if(B70_MTP)
    list(APPEND _drafters ${_own_${_f}})
  endif()
  if(B70_DFLASH)
    list(APPEND _drafters ${_starts_${_f}})
  endif()
  foreach(_c ${_cards_${_f}})
    if(_c GREATER 1 AND NOT B70_TP)
      continue()
    endif()
    if(B70_DEVICE_KERNELS)
      set(_first)
      if(B70_DFLASH AND _starts_${_f})
        list(GET _starts_${_f} 0 _d)
        set(_first --draft "${_d}")
      endif()
      set(_head ${_first})
      if(B70_MTP AND (_own_${_f} OR "own" IN_LIST _starts_${_f}))
        set(_head --draft own)
      endif()
      set(_name family_kernels_short_${_f}_${_c}_test)
      add_test(NAME ${_name} COMMAND family_kernels_test "${_snapshot}" --once --cards ${_c} ${_first} ${_files})
      set(_int8 family_kernels_short_${_f}_${_c}_int8_pass_test)
      add_test(NAME ${_int8} COMMAND family_kernels_test "${_snapshot}" --once --cards ${_c} --int8-pass ${_head} ${_files})
      if(B70_MTP AND B70_KV8 AND _own_${_f})   # the checkpoint's own drafting head over the int8 K/V cache
        set(_cache family_kernels_short_${_f}_${_c}_int8_kv_test)
        add_test(NAME ${_cache} COMMAND family_kernels_test "${_snapshot}" --once --cards ${_c} --int8-kv --draft own ${_files})
      else()
        set(_cache)
      endif()
      set_tests_properties(${_name} ${_int8} ${_cache} PROPERTIES LABELS "host;checkpoint;kernels_short" SKIP_RETURN_CODE 77
                           TIMEOUT 900 RESOURCE_LOCK kernels_start)   # one at a time: a start holds several GB
    endif()
    set(_n 0)
    foreach(_d ${_drafters})
      set(_x)
      if(NOT _d STREQUAL none)
        set(_x --draft "${_d}")
      endif()
      foreach(_form ${_kernels_forms})
        set(_flags)
        if(_form MATCHES int8_pass)
          list(APPEND _flags --int8-pass)
        endif()
        if(_form MATCHES int8_kv)
          list(APPEND _flags --int8-kv)
        endif()
        if((_f STREQUAL qwen4 OR _f STREQUAL flash_next) AND _d STREQUAL none AND _form STREQUAL lossless)
          list(APPEND _flags --counts)   # their lists of several requests are named by the number of them
        endif()
        set(_name family_kernels_${_f}_${_c}_${_form}_${_n}_test)
        add_test(NAME ${_name} COMMAND family_kernels_test "${_snapshot}" --cards ${_c} ${_x} ${_flags} ${_files})
        set_tests_properties(${_name} PROPERTIES LABELS "checkpoint;kernels" SKIP_RETURN_CODE 77 TIMEOUT 3600)
      endforeach()
      math(EXPR _n "${_n} + 1")
    endforeach()
  endforeach()
endforeach()
# ==== every binary a model asks for is in the build ==== (end) ====

b70_note_host_programs()
