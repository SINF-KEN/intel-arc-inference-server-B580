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
      b70_server b70_l0)
    target_compile_options(qwen4exp_dflash_seqs_test PRIVATE -freflection)
    get_property(_q4df_kernels DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
    get_property(_q4df_pf DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
    add_dependencies(qwen4exp_dflash_seqs_test ${_q4df_kernels} ${_q4df_pf})   # b70-serve's
    set(_q4df_cache "")
    if(DEFINED ENV{B70_DATA})
      set(_q4df_cache "$ENV{B70_DATA}/cache/weights")
    endif()
    # floor 8 %: request 0 keeps 16.1 % of its drafts alone (27 of 168)
    add_test(NAME qwen4exp_dflash_seqs_tp_test COMMAND qwen4exp_dflash_seqs_test ${B70_FLASH_NEXT_SNAPSHOT}
      urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids
      tp ${_q4df_cache} floor=8)
    set_tests_properties(qwen4exp_dflash_seqs_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 3600)
    # one card's submit refused in the split drafts and in the verify over two requests; a verify that outlasts its wait
    add_test(NAME qwen4exp_int3_dflash_refused_tp_test COMMAND qwen4exp_dflash_seqs_test
      urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} refused)
    set_tests_properties(qwen4exp_int3_dflash_refused_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # a request paused in its answer and resumed: the ids it writes without the pause
    add_test(NAME qwen4exp_int3_pause_tp_test COMMAND qwen4exp_dflash_seqs_test
      urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} pause)
    set_tests_properties(qwen4exp_int3_pause_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # n-gram rows the drive holds back too long: the requests computed again, the same ids
    add_test(NAME qwen4exp_int3_drive_tp_test COMMAND qwen4exp_dflash_seqs_test
      urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} drive)
    set_tests_properties(qwen4exp_int3_drive_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # a prompt read in cut calls beside a decoding request is the prompt alone, both prompt passes
    foreach(_pass bf16 int8)
      string(REPLACE "bf16" "" _arg ${_pass})
      add_test(NAME qwen4exp_int3_cut_calls_${_pass}_tp_test COMMAND qwen4exp_dflash_seqs_test
        urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} cuts ${_arg})
      set_tests_properties(qwen4exp_int3_cut_calls_${_pass}_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # a step of several requests with no KV page free for the rows a request's list pads it to
    foreach(_n 3 16)
      add_test(NAME qwen4exp_int3_dflash_full_pool${_n}_tp_test COMMAND qwen4exp_dflash_seqs_test
        urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} seqs:${_n} full)
      set_tests_properties(qwen4exp_int3_dflash_full_pool${_n}_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # the next round's draft submitted behind the running verify
    add_test(NAME qwen4exp_int3_dflash_behind16_tp_test COMMAND qwen4exp_dflash_seqs_test
      urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound
      ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp ${_q4df_cache} seqs:16 behind)
    set_tests_properties(qwen4exp_int3_dflash_behind16_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # the int3-experts export at 4, 8 and 16 requests: the batched draft (four blocks in 32 rows, eight in 64; past 8
    # requests one pass of 64 rows over all of them, a group of up to eight alone its own) and the row lists (a group's
    # 16-row list; a step over both groups past 4 requests the 32-row list; past 8 every step of several the 64-row list)
    foreach(_n 4 8 16)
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
  # Qwen3.8-Flash-Next's: its export (B70_FLASH_NEXT_SNAPSHOT), the whole model on tp (a load of about 80 s), and again
  # with the int8 KV cache and the int8 prompt pass (the _KV8 and _I8S twins). Whole, not --layers 18: the int3 experts'
  # 18-layer truncation picks other first ids at a cut by a near tie the logits' distance does not show (0.0032 against
  # the 0.005 bar)
  add_test(NAME qwen4exp_media_flash_next_test COMMAND qwen4exp_media_test "${B70_FLASH_NEXT_SNAPSHOT}"
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp)
  add_test(NAME qwen4exp_media_flash_next_int8_test COMMAND qwen4exp_media_test "${B70_FLASH_NEXT_SNAPSHOT}"
    ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp kv8 l0-int8)
  set_tests_properties(qwen4exp_media_flash_next_test qwen4exp_media_flash_next_int8_test
    PROPERTIES LABELS "checkpoint;qwen4exp;vision" SKIP_RETURN_CODE 77 TIMEOUT 3600)
  # Host: a request's images as the qwen4exp walks read them (runtime/qwen4exp/qwen4exp_media.h): each token's (t, h, w),
  # every chunk start's lead rows and staged rows, where a decode list may run, set_media's refusals.
  b70_unit_test(qwen4exp_media_host_test runtime/qwen4exp_media_host_test.cc)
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
      # n-gram rows the drive holds back too long: the requests computed again, the same ids
      add_test(NAME qwen4_moe_drive_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} drive)
      set_tests_properties(qwen4_moe_drive_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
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
    # the next round's draft submitted behind the running verify
    foreach(_form one:2 one:8 tp:2 tp:16)
      string(REPLACE ":" ";" _form ${_form})
      list(GET _form 0 mode)
      list(GET _form 1 _n)
      if(mode STREQUAL "tp" AND NOT B70_TP)
        continue()
      endif()
      add_test(NAME qwen4_moe_dflash_behind${_n}_${mode}_test COMMAND qwen4exp_dflash_seqs_test
        "${B70_QWEN4_MOE_SNAPSHOT}" urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} seqs:${_n} behind)
      set_tests_properties(qwen4_moe_dflash_behind${_n}_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # a prompt read in cut calls beside a decoding request is the prompt alone, both prompt passes
    foreach(_form one:bf16 one:int8 tp:bf16 tp:int8)
      string(REPLACE ":" ";" _mp ${_form})
      list(GET _mp 0 mode)
      list(GET _mp 1 _pass)
      string(REPLACE "bf16" "" _arg ${_pass})
      add_test(NAME qwen4_moe_cut_calls_${_pass}_${mode}_test COMMAND qwen4exp_dflash_seqs_test
        "${B70_QWEN4_MOE_SNAPSHOT}" RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids
        ${mode} cuts ${_arg})
      set_tests_properties(qwen4_moe_cut_calls_${_pass}_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # a step of several requests with no KV page free for the rows a request's list pads it to
    foreach(_form one:3 one:8 tp:3 tp:16)
      string(REPLACE ":" ";" _mn ${_form})
      list(GET _mn 0 mode)
      list(GET _mn 1 _n)
      if(mode STREQUAL "tp" AND NOT B70_TP)
        continue()
      endif()
      add_test(NAME qwen4_moe_dflash_full_pool${_n}_${mode}_test COMMAND qwen4exp_dflash_seqs_test
        "${B70_QWEN4_MOE_SNAPSHOT}" urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound
        ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode} seqs:${_n} full)
      set_tests_properties(qwen4_moe_dflash_full_pool${_n}_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # the same on tp with --prefill-backend l0-int8 (the prompt pass's int8 linears: each request's pass bitwise itself
    # alone within the backend)
    if(B70_TP)
      add_test(NAME qwen4_moe_dflash_seqs_int8_tp_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp int8)
      set_tests_properties(qwen4_moe_dflash_seqs_int8_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endif()
    # a request paused in its answer and resumed: the ids it writes without the pause
    foreach(mode one tp)
      if(mode STREQUAL "tp" AND NOT B70_TP)
        continue()
      endif()
      add_test(NAME qwen4_moe_pause_${mode}_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids ${mode}
        pause)
      set_tests_properties(qwen4_moe_pause_${mode}_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
    endforeach()
    # one card at eight requests: a step over both groups on the 32-row list, and at K 0 / K <= 1 on the narrow lists (1 or
    # 2 rows a request)
    add_test(NAME qwen4_moe_dflash_seqs8_one_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
      RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids one seqs:8)
    set_tests_properties(qwen4_moe_dflash_seqs8_one_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
      SKIP_RETURN_CODE 77 TIMEOUT 1800)
    # tp at eight requests: two row groups, a step over both on the 32-row list with requests idle in it; at 16 (our int4
    # drafter: its passes over every request) every step of several on the 64-row list (both: at K 0 / K <= 1 the narrow
    # lists)
    if(B70_TP)
      add_test(NAME qwen4_moe_dflash_seqs8_tp_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        RadixArk/Qwen4-35B-A3B-Dflash2 ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp seqs:8)
      set_tests_properties(qwen4_moe_dflash_seqs8_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
        SKIP_RETURN_CODE 77 TIMEOUT 1800)
      add_test(NAME qwen4_moe_dflash_seqs16_tp_test COMMAND qwen4exp_dflash_seqs_test "${B70_QWEN4_MOE_SNAPSHOT}"
        urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound ${CMAKE_SOURCE_DIR}/tests/golden/prompts/q4exp_4k.ids tp
        seqs:16)
      set_tests_properties(qwen4_moe_dflash_seqs16_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash"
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
      ${B70_FLASH_NEXT_SNAPSHOT} urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound tp ${_fn_cache})
    add_test(NAME qwen4exp_verify_rows_bitwise_images_flash_next_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
      ${B70_FLASH_NEXT_SNAPSHOT} urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound tp --prompts images ${_fn_cache})
    add_test(NAME qwen4exp_verify_rows_bitwise_flash_next_mtp_tp_test COMMAND qwen4exp_verify_rows_bitwise_test
      ${B70_FLASH_NEXT_SNAPSHOT} mtp tp ${_fn_cache})
    set_tests_properties(qwen4exp_verify_rows_bitwise_flash_next_tp_test
      qwen4exp_verify_rows_bitwise_flash_next_mtp_tp_test PROPERTIES LABELS "checkpoint;qwen4exp;dflash" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
    set_tests_properties(qwen4exp_verify_rows_bitwise_images_flash_next_tp_test PROPERTIES
      LABELS "checkpoint;qwen4exp;dflash;vision" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" TIMEOUT 3600)
  endif()
endif()
# ==== Qwen4-35B-A3B's DFlash 2 drafter ==== (end) ====

# ==== Kolibri DSpark: speculative decoding for Kolibri-1 (label kolibri) ==== (begin) ====
# intuit/Kolibri-1-dspark beside Kolibri-1. Host tests, then the card's.
# The descriptor: the speculators config -> the DSpark form, held to its kernels and to Kolibri-1. Host only.
add_executable(dspark_desc_test model/dspark_desc_test.cc)
target_include_directories(dspark_desc_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_desc_test PRIVATE b70_dflash_model b70_kolibri_model)
add_test(NAME dspark_desc_test COMMAND dspark_desc_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dspark/config.json)
set_tests_properties(dspark_desc_test PROPERTIES LABELS "kolibri;dflash")
# The loader's host half on a tiny DSpark checkpoint the test writes: names both ways, the Markov tables as the codebooks,
# the bytes formula, a target by its parts. Host only.
b70_unit_test(dspark_loader_test loader/dspark_loader_test.cc b70_dflash_loader)
set_tests_properties(dspark_loader_test PROPERTIES LABELS "kolibri;dflash")
# The drafter's buffers, launch counts, snapshot bytes and key (runtime/dflash/dflash_sizes.h). Host only.
add_executable(dspark_plan_test runtime/dspark_plan_test.cc)
target_include_directories(dspark_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(dspark_plan_test PRIVATE b70_dflash_plan b70_dflash_loader)
add_test(NAME dspark_plan_test COMMAND dspark_plan_test ${CMAKE_CURRENT_SOURCE_DIR}/model/dspark/config.json)
set_tests_properties(dspark_plan_test PROPERTIES LABELS "kolibri;dflash")
# Kolibri's verify lists in the plan: the scratch at 8 rows, the second Control block, the verify link, the launch counts,
# the drafter's prefill tail rule, and the two-card plan with the drafter and its replica on device 1 (DERIVED). Host only.
b70_unit_test(kolibri_spec_plan_test runtime/kolibri_spec_plan_test.cc b70_kolibri_plan)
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
