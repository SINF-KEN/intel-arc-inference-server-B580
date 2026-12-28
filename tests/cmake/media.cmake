# host: image decoding and preprocessing for the vision tower (src/vision) against transformers' Qwen2VLImageProcessor,
# from the fixtures tools/oracle/qwen4_image_fixtures.py wrote: smart_resize sweep, every fixture bit-exact (JPEG decode
# within a few levels), digest, data URLs, refusals, truncated and garbled inputs.
add_executable(image_test vision/image_test.cc)
target_include_directories(image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(image_test PRIVATE b70_vision)
add_test(NAME image_test COMMAND image_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# host: the hostile image files tools/oracle/hostile_image_corpus.py wrote (tests/vision/hostile): each decodes or is
# refused as cases.json says (a deflate bomb, lying headers, huge dimensions, CMYK, 16-bit, palette, animated GIF and
# WebP), none crashes; every decode path's peak resident memory is within what the server charges for it.
add_executable(hostile_image_test vision/hostile_image_test.cc)
target_include_directories(hostile_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_image_test PRIVATE b70_vision)
add_test(NAME hostile_image_test COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/vision/hostile
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(hostile_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# the same files on a server without libwebp7: a libwebp.so.7 that holds none of its symbols first on the library path
# (b70-serve opens libwebp at run time) - every WebP refused with a 400 naming libwebp7, every other file as before.
# (Built by the compiler alone: every CMake target links the contract handler's object, which is not position
# independent.)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                   COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/webp_stub
                   COMMAND ${CMAKE_CXX_COMPILER} -shared -fPIC -o ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7
                           ${CMAKE_CURRENT_SOURCE_DIR}/vision/webp_stub.cc
                   DEPENDS vision/webp_stub.cc)
add_custom_target(webp_stub DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/webp_stub/libwebp.so.7)
add_dependencies(hostile_image_test webp_stub)
add_test(NAME hostile_image_test_no_webp COMMAND hostile_image_test ${CMAKE_SOURCE_DIR}/tests/vision/hostile
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures no-webp)
set_tests_properties(hostile_image_test_no_webp PROPERTIES
                     ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/webp_stub")

# host: audio clip decoding (src/audio: WAV, MP3, FLAC) and d1's resampler against d1's media.resampled (the fixtures
# tools/oracle/audio_fixtures.py wrote); with B70_DATA, d1-Omni-2B's golden audio clips against ffmpeg's decode
add_executable(audio_decode_test audio/audio_decode_test.cc)
target_include_directories(audio_decode_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(audio_decode_test PRIVATE b70_audio b70_third_party_json)
add_test(NAME audio_decode_test COMMAND audio_decode_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures
         ${B70_ORACLE}/d1-omni-2b/audio/clips)
# host: hostile audio bytes (truncated, flipped, endless, lying headers) decode or are refused, never crash
add_executable(hostile_audio_test audio/hostile_audio_test.cc)
target_include_directories(hostile_audio_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(hostile_audio_test PRIVATE b70_audio)
add_test(NAME hostile_audio_test COMMAND hostile_audio_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures)
# host: d1-Omni-2B's log-mel front end against d1's feature extractor (filters bitwise, counts, features)
add_executable(log_mel_test audio/log_mel_test.cc)
target_include_directories(log_mel_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(log_mel_test PRIVATE b70_audio b70_third_party_json)
add_test(NAME log_mel_test COMMAND log_mel_test ${CMAKE_SOURCE_DIR}/tests/audio/fixtures)

# host: cli::VisionSide's image size limits (--vision-min-pixels, --vision-max-pixels)
add_executable(vision_side_test cli/vision_side_test.cc)
target_include_directories(vision_side_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_side_test PRIVATE b70_sidecar b70_vision b70_vision_tower b70_server b70_l0)
add_test(NAME vision_side_test COMMAND vision_side_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)

# host: Inkling 2 Mini's image preprocessing (src/vision/inkling_image.h) against transformers' Inkling2ImageProcessor, from
# the fixtures tools/oracle/inkling2_image_fixtures.py wrote (its inputs are image_test's, plus Inkling's own pictures).
add_executable(inkling_image_test vision/inkling_image_test.cc)
target_include_directories(inkling_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_image_test PRIVATE b70_vision)
add_test(NAME inkling_image_test COMMAND inkling_image_test ${CMAKE_SOURCE_DIR}/tests/vision/inkling_fixtures
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(inkling_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7

# host: Muse Glimmer 1.5's image preprocessing (src/vision/muse_image.h) against transformers' MuseGlimmerImageProcessor,
# from the fixtures tools/oracle/muse_image_fixtures.py wrote (its inputs are image_test's and pictures it computes).
add_executable(muse_image_test vision/muse_image_test.cc)
target_include_directories(muse_image_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(muse_image_test PRIVATE b70_vision)
add_test(NAME muse_image_test COMMAND muse_image_test ${CMAKE_SOURCE_DIR}/tests/vision/muse_fixtures
         ${CMAKE_SOURCE_DIR}/tests/vision/fixtures)
set_tests_properties(muse_image_test PROPERTIES SKIP_RETURN_CODE 77)   # SKIP without libwebp7
# host: Muse Glimmer 1.5's vision tower loads in the server's own process: with it the sidecar flag is refused by name,
# and so is the daemon started on its release.
if(TARGET b70-serve AND COMMAND b70_serve_reject)
  b70_serve_reject(cli_reject_serve_muse_sidecar ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --vision on
    --vision-sidecar on
    EXPECT "Muse Glimmer 1.5's vision stays in this process - drop --vision-sidecar")
  set_tests_properties(cli_reject_serve_muse_sidecar PROPERTIES LABELS "muse;host")
endif()
add_test(NAME visiond_reject_muse COMMAND sh -c [==[
out=$("$1" --socket "$2" --model "$3" 2>&1)
rc=$?
printf '%s\n' "$out" >&2
[ "$rc" -eq 1 ] && printf '%s\n' "$out" | grep -qF "Muse Glimmer 1.5's vision tower loads in b70-serve itself"
]==] visiond_reject_muse $<TARGET_FILE:b70-visiond> ${CMAKE_CURRENT_BINARY_DIR}/visiond_reject_muse.sock
  ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15)
set_tests_properties(visiond_reject_muse PROPERTIES LABELS "muse;host" TIMEOUT 60)

# ==== Qwen4-35B-A3B's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Qwen4MoeVisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/qwen4-vision (tools/oracle/qwen4_vision_ref.py writes them) and the export's snapshot. SKIP 77
# without a card, the snapshot (B70_QWEN4_MOE_SNAPSHOT) or the cases.
set(B70_QWEN4_MOE_SNAPSHOT "" CACHE STRING "Our Qwen4-35B-A3B W4A16 g64 export (its PLE file beside it)")
add_executable(qwen4_vision_test runtime/qwen4_vision_test.cc)
target_include_directories(qwen4_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen4_vision_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(qwen4_vision_test)
add_dependencies(qwen4_vision_test ${B70_VISION_KERNELS} kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4
  kernel_pf_gemm_small_A4_B2_S4)
add_test(NAME qwen4_vision_test COMMAND qwen4_vision_test "${B70_QWEN4_MOE_SNAPSHOT}" ${B70_ORACLE}/qwen4-vision)
set_tests_properties(qwen4_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# vis_flash_attn against vis_attn on seeded random q, k, v at several frame sizes, and the device time of both; the same
# for Inkling's head size (vis_flash_attn_hd64 against vis_attn_hd64). No model data: it needs a card (SKIP 77 without).
add_executable(vis_flash_attn_test runtime/vis_flash_attn_test.cc)
target_include_directories(vis_flash_attn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vis_flash_attn_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(vis_flash_attn_test)
add_dependencies(vis_flash_attn_test kernel_vis_attn kernel_vis_flash_attn kernel_vis_attn_hd64
  kernel_vis_flash_attn_hd64)
add_test(NAME vis_flash_attn_test COMMAND vis_flash_attn_test)
set_tests_properties(vis_flash_attn_test PROPERTIES LABELS vision SKIP_RETURN_CODE 77 TIMEOUT 600)
# the sizes and the description, host only
b70_unit_test(qwen4_vision_plan_test runtime/qwen4_vision_plan_test.cc b70_vision_tower b70_l0)
set_tests_properties(qwen4_vision_plan_test PROPERTIES LABELS vision)
# the tower's VRAM in Qwen3.8's plans - one card, its slots, replica, tp, replica-tp - through b70-serve's planners,
# host only
add_executable(qwen_vision_plan_test runtime/qwen_vision_plan_test.cc)
target_include_directories(qwen_vision_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(qwen_vision_plan_test PRIVATE b70_plan b70_vision b70_vision_tower b70_server b70_l0
  b70_dflash_plan b70_dflash_loader b70_model)
add_test(NAME qwen_vision_plan_test COMMAND qwen_vision_plan_test ${CMAKE_SOURCE_DIR}/tests/vision/fixtures
  ${CMAKE_CURRENT_SOURCE_DIR}/model/dflash/qwen38_dflash2_config.json
  ${CMAKE_CURRENT_SOURCE_DIR}/model/qwen38_dspine/config.json)
set_tests_properties(qwen_vision_plan_test PROPERTIES LABELS vision)
# ==== Qwen4-35B-A3B's vision tower ==== (end) ====

# ==== Inkling 2 Mini's vision tower (label vision) ==== (begin) ====
# The tower on the card against transformers' Inkling2VisionModel on the CPU: the oracle's cases under
# $B70_DATA/oracle-out/inkling2-vision (tools/oracle/inkling2_vision_ref.py writes them) and the Inkling 2 Mini
# snapshot.
# SKIP 77 without a card, the snapshot (B70_INKLING_SNAPSHOT) or the cases.
add_executable(inkling_vision_test runtime/inkling_vision_test.cc)
target_include_directories(inkling_vision_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(inkling_vision_test PRIVATE b70_vision_tower b70_l0)
b70_target_kernel_dir(inkling_vision_test)
add_dependencies(inkling_vision_test ${B70_VISION_KERNELS} kernel_pf_gemm_T0 kernel_pf_gemm_small_A2_B2_S4
  kernel_pf_gemm_small_A4_B2_S4)
add_test(NAME inkling_vision_test COMMAND inkling_vision_test "${B70_INKLING_SNAPSHOT}" ${B70_ORACLE}/inkling2-vision)
set_tests_properties(inkling_vision_test PROPERTIES LABELS "vision;checkpoint" SKIP_RETURN_CODE 77 TIMEOUT 1800)
# the sizes and the description, host only
b70_unit_test(inkling_vision_plan_test runtime/inkling_vision_plan_test.cc b70_vision_tower b70_vision b70_l0)
set_tests_properties(inkling_vision_plan_test PROPERTIES LABELS vision)
b70_unit_test(muse_vision_plan_test runtime/muse_vision_plan_test.cc b70_vision_tower b70_vision b70_l0)
set_tests_properties(muse_vision_plan_test PROPERTIES LABELS vision)
# ==== Inkling 2 Mini's vision tower ==== (end) ====

# The vision sidecar (docs/20-vision-sidecar.md): the framing on a socketpair, and the whole daemon
# round trip over a spawned b70-visiond - --fake, so no card. The daemon's device-handshake check
# inside vision_sidecar_test runs only where a Level Zero driver answers, and skips itself naming it
# where none does.
b70_unit_test(vision_protocol_test vision/protocol_test.cc b70_sidecar)

add_executable(vision_sidecar_test vision/sidecar_test.cc)
target_include_directories(vision_sidecar_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_sidecar_test PRIVATE b70_sidecar)
add_dependencies(vision_sidecar_test b70-visiond)
add_test(NAME vision_sidecar_test COMMAND vision_sidecar_test $<TARGET_FILE:b70-visiond>)

# The serve-side spawn rules: the mask that crosses unless the daemon has a card of its own, the daemon
# that outlives a connecting object, and the owned daemon that outlives neither its object nor a killed
# server. The check of a daemon on a real card skips itself, naming it, where none is in view.
add_executable(vision_spawn_test vision/spawn_test.cc)
target_include_directories(vision_spawn_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_spawn_test PRIVATE b70_sidecar)
add_dependencies(vision_spawn_test b70-visiond)
add_test(NAME vision_spawn_test COMMAND vision_spawn_test $<TARGET_FILE:b70-visiond>)
