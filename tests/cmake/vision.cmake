# host: the shapes the vision towers' kernels and the M-RoPE builds bake in (16 heads, the 2 x 2 merge walk,
# MROPE_H_END / MROPE_W_END), read from src/kernels against kernels::vision's mirror of them, and the checkpoint
# configs vision_desc refuses for them.
add_executable(vision_kernel_shapes_test vision/kernel_shapes_test.cc)
target_include_directories(vision_kernel_shapes_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(vision_kernel_shapes_test PRIVATE b70_vision_tower b70_l0)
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
    EXPECT "--spec mtp: Muse Glimmer 1.5 drafts with DFlash 2")
  b70_serve_reject(cli_reject_serve_muse_parallel ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --parallel replica
    EXPECT "--parallel replica: Muse Glimmer 1.5 serves on one card (--parallel 1) or two cards (--parallel tp or auto)")
  b70_serve_reject(cli_reject_serve_muse_kv ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --kv-cache int8
    EXPECT "--kv-cache int8: Muse Glimmer 1.5 uses its trained 4-bit global / bf16 sliding KV cache")
  b70_serve_reject(cli_reject_serve_muse_seqs ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --max-num-seqs 17
    EXPECT "--max-num-seqs 17: Muse Glimmer 1.5 serves up to 8 requests at once on one card and 16 on two (--parallel tp)")
  set_tests_properties(cli_reject_serve_muse_spec cli_reject_serve_muse_parallel
    cli_reject_serve_muse_kv cli_reject_serve_muse_seqs PROPERTIES LABELS "muse;host")
endif()
if(TARGET b70-decode AND COMMAND b70_cli_reject)
  b70_cli_reject(cli_reject_decode_muse_spec ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --spec mtp
    EXPECT "--spec mtp: Muse Glimmer 1.5 drafts with DFlash 2")
  b70_cli_reject(cli_reject_decode_muse_parallel ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --parallel replica
    EXPECT "--parallel replica: Muse Glimmer 1.5 runs on one card (--parallel 1) or two cards (--parallel tp or auto)")
  b70_cli_reject(cli_reject_decode_muse_kv ${CMAKE_CURRENT_SOURCE_DIR}/model/muse15 --ids ${B70_OK_IDS} --n 4 --kv-cache int8
    EXPECT "--kv-cache int8: Muse Glimmer 1.5 uses its trained 4-bit global / bf16 sliding KV cache")
  set_tests_properties(cli_reject_decode_muse_spec cli_reject_decode_muse_parallel
    cli_reject_decode_muse_kv PROPERTIES LABELS "muse;host")
endif()
# ==== --limit-mm-per-prompt (vLLM's flag) ==== (end) ====
