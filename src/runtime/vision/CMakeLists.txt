# The vision towers on one card: Qwen (VisionTower), Inkling 2 Mini (InklingTower), and Muse Glimmer 1.5 (MuseTower),
# each loading its vision weights onto the device and running its ViT + merger / projector as pf_gemm launches and the
# src/kernels/vision kernels. Its own archive: a target that does not encode images links none of it.
add_library(b70_vision_tower STATIC vision_tower.cc inkling_tower.cc muse_tower.cc)
target_include_directories(b70_vision_tower PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_vision_tower PUBLIC b70_prefill_host b70_loader b70_l0)
b70_target_kernel_dir(b70_vision_tower)
