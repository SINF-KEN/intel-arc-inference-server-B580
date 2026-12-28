# Muse Glimmer 1.5's decode, two-card TP engine, and DFlash 2 drafter - Level Zero.
add_library(b70_muse_runtime STATIC muse_engine.cc muse_dflash.cc muse_tp_engine.cc)
target_include_directories(b70_muse_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_muse_runtime PUBLIC b70_l0 b70_row_moves b70_muse_loader b70_dflash_model b70_dflash_plan)
b70_target_kernel_dir(b70_muse_runtime)
