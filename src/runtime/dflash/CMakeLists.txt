# the DFlash drafter on the card.
#
# b70_dflash_plan: the buffers' sizes, the planner's term (runtime::DrafterPlan) and the RoPE table as device-free
# arithmetic (dflash_sizes.cc), the batched draft's packing and row tables (dflash_rows.cc) - host only, so
# tests/runtime/dflash_plan_test.cc and dflash_rows_test.cc run without a card.
add_library(b70_dflash_plan STATIC dflash_sizes.cc dflash_rows.cc)
target_include_directories(b70_dflash_plan PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_plan PUBLIC b70_dflash_model b70_plan)

# b70_dflash_runtime: DFlashBuffers and the captured draft / projection lists (Level Zero).
# + DFlashDrafter (dflash_drafter.cc), the drafter behind runtime::TapDrafter in the Engine's loop.
# + TpDFlashDrafter (tp_dflash_drafter.cc), the drafter split over both cards behind runtime::TpTapDrafter.
# Kolibri DSpark: + DSparkDrafter (dspark_drafter.cc), the DSpark drafter behind runtime::TapSink beside Kolibri-1.
add_library(b70_dflash_runtime STATIC dflash_buffers.cc dflash_capture.cc dflash_drafter.cc
                                      tp_dflash_drafter.cc dspark_drafter.cc)
target_include_directories(b70_dflash_runtime PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(b70_dflash_runtime PUBLIC b70_l0 b70_dflash_loader b70_dflash_plan b70_runtime b70_prefill_host)
b70_target_kernel_dir(b70_dflash_runtime)
