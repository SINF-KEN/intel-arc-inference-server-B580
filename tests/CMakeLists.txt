# Keep one CMake directory for all suites. They share fixtures, kernel targets
# and test properties. Register base cases before their KV and draft variants.
function(b70_unit_test name source)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  if(ARGN)
    target_link_libraries(${name} PRIVATE ${ARGN})
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()

include(cmake/device.cmake)
include(cmake/server.cmake)
include(cmake/kernels.cmake)
include(cmake/core.cmake)
include(cmake/checkpoints.cmake)
include(cmake/decode_cli.cmake)
include(cmake/tokenizer.cmake)
include(cmake/mtp.cmake)
include(cmake/kv8.cmake)
include(cmake/serve_cli.cmake)
include(cmake/parallel.cmake)

include(cmake/kolibri.cmake)
include(cmake/qwen4exp_decode.cmake)
include(cmake/qwen4exp_prefill.cmake)
include(cmake/qwen4exp_server.cmake)
include(cmake/dflash.cmake)
include(cmake/drafters.cmake)
include(cmake/inkling.cmake)
include(cmake/cpu.cmake)
include(cmake/benchmarks.cmake)
include(cmake/media.cmake)
include(cmake/qwen3.cmake)

include(cmake/lfm3.cmake)
include(cmake/vision.cmake)
include(cmake/mistral5.cmake)

# Assign host labels and collect build targets after all suites exist.
include(cmake/host.cmake)
include(cmake/wait_rounds.cmake)

# Line-buffer test output so a crash preserves the last phase in the log.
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

# Only when CI is set at configure time (GitHub Actions sets it; the workflow passes it into the container): a test that
# opens a device on a runner with no Level Zero GPU is reported skipped, not failed or aborted. ctest reads the error the
# device open prints (an escaped l0::Error, or the message a test's own catch writes). Elsewhere, such as the box, a
# wedged card or an unloaded driver fails the GPU tests.
if(DEFINED ENV{CI})
  set_tests_properties(${_b70_all_tests} PROPERTIES SKIP_REGULAR_EXPRESSION
    "zeInit\\(ZE_INIT_FLAG_GPU_ONLY\\) -> ZE_RESULT_ERROR_UNINITIALIZED|no GPU on Level Zero|no Level Zero driver")
endif()
