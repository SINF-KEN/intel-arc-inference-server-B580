# cmake -P ocloc_stamp.cmake <stamp file> <ocloc> <device>: writes the device compiler's identity (ocloc --version and the
# libigc / libigdfcl ldconfig resolves first, by real path) to the stamp - only when it changed, so its mtime moves
# only then. Every kernel depends on the stamp (ocloc.cmake): a driver / IGC upgrade recompiles them all, which their
# sources' timestamps alone never would.
set(stamp "${CMAKE_ARGV3}")
execute_process(COMMAND "${CMAKE_ARGV4}" --version OUTPUT_VARIABLE ver ERROR_VARIABLE ver)
set(id "ocloc: ${ver}")
execute_process(COMMAND ldconfig -p OUTPUT_VARIABLE cache ERROR_QUIET)
foreach(lib libigc.so.2 libigdfcl.so.2)
  string(REGEX MATCH "${lib} [^\n]*=> ([^\n]*)" m "${cache}")
  set(p "${CMAKE_MATCH_1}")
  if(p)
    file(REAL_PATH "${p}" p)
  endif()
  string(APPEND id "\n${lib}: ${p}")
  # The oldest IGC supported is 2.43 (the one compute-runtime 26.44.40734 is built with): its real path carries
  # the version (libigc.so.2.43.9+...).
  if(lib STREQUAL "libigc.so.2" AND p MATCHES "libigc\\.so\\.2\\.([0-9]+)\\.([0-9]+)" AND CMAKE_MATCH_1 LESS 43)
    message(WARNING "IGC 2.${CMAKE_MATCH_1}.${CMAKE_MATCH_2} (${p}) is older than 2.43: older compilers are not "
                    "supported - install compute-runtime 26.44.40734 or newer with its IGC (tools/install_intel_compute.sh)")
  endif()
endforeach()
string(APPEND id "\nB70_OCLOC_DEVICE=${CMAKE_ARGV5}\n")
set(old "")
if(EXISTS "${stamp}")
  file(READ "${stamp}" old)
endif()
if(NOT old STREQUAL id)
  file(WRITE "${stamp}" "${id}")
  message(STATUS "ocloc toolchain changed: every kernel recompiles")
endif()
