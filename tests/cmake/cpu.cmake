# the host-RAM expert on the CPU (src/cpu): AVX2 (and AVX-512 where present) against the scalar fp32 twin. Host only.
add_executable(cpu_expert_test cpu/cpu_expert_test.cc)
target_include_directories(cpu_expert_test PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests/cpu)
target_link_libraries(cpu_expert_test PRIVATE b70_cpu)
add_test(NAME cpu_expert_test COMMAND cpu_expert_test)
set_tests_properties(cpu_expert_test PROPERTIES LABELS cpu TIMEOUT 600)
# the host-RAM expert from its layout-1 blocks (src/cpu/expert_q4.cc) against q4_moe.cl's host twin,
# bitwise. Host only.
b70_unit_test(cpu_expert_q4_test cpu/cpu_expert_q4_test.cc b70_cpu b70_qwen4exp_loader)
set_tests_properties(cpu_expert_q4_test PROPERTIES LABELS cpu TIMEOUT 600)
