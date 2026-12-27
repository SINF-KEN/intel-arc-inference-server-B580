# Qwen3-8B descriptor, memory plan, and kernel variant names (host only).
b70_unit_test(qwen3_test model/qwen3_test.cc b70_qwen3_plan b70_qwen3_model)
set_tests_properties(qwen3_test PROPERTIES LABELS qwen3)
