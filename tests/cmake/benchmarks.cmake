# tools/bench/served_bench.py (the README's code / prose / tool-call speeds): its stream and server-record timing and
# its table on canned responses. Host only.
add_test(NAME served_bench_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/bench/test_served_bench.py)
add_test(NAME readme_cells_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/docs/test_readme_cells.py)
foreach(bench IN ITEMS benchy_n chrome_trace_analyze commit_range)
  add_test(NAME ${bench}_test COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/bench/test_${bench}.py)
endforeach()
