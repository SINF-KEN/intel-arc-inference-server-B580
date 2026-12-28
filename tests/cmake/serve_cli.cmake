# The renderer extensions - third_party/minja's b70 patches (third_party/VERSIONS) - each
# against Jinja2's own render (tools/tokenizer/dump_minja_ext.py).
add_executable(minja_ext_test tokenizer/minja_ext_test.cc)
target_include_directories(minja_ext_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(minja_ext_test PRIVATE b70_third_party_minja)
add_test(NAME minja_ext_test COMMAND minja_ext_test ${CMAKE_SOURCE_DIR}/tests/tokenizer)
# b70-serve's refusals before the device (b70-decode's b70_cli_reject, for b70-serve).
if(TARGET b70-serve)
  function(b70_serve_reject name)
    cmake_parse_arguments(R "" "EXPECT" "" ${ARGN})
    add_test(NAME ${name} COMMAND sh -c [==[
expect=$1
shift
out=$("$@" 2>&1)
rc=$?
printf '%s\n' "$out" >&2
if [ "$rc" -ne 1 ]
then
  echo "b70_serve_reject: expected exit 1, got $rc" >&2
  exit 1
fi
if printf '%s\n' "$out" | grep -qF 'this machine requires a GPU lock before a device opens'
then
  echo "b70_serve_reject: the rejection reached device enumeration" >&2
  exit 1
fi
if ! printf '%s\n' "$out" | grep -qF -- "$expect"
then
  echo "b70_serve_reject: exit 1, but the message does not contain '$expect'" >&2
  exit 1
fi
]==] b70_serve_reject "${R_EXPECT}" $<TARGET_FILE:b70-serve> ${R_UNPARSED_ARGUMENTS})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60
      ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
  endfunction()
  # The flag parser's own refusals, and every flag accepted.
  b70_serve_reject(cli_reject_serve_flag_needs_value ${B70_NO_MODEL} --port EXPECT "--port needs a value")
  b70_serve_reject(cli_reject_serve_flag_u32 ${B70_NO_MODEL} --port x EXPECT "--port expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_port ${B70_NO_MODEL} --port 65536 EXPECT "--port is out of range")
  b70_serve_reject(cli_reject_serve_otlp_without_metrics ${B70_NO_MODEL} --otlp-traces-endpoint http://127.0.0.1:4318
    EXPECT "--otlp-traces-endpoint exports request traces, which run only with --metrics")
  b70_serve_reject(cli_reject_serve_otlp_d1 ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_lfm3 --metrics
    --otlp-traces-endpoint http://127.0.0.1:4318 EXPECT "--otlp-traces-endpoint: d1-Omni-2B and d1-2B serve their own routes")
  b70_serve_reject(cli_reject_serve_flag_seqs_zero ${B70_NO_MODEL} --max-num-seqs 0
    EXPECT "--max-num-seqs 0 would serve no request")
  b70_serve_reject(cli_reject_serve_flag_layers_zero ${B70_NO_MODEL} --layers 0 EXPECT "--layers 0 would load no layer")
  b70_serve_reject(cli_reject_serve_flag_cache_gb ${B70_NO_MODEL} --prefix-cache-gb x
    EXPECT "--prefix-cache-gb expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_disk_missing ${B70_NO_MODEL} --prefix-cache-disk /nonexistent/b70-kv
    EXPECT "--prefix-cache-disk: /nonexistent/b70-kv does not exist")
  b70_serve_reject(cli_reject_serve_flag_disk_without_ram ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-gb 0 EXPECT "--prefix-cache-disk needs the prefix cache in RAM")
  b70_serve_reject(cli_reject_serve_flag_disk_gb ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-disk-gb x EXPECT "--prefix-cache-disk-gb expects a non-negative integer, got 'x'")
  b70_serve_reject(cli_reject_serve_flag_disk_gb_zero ${B70_NO_MODEL} --prefix-cache-disk ${CMAKE_CURRENT_BINARY_DIR}
    --prefix-cache-disk-gb 0 EXPECT "--prefix-cache-disk-gb 0 would store nothing")
  b70_serve_reject(cli_reject_serve_flag_disk_gb_alone ${B70_NO_MODEL} --prefix-cache-disk-gb x
    EXPECT "--prefix-cache-disk-gb caps the disk tier, which is off without --prefix-cache-disk")
  # the d1 models' one-pass route reads no images (tests/model/d1: its model_type stub)
  b70_serve_reject(cli_reject_serve_d1_vision ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --vision on
    EXPECT "--vision: d1-Omni-2B and d1-2B answer on text ids and read no images")
  b70_serve_reject(cli_reject_serve_d1_request_timeout ${CMAKE_CURRENT_SOURCE_DIR}/model/d1 --request-timeout 30
    EXPECT "--request-timeout: d1-Omni-2B and d1-2B answer each request in one pass")
  b70_serve_reject(cli_reject_serve_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
  b70_serve_reject(cli_reject_serve_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
  b70_serve_reject(cli_reject_serve_flag_no_model --port 1 EXPECT "a snapshot directory or HF repo id is required")
  b70_serve_reject(cli_reject_serve_missing_snapshot ${B70_NO_MODEL} --port 0
    EXPECT "not a directory and not an <org>/<name> repo id")
  b70_serve_reject(cli_accept_serve_flags ${B70_NO_MODEL} --host 127.0.0.1 --port 8001 --max-len 8192 --max-num-seqs 1
    --log-requests /nonexistent/log --prefix-cache-gb 0 --prefix-split-last --spec mtp --spec-max 2 --prefill-backend l0
    --kv-cache bf16 --parallel 1 EXPECT "cannot create directories: Permission denied [/nonexistent/log]")
  b70_serve_reject(cli_accept_serve_flags_draft ${B70_NO_MODEL} --spec dflash --draft-model /nonexistent/drafter
    --prefix-cache-gb auto --parallel auto --max-len auto
    EXPECT "not a directory and not an <org>/<name> repo id: /nonexistent/drafter")
  b70_serve_reject(cli_reject_serve_vision_device_alone ${B70_NO_MODEL} --vision-device 1
    EXPECT "--vision-device belongs to a sidecar started here")
  b70_serve_reject(cli_reject_serve_sidecar_without_vision ${B70_NO_MODEL} --vision-sidecar on
    EXPECT "--vision-sidecar requires --vision on|RELEASE")
  add_test(NAME cli_serve_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_serve_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_serve_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_serve_help $<TARGET_FILE:b70-serve> --spec --spec-max --draft-model --max-num-seqs --max-len --parallel
    --host --port --log-requests --metrics --otlp-traces-endpoint --prefix-cache-gb --prefix-cache-disk --prefix-cache-disk-gb --prefix-split-last
    --layers --kv-cache
    --prefill-backend --vision --vision-max-pixels --vision-min-pixels --vision-sidecar --vision-device --limit-mm-per-prompt)
  # The flag tables (README.md: b70-serve, docs/18-development.md: b70-decode) against both binaries' generated --help:
  # the same flags, the same defaults.
  add_test(NAME cli_readme_flags COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/cli/readme_flags_test.py
    ${CMAKE_SOURCE_DIR}/docs/17-running-models.md ${CMAKE_SOURCE_DIR}/docs/18-development.md $<TARGET_FILE:b70-serve> $<TARGET_FILE:b70-decode>)
endif()
