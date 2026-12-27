# --- b70-decode's host-side rejections ---------------------------------------
# The product binary had no automated test at all. These are the argument
# rejections that short-circuit BEFORE `l0::Context` is constructed
# (src/cli/b70_decode.cc: the parse loop, the mode checks, then `read_ids`) - so
# they need neither a GPU nor the 19 GB checkpoint, and they carry no label:
# they belong in the plain suite that runs everywhere.
#
# Each case runs the real binary and requires **exit 1**, the code `main`'s
# catch-all returns. `WILL_FAIL TRUE` would have been shorter and wrong: it
# accepts *any* non-zero status, and a segfault is non-zero, so a CLI that
# crashed on a bad flag would pass it. The `sh -c` wrapper pins the exact
# number, so exit 0, exit 2 and a signal all fail.
#
# It also greps the output for the `device:` line the CLI prints immediately
# after `l0::Context` is built. That is the guard on this block's own premise:
# if one of these rejections ever moved to after the device is opened it would
# still exit 1 (a bogus model path throws in the loader), the test would still
# pass, and it would silently have stopped testing what it says it tests.
# `EXPECT <substring>` pins WHICH rejection fired. Without it a case only
# asserts "exit 1 before the device", which every unknown flag satisfies too -
# so a test for a flag the parser does not know yet passes for the wrong reason
# and keeps passing if the feature is deleted. The default expectation is
# `b70-decode:`, the prefix `main`'s catch-all prints on every rejection (and
# which `usage()`'s own "b70-decode <snapshot-or-repo>" lines do not match), so
# the nine cases written before this argument existed gain a free check and
# none of them changes.
function(b70_cli_reject name)
  cmake_parse_arguments(R "" "EXPECT" "" ${ARGN})
  if(NOT R_EXPECT)
    set(R_EXPECT "b70-decode:")
  endif()
  add_test(NAME ${name} COMMAND sh -c [==[
expect=$1
shift
out=$("$@" 2>&1)
rc=$?
printf '%s\n' "$out" >&2
if [ "$rc" -ne 1 ]
then
  echo "b70_cli_reject: expected exit 1, got $rc" >&2
  exit 1
fi
if printf '%s\n' "$out" | grep -qF 'this machine requires a GPU lock before a device opens'
then
  echo "b70_cli_reject: the rejection reached device enumeration" >&2
  exit 1
fi
if ! printf '%s\n' "$out" | grep -qF -- "$expect"
then
  echo "b70_cli_reject: exit 1, but the message does not contain '$expect'" >&2
  exit 1
fi
]==] b70_cli_reject "${R_EXPECT}" $<TARGET_FILE:b70-decode> ${R_UNPARSED_ARGUMENTS})
  set_tests_properties(${name} PROPERTIES TIMEOUT 60
    ENVIRONMENT "B70_REQUIRE_GPU_LOCK=1" ENVIRONMENT_MODIFICATION "B70_GPU_LOCK_HELD=unset:")
endfunction()

# The model argument is a path that does not exist, on purpose: every case below
# must reject before anything tries to open it. The lock guard makes reaching the device a failure.
set(B70_NO_MODEL /nonexistent/b70-model)
# tests/cli/ok.ids is three ids from the bench prompt, all in vocabulary. Cases
# that are not about the file's contents use it deliberately, so that a pass
# means the flag combination was rejected and not that the file was bad.
set(B70_OK_IDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/ok.ids)
# tests/cli/oov.ids is one legal id followed by 248320 - `Qwen35::kVocab`
# exactly, the first row `read_ids` rejects (rows [kVocabUsed, kVocab) are
# legitimate; beyond kVocab embed_gather would read past the allocation).
set(B70_OOV_IDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/oov.ids)

# The flag parser's own refusals, and every flag accepted (the run gets past the parser to the model, which does not
# exist) - pinned before the flags became one struct (src/cli/flags.h).
b70_cli_reject(cli_reject_flag_needs_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n EXPECT "--n needs a value")
b70_cli_reject(cli_reject_flag_u32_text ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n x
  EXPECT "--n expects a non-negative integer, got 'x'")
b70_cli_reject(cli_reject_flag_u32_range ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4294967296
  EXPECT "--n is out of range: 4294967296")
b70_cli_reject(cli_reject_flag_unknown ${B70_NO_MODEL} --bogus EXPECT "unknown option '--bogus'")
b70_cli_reject(cli_reject_flag_extra ${B70_NO_MODEL} extra EXPECT "unexpected extra argument 'extra'")
b70_cli_reject(cli_reject_flag_no_model --ids ${B70_OK_IDS} --n 4 EXPECT "a snapshot directory or HF repo id is required")
b70_cli_reject(cli_reject_flag_layers_zero ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --layers 0
  EXPECT "--layers 0 would load no layer")
b70_cli_reject(cli_reject_flag_kv_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --kv-cache fp8
  EXPECT "--kv-cache / B70_KV_CACHE fp8: expected bf16 or int8")
b70_cli_reject(cli_reject_flag_parallel_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel 3
  EXPECT "--parallel expects auto, 1, tp, replica or replica-tp, got '3'")
b70_cli_reject(cli_reject_flag_parallel_pp_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --parallel pp
  EXPECT "--parallel pp was removed - use tp, replica or replica-tp")
b70_cli_reject(cli_accept_flags_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --prefill --max-len auto --kv-cache bf16
  --parallel 1 --spec off --prefill-chunk 256 --prefill-backend l0 EXPECT "not a directory and not an <org>/<name> repo id")
b70_cli_reject(cli_accept_flags_bench ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64 --prefill-chunk 64
  --prefill-backend l0-int8 --max-len 4096 --layers 4 EXPECT "--layers belongs to Qwen3.8-Flash-Next's")
# a --prefill-length list passes every check before the model is read, for every model (here: past them to --layers).
b70_cli_reject(cli_accept_prefill_length_list ${B70_NO_MODEL} --bench --tg 8 --prefill-length 64,128 --max-len 4096
  --layers 4 EXPECT "--layers belongs to Qwen3.8-Flash-Next's")
b70_cli_reject(cli_accept_flags_profile ${B70_NO_MODEL} --profile --depth 64 --steps 2 --repeats 1)
b70_cli_reject(cli_reject_pipeline_split_removed ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --pipeline-split 32
  EXPECT "unknown option '--pipeline-split'")
# --help: exit 0, every flag named.
add_test(NAME cli_decode_help COMMAND sh -c [==[
bin=$1
shift
out=$("$bin" --help 2>&1) || { echo "cli_decode_help: --help did not exit 0" >&2; exit 1; }
for f in "$@"; do printf '%s\n' "$out" | grep -qF -- "$f" || { echo "cli_decode_help: --help does not name $f" >&2; exit 1; }; done
]==] cli_decode_help $<TARGET_FILE:b70-decode> --ids --n --prefill --spec --spec-max --draft-model --max-len --parallel
  --layers --bench --depth --tg --prefill-length --prefill-chunk --profile --steps --repeats --kv-cache
  --prefill-backend)

# --ids beside --bench is one run of each on one load: accepted (the run gets past the parser to the model).
b70_cli_reject(cli_accept_ids_and_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --bench --tg 8 --prefill-length 64
  EXPECT "not a directory and not an <org>/<name> repo id")
# "--n belongs to --ids" - --bench sizes its run with --depth and --tg.
b70_cli_reject(cli_reject_n_with_bench ${B70_NO_MODEL} --bench --n 4)
# "--depth and --tg belong to --bench" - the mirror of the case above.
b70_cli_reject(cli_reject_depth_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --depth 64)
b70_cli_reject(cli_reject_tg_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --tg 8)
# "--prefill-backend belongs to --prefill-length and --prefill".
b70_cli_reject(cli_reject_prefill_backend_with_ids ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  --prefill-backend l0 EXPECT "--prefill-backend belongs to --prefill-length and --prefill")
# "--prefill-backend expects l0 or l0-int8".
b70_cli_reject(cli_reject_prefill_backend_value ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend cuda EXPECT "--prefill-backend expects l0 or l0-int8")
# l0-int8 on a dense model runs on the int8 context - an explicit --kv-cache bf16 is refused (the missing
# model reads as dense); --turbo is gone, an unknown flag.
b70_cli_reject(cli_reject_int8_kv_bf16 ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend l0-int8 --kv-cache bf16 EXPECT "--prefill-backend l0-int8 runs on the int8 context")
b70_cli_reject(cli_reject_turbo_unknown ${B70_NO_MODEL} --bench --prefill-length 64
  --prefill-backend l0-int8 --turbo EXPECT "unknown option")
# the int8 prompt pass's startup notice - printed with l0-int8 on the dense model, not with l0. A real load (the
# model's descriptor decides), so `checkpoint`; each run must reach its "prefill backend:" line.
function(b70_int8_notice name want snapshot backend)
  add_test(NAME ${name} COMMAND sh -c [==[
want=$1
shift
out=$("$@" 2>&1)
printf '%s
' "$out" >&2
printf '%s
' "$out" | grep -q '^prefill backend: ' || { echo "b70_int8_notice: the run never reached its prefill" >&2; exit 1; }
if printf '%s
' "$out" | grep -qF 'the int8 prompt pass is on'; then got=1; else got=0; fi
[ "$got" = "$want" ] || { echo "b70_int8_notice: notice printed $got, expected $want" >&2; exit 1; }
]==] b70_int8_notice ${want} $<TARGET_FILE:b70-decode> ${snapshot} --bench --prefill-length 64 --tg 1
    --prefill-backend ${backend})
  set_tests_properties(${name} PROPERTIES LABELS checkpoint TIMEOUT 600)
endfunction()
b70_int8_notice(cli_int8_notice 1 ${B70_TEST_SNAPSHOT} l0-int8)
b70_int8_notice(cli_no_int8_notice 0 ${B70_TEST_SNAPSHOT} l0)
# "unknown option" - anything starting with '-' the parse loop does not know.
b70_cli_reject(cli_reject_unknown_flag ${B70_NO_MODEL} --bench --frobnicate)
# "a snapshot directory or HF repo id is required" - no positional argument.
b70_cli_reject(cli_reject_no_model --bench)
# "--ids needs --n" - the mode is chosen but not sized.
b70_cli_reject(cli_reject_ids_without_n ${B70_NO_MODEL} --ids ${B70_OK_IDS})
# "cannot open --ids file" - a typo'd prompt path must not cost a 13-second load.
b70_cli_reject(cli_reject_missing_ids_file ${B70_NO_MODEL} --ids /nonexistent/prompt.ids --n 4
  EXPECT "cannot open --ids file")
b70_cli_reject(cli_reject_missing_snapshot ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  EXPECT "not a directory and not an <org>/<name> repo id")
# "id 248320 is outside the vocabulary" - read_ids' bound, from the fixture.
b70_cli_reject(cli_reject_oov_id ${B70_NO_MODEL} --ids ${B70_OOV_IDS} --n 4
  EXPECT "outside the vocabulary")
# a dropped model refused at startup by its config.json's architecture (tests/cli/config_qwen35_moe) and by its
# name (a repo id that is not on the machine: nothing is resolved or downloaded first).
set(B70_DROPPED_REFUSAL "Ornith 1.5 35B-A3B is no longer supported")
b70_cli_reject(cli_reject_dropped_architecture ${CMAKE_CURRENT_SOURCE_DIR}/cli/config_qwen35_moe --ids ${B70_OK_IDS}
  --n 4 EXPECT "${B70_DROPPED_REFUSAL}")
b70_cli_reject(cli_reject_dropped_name urakozz/Ornith-1.5-35B-A3B-W4A16-AutoRound-GPTQ --ids ${B70_OK_IDS} --n 4
  EXPECT "${B70_DROPPED_REFUSAL}")
# --profile is a third mode, exclusive with the other two: it replays an
# INSTRUMENTED list (774 host-scope event signals per step), so it can never
# produce a bench row, and it sizes its own run with --depth and --steps rather
# than with --ids/--n. Both rejections are the mode check, host-side - and both
# name the message, because "exit 1 before the device" is also what an unknown
# flag does: without EXPECT these two would pass on a binary that had never
# heard of --profile.
b70_cli_reject(cli_reject_profile_and_bench ${B70_NO_MODEL} --profile --bench
  EXPECT "exactly one of --ids, --bench and --profile")
b70_cli_reject(cli_reject_profile_and_ids ${B70_NO_MODEL} --profile --ids ${B70_OK_IDS} --n 4
  EXPECT "exactly one of --ids, --bench and --profile")
# "--depth 0 would ingest nothing" - both synthetic modes measure a step at a
# context depth, and depth 0 is not one.
b70_cli_reject(cli_reject_depth_zero_bench ${B70_NO_MODEL} --bench --depth 0
  EXPECT "--depth 0 would ingest nothing")
b70_cli_reject(cli_reject_depth_zero_profile ${B70_NO_MODEL} --profile --depth 0
  EXPECT "--depth 0 would ingest nothing")
# `--repeats` is repeated-run averaging of the INSTRUMENTED replays and belongs
# to --profile alone (src/cli/b70_decode.cc). Both
# rejections are host-side and land before l0::Context, like every case above.
b70_cli_reject(cli_reject_repeats_with_bench ${B70_NO_MODEL} --bench --repeats 5
  EXPECT "--repeats belongs to --profile")
b70_cli_reject(cli_reject_repeats_zero ${B70_NO_MODEL} --profile --repeats 0
  EXPECT "--repeats 0 would profile nothing")
# `--prefill-length` / `--prefill-chunk` / `--prefill` (interfaces.md's CLI contract;
# `--pp` / `--pp-chunk` until the 2026-10-06 rename).
# These five are host-side argument validation. Each names its message: "exit 1 before the device" is
# also what an unknown flag does, and without EXPECT these cases would pass on a
# binary that had never heard of the flag.
b70_cli_reject(cli_reject_prefill_length_without_bench ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4
  --prefill-length 64 EXPECT "--prefill-length belongs to --bench")
b70_cli_reject(cli_reject_prefill_length_and_depth ${B70_NO_MODEL} --bench --prefill-length 64
  --depth 64 EXPECT "--prefill-length and --depth are exclusive")
b70_cli_reject(cli_reject_prefill_length_zero ${B70_NO_MODEL} --bench --prefill-length 0
  EXPECT "--prefill-length 0 would prefill nothing")
b70_cli_reject(cli_reject_prefill_chunk_without_length ${B70_NO_MODEL} --bench --prefill-chunk 1024
  EXPECT "--prefill-chunk belongs to --prefill-length")
b70_cli_reject(cli_reject_prefill_chunk_word ${B70_NO_MODEL} --bench --prefill-length 64 --prefill-chunk wide
  EXPECT "--prefill-chunk expects auto, 4k, 8k, 16k or a number of rows, got 'wide'")
# `--prefill` is the ids-mode equivalent of `--prefill-length`; it must not be accepted as
# an unknown flag or leak as far as l0::Context.
b70_cli_reject(cli_reject_prefill_without_ids ${B70_NO_MODEL} --bench --prefill
  EXPECT "--prefill belongs to --ids")
# --max-len is `auto` or a positive integer, parsed host-side, before the snapshot or
# the device is touched.
b70_cli_reject(cli_reject_max_len_zero ${B70_NO_MODEL} --bench --max-len 0
  EXPECT "--max-len 0 is not a model length")
b70_cli_reject(cli_reject_max_len_word ${B70_NO_MODEL} --bench --max-len big
  EXPECT "--max-len expects auto or a positive integer")
# `--spec mtp` is --ids mode's greedy speculative decoding (queue row 6's
# long-context checks without the server); parsed and placed before the device like the rest.
b70_cli_reject(cli_reject_mtp_with_bench ${B70_NO_MODEL} --bench --spec mtp
  EXPECT "--spec belongs to --ids")
b70_cli_reject(cli_reject_mtp_value ${B70_NO_MODEL} --ids ${B70_OK_IDS} --n 4 --spec mtp --spec-max 4
  EXPECT "expects 1..3")
