# Environment variables

This page lists the environment variables that `b70-serve`, `b70-decode`, the tests and the scripts in `tools/` read.

None of them is needed to run the engine, which configures itself, and a command-line flag overrides the variable of the
same setting. The diagnostic and test variables are for development; leave them unset in production.

## For users

| variable | default | what it does |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | the Hugging Face cache a repo id is looked up in: `$HF_HOME/hub/models--<org>--<name>`, at the revision `refs/main` names |
| `B70_REASONING_MEMORY` | off | `1` lets OpenAI chat requests restore stripped reasoning and tool argument order on formats that accept reasoning token IDs. The process keeps up to 512 turns with a 16 MiB accounting limit. Requests sharing an API key name share this memory. Without authentication all clients share it. Use only with trusted clients. Disabled with `--deterministic` |
| `B70_API_KEY` | no key | `b70-serve`'s `--api-key` when the flag is not given, so that the key stays out of the process list. The Helm chart sets it from the Secret named by `apiKeySecret`. An empty value is the same as unset |
| `B70_API_KEYS_FILE` | no file | `b70-serve`'s `--api-keys` when the flag is not given: the file of named keys, their hashes and limits. The Helm chart mounts it from the Secret named by `apiKeysSecret`. Refused together with `B70_API_KEY` or `--api-key`. An empty value is the same as unset |
| `ZE_AFFINITY_MASK` | every card | read by the Level Zero driver: the cards the process sees. With `ZE_AFFINITY_MASK=1` it sees only the second card, as device 0 |
| `B70_HOST_MARGIN_GB` | `16` | Qwen4-35B-A3B and Qwen3.8-Flash-Next: the host memory in GiB, from 1 to 64, that stays free when the n-gram table, the host experts and the prefix cache are pinned. A host with 64 GB that runs Qwen4-35B-A3B with `--n-gram-location ram` may need a lower value, such as 4 |
| `B70_LOOP_GUARD` | `on` | `off` turns the [repetition guard](#the-repetition-guard) of `b70-serve` off |
| `B70_KV_CACHE` | `bf16` | the default of `--kv-cache`: `bf16` or `int8` |
| `XDG_CACHE_HOME` | `~/.cache` | the cache directory. `b70/session-lookup/` under it holds the session recordings (`--session-record`, `--session-lookup`), and `b70/` the record of the n-gram table's check |
| `XDG_RUNTIME_DIR` | `/tmp` | where `--vision-sidecar on` makes the private directory of the daemon's socket |
| `XDG_STATE_HOME` | `~/.local/state` | the state directory. `b70/thinking/` under it holds the signature key and the ids of the signed thinking blocks of `/v1/messages`. With `--prefix-cache-disk DIR` they are in `DIR/thinking` |

A variable with a value outside its list or range is refused at start.

### The repetition guard

`b70-serve` stops a chat request that repeats itself:

- **Exact repetition.** The same 16 to 256 tokens three times in a row.
- **Repeated sentences, in the reasoning only.** Three different sentences, each written three times within the last 1,500
  tokens. With speculative decoding two sentences are enough when 90 % of the drafts of the last 256 tokens were accepted.

Inside the reasoning the server closes the reasoning and the model goes on to answer. In the answer the request ends with
`finish_reason` `length`. The guard never acts inside a tool call or a fenced code block, nor on a request with
`ignore_eos`. Each case writes one log line that starts with `loop guard:`.

## Diagnostics

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_CHROME_TRACE` | `b70-decode`, `b70-serve` | unset | write CPU spans to this Chrome Trace Event JSON file on clean shutdown. `b70-decode --profile` adds per-card GPU kernel timestamps. Open the file in Perfetto or Chrome DevTools |
| `B70_CHROME_TRACE_MAX_EVENTS` | trace recorder | `300000` | cap the number of events held in memory. The output reports dropped events. Set to `0` for no cap |
| `B70_CHROME_TRACE_DEVTOOLS` | trace recorder | `1` | set to `0` to omit mirrored Chrome custom tracks for a smaller Perfetto file |
| `B70_PREFILL_PROFILE` | the prompt pass, and d1-Omni-2B's audio encoder in `b70-decode --bench` | off | `1` prints the time of each phase, `2` that of every launch with its kernel's name, `3` adds the launch's grid. `b70-decode --profile` times a decode step too ([18-development.md](18-development.md#profiling)) |
| `B70_BENCH_IDS` | `b70-decode --bench` | the built-in 42 ids, repeated | a file of token ids: the bench's prompt, repeated to its length. A real text routes to more distinct experts than the repeated ids |
| `B70_STEP_LOG` | `b70-serve` | off | `1` prints one line on stderr per round of a copy: its time, the requests that write and the prompt rows read and for how many requests, the time since the round before, the host's time, and by part of the round the host's time and, behind a `+`, its wait for the cards (rest, prompt call, open: the waiting draft let go, offer: the drafts read, cut, ask: the next draft planned, step: the verify, accept, keep, learn), the draft passes, those made again, the tree nodes scored and the lists recorded; and one line per admission with the time of its parts |
| `B70_MOE_COUNTS` | the prompt pass of Qwen4-35B-A3B and Qwen3.8-Flash-Next | off | a file: the number of rows each expert received, appended after each prompt call. `tools/probe/moe_routing.py <file>` summarises it |
| `B70_LOAD_HASH` | the loader | off | `1` prints a checksum for each card of what the loaded buffers hold, read back from it. It adds up to a minute to the load |
| `B70_MEMORY_CHECK` | every program that runs a model | off | card memory that is written once - weights, the tables made at the start, experts copied to a card - is read back and compared with what was written: `end` when the program ends, a number such as `32` behind every 32nd prompt call as well, `1` behind each. A difference ends the process with code 1 and a line that names the buffer, the place in it and the prompt calls it was damaged between. A check reads everything the cards hold of it, about 4 seconds for Qwen3.8-Flash-Next's 53 GB on two cards, and one line gives its cost; the start takes one more |
| `B70_PF_GDN_DUMP` | the prompt pass | off | a directory that receives the inputs of three delta-net calls |
| `B70_GIT_SHA` | `b70-decode --bench` | `unknown` | the commit printed in the bench row |

## Engine settings for development

Each variable replaces a choice the engine makes itself.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_FP32_OPS` | `--prefill-backend l0-int8` | per model | which operands of the int8 prompt pass are quantised from fp32 values: `all`, `none`, or a comma list of the names in `src/mqb/prefill/fp32_operands.h` |
| `B70_TP_I8_SUMS` | the prompt pass on two cards (`tp`) | per model: int8 rows on Qwen4-35B-A3B, Inkling 2 Mini and Muse Glimmer 1.5 with `--prefill-backend l0-int8` | how the two cards' partial results cross: `1` as int8 rows, `0` as bf16 rows |
| `B70_EXPERTS_RESIDENT` | Qwen3.8-Flash-Next | the planner's choice | where the routed experts are placed: `all`, `none`, `random:<fraction>:<seed>` or `adversarial`, which puts the most used experts in host memory. The output is the same for every placement |
| `B70_CPU_EXPERTS_AVX2` | experts computed on the CPU | off | `1` uses the AVX2 code path on a CPU with AVX-512 |
| `B70_REQUIRE_GPU_LOCK` | every program that opens a card | off | for machines on which GPU jobs share a lock: opening a card fails unless `B70_GPU_LOCK_HELD` is set too, which the lock's wrapper does |

## Scripts in `tools/`

The quantisation scripts are in the
[quantizer repository](https://github.com/urakozz/intel-arc-inference-server-quantizer).

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_DATA` | tests (at configure time), `tools/ocloc_cache.py`, `tools/oracle`, `tools/toolcall`, the quantizer's `tools/quantize/*.sh` | unset | the root of the reference data: reference outputs under `oracle-out/<model>/<set>/`, captures under `logs/` and `scratch/`, and quantised checkpoints. Without it the tests that need the data are skipped and the quantisation scripts stop |
| `ORACLE_MODEL` or `ORACLE_SNAP`, `ORACLE_THREADS`, `ORACLE_IMAGE`, `ORACLE_MEMORY`, `HF_CACHE`, `REPO_DIR` | `tools/oracle/run_in_container.sh`, `golden.sh`, `check.sh` | Qwen3.8-27B in the Hugging Face cache, all threads, the script's image, `64g`, `~/.cache/huggingface`, this tree | the reference run: the checkpoint (a cache directory, or a snapshot path, which wins), the CPU threads, the container image, its memory limit and the two mounts. `golden.sh` also reads `OUT_DIR`, `IDS_DIR` and `PROMPTS` |
| `B70_GPU_LOCK` | `tools/oracle/run_in_container.sh` | unset | a lock file that GPU jobs hold: a reference run above the 64 GB limit takes it exclusively |
| `B70_CPU_LOCK` | the quantizer's `tools/quantize/*.sh` | unset | a lock file that lets one CPU model job run at a time |
| `B70_CARD_RUN` | the quantizer's `tools/quantize/*.sh` | unset | a wrapper for GPU jobs, called as `<wrapper> <card> -- <command>`. Without it the job runs with `ZE_AFFINITY_MASK=<card>` |
| `B70_OCLOC_CACHE`, `B70_OCLOC_CACHE_DIR`, `B70_TRASH_DIR` | `tools/ocloc_cache.py` | `1`, `$B70_DATA/cache/ocloc` or `~/.cache/b70-ocloc`, `$B70_DATA/trash/<date>` | the cache of compiled kernels: `B70_OCLOC_CACHE=0` turns it off, `B70_OCLOC_CACHE_DIR` moves it, and `--prune` moves old entries to `B70_TRASH_DIR` |
| `B70_TRACE_DIR`, `B70_TEST_NAME` | `tools/test_launcher.sh` | unset | run each test under `strace` and keep its trace, environment and working directory in the directory, under the test's name |
| `B70_DECODE` | `tools/toolcall/engine_generate.sh` | `build/src/cli/b70-decode` | the `b70-decode` binary to run |
| `B70_SIM_I8_X`, `B70_SIM_I8_W`, `B70_SIM_I8_X_MOE`, `B70_SIM_I8_W_MOE` | `tools/oracle/int8_sim.py` | `tok`, `col`, the first two's values | how the int8 simulation scales activations and weights |

## Tests

The path of the checkpoint a test loads is a CMake option (`-DB70_TEST_SNAPSHOT`).

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_Q4_EXPERT_CHECK` | the load of Qwen4-35B-A3B and Qwen3.8-Flash-Next, in `qwen4_family_test` | on | `off` skips the check of the expert blocks after loading |
| `B70_SNAPSHOT_DIR` | `template_test`, `prompt_order_test` | Qwen3.8-27B's snapshot | the snapshot whose chat template is rendered |
| `B70_Q4EXP_TOKENIZER_JSON`, `B70_INKLING2_TOKENIZER_JSON`, `B70_MUSE15_TOKENIZER_JSON` | the Qwen3.8-Flash-Next, Inkling 2 Mini and Muse Glimmer 1.5 tokenizer tests | the snapshot's file | the `tokenizer.json` to test |
| `B70_DUMP_FORCED`, `B70_FORCED_JUDGE`, `B70_FORCED_BF16` | the fp32 judge (`tests/golden/forced_judge.h`) | unset | directories: where forced-token runs are written, the fp32 references, and the bf16 references ([14-golden-gate.md](14-golden-gate.md)) |
| `B70_SERVE_ARGS`, `B70_SERVE_WAIT_S`, `B70_SERVE_CLIENTS`, `B70_SERVE_DECODE_AFTER` | `golden_server_test` | unset, `300`, unset, unset | more `b70-serve` arguments; the seconds to wait for the server; the number of clients that send every prompt at once; `1` to compare the responses with `b70-decode` after the server stops |
| `B70_COPY_PINNED_*`, `B70_COPY_STRESS*` | `copy_test` | unset | sizes and durations of the pinned-memory and copy-engine stress runs, started by hand |
