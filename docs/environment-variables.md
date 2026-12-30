# Environment variables

This page lists the environment variables that `b70-serve`, `b70-decode`, the tests and the scripts in `tools/` read.

None of them is needed to run the engine, which configures itself, and a command-line flag overrides the variable of the
same setting. The diagnostic and test variables are for development; leave them unset in production.

## For users

| variable | default | what it does |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | the Hugging Face cache a repo id is looked up in: `$HF_HOME/hub/models--<org>--<name>`, at the revision `refs/main` names |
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
| `B70_CHECK_SPILL` | every `l0::Kernel` creation | unset | `warn` logs any kernel whose `zeKernelGetProperties().spillMemSize` is non-zero; `error` destroys the handle and throws; property-query errors propagate; empty is the same as unset, any other value is refused |
| `B70_L0_SPIN_SYNC` | Level Zero host waits (`Fence`, `SyncEvent`, `SyncEventPool`, `CmdList`, `Queue`, `prefill::Context`) | `0` (off) | `1` polls in user space (`_mm_pause()` for 200 µs, then `std::this_thread::yield()` up to 20 ms) before falling back to blocking Level Zero host synchronization; empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_CHROME_TRACE` | `b70-decode`, `b70-serve`, `b70-mistral5` and `prefill::Context` | unset | output `.json` file path: writes a Chromium Trace Event JSON waterfall with hardware-timestamped GPU compute/copy kernels (`zeDeviceGetGlobalTimestamps`), CPU AVX-512 worker lanes, NVMe `io_uring` O_DIRECT spans, handoff flow arrows and tok/s counters for Mistral 5 Nano and one-card/`tp` Qwen4. Qwen3-8B and Goedel-8B record GPU launches for single and batched decode. Load in Chrome DevTools Performance (`Load profile...`) or Perfetto UI. Compare busy times, idle gaps and three-way overlap with `tools/bench/chrome_trace_analyze.py before.json --compare after.json` |
| `B70_CHROME_TRACE_MAX_EVENTS` | `common::chrome_trace` (when `B70_CHROME_TRACE` is set) | `300000` | maximum buffered trace events before excess events are dropped and counted in `metadata.dropped`; `0` removes the cap |
| `B70_CHROME_TRACE_DEVTOOLS` | `common::chrome_trace` (when `B70_CHROME_TRACE` is set) | `1` | `0` disables mirrored `blink.user_timing` DevTools custom track entries for smaller Perfetto-only JSON files |
| `B70_PREFILL_PROFILE` | the prompt pass | off | `1` times each phase of the prompt pass, `2` also names the kernel of every launch, `3` adds each launch's grid. `b70-decode --bench --prefill-length` prints the table on stderr. It adds a host wait per phase; under `--parallel tp` it adds none and prints each card's kernels and idle time. d1-Omni-2B reads `2` only |
| `B70_BENCH_IDS` | `b70-decode --bench` | the built-in 42 ids, repeated | a file of token ids: the bench's prompt, repeated to its length. A real text routes to more distinct experts than the repeated ids |
| `B70_Q4_PROFILE` | `b70-decode --bench`, Qwen4-35B-A3B and Qwen3.8-Flash-Next | off | a number R: after the bench, print each launch's mean device time over R replays |
| `B70_STEP_LOG` | `b70-serve` | off | `1` prints one line on stderr per scheduler round: the time, rows and requests of the prompt call, the time and requests of the decode step, and the time of the admissions. A second line splits each decode round, from the end of the one before to its own end, into parts in ms that add up to it: `grants` and `prompt` (admissions, the prompt call), `choose` (each request's draft count, its pages), the draft call and the verify call (`build` on the host, `submit`, `wait` for the cards, `read` what came back, with the number of waits; the verify's `rows` is the time its lists wait for n-gram rows from the drive), `accept`, `commit`, `streams` (the tokens through each request's text and tool-call rules), `ends` (finished requests) and `rest`. A draft and verify submitted together count as the verify. Under `--parallel replica` each card has its own rounds, and with no drafter or lookup one round covers both |
| `B70_MOE_COUNTS` | the prompt pass of Qwen4-35B-A3B and Qwen3.8-Flash-Next | off | a file: the number of rows each expert received, appended after each prompt call. `tools/probe/moe_routing.py <file>` summarises it |
| `B70_Q4_LOAD_HASH` | the loader, Qwen models | off | `1` prints a hash of every loaded buffer, read back from the card. It adds up to a minute to the load |
| `B70_PF_GDN_DUMP` | the prompt pass | off | a directory that receives the inputs of three delta-net calls |
| `B70_GIT_SHA` | `b70-decode --bench` | `unknown` | the commit printed in the bench row |

## Engine settings for development

Each variable replaces a choice the engine makes itself.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_DECODE_PER_SLICE` | `b70-serve`, Qwen4 single-card and `tp` with layer slicing enabled | `1` | Run up to 1–8 decode rounds per layer boundary where prefill yields. More rounds advance active streams sooner at the cost of a longer wait for the incoming prompt. Empty means one round. The pass resumes early if no request can advance |
| `B70_PREFILL_LAYER_SLICE` | `b70-serve`, Qwen4 single-card and `tp` prompt passes | `0` (off) | integer `0..255` validated at engine load (empty is the same as unset; any other value is refused): when `0 < N < layers` and another request is actively decoding, drains the prefill list every `N` layers and yields to run `decode_round()` while keeping full pass width in `pack_pass()` |
| `B70_PREFIX_SECOND_CHANCE` | `b70-serve`, host prefix cache | `0` (off) | With `1`, when the oldest eligible leaf is a restored snapshot, refresh it once and evict the oldest eligible leaf without that protection. If all candidates are protected, evict the oldest. Useful for shared prompts interspersed with unrelated requests. A recent one-off session may be evicted sooner |
| `B70_PREFIX_SUB_BLOCK` | `b70-serve`, Qwen4 prompt passes with `--prefix-cache` | `0` (off) | sub-block snapshot stride inside the final partial prefix-cache block (e.g. `512` captures up to 4 mid-pass shadows inside one 2048-row block); empty is the same as unset, must be `0` or a positive multiple of `64` (any other value is refused); takes effect where it strictly divides the model's prefix block size |
| `B70_M5_RAM_PROFILE` | Mistral 5 Nano | unset | Preload host experts by frequency in a previous workload saved with `b70-mistral5 --dump-profile <file>`. The general profile breaks ties and still determines GPU placement. Use a separate file from the general profile. An unrelated workload can increase misses. A missing or short file fails the load |
| `B70_M5_VRAM_RESERVE_MIB` | Mistral 5 Nano | `384` | VRAM safety reserve in MiB (`128`..`4096`) kept above Level Zero's reported device memory |
| `B70_M5_DYNAMIC_VRAM` | Mistral 5 Nano | `1` (on) | `0` disables online dynamic VRAM hot-expert caching and full-duplex VRAM↔RAM expert swaps on the copy engine |
| `B70_M5_DRAFT_VRAM_SLOTS` | Mistral 5 Nano (with MTP & dynamic VRAM) | `32` | Number of dynamic VRAM expert slots (`0`..`512`) reserved for the MTP draft MoE layer |
| `B70_M5_PROMO_COLD` | Mistral 5 Nano (dynamic VRAM) | `1` | Minimum recent hit threshold (`1`..`16`) to promote a host expert into a cold VRAM slot |
| `B70_M5_PROMO_MARGIN` | Mistral 5 Nano (dynamic VRAM) | `2` | Minimum score margin (`1`..`32`) required to evict an active VRAM expert in favor of a hotter host expert |
| `B70_M5_PROMO_COPIES` | Mistral 5 Nano (dynamic VRAM) | `10` | Maximum target expert VRAM↔RAM swaps queued during an `lm_head` window |
| `B70_M5_PROMO_DRAFT_COPIES` | Mistral 5 Nano (dynamic VRAM) | `2` | Maximum MTP draft expert swaps queued per promotion window |
| `B70_Q4_PROFILE_PATH` | Qwen4 MoE and Flash-Next (whole model, `experts > 0`) | unset | read this routing profile instead of the snapshot sidecar (`expert-profile.safetensors` or `<snapshot>-expert-profile.safetensors`). A missing explicit path fails the load; ignored for dense models |
| `B70_Q4_LEND` | Qwen4 MoE and Flash-Next | unset | `frequency` ranks spare slots across each device's layers by routing count when a profile is available (any other non-empty value is refused). This does not change the permanent allocation. See [the B580 measurements](qwen4-b580.md) |
| `B70_Q4_NONUNIFORM` | Qwen4 MoE and Flash-Next (with a routing profile) | `0` (off) | `1` allocates permanent VRAM expert counts non-uniformly across layers by normalized routing probability while keeping the total permanent plus prefill-ring VRAM budget within the card's plan; empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_Q4_DYNAMIC_LEND` | Qwen4 MoE and Flash-Next | `0` (off) | `1` enables two-tier dynamic expert placement with decode-route feedback: retargets reclaimed scratch slots globally each prompt pass and performs bounded in-place same-layer permanent VRAM <-> host-mirror BCS swaps (skipped on layers whose host mirror is shared across sibling engines); empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_Q4_DYNAMIC_LRU` | Qwen4 MoE and Flash-Next (with `B70_Q4_DYNAMIC_LEND=1`) | `1` when dynamic lend is on | `0` disables permanent VRAM <-> host-mirror L2 swaps while keeping fast L1 scratch retargeting; empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_Q4_DECODE_PROMOTE` | Qwen4 MoE and Flash-Next | `0` (off) | integer `0..64` (`1` selects the 8-row window, `2..64` sets the decode-row window explicitly; empty is the same as unset; any other value is refused): observes decode routing between zero-sync steps, tracks prompt domain-shift churn, protects cross-domain kept L1 anchor slots, detaches cold L1 scratch victims only when expected saved misses over the stability-adjusted horizon exceed transfer cost, submits bounded asynchronous BCS copies, and publishes the updated expert table once the copy lands |
| `B70_Q4_LEND_STATS` | Qwen4 MoE and Flash-Next | `0` (off) | `1` prints one summary line on engine shutdown with dynamic retargets, L2 swaps, decode-promotion batches/experts/shifts, and observed decode expert hit rate; empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_Q4_SMALL_BATCH` | Qwen4 MoE and Flash-Next | unset | if present, submit 32 MiB instead of 96 MiB per asynchronous scratch refill batch, rounded up to a whole block |
| `B70_Q4_TRACE` | one-card Qwen4 MoE and Flash-Next | unset | append live expert IDs and host flags after each decode or verify fence. Includes load-time probes. Use a private file and exclude traced runs from timings |
| `B70_DUMP_ROUTES` | Qwen4 MoE and Flash-Next plain `b70-decode` on one card | unset | overwrite this file with the decode route counts, one uint32 per layer and expert in layer order. The readbacks affect timings |
| `B70_Q4_LOGITS` | Qwen4 MoE and Flash-Next plain `b70-decode` on one card | unset | write each generated step's next-token logits as a raw FP32 vocabulary row in a new file. Timing includes the readback |
| `B70_BF16_PCI_PCT` | Qwen3.8-27B (`b70-serve --stream-bf16 auto`) | `23` (AVX-512), `0` otherwise | percentage (`0`..`40`) of host-RAM budget pinned as `HostPci` buffers for concurrent async PCIe + GPU GEMV overlap |
| `B70_BF16_PROFILE` | Qwen3.8-27B (`b70-serve --stream-bf16 auto`) | unset | `1` synchronizes and prints per-pass GPU/CPU/NVMe streaming breakdown on stderr; leave unset for timed runs |
| `B70_CONFIDENCE_CUT` | `b70-serve` with DFlash 2: Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Muse Glimmer 1.5 (`b70-decode` too) | on | `on` or `off`: verify only the drafts whose expected gain covers their cost. The output is the same either way |
| `B70_SPEC_LOOKUP_ROWS` | prompt lookup with MTP on one card | `64` | `16`, `32` or `64`: the most rows one verify step may use for a copied run |
| `B70_DFLASH_TREE` | `b70-serve` and `b70-decode` with Muse Glimmer 1.5; `b70-serve` with Qwen3.8-27B and DFlash 2; `b70-decode --spec dflash` with DSpine on one card | on where the build has the kernels | `off` verifies a chain of drafts instead of a tree. The output is the same either way |
| `B70_ROUND_WAYS` | `b70-serve` with a DFlash 2 drafter and several requests at once | off | `on`: the server times its own rounds and takes, at each number of requests, the faster way to draft them (the next draft behind the verify, whole blocks, the confidence cut, the deal by the lists' prices alone), starting from the model's rules, and prices its steps at what they take. The output is the same either way |
| `B70_FP32_OPS` | `--prefill-backend l0-int8` | per model | which operands of the int8 prompt pass are quantised from fp32 values: `all`, `none`, or a comma list of the names in `src/runtime/prefill/fp32_operands.h` |
| `B70_TP_I8_SUMS` | the prompt pass on two cards (`tp`) | per model: int8 rows on Qwen4-35B-A3B and Inkling 2 Mini with `--prefill-backend l0-int8` | how the two cards' partial results cross: `1` as int8 rows, `0` as bf16 rows |
| `B70_Q4_RESIDENT` | Qwen3.8-Flash-Next | the planner's choice | where the routed experts are placed: `all`, `none`, `random:<fraction>:<seed>` or `adversarial`, which puts the most used experts in host memory. The output is the same for every placement |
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

The path of the checkpoint a test loads is a CMake option (`-DB70_TEST_SNAPSHOT`). A tie tolerance is how close two
candidates' scores may be before a test treats the choice between them as undetermined.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_LONGCTX_TESTS` | `mtp_verify_{32k,128k}_test`, `mtp_gpu_{32k,128k}_test` | skipped | `1` runs the long-context tests |
| `B70_Q4_TIE_TOL`, `B70_Q4_SEL_TOL` | `qwen4exp_golden_test`, `qwen4exp_partial_test` | `1e-3` | the tie tolerances of the expert routing and of the sparse attention's block selection |
| `B70_Q4_EXPERT_CHECK` | `qwen4exp_tier_synth_test` | on | `off` skips the check of the expert blocks after loading |
| `B70_SNAPSHOT_DIR` | `template_test`, `prompt_order_test` | Qwen3.8-27B's snapshot | the snapshot whose chat template is rendered |
| `B70_Q4EXP_TOKENIZER_JSON`, `B70_INKLING2_TOKENIZER_JSON`, `B70_MUSE15_TOKENIZER_JSON` | the Qwen3.8-Flash-Next, Inkling 2 Mini and Muse Glimmer 1.5 tokenizer tests | the snapshot's file | the `tokenizer.json` to test |
| `B70_DUMP_FORCED`, `B70_FORCED_JUDGE`, `B70_FORCED_BF16` | the fp32 judge (`tests/golden/forced_judge.h`, `tests/server/spec_judge.h`) | unset | directories: where forced-token runs are written, the fp32 references, and the bf16 references ([14-golden-gate.md](14-golden-gate.md)) |
| `B70_MTP_JUDGE` | `mtp_head_test` | unset | the directory of the MTP head's fp32 references |
| `B70_SERVE_ARGS`, `B70_SERVE_WAIT_S`, `B70_SERVE_CLIENTS`, `B70_SERVE_DECODE_AFTER` | `golden_server_test` | unset, `300`, unset, unset | more `b70-serve` arguments; the seconds to wait for the server; the number of clients that send every prompt at once; `1` to compare the responses with `b70-decode` after the server stops |
| `B70_SPLIT_VERBOSE`, `B70_SPLIT_REFS` | `prefill_split_test` | unset | print the worst row per layer of each split; the fp32 and bf16 reference files, separated by a comma |
| `B70_TP_LAUNCHES` | `tp_dflash_test cost` | unset | print every launch's median time on each card |
| `B70_COPY_PINNED_*`, `B70_COPY_STRESS*` | `copy_test` | unset | sizes and durations of the pinned-memory and copy-engine stress runs, started by hand |
