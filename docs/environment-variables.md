# Environment variables

This page lists what `b70-serve`, `b70-decode`, the tests and the scripts in `tools/` read from the environment. It is
a reference for people who run experiments, tests or the scripts.

You do not need any of these to run the engine. The engine configures itself, and a command-line flag always wins
over a variable. Leave the experiment switches unset to run what the tests ran.

The page has four parts:

1. the three variables a user may meet;
2. switches for experiments;
3. the scripts' settings;
4. test-only variables.

## The three a user may meet

| variable | default | what it does |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | where a model's repo id is looked up: `$HF_HOME/hub/models--<org>--<name>`, at the revision `refs/main` names. The same place `hf download` writes to |
| `B70_API_KEY` | unset: no key | `b70-serve`'s `--api-key` when the flag is not given, so the key stays out of the process list (the Helm chart's `apiKeySecret` sets it from a Secret). A request with a wrong key is refused with 401; one without a key is served. Empty is the same as unset |
| `ZE_AFFINITY_MASK` | unset: every card visible | read by the Level Zero driver, not by the engine. It hides cards from the process: `ZE_AFFINITY_MASK=1` leaves only the second card, which the engine then sees as device 0. |

## Switches for experiments: the engine

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_SPEC_LOOKUP_ROWS` | one card, MTP with prompt lookup | `64` | `16`, `32` or `64`: the widest verify list a long copied run may use. Any other value is refused |
| `B70_KV_CACHE` | both CLIs | `bf16` | the default of `--kv-cache` (`bf16` or `int8`); any other value is refused. The tests use it to run the same binaries over the int8 cache |
| `B70_CONFIDENCE_CUT` | `b70-serve`, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B with DFlash | the model's choice: on for Qwen4-35B-A3B and Flash-Next, off for Qwen3.8-27B | `on` or `off` (any other value is refused): the calibrated draft stop, which verifies the count of a request's drafts with the most expected ids per cost, and the cut of weak drafts in a step of several requests. Qwen4-35B-A3B and Flash-Next: `off` turns off the stop of every request that steps on its own (a lone request, and every Flash-Next request: its requests step one at a time) and the cut; Flash-Next has no step of several requests' rows, so `on` changes nothing there. Qwen3.8-27B: the stop of a lone request and the cut, off by default (one card, tool calls 164.6 -> 159.4 t/s with it). Off, each request verifies its policy's K; an experiment switch |
| `B70_LOOP_GUARD` | `b70-serve` | `on` | `off` turns the repetition-loop guard off; any other value but `on` is refused. On, a chat request whose output repeats the same 16 to 256 ids three times in a row is cut short: inside the model's reasoning the server writes the close of the reasoning (`\n</think>\n\n`; Inkling 2 Mini: its end-of-block marker) and the model goes on to answer, in the answer the request stops with `finish_reason` `length`; each is one line on the log (`loop guard: request ... stopped a 40-id cycle ...`). The reasoning is also closed when the model goes round a few sentences in a shifting order: three different sentences (of 20 characters and three words or more, compared without case and punctuation) each written three times within its last 1,500 tokens; with MTP or DFlash, two are enough while the drafts of its last 256 tokens were 90 % accepted, as looping text is. The log line says `... ended its thinking: 3 sentences each repeated 3 or more times ...`. In the answer only the exact cycle stops a request. Never inside a tool call or a fenced code block, and not for a request with `ignore_eos` |
| `B70_HOST_MARGIN_GB` | Qwen4-35B-A3B and Qwen3.8-Flash-Next | `16` | an integer `1..64` (GiB): the headroom kept below `MemAvailable` when the n-gram table, the host experts and the prefix cache are pinned. 16 GiB is the measured pinned cap ([13-loader.md](13-loader.md)): below it the pinning can fail. A 64 GB host running Qwen4-35B-A3B with `--n-gram-location ram` may need less, e.g. `B70_HOST_MARGIN_GB=4`. Any other value is refused
| `B70_MOE_COUNTS` | the Qwen4-35B-A3B and Qwen3.8-Flash-Next prompt pass | unset | a file: after each prompt call, every MoE block's routed experts' row counts (card 0's under `tp`) are appended to it, one record a block (layer, the walk's first position, its rows, then each expert's rows). `tools/probe/moe_routing.py <file>` turns them into the grouped GEMMs' distinct experts, tiles, work items and weight bytes. It adds one small copy a block and nothing else
| `B70_PREFILL_PROFILE` | the prompt pass | off | `1` times every phase of the prompt pass, and `b70-decode --bench --prefill-length` prints the table on stderr; `2` also names the kernel of every launch, `3` adds each launch's grid to the name. It adds a host wait per phase, so never use it for a recorded speed. d1-Omni-2B reads `2` only: its bench runs one more pass a length and prints that pass's launches by stage and kernel |
| `B70_DFLASH_TREE` | `b70-decode --spec dflash --ids`, Qwen3.8 with DSpine on one card | on | `off` verifies the chain where a round of 8 or more drafts would verify a draft tree; the ids are the same either way |
| `B70_STEP_LOG` | `b70-serve` with several requests on one card or `tp` | unset | `1` prints one line a scheduler round on stderr: the prompt call's time, rows and requests with the stall budget's fit of the card's calls (a fixed time plus a time a row), then the decode step's time and requests (`step log: <clock s> prefill <ms> ms <rows> rows of <n> requests (fit <ms> ms + <ms> a row) \| decode <ms> ms <n> requests`). Where each card runs its own prompt calls beside the step (`replica`, and Qwen4-35B-A3B / Flash-Next under `tp` with several requests), the step prints `step log: <clock s> decode <ms> ms <n> requests` and each prompt call its own `step log: <clock s> card <c> prefill <ms> ms <rows> rows of <n> requests (fit <ms> ms + <ms> a row)`. It reads the clock twice a round and nothing else; any other value is refused |
| `B70_PF_GDN_DUMP` | the prompt pass | unset | a directory: the inputs of three delta-net calls are written there for debugging. It waits on the host, so never use it in a timed run |
| `B70_GIT_SHA` | `b70-decode --bench` | `unknown` | the commit printed in the bench row. A tree copied without `.git` cannot know it, so whoever runs the bench sets it |
| `XDG_CACHE_HOME` | `--session-record`, `--session-lookup`, the n-gram table check | `~/.cache` | the cache directory: the session recordings (`b70/session-lookup/`) and the n-gram table's check record (`b70/`) live under it |
| `XDG_STATE_HOME` | `b70-serve` without `--prefix-cache-disk` | `~/.local/state` | the state directory: `/v1/messages`' thinking-signature key and the ids of the signed blocks live in `b70/thinking/` under it (with `--prefix-cache-disk DIR`, in `DIR/thinking`) |
| `B70_EXTRA_KERNELS` | every load of a compiled kernel | unset | `0` loads each variant's own binary even where the build also made an extra form of it (`extra_<variant>.bin`, from a `kernels-extra/` folder in the tree): to run and time the public kernels in a tree that has extra forms |
| `B70_FP32_OPS` | engine load, `--prefill-backend l0-int8` | unset | a comma list of the int8 prompt pass's operands quantised from fp32 in the producer's epilogue (`q4_mixer_x`, `q4_expert_x`, `q4_head`, `q4_gate`, `q4_expert_h`, `q4_int3`, `ink_mix`, `ink_ctrl`, `ink_wo`, `q38_down`), `all` or `none`; it replaces each model's and mode's own set for the run. Unset, each model runs the set its f32 judge chose |
| `B70_REQUIRE_GPU_LOCK` | both CLIs | unset | set on a machine whose card jobs must hold a lock: opening a card then fails unless `B70_GPU_LOCK_HELD` is also set (the lock helper sets it for the command it runs) |
| `B70_DECODE_PER_SLICE` | `b70-serve`, Qwen4 single-card and `tp` with layer slicing enabled | `1` | Run up to 1–8 decode rounds per layer boundary where prefill yields. More rounds advance active streams sooner at the cost of a longer wait for the incoming prompt. Empty means one round. The pass resumes early if no request can advance |
| `B70_PREFILL_LAYER_SLICE` | `b70-serve`, Qwen4 single-card and `tp` prompt passes | `0` (off) | integer `0..255` validated at engine load (empty is the same as unset; any other value is refused): when `0 < N < layers` and another request is actively decoding, drains the prefill list every `N` layers and yields to run `decode_round()` while keeping full pass width in `pack_pass()` |
| `B70_PREFIX_SECOND_CHANCE` | `b70-serve`, host prefix cache | `0` (off) | With `1`, when the oldest eligible leaf is a restored snapshot, refresh it once and evict the oldest eligible leaf without that protection. If all candidates are protected, evict the oldest. Useful for shared prompts interspersed with unrelated requests. A recent one-off session may be evicted sooner |
| `B70_PREFIX_SUB_BLOCK` | `b70-serve`, Qwen4 prompt passes with `--prefix-cache` | `0` (off) | sub-block snapshot stride inside the final partial prefix-cache block (e.g. `512` captures up to 4 mid-pass shadows inside one 2048-row block); empty is the same as unset, must be `0` or a positive multiple of `64` (any other value is refused); takes effect where it strictly divides the model's prefix block size |
| `B70_CHECK_SPILL` | every `l0::Kernel` creation | unset | `warn` logs any kernel whose `zeKernelGetProperties().spillMemSize` is non-zero; `error` destroys the handle and throws; property-query errors propagate; empty is the same as unset, any other value is refused |
| `B70_L0_SPIN_SYNC` | Level Zero host waits (`Fence`, `SyncEvent`, `SyncEventPool`, `CmdList`, `Queue`, `prefill::Context`) | `0` (off) | `1` polls in user space (`_mm_pause()` for 200 µs, then `std::this_thread::yield()` up to 20 ms) before falling back to blocking Level Zero host synchronization; empty is the same as unset, any other value than `0` or `1` is refused |
| `B70_CHROME_TRACE` | `b70-decode`, `b70-serve`, `b70-mistral5` and `prefill::Context` | unset | output `.json` file path: writes a Chromium Trace Event JSON waterfall with hardware-timestamped GPU compute/copy kernels (`zeDeviceGetGlobalTimestamps`), CPU AVX-512 worker lanes, NVMe `io_uring` O_DIRECT spans, handoff flow arrows and tok/s counters for Mistral 5 Nano and one-card/`tp` Qwen4. Qwen3-8B and Goedel-8B record GPU launches for single and batched decode. Load in Chrome DevTools Performance (`Load profile...`) or Perfetto UI. Compare busy times, idle gaps and three-way overlap with `tools/bench/chrome_trace_analyze.py before.json --compare after.json` |
| `B70_CHROME_TRACE_MAX_EVENTS` | `common::chrome_trace` (when `B70_CHROME_TRACE` is set) | `300000` | maximum buffered trace events before excess events are dropped and counted in `metadata.dropped`; `0` removes the cap |
| `B70_CHROME_TRACE_DEVTOOLS` | `common::chrome_trace` (when `B70_CHROME_TRACE` is set) | `1` | `0` disables mirrored `blink.user_timing` DevTools custom track entries for smaller Perfetto-only JSON files |

## Switches for experiments: single models

Each of these selects a measured alternative form of one model's kernels. The default is what the tests ran. Any
value not listed is refused.

| variable | model | default | what it does |
|---|---|---|---|
| `B70_M5_RAM_PROFILE` | Mistral 5 Nano | unset | Preload host experts by frequency in a previous workload saved with `b70-mistral5 --dump-profile <file>`. The general profile breaks ties and still determines GPU placement. Use a separate file from the general profile. An unrelated workload can increase misses. A missing or short file fails the load |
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
| `B70_Q4_RESIDENT` | Qwen3.8-Flash-Next (any load) | unset | a test placement of the routed experts: `all`, `none`, `random:<f>:<seed>` or `adversarial` (the profile's most-routed experts in host memory). Unset, the planner fills VRAM from the routing profile. Placement never changes the output (tested byte for byte) |
| `B70_Q4_LOAD_HASH` | Qwen3.8-Flash-Next, Qwen3.8 (any load) | unset | `1` prints one line of hashes of every loaded buffer (each card's weights read back; Flash-Next's host experts and PLE table) after the load, for comparing two loader versions byte for byte. Adds up to a minute |
| `B70_CPU_EXPERTS_AVX2` | Qwen3.8-Flash-Next (host-RAM experts computed on the CPU) | unset | `1` uses the AVX2 kernel even on a CPU with AVX-512; the startup line then says `AVX2 (forced)`. The AVX-512 kernel has not yet been tested; if output looks wrong (garbage, wrong tokens), please report it and set `B70_CPU_EXPERTS_AVX2=1` to use the AVX2 kernel |
| `B70_Q4_PROFILE` | Qwen3.8-Flash-Next (`b70-decode --bench`) | unset | `R`: after the bench, print each launch's mean device time over R profiled replays. For probes |
| `B70_BF16_PCI_PCT` | Qwen3.8-27B (`b70-serve --stream-bf16 auto`) | `23` (AVX-512), `0` otherwise | percentage (`0`..`40`) of host-RAM budget pinned as `HostPci` buffers for concurrent async PCIe + GPU GEMV overlap |
| `B70_BF16_PROFILE` | Qwen3.8-27B (`b70-serve --stream-bf16 auto`) | unset | `1` synchronizes and prints per-pass GPU/CPU/NVMe streaming breakdown on stderr; leave unset for timed runs |

## The scripts in `tools/`

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_DATA` | tests (at configure time), `tools/ocloc_cache.py`, `tools/quantize/*.sh`, `tools/oracle`, `tools/toolcall` | unset | the root of the reference data some tests and tools read: the CPU reference sets under `oracle-out/<model>/<set>/` (`tools/oracle/README.md`), captures under `logs/` and `scratch/`, quantize output and logs. Unset, those tests skip (exit 77) and the quantize scripts stop and ask for it. It also places the ocloc cache at `$B70_DATA/cache/ocloc`, else `~/.cache/b70-ocloc`, and `qwen4exp_tp_prefill_test`'s weights cache (`--weights-cache`) at `$B70_DATA/cache/weights` |
| `ORACLE_MODEL` / `ORACLE_SNAP`, `ORACLE_THREADS`, `ORACLE_IMAGE`, `ORACLE_MEMORY`, `HF_CACHE`, `REPO_DIR` | `tools/oracle/run_in_container.sh` and the scripts that call it (`golden.sh`, `check.sh`) | Qwen3.8 in the HF cache, all threads, the script's reference image, `64g`, `~/.cache/huggingface`, this tree | the CPU reference's checkpoint (a repo directory in the cache, or an absolute snapshot path, which wins), its CPU threads, the container, its memory cap, and the two mounts. `golden.sh` adds `OUT_DIR` (`$B70_DATA/oracle-out/qwen38/golden`), `IDS_DIR` (`tests/golden/prompts`) and `PROMPTS` (`prose code cjk`) |
| `B70_GPU_LOCK` | `tools/oracle/run_in_container.sh` | unset | a lock file the machine's GPU jobs hold: a reference run above the 64g CPU cap takes it exclusively (refused while a GPU job holds it). Unset, no lock is taken |
| `B70_CPU_LOCK` | `tools/quantize/*.sh` (the CPU reference and export-reload checks) | unset | a lock file for CPU model jobs, so one runs at a time; unset, no lock is taken |
| `B70_OCLOC_CACHE`, `B70_OCLOC_CACHE_DIR`, `B70_TRASH_DIR` | `tools/ocloc_cache.py` | `1`, `$B70_DATA/cache/ocloc` (else `~/.cache/b70-ocloc`), `$B70_DATA/trash/<date>` | `B70_OCLOC_CACHE=0` runs ocloc uncached; `B70_OCLOC_CACHE_DIR` moves the cache; `--prune` moves evicted entries into `B70_TRASH_DIR` instead of deleting them |
| `B70_TRACE_DIR`, `B70_TEST_NAME` | `tools/test_launcher.sh` | unset | with `B70_TRACE_DIR` set (and `strace` installed) every test runs under `strace` and leaves its trace, environment and working directory there, named by `B70_TEST_NAME`; unset, the test runs as it is |
| `B70_DECODE` | `tools/toolcall/engine_generate.sh` | `build/src/cli/b70-decode` | the `b70-decode` binary the script runs |
| `B70_SIM_I8_X`, `B70_SIM_I8_W`, `B70_SIM_I8_X_MOE`, `B70_SIM_I8_W_MOE` | `tools/oracle/int8_sim.py` | `tok`, `col`, the dense values | the int8 simulation's activation and weight scale layouts (`tools/oracle/int8_sim.py` lists the values) |
| `B70_CARD_RUN` | `tools/quantize/*.sh` | unset | a wrapper the card jobs run through, called as `<wrapper> <card> -- <cmd...>` (a machine's GPU lock); unset, the job runs with `ZE_AFFINITY_MASK=<card>` |

## Test-only

The checkpoint paths the tests load are CMake options (`-DB70_TEST_SNAPSHOT`), not
environment variables. A near-tie tolerance below is how close two candidates' scores may be before a test calls the
choice between them undetermined.

| variable | read by | default | what it does |
|---|---|---|---|
| `B70_LONGCTX_TESTS` | the `longctx` tests | unset: SKIP | `1` runs the long-context MTP variants (`mtp_verify_{32k,128k}_test`, `mtp_gpu_{32k,128k}_test`) |
| `B70_KOL_TIE_TOL` | `kolibri_golden_test`, `kolibri_partial_test` | `1e-2` | the near-tie tolerance of Kolibri-1's expert routing check |
| `B70_Q4_TIE_TOL`, `B70_Q4_SEL_TOL` | `qwen4exp_golden_test`, `qwen4exp_partial_test` | `1e-3` | the same for Qwen3.8-Flash-Next: expert routing (the 10th against the 11th expert) and the sparse attention's position selection (the 512th against the 513th); a gap of exactly 0 is undetermined |
| `B70_Q4_EXPERT_CHECK` | the Qwen3.8-Flash-Next engine (`qwen4exp_tier_synth_test`, `qwen4exp_tier_synth_pp_test` set it) | on | `off` skips the load-time check that reads every expert block back through the address tables. Only for the residency tests, which must run nothing on the card before the decode lists |
| `B70_SNAPSHOT_DIR` | `template_test`, `prompt_order_test` | Qwen3.8's snapshot under `$HF_HOME` | the snapshot whose chat template it renders |
| `B70_Q4EXP_TOKENIZER_JSON`, `B70_KOLIBRI_TOKENIZER_JSON`, `B70_INKLING2_TOKENIZER_JSON` | the Flash-Next, Kolibri-1 and Inkling tokenizer tests | the snapshot's file | a `tokenizer.json` to test instead |
| `B70_DUMP_FORCED`, `B70_FORCED_JUDGE`, `B70_FORCED_BF16` | the f32 judge (`tests/golden/forced_judge.h`, `tests/server/spec_judge.h`) | unset | directories: where to dump forced-token runs, the f32 judge's references, and the bf16 twin's references ([14-golden-gate.md](14-golden-gate.md)) |
| `B70_MTP_JUDGE` | `mtp_head_test` | unset | the directory of the MTP head's f32 references |
| `B70_SERVE_ARGS` | `golden_server_test` | unset | extra `b70-serve` arguments for the test's server |
| `B70_SERVE_WAIT_S`, `B70_SERVE_CLIENTS`, `B70_SERVE_DECODE_AFTER` | `golden_server_test` | `300`, unset, unset | how many seconds to wait for the server to load; in chat mode, the number of clients that send every prompt at once; `1`: collect every chat response, stop the server, then run `b70-decode` on the same prompts |
| `B70_SPLIT_VERBOSE`, `B70_SPLIT_REFS` | `prefill_split_test` | unset | `B70_SPLIT_VERBOSE` set: also print the worst KV row per attention layer of each non-bitwise split; `B70_SPLIT_REFS=<f32>,<bf16>`: the f32 and bf16 reference files the f32 judge compares the splits against |
| `B70_COPY_PINNED_GB`, `B70_COPY_STRESS`, ... | `copy_test` | unset | probes of large pinned host allocations and copy-engine stress, run by hand |
| `B70_TP_LAUNCHES` | `tp_dflash_test`'s `cost` mode | unset | set: also print every launch's median on each card, and the draft and projection lists launch by launch, in `tools/probe/step_budget.py`'s line form |
