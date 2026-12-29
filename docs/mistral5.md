# Mistral 5 Nano on one Arc card

The Mistral 5 runtime splits routed experts between an Arc GPU, host memory and the checkpoint shards. It reads a consolidated NemoChonk Nano checkpoint with `params.json` and `tekken.json`. The current runtime uses one card and BF16 attention caches.

```sh
build/src/cli/b70-serve "$MODEL" --served-model-name mistral-5-nano --max-len 8192 --port 8091
```

The server uses INT4 dense projections on cards with up to 16 GiB of VRAM and INT8 on larger cards. The router stays BF16 and the output head stays INT8 by default. A frequency profile at `$MODEL/m5_profile.bin` ranks the experts for the GPU and host tiers.

## Prompt and chat reuse

The default prompt pass takes 32 rows per chunk. `--prefill-chunk` accepts 1 through 64. Each chunk walks the layers in order, advances the recurrent state in token order, shares expert reads across rows and computes vocabulary logits only at the end of the prompt. The working set of the host expert cache can limit the chunk width.

The server reserves 1 GiB of host memory for prefix reuse by default. `--prefix-cache-gb 0` disables it. A snapshot holds the convolution and recurrent states, attention keys and values, indexer keys and the prediction head's history when enabled. Whole-prompt hits also restore the logits so the next request can choose a different seed or temperature. Under `--ram-gb 27.5`, `PrefixCache::ease()` uses a 1.5 GiB non-swapping floor (while still evicting if swap grows) so the 1 GiB Mistral 5 prefix cache stays resident instead of auto-evicting on tight-RAM hosts.

## Dynamic VRAM expert cache and MTP draft slots

On a 12 GiB Arc B580 (with the default 384 MiB VRAM safety reserve, `B70_M5_VRAM_RESERVE_MIB`), the loader fits
2,634 hot target experts plus 32 dynamic VRAM slots for the MTP draft MoE layer (`B70_M5_DRAFT_VRAM_SLOTS`).
Online dynamic VRAM caching (`B70_M5_DYNAMIC_VRAM=1`, enabled by default) tracks per-expert hits and swaps hot
host experts into VRAM while demoting cold VRAM experts back to host RAM over the dedicated PCIe copy engine
(`QueueGroup 1`), running on-GPU swizzle/unswizzle kernels without `userptr` mappings.

When MTP speculation is active, Prompt Lookup is also checked inside the MTP loop so repeated spans from the
prompt or prior output can be drafted alongside or ahead of the neural MTP head.

## Reduce expert reads on new prompts

`b70-serve`, `b70-decode` and `b70-mistral5` accept `--ram-gb` in decimal GB. The budget covers host
experts, the prediction head's experts, the server prefix cache and the optional funnel rescorer.
Omit it or pass zero for automatic sizing. The two decoding tools also honor an explicit budget with
`--plan`. The server's default 1 GiB prefix cache leaves fewer slots than the CLI at the same budget.

On the 30.5 GiB B580 host, `--ram-gb 27.5` kept 7,392 target experts in server RAM at 8,192 positions
with the INT8 head and three drafts. This overrides the automatic reserve. Leave room for the OS,
driver, temporary load buffers and other processes. Check available RAM and process swap before raising
the budget. The Linux loader requests small pages for the expert slabs to avoid compaction during preload.

Keep the general frequency profile for GPU placement. Save the expert counts from a representative request
to a separate file and set `B70_M5_RAM_PROFILE` on the next load. The loader gives those experts priority
in host RAM, using the general frequencies to break ties. This works across restarts and does not require a
shared prompt prefix. A profile from unrelated work can increase misses.

The following Bash example records the CLI's default quicksort request, then compares two RAM budgets on
a different prompt. It assumes a general profile at `$MODEL/m5_profile.bin`. The larger budget is specific
to the [B580 measurements](benchmarks.md#mistral-5-expert-reads-on-new-prompts). Both runs started with
about 29 GiB available and used compressed swap. Keep automatic sizing on machines with less headroom.

```bash
(
  set -e
  unset B70_CHROME_TRACE B70_M5_RAM_PROFILE
  test -s "$MODEL/m5_profile.bin"
  recent=$(mktemp)
  trap 'rm -f "$recent"' EXIT
  args=("$MODEL" --profile "$MODEL/m5_profile.bin" --m5-funnel-head --prefill-backend l0-int8
        --bench --ignore-eos --n 129)
  build/src/cli/b70-mistral5 "${args[@]}" --ram-gb 21 --dump-profile "$recent"
  export B70_M5_RAM_PROFILE="$recent"
  prompt='Implement a function in Python that merges two sorted lists into one, then walk through a small example.'
  build/src/cli/b70-mistral5 "${args[@]}" --prompt "$prompt"
  build/src/cli/b70-mistral5 "${args[@]}" --prompt "$prompt" --ram-gb 27.5
)
```

Compare `NVMe misses` in the decode summaries. To eliminate cold expert reads for arbitrary prompts,
the host must hold every expert left after GPU placement. Check for `0 NVMe-backed cold experts` at
startup. With 2,072 GPU experts in this configuration, the remaining 12,264 slots alone take 38.22 GiB
including direct I/O padding. Allow space for the output head, driver, temporary buffers and OS as well.
Loading the model and fetching uncached token embeddings can still read storage.

## Decoding

The server's `--spec auto` uses the checkpoint's prediction head when it fits. `--spec mtp --spec-max 3` allows up to three drafts per step. The target evaluates the current token and the drafts together. Each accepted draft must match the target's choice at that position, including the request's sampling filters. A rejection restores the recurrent state at the last accepted row. Grammar-constrained requests use single steps. Use `--spec off` for plain decoding.

After each prediction the engine estimates confidence from the winning logit's softmax share among the
256 partition maxima, or among the rescored candidates with the funnel head. It reuses the routing
buffer to read back the maxima alongside the winning ID. This estimate precedes sampling and only
determines how much work to send to the target.

Below one third, the engine omits that prediction and verifies the current token with any earlier drafts.
From one third to under 80% it includes the prediction and stops drafting. At 80% or higher it can extend
the burst, up to the requested limit. On two B580 requests only 6 of 31 guesses below one third matched,
and only 19 of 146 follow-on guesses matched when the first prediction was below 80%. The draft count
includes only candidates sent for verification. For benchmarking, `b70-serve --spec-fixed-k` skips
confidence scoring and drafts the full count up to the remaining context limit.

The prediction head keeps its 512 experts in host memory, using 1,632 MiB of the expert budget. A first read of a cold target expert uses its original row layout. Reuse promotes it to the protected queue and repacks its second projection. On AVX-512 BF16 hosts, preload also pairs neighboring output rows of the first projection. Two weights for the same input share a byte. The dot products prefetch the next four rows as they consume the current four. As the activations become available, workers also prefetch the active rows of the transposed second projection. This layout uses the same number of bytes and leaves the order of the sums unchanged.

The pool uses one worker per physical core by default. With `--m5-cpu-threads 6`, six workers handle
the expert jobs and the caller waits without changing its CPU affinity. This keeps a spinning caller
from blocking a worker on the same logical CPU. A single worker runs on the caller. Changing the
worker count can change floating-point reductions.

During prefill, rows that share an expert run in groups of up to four. One worker handles all groups
for a given 512-row band of weights so it can reuse them in the same core's cache. Each input row
still accumulates its bands in the same order.

## Optional arithmetic changes

These switches can change the generated tokens. Speculative verification always uses the selected target weights.

- `--prefill-backend l0-int8` uses XMX matrix operations for the prompt's tiled projections. Integer weights and BF16 activations feed BF16 DPAS. Its reduction order can differ from the default `l0`
- `--m5-int8-gate` packs router weights as INT8 with one scale per expert. It can change which experts run.
- `--m5-int4-head` uses symmetric INT4 weights with one scale per 64 input channels for both target and draft logits. The head takes 408 MiB, down from 769 MiB.
- `--m5-funnel-head` uses a two-stage Lloyd-Max 2-bit output projection (193 MiB VRAM, freeing 576 MiB for extra GPU-resident experts) with AVX-512/AVX2 exact INT8 rescoring of the top-512 candidates in host RAM (769 MiB RAM). Cannot be combined with `--m5-int4-head`

## Compare hardware traces

Capture the same prompt and output length with each binary, using a fresh file for each run.

```bash
PROMPT='Implement a function in Python that merges two sorted lists into one, then walk through a small example.'
args=("$MODEL" --dense-weights int4 --max-len 8192 --profile "$MODEL/m5_profile.bin"
      --ram-gb 24.85 --prefill-backend l0
      --spec mtp --spec-max 3 --bench --ignore-eos --n 49 --prompt "$PROMPT")
B70_CHROME_TRACE=/tmp/m5-before.json "$BEFORE" "${args[@]}"
B70_CHROME_TRACE=/tmp/m5-after.json "$AFTER" "${args[@]}"
python3 tools/bench/chrome_trace_analyze.py /tmp/m5-before.json --compare /tmp/m5-after.json
```

The default window skips the first decode burst. A burst returns the anchor and zero or more accepted drafts, so compare time per verified token when burst lengths differ. Use `--window m5_ingest --skip 0` to examine prompt processing. Open either JSON file in Perfetto or Chrome DevTools to inspect individual layers.

The analyzer merges overlapping GPU intervals across cards and worker intervals across cores. Worker busy time counts wall time with at least one active worker. The per-worker line reports the shortest, mean and longest busy times, then their sum in thread-ms. It excludes I/O waits and counts nested spans once per worker.

The analyzer splits gaps longer than 5 µs between GPU operations by whether workers, I/O, both or neither were active. I/O spans run from submission until the host reaps completions, so they can outlast the device transfer. Capture throughput separately with `B70_CHROME_TRACE` unset.

## Check a checkpoint

```sh
build/tests/mistral5_inference_test "$MODEL"
build/tests/mistral5_inference_test "$MODEL" l0-int8
```

The first invocation compares single-step and chunked prompt logits. The second enables XMX, the INT8 router and the INT4 head and checks the first greedy ID on the test prompt. Each checks snapshot restoration and compares 24 generated IDs and final logits between plain and speculative decoding on the same weights. The single-step prompt runs first and warms caches for the chunked pass. These short timings include both effects and do not establish sustained throughput.

Each invocation also ingests the same sequence one row at a time and then in chunks of 1 through 8 and 16 rows. At every chunk boundary all 262,144 logits must match the single-row result byte for byte within that prompt backend.
