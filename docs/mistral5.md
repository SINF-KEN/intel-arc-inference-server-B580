# Mistral 5 Nano on one Arc card

The Mistral 5 runtime splits routed experts between an Arc GPU, host memory and the checkpoint shards. It reads a consolidated NemoChonk Nano checkpoint with `params.json` and `tekken.json`. The current runtime uses one card and BF16 attention caches.

```sh
build/src/cli/b70-serve "$MODEL" --served-model-name mistral-5-nano --max-len 8192 --port 8091
```

The server uses INT4 dense projections on cards with up to 16 GiB of VRAM and INT8 on larger cards. The router stays BF16 and the output head stays INT8 by default. A frequency profile at `$MODEL/m5_profile.bin` ranks the experts for the GPU and host tiers.

## Prompt and chat reuse

The default prompt pass takes 32 rows per chunk. `--prefill-chunk` accepts 1 through 64. Each chunk walks the layers in order, advances the recurrent state in token order, shares expert reads across rows and computes vocabulary logits only at the end of the prompt. The working set of the host expert cache can limit the chunk width.

The server reserves 1 GiB of host memory for prefix reuse by default. `--prefix-cache-gb 0` disables it. A snapshot holds the convolution and recurrent states, attention keys and values, indexer keys and the prediction head's history when enabled. Whole-prompt hits also restore the logits so the next request can choose a different seed or temperature.

## Decoding

The server's `--spec auto` uses the checkpoint's prediction head when it fits. `--spec mtp --spec-max 3` requests three drafts explicitly. The target evaluates the current token and the drafts together. Each accepted draft must match the target's choice at that position, including the request's sampling filters. A rejection restores the recurrent state at the last accepted row. Grammar-constrained requests use single steps. Use `--spec off` for plain decoding.

The prediction head keeps its 512 experts in host memory, using 1,632 MiB of the expert budget. A first read of a cold target expert uses its original row layout. Reuse promotes it to the protected queue and repacks its second projection. By default the CPU uses the available hardware thread count. For example, `--m5-cpu-threads 6` pins six workers, picking one thread per physical core first. Changing the worker count can change floating-point reductions.

## Optional arithmetic changes

These switches can change the generated tokens. Speculative verification always uses the selected target weights.

- `--prefill-backend l0-int8` uses XMX matrix operations for the prompt's tiled projections. Integer weights and BF16 activations feed BF16 DPAS. Its reduction order can differ from the default `l0`
- `--m5-int8-gate` packs router weights as INT8 with one scale per expert. It can change which experts run.
- `--m5-int4-head` uses symmetric INT4 weights with one scale per 64 input channels for both target and draft logits. The head takes 408 MiB, down from 769 MiB.
- `--m5-funnel-head` uses a two-stage Lloyd-Max 2-bit output projection (193 MiB VRAM, freeing 576 MiB for extra GPU-resident experts) with AVX-512/AVX2 exact INT8 rescoring of the top-512 candidates in host RAM (769 MiB RAM). Cannot be combined with `--m5-int4-head`

## Check a checkpoint

```sh
build/tests/mistral5_inference_test "$MODEL"
build/tests/mistral5_inference_test "$MODEL" l0-int8
```

The first invocation compares single-step and chunked prompt logits. The second enables XMX and both optional weight formats and checks the first greedy ID on the test prompt. Each checks snapshot restoration and compares 24 generated IDs and final logits between plain and speculative decoding on the same weights. The single-step prompt runs first and warms caches for the chunked pass. These short timings include both effects and do not establish sustained throughput.
