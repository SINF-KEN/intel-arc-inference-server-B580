# INT4 KV cache on the Arc B580

Use `--kv-cache int4` with **Qwen4-35B-A3B** in `b70-serve` or `b70-decode`. The default stays unchanged. Rebuild the Qwen4 MoE kernels with the host binaries (`q4m` shape and `B70_KV8` enabled). This option changes only the target KV cache. Weight and drafter quantization are separate choices.

The cache uses the existing rotation and one binary16 scale per head, position and K or V vector. It rounds and clamps to signed codes from −7 to 7, packing even dimensions in the low nibble. Attention expands the codes as it reads them. The indexer keys and recurrent state keep their existing formats. INT4 has a separate prefix-cache identity.

| KV and indexer keys, one sequence | INT8 | INT4 | Saved |
|---|---:|---:|---:|
| Bytes per position, averaged over a complete index block | 10,500 | 5,380 | 48.76% |
| 16,384 positions | 164.06 MiB | 84.06 MiB | 80 MiB |
| 73,728 positions | 738.28 MiB | 378.28 MiB | 360 MiB |

These sizes come from the layout and were checked against the planner and server allocations. Total device memory includes scratch, weights and state. With drafting off, permanent GPU expert counts went from 4,840 to 4,880 at 16,384 positions and from 4,400 to 4,600 at 73,728. The planner spent some of the savings on weights.

## Measurements on 2026-12-28

A single Arc B580 12 GiB, Ryzen 5 7600, Linux 7.4.0-6-cachyos. One local client, one slot, one server at a time. Each short suite started a fresh server with a 16,384-token window, warmed it once with 32 output tokens, then alternated an encyclopedia entry, a Python trie and an exact lookup for each of three variants. Prose used 45 input tokens and code used 52. Both generated 128 tokens. All measurements below use the same streaming client. Each short figure is the median of three different prompts, one trial each. Small differences can be noise.

| Engine | KV | Draft | Prose first text (ms) | Prose decode (tok/s) | Prose total (s) | Code first text (ms) | Code decode (tok/s) | Code total (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| b70-serve | INT8 | Off | 383 | 88.7 | 1.824 | 336 | 118.2 | 1.421 |
| b70-serve | INT4 | Off | 384 | 89.7 | 1.809 | 341 | 118.9 | 1.417 |
| xe-serve | INT8 | Off | 90 | 75.2 | 1.776 | 85 | 84.8 | 1.583 |
| xe-serve | INT4 | Off | 86 | 76.2 | 1.752 | 84 | 84.2 | 1.594 |
| b70-serve | INT8 | DFlash 2 K=7 | 445 | 83.4 | 1.980 | 398 | 217.1 | 0.985 |
| b70-serve | INT4 | DFlash 2 K=7 | 443 | 95.2 | 1.781 | 399 | 239.0 | 0.930 |
| xe-serve | INT8 | DFlash 2 K=7 | 124 | 62.9 | 2.150 | 143 | 112.6 | 1.254 |
| xe-serve | INT4 | DFlash 2 K=7 | 120 | 64.8 | 2.084 | 140 | 114.8 | 1.226 |
| xe-serve | INT8 | DFlash 2 adaptive | 128 | 79.0 | 1.736 | 135 | 117.0 | 1.221 |
| xe-serve | INT4 | DFlash 2 adaptive | 120 | 81.9 | 1.664 | 135 | 113.9 | 1.250 |

First text is the first nonempty content event. Decode is 127 divided by seconds between first and last content events. Total includes first text and stream completion. Servers can batch tokens into events, especially with drafting. Total time best reflects the wait for a complete response. For example, xe-serve started short answers sooner. With plain INT4 it finished prose sooner despite slower decode. DFlash varied considerably with the output. The three b70-serve INT4 code rates were 239.0, 283.9 and 218.2 tok/s.

### Long context and output checks

One additional 67,679-token prompt per setting, a 73,728-token window, drafting off, 128 output tokens. Each response had to give the same three keys from records 259, 1929 and 3502 of 3800 on its first line.

| Engine | KV | First text (s) | Decode (tok/s) | Total (s) | Keys |
|---|---|---:|---:|---:|---:|
| b70-serve | INT8 | 23.302 | 86.3 | 24.785 | 3/3 |
| b70-serve | INT4 | 22.553 | 86.9 | 24.026 | 3/3 |
| xe-serve | INT8 | 27.242 | 74.2 | 28.955 | 3/3 |
| xe-serve | INT4 | 26.193 | 75.4 | 27.876 | 3/3 |

All short suites passed the three exact lookups (4,549, 4,603 and 4,597 prompt tokens). Five of six b70-serve prose/code outputs changed between INT8 and INT4 with drafting off. With INT4, all six matched between plain and fixed drafting. Retrieval alone cannot establish equivalent model quality. Generated code was truncated for timing and was not graded.

### Short-prompt TTFT optimization (CPU+GPU hybrid prefill)

On short prompts (`<= 256` tokens, single-card `l0-int8`), `b70-serve` now offloads 90% of host-RAM routed experts to AVX-512 VNNI on the CPU (multi-row batched up to `B=8`, overlapped with the GPU running VRAM-resident experts plus the heaviest 10% of host experts, using grouped parallel copies). Disable with `B70_Q4_PREFILL_CPU=0`, or verify bit-exact agreement against the GPU with `B70_Q4_PREFILL_CPU=check` (0 differing elements across all 280 checked layers).

Matched 9-trial medians per category on the same Arc B580 host (45-token prose, 52-token code, 128 output tokens, INT4 KV, greedy, prefix cache off):

| Engine | Draft | Prose TTFT (ms) | Prose decode (tok/s) | Prose e2e (tok/s) | Code TTFT (ms) | Code decode (tok/s) | Code e2e (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| b70-serve (before) | Off | 384.9 | 92.5 | 72.7 | 340.5 | 119.8 | 90.3 |
| b70-serve (after) | Off | **92.9** | **92.4** | **86.7** | **88.5** | **119.6** | **110.5** |
| xe-serve | Off | 79.7 | 84.0 | 80.5 | 82.3 | 84.6 | 80.9 |
| b70-serve (before) | DFlash 2 K=7 | 442.6 | 96.5 | 72.6 | 398.8 | 241.9 | 138.5 |
| b70-serve (after) | DFlash 2 K=7 | **102.5** | **94.1** | **87.6** | **96.6** | **257.8** | **217.2** |
| xe-serve | DFlash 2 K=7 | 109.6 | 83.8 | 79.0 | 118.1 | 135.2 | 121.2 |

All 18 prose/code responses matched byte-for-byte between before and after for both plain and DFlash runs.

### What was matched

* Identical request bodies, greedy sampling, top-k 1, top-p 1, seed 42, thinking disabled, matching prompt counts and zero reported cached tokens. The tokenizer vocabularies, added tokens and merge rules matched after normalizing merge representation. Prompt counts alone do not prove identical token IDs after chat templating.
* The same b70-serve executable for the INT8/INT4 table, Release build from a working tree based on `70c1c69f`, GPTQ W4A16 g64 revision `0a0c1f7b2cf8a71f5c06e23ed4e74f6877f314ca`, INT8 PLE, l0-int8 prefill, AVX-512 host experts, frequency lending with the same routing profile. The matching control includes the short-prefill stride fix. Before that fix, attention and the gate disagreed on the stride, producing empty or repetitive output. Those runs were discarded.
* [xe-serve](https://github.com/SergiioB/xe-serve) reported 0.18.0. The installed binary used EXL3 3.65, LM4 n-grams, automatic MoE cache slots and 14 GB host budget. Draft runs used RadixArk DFlash 2 on xe-serve and urakozz W4 g64 DFlash 2 on b70-serve. The target model family matches, but weights, routing, CPU work and drafters differ. Use within-engine plain comparisons to assess INT4. The cross-engine figures describe these two deployments.
* For fixed drafting the b70-serve iteration histograms confirmed seven drafts despite the startup banner saying adaptive. Its integrated prompt lookup can also contribute. xe-serve logged `adaptive_k=0` with `--dflash-k 7`. Adaptive xe-serve results are separate because forcing seven slowed prose.
* No competing Mistral run. The client recorded host and GPU clock samples every 100 ms and checked for GPU throttling. The paged b70-serve INT4 smoke test used four slots with one active request. Multi-card, vision, concurrent throughput and prefix restore were not benchmarked.

## Reproduce

Run the server on the GPU host, substituting your profile path. For plain INT8 change only the cache flag. For fixed drafting replace `--spec off` with `--spec dflash --spec-max 7 --spec-fixed-k`.

```sh
B70_Q4_LEND=frequency B70_Q4_PROFILE_PATH=/path/to/recent.safetensors \
build/src/cli/b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \
  --kv-cache int4 --parallel 1 --max-num-seqs 1 --max-len 16384 \
  --prefill-backend l0-int8 --prefix-cache-gb 0 --spec off \
  --served-model-name qwen4 --host 127.0.0.1 --port 19645
```

Stop the first server before running the other. For xe-serve use the same port and model alias. For fixed drafting add `--dflash /path/to/RadixArk-DFlash2 --dflash-k 7` with `XE_DFLASH_ADAPTIVE_K=0`.

```sh
xe-serve serve --model /path/to/exl3-3.65 --ngram-table /path/to/ngram_lm4_row128.bin \
  --kv-quant int4 --moe-cache-slots auto --moe-host-gb 14 --max-seq 16384 \
  --max-concurrent 1 --no-vision --no-think --no-prefix-cache --no-mtp \
  --no-update-check --served-model-name qwen4 --host 127.0.0.1 --port 19645
```

In another terminal run the client once per server with a fresh output filename. Restart with a 73728-token window for the second command. The JSONL includes request hashes, responses, token usage and timestamped SSE events.

```sh
python3 tools/bench/q4_kv_compare.py short.jsonl
python3 tools/bench/q4_kv_compare.py --long long.jsonl
```
