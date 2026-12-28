# Qwen4-35B-A3B on one Arc B580

This page covers Qwen4 expert placement, transfer costs and throughput on a 12 GiB B580.

See [INT4 KV cache on the B580](qwen4-kv4.md) for the optional packed cache and matched Qwen4 runs against xe-serve.

## Current measurements

Measured on `4c40eea5` (`bmg-g21`, GCC 16.2.1, CPU AVX-512 host-expert offload + fused Q4 dispatch +
draft-verification overlap) on the same Arc B580 (`2,850 MHz`, 0 throttling, ~11,154 MiB VRAM) and Ryzen 5 7600
using the same `b70-serve` flags (`--parallel 1 --max-num-seqs 4 --kv-cache int8 --max-len 16384 --prefill-backend l0-int8 --prefix-cache-gb 0 --spec dflash`),
trie prompt (256 tok), and 4-request Lean batch (`batch.json`, 4×512 tok). One discarded warm-up per arm
followed by three alternating measured pairs (`base` vs `combined` with `B70_Q4_LEND=frequency` and
`B70_Q4_PROFILE_PATH=recent.safetensors`):

| Workload and arm | Median tok/s | Min | Max | Median first token (ms) |
|---|---:|---:|---:|---:|
| Trie, base | 144.69 | 143.91 | 164.86 | 441.9 |
| Trie, combined | **189.33** | 179.04 | 210.46 | **399.7** |
| Four (4× Lean), base | 129.95 | 128.34 | 134.91 | 3,502.6 |
| Four (4× Lean), combined | **152.10** | 144.34 | 154.17 | **3,490.7** |

Note: because host-resident experts now execute on AVX-512 while VRAM-resident experts execute on GPU DPAS,
asynchronous refill timing can change per-step placement and introduce FP32 rounding differences on long
512-token batches compared to the historical GPU-only 1.5.3 baseline below.

## Historical 1.5.3 paired study

The detailed placement analysis below used version 1.5.3 before incremental expert publishing and CPU AVX-512 host-expert offload.

The strongest reproducible result was **98.89 tok/s for one request** with the recent distinct-expert profile and frequency-ranked spare slots. That is 25.99 tok/s (35.7%) above the historical 72.9 tok/s and 42.9% above the same-session median of 69.19. Use the combination for similar single-request code workloads. Keep the existing default for general serving. Four-request throughput did not show a reliable gain.

## Paired results

One discarded warm-up per arm and five alternating measured pairs. Each process served the trie prompt first and then four concurrent Lean requests. The single rate excludes prompt processing. The batch rate includes it. Each process started afresh, with the same model, server binary, adaptive DFlash settings and prefill chunk. The only changes were the profile path and spare-slot order.

| Workload and arm | Median tok/s | Min | Max | Population SD | Median wall s | First token ms | ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trie, base | 69.19 | 50.15 | 69.91 | 7.75 | 4.03 | 346 | 14.40 |
| Trie, combined | 98.89 | 93.94 | 102.07 | 2.68 | 2.90 | 339 | 10.07 |
| Four, base | 80.92 | 71.94 | 84.05 | 4.17 | 25.31 | 3,382 | 42.10 |
| Four, combined | 82.08 | 75.04 | 88.51 | 5.18 | 24.95 | 3,344 | 39.16 |

First token is the median of the slowest server prompt time in each window. Inter-token time is the median of per-request predicted milliseconds divided by generated IDs. The server reports averages. No streaming latency distribution was collected. Paired geometric mean ratios with 95% Student t intervals on log ratios were **1.516× [1.247, 1.842]** for single and **1.025× [0.895, 1.175]** for four. The single ratio is sensitive to the last base run. Its adaptive policy used seven drafts on 96 of 98 iterations and accepted 163 of 678. We retained that run. The median is more representative here. Single-request results do not establish an improvement on arbitrary prompts or model quality.

| Measured pair | Trie base | Trie combined | Four base | Four combined |
|---:|---:|---:|---:|---:|
| 1 | 69.03 | 98.64 | 82.17 | 76.99 |
| 2 | 69.91 | 98.89 | 79.43 | 75.04 |
| 3 | 69.19 | 102.07 | 80.92 | 82.08 |
| 4 | 69.87 | 93.94 | 71.94 | 88.51 |
| 5 | 50.15 | 100.02 | 84.05 | 86.28 |

One diagnostic pair held the verifier at three drafts per step (`--spec-max 3 --spec-fixed-k`). Single-request decode rose from 72.26 to 97.99 tok/s and the four-request window from 83.68 to 94.65 tok/s. All IDs matched the adaptive runs. The trie took 105 base and 112 combined iterations, so holding the width fixed did not make draft acceptance identical. This one pair supports the single-request finding. It cannot resolve the batch uncertainty.

| Median resource use | VRAM MiB | GTT MiB | Process RSS MiB | CPU cores | Compute busy | Copy busy |
|---|---:|---:|---:|---:|---:|---:|
| Trie, base | 10,729 | 11,917 | 821 | 1.01 | 99.23% | 3.10% |
| Trie, combined | 10,729 | 11,917 | 813 | 1.01 | 98.28% | 3.79% |
| Four, base | 10,753 | 11,919 | 821 | 1.02 | 99.82% | 10.69% |
| Four, combined | 10,753 | 11,919 | 813 | 1.02 | 99.82% | 10.72% |

The server planned 10.992 GB plus its 1.500 GB reserve, and pinned 12.434 GB including 10.963 GB for experts. The highest sampled package temperature was 58 °C. All measured windows had a median 2,850 MHz and zero sampled throttling or detected competing GPU work. Intel PMT telemetry files were inaccessible to this account. The report therefore gives measured copy bandwidth and logical requests separately.

All five response digests matched the historical run. The matched pair check compared all 2,304 token IDs per process, including reasoning tokens, over warm-ups and all five pairs. With speculation off, a separate 90-ID prompt generated identical 32-token sequences and route histograms. All 7,946,240 FP32 next-token logits were finite and byte-identical (maximum absolute difference zero). The existing automatic scratch planner selected different capacities on that plain check, so its instrumented timings are excluded. The plain logits diagnostic avoids the existing Flash-Next tap list, which includes layer 45 and does not match this 40-layer checkpoint. The host plan test passed the single-card, pp and tp matrix with both prefill backends and KV types, including 88 configurations with DFlash and 88 without. GPU execution was tested on one B580 only.

## What changed

The optional placement uses the same device allocations, host mirrors, 256-byte alignment, prefill ring and copy fences as the default. The shared Qwen4 MoE and Flash-Next tier ranks the next eligible whole experts on each device. It skips permanent residents and already assigned copies, including copies in earlier idle requests. Ties keep the existing round-robin order. The highest-ranked copies go into the regions that survive the most prompt walks. Reclaiming a request invalidates just its own copies. A table switch still waits for the entire asynchronous refill to finish. The default order is unchanged.

Two controls can be used independently.

* `B70_Q4_LEND=frequency` ranks spare slots by the profile's marginal count across the device's layers. The permanent allocation stays fixed at the count chosen by the planner. Applies to single-card, pp and tp through the same scratch and idle-request code.
* `B70_Q4_PROFILE_PATH=/absolute/path/recent.safetensors` selects a profile at load time without touching the model directory. Use a matched checkpoint. The loader checks dimensions, which alone cannot identify a checkpoint. To refresh after a distribution change, collect a separate representative calibration run and generate a new file in a fresh directory. This is a next-load update. There is no host readback or ranking in an ordinary decode step.

The score uses the original calibration and an independent served sample with equal total weight. The new half is either all routed rows (`rows`), one count per distinct expert in a layer per verify (`distinct`), or equal parts distinct and distinct over the last half by trace bytes (`recent`). Each histogram is normalized to the old total before mixing. Scores are rounded to U32 after scaling the sum by 1,024. These are ranking weights. Do not interpret them as raw counts of generated tokens. The served sample comprised four concurrent 192-token requests about Lean, Python and Rust. The timed prompts were excluded.

## Calibration and live traffic

This is a Level Zero engine with ahead-of-time OpenCL C kernels. The 40 layers each have 256 routed experts and select eight. That gives 10,240 possible placements and 320 selections per token. The 1,536-token calibration file held 491,520 decisions, exactly 12,288 per layer. Its counts matched the installed profile byte for byte. SHA-256 of `routes.bin` was `8688154cb5a37c5f306588eebb5086762671e532e46e87e07d05354c0be68946`.

| Placement | Slots | Calibration hits |
|---|---:|---:|
| First 94 IDs per layer, historical comparison | 3,760 | 40.5101% |
| First 92 IDs per layer | 3,680 | 40.0421% |
| Top 92 by layer, permanent | 3,680 | 89.6525% |
| Permanent plus uniform scratch | 4,346 | 92.9891% |
| Permanent plus frequency-ranked scratch | 4,346 | 93.8243% |
| Unrestricted global top counts, offline | 4,346 | 94.1616% |

The constrained strategy removes 11.91% of remaining calibration misses. An expert is 1,671,168 bytes including FP16 scales. Each layer has 92 permanent residents. Scratch fits 666 more experts and idle request slots lend up to 231 additional copies. A short prompt preserves 330 scratch experts in the measured four-slot server. The unrestricted solution can leave too few permanent experts in one layer. On the baseline trace replay the global ranking left as few as 45 in one layer. At least 47 extra slots per prefill buffer would then be needed, or 157 MB for both, beyond the 61 MB left after the reserve. The global curve is an offline bound only.

The existing `q4_moe_union.cl` groups rows by first occurrence and reads each distinct expert once per verify. Wider lists precompute the schedule on device. The gate/up path already uses a 1 KiB shared lookup table for packed INT4 pairs with SIMD16 DPAS. A second host deduplication pass would require a synchronization after routing. The profile therefore learns from the existing grouping. `B70_Q4_TRACE` records the actual address-table tier after the fence. The tool excludes startup probes by using offsets saved around each request window and checks every top-eight row. Distinct host selections count logical expert reads, including rejected drafts and executed padding rows. They are not PCIe hardware transactions or L2 cache misses.

| Trace | Selected slots | Distinct experts | Distinct in host RAM | Distinct VRAM hit rate |
|---|---:|---:|---:|---:|
| Base, trie | 144,640 | 89,838 | 18,039 | 79.92% |
| Frequency only, trie | 166,400 | 95,100 | 17,825 | 81.26% |
| Combined, trie | 232,960 | 111,908 | 11,741 | 89.51% |
| Base, four requests | 1,086,720 | 466,663 | 94,731 | 79.70% |
| Frequency only, four requests | 1,123,520 | 469,615 | 91,076 | 80.61% |
| Combined, four requests | 1,132,800 | 484,596 | 73,327 | 84.87% |

The base batch avoided 48,308 duplicate host selections through the existing union. Adaptive speculation changes batch widths between runs. Replaying the **same** base four-request trace offline with exactly 4,346 slots throughout gives 93,721 misses with uniform placement, 86,702 with frequency alone, 76,030 with recent alone and 69,169 with both. This deliberately ignores transient refills and idle slots. Do not use traced runs for throughput.

## What limits throughput

A separate synthetic plain-decode run at depth 128 with 32 generated IDs and four timestamped replays recorded 28.646 ms across 661 launches. Expert gate/up took 14.881 ms, expert down 7.707 ms, the INT8 output head 1.141 ms and routing 0.161 ms. The two expert kernels accounted for 78.9% of summed device time. There were 155.38 host selections per token in 16 sampled steps. The prefill MoE GEMMs took 321.1 of 376.2 ms of summed device time. The plain run had no drafter and more room for experts. These timings cannot be assigned directly to DFlash.

The pinned-copy probe used the copy-only queue alongside independent writes on the compute queue. Each value is the median of five after two warm-ups. The 256 MiB device fill repeated eight times took 3.133 ms alone.

| Experts | Two transfers per expert | Contiguous | Concurrent with fill | Split bandwidth |
|---:|---:|---:|---:|---:|
| 1 | 0.125 ms | 0.123 ms | 3.110 ms | 13.38 GB/s |
| 20 | 2.428 ms | 2.334 ms | 3.319 ms | 13.77 GB/s |
| 60 | 7.280 ms | 6.988 ms | 8.131 ms | 13.77 GB/s |

The fraction hidden, (copy + fill − concurrent) / min(copy, fill), was 92.35% at 20 experts and 72.83% at 60. One expert was below the resolution of this subtraction. A single contiguous upload requires an already packed buffer. The numbers omit host packing. The engine already pipelines two batches of copies into idle scratch. On-demand misses are read directly from pinned host memory by kernels. Copy-engine busy time does not measure those reads. No per-miss stall counter was available. Adding a third buffer would need a new memory budget.

## Weight formats

The stratified sample used eight expert IDs spaced by 32 per layer and the first 4,096 packed bytes of each of three projections. All sampled GPTQ zero-point bytes were 0x77, so nibble 8 represents zero. Among 7,864,320 weights there were 1,064,864 zeros (13.54%). Entropy was 3.645 bits per weight. The earlier sample's exact offsets were unavailable. At the observed density a bitmap plus four bits per nonzero costs 4.458 bits per weight, up 11.46% before alignment or indices. A second sample of eight cold experts per layer had 13.57% zeros and 3.643 bits of entropy. The cold sample used zero-based layer ranks 112 through 238 in steps of 18. The whole-expert test used rank 200 in each layer.

Georganas, Heinecke and Dubey's *Breaking the 1.58-bit Barrier for Ternary LLMs* uses a four-bit nonzero mask, a sliding window of sign bits, population count and a 256-entry, 2 KiB shared table. Each nonzero is one sign bit because its magnitude is fixed. Here the nonzero magnitudes vary. Replacing them with signs would change the model. There was no compatible native CAT-Q or Bonsai checkpoint on this host. No ternary backend or ternary speedup is claimed.

Zstandard level 1 on one cold expert per layer, including all three GPTQ projections and FP16 scales, produced 60,871,005 bytes from 66,846,720 bytes. Each expert was an independent frame. Exact reconstruction passed. The Python standard-library decoder took a median 37.92 ms over five passes after one warm-up. Even transferring the compressed form at 13.77 GB/s would save only 0.43 ms. CPU expansion before upload would also forfeit that saving. This rejects the measured path, without making a claim about a fused GPU decoder.

## Run conditions

The saved 72.9145 tok/s was one served decode of a 46-token prompt and 256 generated IDs. The subsequent four requests each generated 512 IDs. Their combined rate includes prefill and the 25 ms launch stagger. The historical 75.14 tok/s batch and single-request rate have different denominators. A fresh run of the installed binary returned the same five message hashes at 68.75 and 73.02 tok/s respectively. Its SHA-256 was `d0f9d49187cf957b67b748a1c5f721c6e5bf6f3e4a8ca5f1f4203a663200ff47`.

* Arc B580, 20 Xe cores, 12.553 GB reported, Ryzen 5 7600, Linux 7.3.6-3-cachyos, Intel compute runtime 26.44.40734.8-1.1, Level Zero loader 1.34.0, IGC 2.43.9. No clock or power changes.
* Qwen4-35B-A3B AutoRound GPTQ W4A16 g64 revision `0a0c1f7b2cf8a71f5c06e23ed4e74f6877f314ca`, RadixArk DFlash 2 revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, adaptive K up to seven. Greedy chat, low reasoning effort, top-p 0.95, presence penalty 0.2 and repetition penalty 1.05. Server runs use a 16,384-token pool, four slots, int8 KV, l0-int8 prefill and no prefix cache.
* Both main arms used the same Release host binary built from `02ee21df90641a0484f86b6f2d1f3a16cb3d0fcb` plus these changes. Binary SHA-256 was `9412af239c1fb291628c112fe325f1296119e6822e3c9ffddd59952118b44a13`. The branch on the host was a dirty 1.5.3 build based on `ab42fb12`. Its Qwen4 sources matched the local checkout. The installed BMG-G21 binaries came from ocloc 26.40.40196 and IGC 2.42.0. The comparison used private copies of those binaries after matching manifests. The vector unpack comparison rebuilt just the affected table-based verify kernels in **both** arms with ocloc 26.44.40734.
* The [Goldbach benchmark procedure](https://github.com/SINF-KEN/goldbach-l0/blob/main/docs/BENCHMARKING.md) motivated alternating process order, discarding startup and warm-up, checking other GPU work and using a paired log-ratio interval. The GPU lock is advisory. Client counters only cover readable Linux fdinfo entries. CPU cores are process CPU seconds per wall second. Xe utilization is the ratio of engine cycles to total cycles for that client. Resident VRAM and GTT are end-of-window snapshots. GTT can include mappings outside the pinned expert pool. Do not sum it with RSS.

### Isolated screening

One fresh process per arm, no discarded process, trie followed by a separate 128-token science answer. The screening numbers identify candidates for pairing. A single observation cannot establish an improvement. Each arm matched all 384 output IDs.

| Change from base | Trie tok/s | Science tok/s |
|---|---:|---:|
| Base | 67.28 | 34.32 |
| Spare slots by frequency | 74.85 | 37.44 |
| Profile counting rows | 78.76 | 32.38 |
| Profile counting distinct experts | 91.99 | 38.16 |
| Recent distinct profile | 100.46 | 36.93 |
| 32 MiB refill batches | 69.05 | 31.41 |

The 32 MiB batching experiment lowers the outstanding copy volume but waits for more host polls. It regressed on the science prompt. Keep the existing 96 MiB batching. The code-only row profile also regressed on science. The shared placement and copy controls apply to Flash-Next when it offloads, but these scores only match this 40 × 256 checkpoint. Dense models have no routed expert slots. Other MoE implementations do not bind this address-table code.

The vector unpack control and candidate both used the newer compiler. In one pair, `Q4_VECTOR_UNPACK=1` in the shared union kernel changed trie throughput from 70.57 to 69.76 tok/s and science from 35.79 to 35.20 tok/s with identical IDs. It converts packed bytes to two vectors of four magnitudes before interleaving them, leaving arithmetic order and DPAS tables intact. Keep this define off. There is no positive result to transfer to the Flash-Next shapes.

## Next measurements

The first priority is the adaptive draft policy. Record distinct host reads per accepted token at each width on a wider mix of code, prose and multi-request prompts before changing the selector. A second priority is a matched fixed-width comparison with independent profiles per concurrency level. The refreshed profile reduced host reads in the live four-request trace, yet the five alternating pairs did not resolve an end-to-end batch gain. Keep the existing batch launcher. A global permanent allocation would need to charge each prefill buffer for the worst layer and recheck all memory plans. It offers only 0.34 percentage points over the constrained calibration result at the same slot count.

No additional staging buffer, new quantization, on-device compression, repartitioned permanent arena, live expert migration, dedicated ternary backend or change to the default kernel was deployed. The experiments did not measure hardware cache misses, register occupancy, or per-kernel execution time in the live DFlash server. The timestamp breakdown is a separate plain-decode measurement.

## Reproduction on the B580

Start in the checkout with the model, drafter, tokenizer and installed sidecar in the Hugging Face cache.
Set `cal` to a directory containing `calibration.ids`, the corresponding `routes.bin` and `expert-profile.safetensors`.
Set `B70_GPU_LOCK` to the lock file shared by other jobs on this card. The default is `$HOME/.b70-gpu.lock`

Use an idle card and leave the host's 16 GiB margin intact. The scripts expect the Linux Xe device on card0. Use Python 3.14 or newer for the optional standard-library Zstandard test. The results directory contains private prompts and token IDs.

```bash
repo=$(git rev-parse --show-toplevel)
lab=$(mktemp -d "$HOME/qwen4-measure.XXXXXX")
cd "$lab"
cal=/absolute/path/to/calibration
bench="$repo/tools/bench"
rev=$(git -C "$repo" rev-parse HEAD)
cmake -S "$repo" -B build -G Ninja -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_BUILD_TYPE=Release -DB70_OCLOC_DEVICE=bmg-g21 -DB70_Q4_SHAPES='q4d;q4m'
ninja -C build -j 8 b70-serve b70-decode qwen4exp_plan_test probe_host_copy
build/tests/qwen4exp_plan_test
build/tools/probe/probe_host_copy --q4-experts
python3 "$bench/q4_weights.py" ~/.cache/huggingface/hub/models--urakozz--Qwen4*/snapshots/0*/ "$cal/routes.bin"
python3 "$bench/q4_weights.py" ~/.cache/huggingface/hub/models--urakozz--Qwen4*/snapshots/0*/ "$cal/routes.bin" --whole
```

The historical comparison reused archived kernels. The commands above rebuild them with the installed compiler.
For a paired comparison, supply the same `batch.json` to both runs, with four arrays of chat messages in request order.
Without `--batch` the second window is the science prompt. Use new output directory names for new sessions. Use the same calibration trace to reproduce a ranking. Fresh calibration can differ when the adaptive verifier changes width.

```bash
python3 "$bench/q4_b580.py" training --revision "$rev" --trace --calibrate --arms base --warmup 0 --rounds 1
python3 "$bench/q4_routes.py" "$cal" training/runs.jsonl --train
python3 "$bench/q4_b580.py" screen --revision "$rev" --warmup 0 --rounds 1 \
  --arms base frequency rows distinct recent small
python3 "$bench/q4_b580.py" paired --revision "$rev" --batch batch.json --arms base combined
python3 "$bench/q4_b580.py" paired --summary
python3 "$bench/q4_b580.py" fixed --revision "$rev" --batch batch.json --arms base combined --fixed-k 3 --rounds 1 --warmup 0
python3 "$bench/q4_b580.py" live --revision "$rev" --batch batch.json --trace \
  --arms base frequency combined --rounds 1 --warmup 0
python3 "$bench/q4_routes.py" "$cal" live/runs.jsonl --replay rows.safetensors distinct.safetensors recent.safetensors
python3 "$bench/q4_kernel_pair.py" build
python3 "$bench/q4_b580.py" kernel --revision "$rev" --server build/unpack-0/b70-serve \
  --variant build/unpack-1/b70-serve --arms base kernel --rounds 1 --warmup 0
```

To profile, compare logits and check plain greedy generation, use the same calibration IDs for both arms. The observational readbacks belong outside timing runs.

```bash
model=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
decode=(build/src/cli/b70-decode "$model" --spec off --max-len 16384 --kv-cache int8 --prefill-backend l0-int8 --parallel 1)
B70_Q4_PROFILE=4 B70_PREFILL_PROFILE=1 "${decode[@]}" --bench --prefill-length 128 --tg 32
for arm in base combined; do
  (
    if [ "$arm" = combined ]; then
      export B70_Q4_LEND=frequency B70_Q4_PROFILE_PATH=recent.safetensors
    fi
    B70_DUMP_ROUTES="$arm.bin" B70_Q4_LOGITS="$arm.f32" "${decode[@]}" \
      --ids "$cal/calibration.ids" --n 32 --prefill > "$arm.ids"
  )
done
for ext in f32 bin ids; do cmp "base.$ext" "combined.$ext"; done
```
