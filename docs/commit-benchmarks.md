# Arc B580 commit benchmarks

The fork's 45 feature commits retain the original author and committer timestamps of their source commits.
Some author dates precede the upstream 1.12.0 base because the work was rebased. We measured each tree on
December 28, 2026 (UTC+02), including the subsequent cleanup commits. The dates in the table are author dates.

## Reading the results

- **CPU** measures cold INT4 expert evaluation on one Ryzen 5 7600 thread with AVX-512. The probe warms up,
  streams 192 MiB before each trial, then evaluates 64 experts with one input row each. Each row reports the
  median time per expert over 11 trials and the corresponding weight bandwidth in decimal GB/s.
- **GPU** measures the full Goedel Prover V2 8B GPTQ W4A16-g64 model on a 12 GiB Arc B580. Each measured
  checkpoint used its own Release decoder and G21 kernels. One synthetic run ingests 512 copies of token 100
  and generates 128 tokens with BF16 KV and speculation disabled. A dash means that checkpoint had no GPU run.
- The CPU workload stays the same across models, build changes and documentation commits. Many revisions
  produce the same benchmark binary. The CPU series ran on a shared system. The inference service was stopped
  for the GPU runs. Use repeated, interleaved runs to investigate small changes.
- **Correctness** was checked separately. The original and cleaned decoders produced the same 32 token IDs for
  the Qwen3 Hello prompt. The Mistral 5 Nano checkpoint passed the GPU kernel tests and the inference test
  covering prompt logits, prefix restoration and speculative decoding.

## Reproduce

Run on Linux with GCC 16, Ninja and the [build dependencies](../README.md#build-for-arc-b580).
The CPU script builds the first-parent range in a temporary clone before measuring. The base is exclusive.
To include the upstream baseline, use `9b526451^` as the first argument.
Only run it on revisions you trust, since it executes the build scripts and binaries from each checkout.

```sh
python3 tools/bench/commit_range.py 9b526451 HEAD > /tmp/arc-cpu.csv
```

For a GPU checkpoint, build the chosen revision in its own build directory, then run the decoder against the local
checkpoint. Keep the same driver, model and settings across runs.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DB70_OCLOC_DEVICE=bmg-g21 -DB70_QWEN3=ON
cmake --build build --target b70-decode -j4
flock "$HOME/.b70-gpu.lock" build/src/cli/b70-decode "$HOME/models/goedel-prover-v2-8b-w4g64" \
  --bench --depth 512 --tg 128 --max-len 2048 --kv-cache bf16 --spec off
```

## Measurements

The history retains the upstream base. For each consolidated feature, `Source-commit` identifies the original
author and committer metadata, and `Source-snapshot` identifies the integrated source tree, including any merge
resolutions. The last historical tree matches `b22f5727`. The remaining rows cover the cleanup and benchmark tools.
Each commit records its own CPU result in the `Bench-CPU` trailer, including this report's commit.
The nine decoder measurements also appear in `Bench-B580` trailers.

| Commit | Author date | Change | CPU µs/expert | CPU GB/s | GPU prefill tok/s | GPU decode tok/s |
|---|---|---|---:|---:|---:|---:|
| `9b5264515b` | 2026-12-21 | Upstream 1.12.0 baseline | 357.9 | 7.30 | — | — |
| `a4c28516b7` | 2026-12-14 | build(arc): recognize the B580 and emit G21 device binaries | 358.3 | 7.29 | — | — |
| `a3145c3286` | 2026-12-14 | feat(qwen4): rank spare expert slots by routing frequency | 361.0 | 7.23 | — | — |
| `f5896e0edc` | 2026-12-14 | feat(cache): reuse prompt KV across requests and short interruptions | 361.7 | 7.22 | — | — |
| `c6299398e0` | 2026-12-14 | feat(qwen3): serve and decode GPTQ 8B checkpoints on one GPU | 355.6 | 7.34 | — | — |
| `52f91d4f8a` | 2026-12-14 | feat(prefill): stream Qwen3.8 weights from BF16 checkpoints | 361.9 | 7.21 | — | — |
| `b1300dda89` | 2026-12-14 | feat(bench): measure Qwen4 routing and B580 offload costs | 365.3 | 7.15 | 2660.0 | 87.9 |
| `98bb87eed3` | 2026-12-20 | feat(mistral5): run Nano with Tekken and tiered MXFP4 experts | 361.1 | 7.23 | 2756.2 | 87.9 |
| `06787e5cfd` | 2026-12-20 | feat(cache): capture multiple prefix snapshots in one prefill pass | 358.3 | 7.29 | — | — |
| `c7543ebfb9` | 2026-12-20 | perf(qwen4): retarget GPU expert slots from live decode routes | 367.4 | 7.11 | — | — |
| `09554cd742` | 2026-12-20 | perf(dflash): stage draft selection locally and audit register spills | 362.3 | 7.21 | — | — |
| `5133d1cd26` | 2026-12-21 | perf(scheduler): interleave prompt layers with streaming decode | 357.8 | 7.30 | — | — |
| `9555bb5db8` | 2026-12-21 | perf(qwen4): promote hot experts within per-layer memory budgets | 364.2 | 7.17 | — | — |
| `041a21b364` | 2026-12-21 | perf(prefill): size multi-slot Qwen4 scratch by local head count | 362.7 | 7.20 | — | — |
| `a3aa7c8c68` | 2026-12-21 | perf(l0): reuse upload lists and bound host spin waits | 360.3 | 7.25 | — | — |
| `548b59c15c` | 2026-12-21 | feat(scheduler): bound prompt slices and protect restored prefixes | 360.0 | 7.25 | — | — |
| `4f9f9a8f41` | 2026-12-21 | feat(qwen4): offload 35B-A3B host experts to the CPU | 360.7 | 7.24 | — | — |
| `2772cb04d9` | 2026-12-21 | perf(cache): reuse turn boundaries and match suffixes before drafting | 359.3 | 7.27 | 2721.1 | 87.9 |
| `6a326a7908` | 2026-12-25 | perf(cpu): fuse Q4 expert dispatch on AVX2 and AVX-512 | 357.4 | 7.31 | — | — |
| `f53cae7418` | 2026-12-26 | perf(lookup): score suffix matches and reuse Jacobi candidates | 359.7 | 7.26 | — | — |
| `4257133f27` | 2026-12-26 | perf(qwen4): overlap CPU experts with draft verification | 360.2 | 7.25 | — | — |
| `1d4629ed37` | 2026-12-26 | feat(server): restore tool-scoped reasoning and accelerate grammar masks | 358.0 | 7.29 | 2614.7 | 87.9 |
| `b0b7d640d1` | 2026-12-26 | perf(mistral5): stream cold experts with direct io_uring reads | 356.5 | 7.32 | — | — |
| `df6c646786` | 2026-12-26 | feat(mistral5): add a two-bit funnel head with INT8 rescoring | 361.3 | 7.23 | — | — |
| `4dd473cb2d` | 2026-12-26 | feat(kernels): add rotated K8/V4 attention and a B580 probe | 360.2 | 7.25 | 2612.2 | 87.9 |
| `559238b1dc` | 2026-12-26 | feat(trace): export CPU, GPU and NVMe timelines to Perfetto | 362.4 | 7.21 | — | — |
| `2c2e218a10` | 2026-12-26 | perf(mistral5): fuse MXFP4 expert batches and overlap NVMe reads | 354.8 | 7.36 | — | — |
| `64440c883c` | 2026-12-26 | perf(qwen4): overlap post-down CPU work with GPU projections | 360.0 | 7.25 | — | — |
| `444c4f684c` | 2026-12-26 | chore(ci): align host checks with streaming and retire stale guidance | 359.8 | 7.26 | — | — |
| `9d1661b63f` | 2026-12-26 | feat(trace): measure concurrent expert work across worker threads | 361.6 | 7.22 | — | — |
| `afda18fd9a` | 2026-12-26 | perf(mistral5): group wide INT8 loads and evict cold preloads first | 355.1 | 7.35 | — | — |
| `1d7139a4c3` | 2026-12-26 | feat(trace): record hardware timestamps for Qwen3 decode replays | 357.8 | 7.30 | — | — |
| `d71fc84344` | 2026-12-26 | fix(qwen4): bound expert checks per GPU submission | 361.4 | 7.22 | — | — |
| `d50a8701f9` | 2026-12-26 | perf(mistral5): tile cold W2 reads separately from cached experts | 356.2 | 7.33 | — | — |
| `1cd02ea254` | 2026-12-26 | perf(qwen3): group adjacent slices in down projections | 352.6 | 7.41 | 2723.3 | 90.2 |
| `344421c201` | 2026-12-26 | perf(mistral5): preload host experts from routing profiles | 354.2 | 7.37 | — | — |
| `33bf5e1b79` | 2026-12-27 | docs(arc): document B580 models and deployment options | 356.0 | 7.33 | — | — |
| `6645d998c4` | 2026-12-27 | feat(trace): attribute GPU gaps to workers and snapshot transfers | 354.2 | 7.37 | — | — |
| `1191922e4f` | 2026-12-27 | perf(mistral5): tune MXFP4 locality and expose the host RAM budget | 362.1 | 7.21 | — | — |
| `92560ff8f7` | 2026-12-27 | feat(mistral5): adapt draft length to verification confidence | 360.3 | 7.25 | 2723.9 | 90.4 |
| `2d3d9649fb` | 2026-12-27 | perf(mistral5): specialize short projections and coalesce W2 loads | 358.6 | 7.28 | — | — |
| `b271cffb32` | 2026-12-27 | perf(mistral5): defer W2 promotion and warm frequent embeddings | 354.3 | 7.37 | — | — |
| `8f372470f1` | 2026-12-27 | perf(mistral5): rescore two-bit draft candidates on the GPU | 358.1 | 7.29 | — | — |
| `db61e9bf87` | 2026-12-27 | perf(server): reduce sampling overhead and logits readback | 358.3 | 7.29 | — | — |
| `f8101e031a` | 2026-12-27 | docs(arc): streamline the B580 quick start and benchmarks | 359.9 | 7.26 | — | — |
| `75790abb72` | 2026-12-27 | perf(mistral5): parallelize routing and consolidate expert dispatch | 362.1 | 7.21 | 2742.9 | 90.1 |
| `9f8df30bec` | 2026-12-28 | refactor(tests): split CMake suites and restore host coverage | 361.1 | 7.23 | — | — |
| `2d7c11da77` | 2026-12-28 | refactor(mistral5): isolate logits and prefix snapshot transfers | 355.9 | 7.34 | — | — |
| `6251ad375e` | 2026-12-28 | refactor(build): share inference targets and Mistral kernel dependencies | 359.9 | 7.25 | — | — |
| `0471c74933` | 2026-12-28 | refactor(cli): share prompt readers and pending token selection | 357.9 | 7.30 | — | — |
| `cfa496fe7e` | 2026-12-28 | chore(quantize): drop the unused NumPy import from Qwen3 RTN | 363.8 | 7.18 | — | — |
| `f0e4ec3095` | 2026-12-28 | feat(bench): measure cold INT4 expert throughput across a commit range | 357.0 | 7.31 | 2754.3 | 90.4 |
