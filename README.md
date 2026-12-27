<div align="center">

# intel-arc-inference-server-B580

**An Intel Arc B580 fork of [intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) — hand-written Level Zero kernels, no PyTorch or vLLM underneath.**

Built on the upstream Intel Arc Pro B70 engine for 12 GiB Battlemage G21 (`bmg-g21`) cards, adding Mistral 5 Nano
with three-tier MXFP4 offloading, Qwen3-8B, dynamic expert placement and CPU offload for Qwen4-35B-A3B, and
hardware-timestamped waterfall traces behind an OpenAI- and Anthropic-compatible API.

<a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue?style=for-the-badge" alt="License"></a>
<img src="https://img.shields.io/badge/hardware-Arc%20B580%20(bmg--g21)-0071C5?style=for-the-badge&logo=intel&logoColor=white" alt="Arc B580">
<a href="https://github.com/urakozz/intel-arc-inference-server"><img src="https://img.shields.io/badge/upstream-v1.12.0-4c1?style=for-the-badge" alt="Upstream v1.12.0"></a>
<a href="https://discord.gg/dNWkGB9fvJ"><img src="https://img.shields.io/badge/discord-OpenArc-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>

[What this fork adds](#what-this-fork-adds) · [Arc B580 performance](#arc-b580-performance) · [Models](#models) · [Build](#build-for-arc-b580) · [Run](#run) · [Profiling](#profiling) · [Upstream B70 & B60](#upstream-arc-pro-b70-and-b60) · [Docs](#docs)

</div>

---

## What this fork adds

This repository extends [urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server)
for single-card 12 GiB Intel Arc B580 (`bmg-g21`) workstations while keeping full Arc Pro B70, B65 and B60
compatibility:

- **Mistral 5 Nano on one 12 GiB card.** Native MXFP4 routed experts tiered across VRAM, pinned host RAM and NVMe
  (`io_uring` `O_DIRECT`), union-batched GPU kernels, paired AVX-512/AVX2 CPU workers, an optional 2-bit Lloyd-Max
  funnel output head (`--m5-funnel-head`, freeing 576 MiB of VRAM for extra GPU experts), explicit host budgets
  (`--ram-gb`), workload RAM preload profiles (`B70_M5_RAM_PROFILE`), prefix caching and confidence-guided multi-token
  prediction ([docs/mistral5.md](docs/mistral5.md)).
- **Qwen4-35B-A3B tiered for 12 GiB VRAM.** Frequency-ranked spare expert slots (`B70_Q4_LEND=frequency`), workload
  routing profiles (`B70_Q4_PROFILE_PATH`), non-uniform per-layer VRAM budgets (`B70_Q4_NONUNIFORM=1`), dynamic
  two-tier placement (`B70_Q4_DYNAMIC_LEND=1`), adaptive decode-time promotion (`B70_Q4_DECODE_PROMOTE`), CPU offload
  for host experts with post-down overlap, in-window suffix lookup before DFlash drafting and layer-sliced prefill
  (`B70_PREFILL_LAYER_SLICE`) ([docs/qwen4-b580.md](docs/qwen4-b580.md)).
- **Qwen3-8B on Arc B580.** Tested with Goedel Prover V2 8B W4A16-g64: direct INT4 kernels for short prompt chunks,
  fused SiLU gate/up prefill, in-place KV prefix reuse that protects long prompts across short interruptions, top-64
  GPU candidate sampling and low-RSS streaming loads ([docs/17-running-models.md](docs/17-running-models.md#qwen3-8b)).
- **Hardware waterfall traces.** Setting `B70_CHROME_TRACE=trace.json` records Level Zero GPU kernel timestamps, CPU
  worker lanes, NVMe `io_uring` spans and handoff arrows for Chrome DevTools or Perfetto UI, paired with
  `tools/bench/chrome_trace_analyze.py` for before/after comparisons
  ([docs/environment-variables.md](docs/environment-variables.md)).
- **Full upstream serving stack.** Keeps OpenAI Chat/Completions, Anthropic Messages (`/v1/messages` for Claude
  Code), structured output, vision input (`--vision on`), prefix caching, DFlash 2 / DSpine / MTP speculative
  decoding, Prometheus `/metrics`, live `/v1/control/reconfigure` and multi-card B70/B60 modes.

---

## Arc B580 performance

Measured on one 12 GiB Intel Arc B580 (`bmg-g21`, 20 Xe-cores) and a Ryzen 5 7600 on Linux (`xe` driver). Full run
conditions, spreads, paired intervals and reproduction scripts live in [docs/benchmarks.md](docs/benchmarks.md) and
[docs/qwen4-b580.md](docs/qwen4-b580.md).

### Qwen4-35B-A3B

W4A16-g64 with DFlash 2, `--kv-cache int8`, `--prefill-backend l0-int8`, 16k KV pool, 4 slots, median of five paired
runs (measured on 1.5.3 before incremental expert publishing; see [docs/qwen4-b580.md](docs/qwen4-b580.md)):

| Setup | 1 request (t/s) | 4 requests total (t/s) | First token, 1 req (ms) |
|---|---:|---:|---:|
| Base placement | 69.2 (trie) | 80.9 (4x Lean) | 346 (46 tok) |
| **Combined profile + frequency lending** | **98.9** (trie) | **82.1** (4x Lean) | **339** (46 tok) |

### Mistral 5 Nano

Consolidated MXFP4 checkpoint, 8,192 context, `--prefill-backend l0-int8`, `--m5-funnel-head`, plain decode
(`--spec off`) on unseen prompts with a workload RAM preload profile
([docs/benchmarks.md](docs/benchmarks.md#mistral-5-expert-reads-on-new-prompts)):

| Host RAM budget | Code prompt (t/s) | Prose prompt (t/s) |
|---|---:|---:|
| Automatic | 47.5 (128 tok) | 45.2 (128 tok) |
| **27.5 GB** (`--ram-gb 27.5`) | **49.8** (128 tok) | **46.5** (128 tok) |

With confidence-guided speculative decoding (`--spec mtp --spec-max 3`), INT4 dense weights, `bf16` KV and router,
and 8,192 positions ([docs/benchmarks.md](docs/benchmarks.md#mistral-5-nano-on-arc-b580)):

| Setup | Automatic / 24.85 GB (t/s) | 27.5 GB (`--ram-gb 27.5`) (t/s) |
|---|---:|---:|
| CLI code (`l0`, INT8 head) | 64.5 (192 steps) | **71.6** (192 steps) |
| CLI prose (`l0-int8`, INT8 head) | 56.7 (192 steps) | **60.8** (192 steps) |
| CLI code (`l0`, `--m5-funnel-head`) | 72.5 (192 steps) | **80.7** (192 steps) |
| `b70-serve` HTTP (sampled, 1 GiB prefix) | 47.3 (193 tok) | **51.0** (193 tok) |

On a 2,037-token prompt crossing the 2,048-position sparse-attention boundary at 24.85 GB (`l0`), prompt ingestion ran
at **170.3 t/s** and decode at **55.2 t/s** ([docs/benchmarks.md](docs/benchmarks.md#long-prompt-and-worker-scheduling)).

### Qwen3-8B (Goedel Prover V2 8B)

W4A16-g64 with INT4 head, `bf16` KV, 12,288 positions per slot
([docs/benchmarks.md](docs/benchmarks.md#qwen3-8b-on-arc-b580)):

| Metric | 1 slot | 2 slots |
|---|---:|---:|
| Decode (LRU code, 128 tok) | **88.1** t/s | 86.9 t/s |
| First token, cold 5.8k review | 2,104 ms | 2,110 ms |
| First token, cached retry | **14.4 ms** (5,814 reused) | **16.3 ms** (5,814 reused) |
| First token, return after title interruption | **16.9 ms** (7,181 reused) | **18.0 ms** (7,181 reused) |
| Peak host RSS at startup | 724 MiB | 723 MiB |

---

## Models

| Model | Type | Cards | B580 status | Drafter |
|---|---|---|---|---|
| **Mistral 5 Nano** | MoE, MXFP4 experts (VRAM + RAM + NVMe) | 1 | Tested (8k context) | Built-in MTP (up to 3 drafts) |
| [**Qwen4-35B-A3B**](https://huggingface.co/urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ) | MoE, 256 experts (W4A16-g64) | 1 or 2 | Tested (expert offload, 16k pool); up to 524k / 1M on B70 | [DFlash 2](https://huggingface.co/urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound) or MTP |
| **Qwen3-8B** (e.g. Goedel Prover V2 8B) | Dense (W4A16-g64) | 1 | Tested (12k/slot, `bf16` KV) | None |
| [**Qwen3.8-27B**](https://huggingface.co/urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ) | Dense (W4A16-g64) | 1 or 2 | B70/B60 (262k context) | [DFlash 2](https://huggingface.co/urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound), [DSpine](https://huggingface.co/urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound) or MTP |
| [**Qwen3.8-Flash-Next**](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ) | MoE, 512 experts (int3 experts) | 2 (`tp`) | Two-card B70 (64k–262k) | [DFlash 2](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound) or MTP |
| [**Inkling 2 Mini**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Looped MoE | 1 or 2 | B70 (up to 1M on 2 cards) | [DFlash 2](https://huggingface.co/urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound) or built-in DSpark |
| [**d1-Omni-2B**](https://huggingface.co/LiquidAI/d1-Omni-2B) / [**d1-2B**](https://huggingface.co/LiquidAI/d1-2B) | Dense, one-pass decision model | 1 | 64k context (W8A8 or `bf16`) | None |

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini and Qwen3.8-27B accept images in chat requests with `--vision on`
([docs/17-running-models.md](docs/17-running-models.md#images)). Qwen3.8-Flash-Next needs 64 GB of RAM with its n-gram
table on NVMe, or 128 GB with `--n-gram-location ram`

---

## Build for Arc B580

You need Linux with the `xe` kernel driver, Intel's compute runtime and `ocloc` (tested with compute runtime
26.44.40734, IGC 2.43.x and Level Zero loader 1.34.0), **GCC 16** (C++26 with `-freflection` and `-fcontracts`),
CMake 3.22+, Ninja and Rust (for the tokenizer). Install `libwebp7` if you want WebP image input.

The default CMake kernel target is `bmg-g31` (Arc Pro B70). Always pass `-DB70_OCLOC_DEVICE=bmg-g21` when building
for an Arc B580 (or Arc Pro B60):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DB70_OCLOC_DEVICE=bmg-g21
cmake --build build -j
```

This builds `build/src/cli/b70-serve`, `build/src/cli/b70-decode`, `build/src/cli/b70-mistral5` and the ahead-of-time
compiled `bmg-g21` device binaries in `build/kernels/`. To run only the host unit tests without `ocloc`, configure
with `-DB70_DEVICE_KERNELS=OFF` and run `ctest --test-dir build`

<details>
<summary><b>Build a Docker image for Arc B580 (<code>bmg-g21</code>)</b></summary>
<br>

The [Dockerfile](Dockerfile) compiles GCC 16, Rust, Intel's compute runtime stack and the `bmg-g21` kernels into a
self-contained runtime image:

```sh
docker build --target runtime --build-arg B70_OCLOC_DEVICE=bmg-g21 -t b70-serve:bmg-g21 .
```

Run it with access to `/dev/dri` and your Hugging Face cache:

```sh
docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -p 8000:8000 \
  b70-serve:bmg-g21 urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1 --kv-cache int8 --prefill-backend l0-int8
```

</details>

<details>
<summary><b>Download model weights</b></summary>
<br>

The engine never downloads weights at runtime. Fetch the checkpoints you want into the Hugging Face cache once:

```sh
# Qwen4-35B-A3B (41 GB) and its DFlash 2 drafter
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound

# Qwen3.8-27B and its DFlash 2 (or optional DSpine) drafter
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound
hf download urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound

# Qwen3.8-Flash-Next (112 GB, two cards) and its DFlash 2 drafter
hf download urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ
hf download urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound

# Inkling 2 Mini (20 GB) and its DFlash 2 drafter
hf download thinkingmachines/Inkling-2-Mini
hf download urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound

# d1-Omni-2B (4 GB) and W8A8 export
hf download LiquidAI/d1-Omni-2B
hf download urakozz/d1-Omni-2B-W8A8-AutoRound
```

Mistral 5 Nano reads a local consolidated NemoChonk Nano checkpoint directory containing `params.json` and
`tekken.json` (with an optional routing profile at `$MODEL/m5_profile.bin`). Qwen3-8B reads a local GPTQ W4A16-g64
checkpoint directory containing `config.json` and the safetensors index.

</details>

---

## Run

### Mistral 5 Nano on Arc B580

Serve over HTTP (cards with up to 16 GiB VRAM automatically select INT4 dense projections; add `--m5-funnel-head`
and `--prefill-backend l0-int8` to free 576 MiB of VRAM for extra GPU experts and use XMX prefill, or `--ram-gb 27.5`
on a 32 GiB host when memory headroom allows):

```sh
build/src/cli/b70-serve "$MODEL" \
  --served-model-name mistral-5-nano \
  --max-len 8192 --port 8091 \
  --m5-funnel-head --prefill-backend l0-int8
```

For standalone runs, profiling or saving a workload RAM preload profile (`B70_M5_RAM_PROFILE`), use `b70-mistral5`
([docs/mistral5.md](docs/mistral5.md#reduce-expert-reads-on-new-prompts)):

```sh
build/src/cli/b70-mistral5 "$MODEL" \
  --profile "$MODEL/m5_profile.bin" \
  --m5-funnel-head --prefill-backend l0-int8 \
  --bench --n 128
```

### Qwen4-35B-A3B on Arc B580

Run on one 12 GiB card with the INT8 KV cache, INT8 prompt pass and DFlash 2 drafter:

```sh
build/src/cli/b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ \
  --parallel 1 --max-len 16384 --max-num-seqs 4 \
  --kv-cache int8 --prefill-backend l0-int8 --prefix-split-last
```

To use frequency-ranked spare slots and a workload routing profile on single-request code workloads, set
`B70_Q4_LEND=frequency` and `B70_Q4_PROFILE_PATH=/path/to/recent.safetensors` ([docs/qwen4-b580.md](docs/qwen4-b580.md)).
Additional dynamic placement, decode promotion and layer-sliced prefill switches are listed in
[docs/environment-variables.md](docs/environment-variables.md).

### Qwen3-8B on Arc B580

```sh
build/src/cli/b70-serve "$HOME/models/goedel-prover-v2-8b-w4g64" \
  --host 127.0.0.1 --max-len auto --max-num-seqs 2
```

### Server endpoints and controls

- **OpenAI & Anthropic APIs** on port 8000 (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, and
  `/v1/messages` for Claude Code; see [docs/17-running-models.md](docs/17-running-models.md)).
- **Health and metrics:** `GET /health` returns 503 while loading and 200 once ready; `GET /ready` returns 503 when
  the request queue is full; `GET /metrics` exposes Prometheus counters.
- **Coding-agent prefix reuse:** pass `--prefix-split-last` for agents that strip prior reasoning blocks from chat
  history so the next turn hits the prefix cache where the conversation actually diverged.
- **Concurrency:** pick `--max-num-seqs N` and the engine sizes context, cards and KV page pools from it, refusing at
  startup if a configuration does not fit.
- **Live reconfiguration:** switch speculation without reloading via
  `curl localhost:8000/v1/control/reconfigure -d '{"spec": "off"}'`

<details>
<summary><b>Recipes for other models (B70 / B60 / multi-card)</b></summary>
<br>

```sh
# Qwen4-35B-A3B on one B70 (262k bf16 KV, 524k with --kv-cache int8) or two cards (--parallel tp, up to 1M)
build/src/cli/b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --prefix-split-last

# Qwen3.8-Flash-Next on two B70 cards (64k context; --max-len 131072 or 262144 for more)
build/src/cli/b70-serve urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --prefix-split-last

# Inkling 2 Mini on one card
build/src/cli/b70-serve thinkingmachines/Inkling-2-Mini --prefix-split-last

# Qwen3.8-27B with DFlash 2 and INT8 prefill
build/src/cli/b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefill-backend l0-int8 --prefix-split-last

# Qwen3.8-27B with DSpine drafter on one card (faster on JSON and file edits)
build/src/cli/b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefix-split-last \
  --spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound

# d1-Omni-2B W8A8 decision server (POST /v1/decisions)
build/src/cli/b70-serve LiquidAI/d1-Omni-2B --prefill-backend l0-int8
```

</details>

---

## Profiling

Set `B70_CHROME_TRACE` on any `b70-serve`, `b70-decode` or `b70-mistral5` run to record a Chromium Trace Event JSON
waterfall with Level Zero hardware timestamps (`zeDeviceGetGlobalTimestamps`), CPU worker lanes, `io_uring` NVMe
spans, handoff arrows and tok/s counters:

```sh
B70_CHROME_TRACE=run.json build/src/cli/b70-mistral5 "$MODEL" \
  --profile "$MODEL/m5_profile.bin" --m5-funnel-head --prefill-backend l0-int8 --bench --n 64
```

Open `run.json` in Chrome DevTools Performance (`Load profile...`) or [Perfetto UI](https://ui.perfetto.dev/), or
compare GPU utilization, idle gaps and three-way GPU/CPU/NVMe overlap across two runs from the terminal:

```sh
python3 tools/bench/chrome_trace_analyze.py before.json --compare after.json
```

---

## Upstream Arc Pro B70 and B60

This fork is based on [urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server)
(synced through v1.12.0). If you are running Arc Pro B70, B65 or B60 cards and want prebuilt signed Docker images or
Linux release tarballs without compiling from source, upstream publishes images on Docker Hub.

<details>
<summary><b>Upstream B70 &amp; B60 prebuilt images and headline numbers</b></summary>
<br>

Upstream prebuilt Docker images (two B70 cards require kernel peer-to-peer and GuC firmware 70.83.0 or newer; see
[docs/guc-firmware.md](docs/guc-firmware.md)):

```sh
# Arc Pro B70 / B65 (bmg-g31)
docker pull urakozz/intel-arc-inference-server:1.12.0

# Arc Pro B60 (bmg-g21)
docker pull urakozz/intel-arc-inference-server:1.12.0-bmg-g21
```

Every upstream image is signed with [cosign](https://docs.sigstore.dev/cosign/) against [cosign.pub](cosign.pub):

```sh
cosign verify --key cosign.pub urakozz/intel-arc-inference-server:1.12.0
```

Upstream BetterBench decode scores (standard profile, thinking off, t/s) and prompt speeds on Arc Pro B70
([docs/benchmarks.md](docs/benchmarks.md)):

| Model | Setup | Score | Code | Prose | Prompt |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 1x B70 | 323 | 380 | 184 | 11,537 (4k, int8) |
| Qwen4-35B-A3B | 2x B70, `tp` | 372 | 433 | 205 | 17,431 (32k, int8) |
| Qwen3.8-Flash-Next | 2x B70, `tp` | 256 | 308 | 147 | 7,357 (32k, int8) |
| Inkling 2 Mini | 1x B70 | 191 | 216 | 131 | 5,417 (4k, int8) |
| Inkling 2 Mini | 2x B70, `tp` | 249 | 276 | 171 | 8,514 (4k, int8) |
| Qwen3.8-27B | 1x B70 | 136 | 169 | 71 | 3,329 (4k, int8) |
| Qwen3.8-27B | 2x B70, `tp` | 180 | 216 | 106 | 5,146 (4k, int8) |

For Arc Pro B60 measurements (Qwen4-35B-A3B at 128k context, code at 266 t/s and 4k prompt at 6,300 t/s), see
[docs/01-hardware.md](docs/01-hardware.md#arc-pro-b60) and [docs/benchmarks.md](docs/benchmarks.md#arc-pro-b60).

</details>

---

## Docs

[docs/README.md](docs/README.md) indexes the full documentation set. Key entry points for this fork:

- [docs/mistral5.md](docs/mistral5.md) — Mistral 5 Nano tiering, funnel head, RAM preload profiles and checkpoint checks
- [docs/qwen4-b580.md](docs/qwen4-b580.md) — Qwen4-35B-A3B placement, transfer costs and paired B580 measurements
- [docs/benchmarks.md](docs/benchmarks.md) — every measured B580, B60 and B70 speed table and reproduction command
- [docs/17-running-models.md](docs/17-running-models.md) — every server flag, API route, Qwen3-8B guide and per-model recipe
- [docs/environment-variables.md](docs/environment-variables.md) — runtime, expert-placement and `B70_CHROME_TRACE` switches
- [docs/04-architecture.md](docs/04-architecture.md) and [docs/12-kernels.md](docs/12-kernels.md) — engine and OpenCL C kernel design
- [docs/kubernetes.md](docs/kubernetes.md) — Helm chart for Kubernetes deployments

---

## Licence

Dual-licensed under AGPL-3.0-only ([LICENSE](LICENSE)) or a commercial licence ([LICENSING.md](LICENSING.md) explains
which applies).

Upstream engine written by Jürgen Kozyrev ([urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server)).
Join the community on the [OpenArc Discord](https://discord.gg/dNWkGB9fvJ).
