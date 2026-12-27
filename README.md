<div align="center">

# intel-arc-inference-server

**A fast LLM server for Intel Arc Pro B70 cards, written from scratch.**

Hand-written Level Zero kernels for every model it runs, no PyTorch or vLLM underneath, and an OpenAI-compatible
API built for long coding-agent sessions.

<a href="https://hub.docker.com/r/urakozz/intel-arc-inference-server"><img src="https://img.shields.io/docker/v/urakozz/intel-arc-inference-server?sort=semver&label=docker&style=for-the-badge&logo=docker&logoColor=white&color=2496ED" alt="Docker"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue?style=for-the-badge" alt="License"></a>
<img src="https://img.shields.io/badge/hardware-Arc%20Pro%20B70-0071C5?style=for-the-badge&logo=intel&logoColor=white" alt="Arc Pro B70">
<a href="https://discord.gg/dNWkGB9fvJ"><img src="https://img.shields.io/badge/discord-OpenArc-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>

[Performance](#performance) · [Models](#models) · [Install](#install) · [Run](#run) · [Docs](#docs)

</div>

---

## Highlights

- **Fast writing, on by default.** Every model drafts ahead with its MTP head or a DFlash 2 drafter. Qwen4-35B-A3B
  writes code at **380 t/s** on a single card. Qwen3.8-27B can also take Tencent's DSpine drafter, which guesses up to
  15 tokens at a time: JSON at **230 t/s** and file edits at 212 t/s on one card.
  Qwen3.8-Flash-Next writes code at **308 t/s** on two cards.
- **Fast prompts.** Qwen4-35B-A3B reads a 32k prompt at **17,431 t/s** on two cards, a 4k prompt at 11,537 t/s on one card.
- **Long context on modest hardware.** Qwen3.8-27B's full 262k tokens on one 32 GB card, Qwen4-35B-A3B's 524k, and
  1M tokens on two cards.
- **Several requests at once.** A coding agent and its subagents share the cards: 8 requests on Qwen4-35B-A3B write
  **592 t/s** in total on one card, 8 on Qwen3.8-Flash-Next 371 t/s on two cards; the other models take up to 4 a card.
- **One choice to make.** You pick how many requests run at once; the engine sizes context, cards and caches from
  that, and tells you at startup if something does not fit.

---

## Performance

Tokens per second, measured through the server with [BetterBench](https://github.com/GGZ14/BetterBench): sampled,
its standard profile, thinking off. **Score** is BetterBench's weighted mix of its eight categories. **Prompt** is how
fast a prompt is read: 4k / 32k.

### Qwen4-35B-A3B

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math | Prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **One card** | **323** | **380** | 342 | 479 | 230 | 297 | 184 | 294 | 414 | 11,537 (4k, int8) |
| Two cards, `tp` | 372 | 433 | 394 | 571 | 277 | 313 | 205 | 370 | 501 | 17,431 (32k, int8) |

### Qwen3.8-Flash-Next

| Setup | Score | Code | File edits | JSON | Reasoning | Summaries | Prose | Chat | Math | Prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Two cards, `tp`** | **256** | **308** | 308 | 348 | 183 | 215 | 147 | 225 | 315 | 7,357 (32k, int8) |

<details>
<summary><b>Several requests at once</b></summary>
<br>

Total tokens per second across all requests, greedy (BetterBench's concurrency sweep). One request is the same server
alone, for scale.

| Model | Setup | 1 request | 8 requests |
|---|---|---:|---:|
| Qwen4-35B-A3B | One card | 301 (int8) | 592 (int8) |
| Qwen4-35B-A3B | Two cards, `tp` | 344 (int8) | 627 (int8) |
| Qwen4-35B-A3B | Two cards, `replica` (a model copy per card) | 277 | 802 |
| Qwen3.8-Flash-Next | Two cards, `tp` | 206 (int8) | 371 (int8) |

</details>

### Other models

| Model | Setup | Score | Code | Prose | Prompt |
|---|---|---:|---:|---:|---:|
| Inkling 2 Mini | one card | 191 | 216 | 131 | 5,417 (4k, int8) |
| Inkling 2 Mini | two cards, `tp` | 249 | 276 | 171 | 8,514 (4k, int8) |
| Inkling 2 Mini | one card, DSpark drafter | 141 | 152 | 93 | 5,417 (4k, int8) |
| Inkling 2 Mini | two cards, `tp`, DSpark drafter | 187 | 207 | 115 | 8,514 (4k, int8) |
| Qwen3.8-27B | one card | 136 | 169 | 71 | 3,329 (4k, int8) |
| Qwen3.8-27B | one card, DSpine drafter | 142 | 168 | 58 | 3,329 (4k, int8) |
| Qwen3.8-27B | two cards, `tp` | 180 | 216 | 106 | 5,146 (4k, int8) |

Inkling 2 Mini's own DSpark drafter (`--spec mtp`) is slower than DFlash 2 in every category, so DFlash 2 is the
default when it is downloaded.

DSpine pays off on structured output: on one card Qwen3.8-27B writes JSON at 230 t/s with it against 185 with DFlash 2,
and file edits at 212 against 163, but plain prose is slower with it, so DFlash 2 stays the default.

Prompt speeds use the faster int8 prompt pass (`--prefill-backend l0-int8`) at `--max-len 33280`. More numbers: [docs/benchmarks.md](docs/benchmarks.md).

### d1-Omni-2B

LiquidAI's d1-Omni-2B reads a text and answers questions about it in one prompt pass, with no generation.
Milliseconds for one pass:

| Pass | Setup | 200 tokens | 1k tokens | 4k tokens | 16k tokens |
|---|---|---:|---:|---:|---:|
| **W8A8** (`--prefill-backend l0-int8`) | one card | **7.1** | 17.9 | 89 | 577 |
| bf16 | one card | 16.0 | 67.3 | 137 | 928 |

---

## Models

We run our own int4 quantisations (AutoRound, group 64, GPTQ format); Inkling 2 Mini runs its own release, and
d1-Omni-2B its own release or our W8A8 export for the faster pass.

| Model | Type | Cards | Context | Drafter |
|---|---|---|---|---|
| [**Qwen4-35B-A3B**](https://huggingface.co/urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ) | MoE, 256 experts | 1 or 2 | 262k, 524k with int8 KV, 1M on two cards | [DFlash 2](https://huggingface.co/urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound) |
| [**Qwen3.8-Flash-Next**](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ) | MoE, 512 experts | 2 | 64k, up to 262k | [DFlash 2](https://huggingface.co/urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound) |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | looped MoE | 1 or 2 | 1M on two cards | [DFlash 2](https://huggingface.co/urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound) |
| [Qwen3.8-27B](https://huggingface.co/urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ) | dense | 1 or 2 | 262k | [DFlash 2](https://huggingface.co/urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound), or [DSpine](https://huggingface.co/urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound) on one card |
| [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) | dense, answers in one pass, no generation | 1 | 64k | none |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B) | the same text model, bf16 pass only | 1 | 64k | none |

Source builds also run [Mistral 5 Nano](docs/mistral5.md) on one card with MXFP4 experts split across the GPU,
host RAM and NVMe. See the [Arc B580 measurements](docs/benchmarks.md#mistral-5-nano-on-arc-b580)

Qwen3.8-Flash-Next needs 64 GB of RAM and a fast NVMe for its n-gram table (128 GB of RAM to hold it in memory with
`--n-gram-location ram`).

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini and Qwen3.8-27B read images in chat requests with `--vision on`
(their vision tower on card 0; see [images](docs/17-running-models.md#images) and
[Inkling 2 Mini's](docs/17-running-models.md#images-inkling-2-mini)); d1 reads text only.

---

## Install

You need Linux with the `xe` kernel driver. Two cards also need peer-to-peer between them (native from kernel 7.4)
and the cards' GuC firmware 70.83.0 or newer: older versions hang a card now and then
([how to check and update](docs/guc-firmware.md)).

```sh
docker pull urakozz/intel-arc-inference-server:1.12.0
```

The image runs on the Arc Pro B70 and B65. The Arc Pro B60 is another die and takes its own build: the image
`urakozz/intel-arc-inference-server:<version>-bmg-g21` or the tarball
`intel-inference-server-<version>-bmg-g21-linux-x86_64.tar.gz` ([the B60](docs/01-hardware.md#arc-pro-b60))

The engine never downloads models. Fetch the one you want into the Hugging Face cache once:

```sh
# Qwen4-35B-A3B (41 GB) and its drafter
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound

# Qwen3.8-Flash-Next (112 GB) and its drafter
hf download urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ
hf download urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound

# Inkling 2 Mini (20 GB) and its drafter
hf download thinkingmachines/Inkling-2-Mini
hf download urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound

# Qwen3.8-27B and its drafter
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound
# optional: the DSpine drafter for JSON and file edits on one card
hf download urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound

# d1-Omni-2B (4 GB) and our W8A8 export for the faster pass
hf download LiquidAI/d1-Omni-2B
hf download urakozz/d1-Omni-2B-W8A8-AutoRound
```

<details>
<summary><b>Verify the image</b></summary>
<br>

Every image is signed with [cosign](https://docs.sigstore.dev/cosign/) by its digest, and carries an SBOM (the list
of packages in it) and its build provenance. The public key is [cosign.pub](cosign.pub) at the root of this
repository and on every GitHub release:

```sh
curl -LO https://raw.githubusercontent.com/urakozz/intel-arc-inference-server/main/cosign.pub
cosign verify --key cosign.pub urakozz/intel-arc-inference-server:1.12.0
```

`cosign verify` lists the checks it made and exits non-zero when no valid signature matches the key. To read the SBOM
or the provenance:

```sh
docker buildx imagetools inspect urakozz/intel-arc-inference-server:1.12.0 --format '{{ json .SBOM.SPDX }}'
docker buildx imagetools inspect urakozz/intel-arc-inference-server:1.12.0 --format '{{ json .Provenance.SLSA }}'
```

</details>

<details>
<summary><b>Offline install: a USB stick</b></summary>
<br>

On a machine with internet access, pull and verify the image as above, fetch the models with `hf download`, then save
both to a stick formatted exFAT or ext4 (FAT32 stops at 4 GB a file). A tar file keeps the Hugging Face cache's
links, which exFAT cannot hold:

```sh
docker save urakozz/intel-arc-inference-server:1.12.0 | gzip > /media/usb/b70-serve-1.12.0.tar.gz
tar -C ~/.cache/huggingface -cf /media/usb/hf-models.tar hub/models--urakozz--Qwen4-35B-A3B-*
```

On the offline machine:

```sh
docker load -i /media/usb/b70-serve-1.12.0.tar.gz
mkdir -p ~/.cache/huggingface && tar -C ~/.cache/huggingface -xf /media/usb/hf-models.tar
```

The engine never downloads anything, so it starts from these as it would online. The tarball below travels the same
way. Its GPU packages are fetched on a connected machine with the same Ubuntu release that does not have them yet:
`apt-get install --download-only` puts each package and every dependency that machine lacks into its apt cache
(`/var/cache/apt/archives`), and the stick's copy of those files is installed with `sudo apt install ./*.deb`

</details>

<details>
<summary><b>Without Docker: the tarball</b></summary>
<br>

`intel-inference-server-<version>-linux-x86_64.tar.gz` holds `bin/b70-serve`, `bin/b70-decode` and the compiled
kernels. The host also needs the GPU packages the Docker image and the kernels are built with - compute runtime
26.44.40734.11, IGC 2.43.10, gmmlib 22.10.2 and the Level Zero loader 1.34.0, from Intel's graphics PPA (the
command below) - and glibc 2.43 or newer; libwebp 7 (`libwebp7`) for WebP image input (without it b70-serve starts,
says so, and refuses WebP images).

```sh
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
sudo apt install libze1=1.34.0-1~26.04~ppa1 libze-intel-gpu1=26.44.40734.11-1~26.04~ppa1 \
  libigc2=2.43.10-1~26.04 libigdfcl2=2.43.10-1~26.04 libigdgmm12=22.10.2-1~26.04~ppa1
```

```sh
tar -xzf intel-inference-server-1.12.0-linux-x86_64.tar.gz
./intel-inference-server-1.12.0/bin/b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
```

</details>

<details>
<summary><b>Build from source</b></summary>
<br>

With the [Dockerfile](Dockerfile) (`docker build -t urakozz/intel-arc-inference-server .`), or directly with Intel's
compute runtime and `ocloc`, the Level Zero loader, GCC 16, CMake and Rust (for the tokenizer):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

</details>

---

## Run

```sh
B70="docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
    -v $HOME/.cache/huggingface:/root/.cache/huggingface -p 8000:8000 urakozz/intel-arc-inference-server:1.12.0"

$B70 urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --prefix-split-last
```

That serves an OpenAI-compatible API on port 8000, and Anthropic's Messages API for Claude Code
(docs/17-running-models.md). `GET /health` answers 503 while the model loads and 200 once it
serves; `GET /ready` also answers 503 while the request queue is full. For Kubernetes there is a Helm chart
([docs/kubernetes.md](docs/kubernetes.md)). The drafter, the prefix cache and the model's own sampling settings are on by default.
`--prefix-split-last` is for coding agents such as opencode that drop the model's reasoning from the history: the next
turn then hits the prefix cache exactly where it changed. Leave it off for benchmarks.

<details>
<summary><b>Recipes per model</b></summary>
<br>

```sh
# Qwen4-35B-A3B on one card, 262k context
$B70 urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1 --prefix-split-last
#   --kv-cache int8            524k context
#   --prefill-backend l0-int8  the faster prompt pass
#   --parallel tp              two cards

# Qwen3.8-Flash-Next on two cards, 64k context (--max-len 131072 or 262144 for more)
$B70 urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --prefix-split-last

# Inkling 2 Mini on one card
$B70 thinkingmachines/Inkling-2-Mini --prefix-split-last

# Qwen3.8-27B, fastest: the drafter and the int8 prompt pass
$B70 urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefill-backend l0-int8 --prefix-split-last
# Qwen3.8-27B with the DSpine drafter, one card
$B70 urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefix-split-last \
    --spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound
# Qwen3.8-27B, full 262k context on one 32 GB card
$B70 urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --spec mtp --kv-cache int8 --prefix-split-last

# d1-Omni-2B on one card, the W8A8 pass; it answers d1's requests on POST /v1/decisions (docs/17-running-models.md)
$B70 LiquidAI/d1-Omni-2B --prefill-backend l0-int8
```

</details>

### How many requests at once

The one setting to choose is `--max-num-seqs N`. The engine sizes everything else from it.

| N | What you get |
|---|---|
| **1** (default) | One session with the largest context that fits. On two cards every layer is split over both (`tp`), the fastest single session. |
| **8** | A coding agent with subagents. The requests share the KV cache: the main session uses most of it while subagents run short, and a paused session resumes from the prefix cache in about a second. Qwen4-35B-A3B on one card, or on two (a model copy per card by default, or one copy split over both with `--parallel tp` for about twice the KV room); Qwen3.8-Flash-Next on two cards. The other models take up to 4 a card |

Each request can set its reasoning effort (`reasoning_effort`: `xhigh`, `high`, `low` or `off`). The drafter can be
switched on a running server without a reload:
`curl localhost:8000/v1/control/reconfigure -d '{"spec": "off"}'`. Every flag and recipe:
[docs/17-running-models.md](docs/17-running-models.md).

---

## Docs

[docs/README.md](docs/README.md) is the index. Start with [the architecture](docs/04-architecture.md),
[running models](docs/17-running-models.md) and [the kernels](docs/12-kernels.md).

## Licence

AGPL-3.0-only ([LICENSE](LICENSE)), with a commercial licence for companies that cannot work under the AGPL:
[LICENSING.md](LICENSING.md) explains which applies to you.

Written by Jürgen Kozyrev. Join us on the [OpenArc Discord](https://discord.gg/dNWkGB9fvJ).
