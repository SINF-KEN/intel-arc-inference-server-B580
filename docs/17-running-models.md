# Running the models

How to serve each supported model: the commands, the flags, the HTTP API, and what each model gives in context and
requests. How the engine works is in [04-architecture.md](04-architecture.md); measured speeds are in
[benchmarks.md](benchmarks.md).

- [b70-serve flags](#b70-serve-flags)
- [Before you start](#before-you-start), [two and four cards](#two-cards), [several requests at once](#several-requests-at-once)
- [Connecting a client](#connecting-a-client): OpenAI and Anthropic APIs, keys, health, metrics, traces, images, the
  disk tier
- [Speculative decoding](#speculative-decoding) and [reproducible output](#reproducible-output)
- The models: [Qwen4-35B-A3B](#qwen4-35b-a3b), [Qwen3.8-Flash-Next](#qwen38-flash-next),
  [Qwen3.8-27B](#qwen38-27b), [Inkling 2 Mini](#inkling-2-mini), [d1-Omni-2B and d1-2B](#d1-omni-2b)

`b70-decode`, the command-line decoder and benchmark, is in [18-development.md](18-development.md), environment
variables in [environment-variables.md](environment-variables.md).

## b70-serve flags

`b70-serve`:

| flag | default | what it does |
|---|---|---|
| `<snapshot-or-repo>` | required | a Hugging Face repo id in the local cache, or a snapshot directory; never downloads |
| `--max-num-seqs N` | `1` | how many requests run at once. They share one KV cache per model copy, and any one may use all of it. The most per model and mode: [Several requests at once](#several-requests-at-once). d1-2B and d1-Omni-2B do not take it: up to 8 waiting sequences share one pass on their own |
| `--max-len auto\|L` | `auto` | context length (the most one request may use with `--max-num-seqs`). `auto`: the largest that fits, up to the model's trained context; Qwen4-35B-A3B picks a shorter one for speed (its section) |
| `--parallel auto\|1\|tp\|replica\|replica-tp` | `auto` | `1`: one card. `tp`: every layer split over two cards (needs peer-to-peer between them). `replica`: a model copy per card. `replica-tp` (four cards): two pairs of cards behind one server, each pair `tp`. What `auto` picks per model: [Two and four cards](#two-cards) |
| `--spec auto\|off\|mtp\|dflash` | `auto` | speculative decoding: a drafter guesses tokens and the model checks them all in one pass. `mtp` is the model's own head (Inkling 2 Mini: its DSpark drafter), `dflash` a separate draft model, `auto` the DFlash 2 drafter when it is in the Hugging Face cache and the model's own otherwise; the `spec:` startup line names the one in use. See [Speculative decoding](#speculative-decoding) |
| `--spec-max K` | the most | the drafter's cap on guesses per step: 1 to 3 with `mtp` (Inkling 2 Mini: 1 to 7); with `dflash` 1 to 7 for DFlash 2 and 1 to 15 for DSpine |
| `--draft-model PATH` | none | the draft model, a repo id or a directory. `--spec dflash` needs it for Qwen3.8-27B; every other model finds its DFlash 2 drafter in the Hugging Face cache, and so does `--spec auto` on every model. The drafters: [Speculative decoding](#speculative-decoding) |
| `--kv-cache bf16\|int8` | `bf16` | how the context is stored; `int8` halves it (more context, more requests) |
| `--prefill-backend l0\|l0-int8` | `l0` | the prompt pass: bf16, or int8 on the matrix engines, which is faster. On Qwen3.8-27B and Inkling 2 Mini it turns `--kv-cache int8` on. The int8 pass is a lossy approximation of the bf16 one: [16-int8-prefill.md](16-int8-prefill.md) |
| `--prefix-cache-gb auto\|N` | `auto` | the prefix cache in pinned system RAM, locked against swap when `ulimit -l` covers it; `auto` = the smallest of 32 GiB, half the RAM and what is free minus 8 GiB, off below 4 GiB; `0` = off. See [host memory](#host-memory) |
| `--prefix-cache-disk DIR` | off | also keep the prefix cache's entries in `DIR`: they outlive their eviction from RAM and a restart, and a long session pushed out of RAM comes back from the disk instead of being read again. Needs the RAM cache (not `--prefix-cache-gb 0`); see [the disk tier](#the-disk-tier) |
| `--prefix-cache-disk-gb auto\|N` | `auto` | the most `DIR` may hold, GiB, counting every model's files in it (the oldest used go first); `auto` = half of what the filesystem can give it, at most 64 GiB; refused below 1 GiB |
| `--thinking-key-file F` | off | sign `/v1/messages` thinking blocks with the key in `F` (32 bytes or more), shared by several servers behind one load balancer so a block one signed verifies on another; refused at start when `F` cannot be read. Off, each server makes and keeps its own key; see [Claude Code and other Anthropic API clients](#claude-code-and-other-anthropic-api-clients) |
| `--prefix-split-last` | off | for chat clients that drop the reasoning (opencode): the next turn is a prefix cache hit exactly where it diverges. On for agentic sessions, off for benchmarks |
| `--reasoning-budget N` | `-1` | chat requests: the most tokens of reasoning before the server writes the close of the reasoning and the model answers. `-1`: no cap, `0`: no reasoning. A request's own `reasoning_budget_tokens`, `thinking_budget_tokens` or `thinking_token_budget` (vLLM's field) wins; `-1` there means the flag's value |
| `--override-generation-config JSON` | none | vLLM's flag: sampling defaults over the model's `generation_config.json`, e.g. `'{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}'`; also `min_p`, `repetition_penalty`, `frequency_penalty`, each checked as a request's field. A temperature above 0 samples, `0` is greedy. A request's own fields win. A `top_k` above 64, or a penalty that raises scores, reads each token's whole vocabulary row back, which slows decode. Its `presence_penalty` replaces the built-in one; `0` turns it off ([sampling defaults](#connecting-a-client)) |
| `--host H`, `--port P` | `0.0.0.0`, `8000` | where it listens |
| `--served-model-name NAME` | none | the name `/v1/models` lists the model under (vLLM's flag); without it the model's own - the repo id, or the snapshot directory's name |
| `--log-requests DIR` | off | one JSON file per request: timings, body, ids, text (with reasoning: its ids and the time its last id came) |
| `--metrics` | off | `GET /metrics`: Prometheus text under vLLM's metric names, so vLLM's Grafana dashboard reads it as is; see [Metrics](#metrics) |
| `--otlp-traces-endpoint URL` | off | with `--metrics`: one OpenTelemetry trace a request, sent as OTLP/HTTP JSON to `URL` (vLLM's flag); refused without `--metrics`; see [Traces](#traces) |
| `--max-queued-requests N` | 4 may wait, then 503 | the most requests that may wait for a turn beyond the ones running (with `--parallel replica-tp`, a pair's each); one more gets 429 with `Retry-After: 1`, an OpenAI error (`rate_limit_exceeded`) on the OpenAI routes and a `rate_limit_error` on `/v1/messages`, and `GET /ready` answers 503 while the queue is full; see [Health, readiness and limits](#health-readiness-and-limits) |
| `--request-timeout S` | no limit | a request still running `S` seconds after it arrived, its wait in the queue counted, ends with the output it has and `finish_reason` `"timeout"`, streamed or not; on `/v1/messages` its `stop_reason` is `max_tokens`. d1-Omni-2B and d1-2B refuse it |
| `--api-key KEY` | off | every request must send this key: `Authorization: Bearer KEY`, or on `/v1/messages` also `x-api-key: KEY`. A request with a wrong key or none is refused with 401. `GET /health`, `/ready` and `/metrics` are never checked. Without the flag, `B70_API_KEY` from the environment when it is set; see [API key](#api-key) |
| `--api-keys FILE` | off | named keys, one a line with its sha256 and optional `max_concurrent=N` and `tokens_per_minute=N`, read again when the file changes. Every request must send one of them, `/metrics` too; a key past a limit gets 429. The name shows on the request log, the metrics and the traces. Not with `--api-key`. Without the flag, `B70_API_KEYS_FILE`; see [Per-user API keys](#per-user-api-keys) |
| `--session-record` | off | record each request's token ids under `~/.cache/b70/session-lookup` (at most 256 MiB per vocabulary, oldest first); nothing leaves the machine. For a server one person uses: on a shared server one user's speed can reveal whether a text was in another's sessions |
| `--stream-bf16 auto\|serial` | off | Qwen3.8-27B BF16: stream the original BF16 checkpoint from VRAM, RAM and SSD on one card (`auto` uses lossless 3-bit+escape compression, hybrid CPU AVX-512 + GPU XMX execution, async copy and speculative decoding; `serial` waits for each uncompressed read) |
| `--m5-int4-head` | off | Mistral 5: quantize the output projection to INT4 g64 (changes logits) |
| `--m5-funnel-head` | off | Mistral 5: two-stage 2-bit Lloyd-Max funnel output projection with CPU INT8 Stage-2 rescore (193 MiB VRAM, 769 MiB RAM) |
| `--m5-int8-gate` | off | Mistral 5: quantize the router to INT8 (can change expert choices) |
| `--m5-cpu-threads N` | physical cores (0) | Mistral 5 uses N expert workers, physical cores first. The caller keeps its CPU affinity and handles the work itself when N is 1. |
| `--ram-gb GB` | automatic (0) | Mistral 5 host budget in decimal GB, including expert weights and the prefix cache. An explicit value overrides the automatic reserve. See [sizing host memory](mistral5.md#reduce-expert-reads-on-new-prompts) |
| `--session-lookup` | off | draft repeats from earlier recordings (`--session-record`) and from tracked files, wherever the drafter supports prompt lookup. The server builds and refreshes the store while idle. `b70-lookup <model> add-tree DIR` names a directory of files and `drop-tree DIR` drops it, `status` (the default) shows the store, `rebuild` builds it at once and `forget` deletes the recordings, the named directories and the store (with the server stopped); the tool is built from source with the engine |
| `--layers N` | - | development mode, Qwen3.8-Flash-Next on `tp`: load its first N layers only |
| `--host-experts auto\|gpu\|cpu` | `auto` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: how experts held in host RAM are served. `auto` picks per step from a startup measurement, `gpu` reads them over PCIe into the card, `cpu` computes them on the CPU. Same output either way |
| `--weights-cache DIR` | off | Qwen3.8-Flash-Next and Qwen4-35B-A3B: keep the repacked weights in `DIR`, so a later load of the same checkpoint and layout reads them instead of repacking every layer. Qwen3.8-Flash-Next takes 52.5 GB there, and its load on a PCIe 3.0 NVMe 42 s instead of 70 s. The first load writes the entry and takes longer (about 5 minutes on a drive that writes 400 MB/s). Each checkpoint has its own entry, and an engine version with another layout replaces it |
| `--vision off\|on\|P` | `off` | image input: the model's vision tower on card 0 (Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B share one design; Inkling 2 Mini has its own). `off` refuses image parts and holds no VRAM for them; `on` loads the checkpoint's own tower (`model.visual.*`); `P` names another checkpoint whose tower and image processor run (a directory or HF repo id, e.g. `Qwen/Qwen3.8-27B`). The tower's VRAM comes out of the context. See [images](#images) |
| `--vision-max-pixels N` | `4194304` | the largest image; a larger one is scaled down to it as the image processor does (2048 x 2048: 4,096 image tokens). Inkling 2 Mini's processor cuts 40 x 40 pixel tiles at the image's own size and never rescales, so there a larger image is refused (4,194,304: 2,621 tiles). Muse Glimmer 1.5 scales to at most 4,096 tokens of 28 x 28 pixels, fewer under a smaller value (N / 784). The tower's scratch on card 0 grows with it |
| `--vision-min-pixels N` | checkpoint's own | the smallest image; a smaller one is scaled up to it as the image processor does (the checkpoint's own is 65,536 pixels; vLLM's `min_pixels`; a 512 x 208 picture is 96 image tokens at 65,536 and 540 at 524,288). At most `--vision-max-pixels`. Inkling 2 Mini's processor never rescales, so it refuses the flag |
| `--limit-mm-per-prompt JSON` | `{"image": 64}` | vLLM's flag: the most images one request may hold, `'{"image": N}'` (images are the only kind this server reads; another kind is taken at 0, e.g. `'{"image": 4, "video": 0}'`, and refused above it). A request of more is refused (400) before any of its images is read. A request's images are also limited to 400 MP together and 30 s of decoding. See [images](#images) |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: where the n-gram table is kept (Flash-Next's is 51.8 GB). `ssd` leaves it in the model's `ple-int8/` folder and pins only its scales and a row cache; each step reads the rows it needs from the drive, so it wants a fast NVMe (on a PCIe 3.0 x4 NVMe prompts run within about 1 % of `ram` and decode past 32k about 5 % slower). `ram` pins it in host memory. `auto` takes `ram` when host memory holds the table, the experts and a 16 GiB margin, else `ssd`. Same output either way. A rotational disk is refused under `ssd` |
| `--deterministic` | off | a request gives a cold run's ids on every prefix cache hit, a follow-up turn over an earlier answer included, and on the few paths that trade this for speed by default. See [Reproducible output](#reproducible-output) |
| `--vision-sidecar on\|PATH` | off | the vision encoder in a process of its own (`b70-visiond`, [20-vision-sidecar.md](20-vision-sidecar.md)): `on` starts it beside `b70-serve` on a socket of the server's own and greets it, with the `--vision` release as its tower; a PATH connects to a daemon already listening there. With `--vision on`, images encode through it: this process loads no vision weights, and text serving does not notice a daemon that is not there |
| `--vision-device N` | - | `--vision-sidecar on`: the card the daemon seats itself on, counted over every card of the machine (`ZE_AFFINITY_MASK` does not reach the daemon then). Without it the daemon takes the first card the server sees. Name a card the server does not use: the memory plan leaves room for the tower on the server's card 0 alone |
| `--spec-fixed-k` | off | developer: draft `--spec-max` ids every round and verify them all, instead of the count the engine picks ([18-development.md](18-development.md)) |
| `--prefill-chunk auto\|4k\|8k\|16k` | `auto` | the prompt pass's chunk width, on every model that takes a prompt pass (below the table) |

`--prefill-chunk` trades memory for prompt speed: a wider chunk reads the weights fewer times, and its scratch takes
memory from the context or from the experts held on the card. `auto` is the planner's choice for the model, the pass and
the context. A width (`4k`, `8k`, `16k`, or a number of rows) is refused at startup, with one line saying why, when the
model's kernels are not built that wide or the plan does not fit. It is also the most prompt tokens one request gets in
a prefill call.

## Before you start

Install the engine as in the [README](../README.md#build-for-arc-b580). It never downloads anything, so fetch each checkpoint into
the Hugging Face cache once:

```sh
hf download <org>/<name>
```

| tool | what it does |
|---|---|
| `b70-serve` | the OpenAI- and Anthropic-compatible server |
| `b70-decode` | greedy decoding from token ids, benchmarks and profiles |
| `b70-visiond` | the image encoder in a process of its own, which `b70-serve --vision-sidecar on` starts ([20-vision-sidecar.md](20-vision-sidecar.md)) |

The first two take a repo id, looked up under `$HF_HOME` (default `~/.cache/huggingface`), or a snapshot directory. The
Docker image's entry point is `b70-serve`; the tarball has all three in `bin/`, a source build in `build/src/cli/`. The
commands below leave the path out.

### Hardware

The engine runs on 1, 2 or 4 Intel Arc Pro B70 or B65 cards, or on Arc Pro B60 cards with the B60's own build (the
`-bmg-g21` image or tarball, [01-hardware.md](01-hardware.md#arc-pro-b60)). The Intel D270 (Crescent Island) has
[experimental support](01-hardware.md#intel-d270) with its own build, the `-cri` image or tarball. Before it reads any weight the engine checks the vendor, the device
id, the Xe-core count and, with several cards, that they are the same model and have peer access: one card writing
straight into the other's memory, which `tp` depends on. Mixed card models are refused.

The cards are the first ones `ZE_AFFINITY_MASK` exposes, so `ZE_AFFINITY_MASK=1` runs on the second card alone. With
three cards visible the engine uses the best pair and says so; with more than four it refuses and names the variable.

One server process serves one model.

### Two cards

`--parallel` picks how the model is laid out:

| mode | cards | layout | best for |
|---|---|---|---|
| `1` | 1 | the whole model on one card | one card |
| `tp` | 2 | every layer split over both cards, one KV cache over both | the fastest single request, the longest context |
| `replica` | 2 | a full model copy per card, each with its own KV cache | the highest total speed over several requests |
| `replica-tp` | 4 | two pairs of cards, each pair `tp` | several requests on four cards |

`--parallel auto`, the default, takes two cards wherever two usable ones are there and the model runs on two, with one
request as with several, whatever `--max-len`, `--prefill-backend` or `--kv-cache` say:

| Model | 1 card | 2 cards | 4 cards, one request | 4 cards, several requests |
|---|---|---|---|---|
| Qwen4-35B-A3B | `1` | `tp` | `tp` on one pair | `replica-tp` |
| Qwen3.8-Flash-Next | refused | `tp` | `tp` on one pair | `replica-tp` |
| Qwen3.8-27B | `1` | `tp` | `tp` on one pair | `replica-tp` |
| Inkling 2 Mini | `1` | `tp` | `tp` on one pair | `replica-tp` from 3 requests |
| Muse Glimmer 1.5 | `1` | `tp` | `tp` on one pair | `tp` on one pair |
| d1-Omni-2B, d1-2B | `1` | `1` | `1` | `1` |

It takes one card, and the `parallel:` line at startup says why, when the two cards cannot reach each other's memory, or
when an option runs on one card alone: `--layers` with Qwen4-35B-A3B, and in `b70-decode` `--dump-taps`, `--profile` and
the DFlash drafter with Qwen3.8-27B. To keep a model on one card of two, give `--parallel 1`

`replica` runs only when asked for: it gives each request at most one card's KV cache; `tp` gives it the memory of both. `tp` needs peer-to-peer
between the cards and GuC firmware 70.83.0 or newer ([guc-firmware.md](guc-firmware.md)).

Under `replica-tp` the engine pairs the cards by their peer access and a bandwidth probe, and prints the pairing. Each
pair has its own KV cache and drafter; the pairs share one copy of the model's tables in host memory. A lone request
runs on the first pair. `--parallel tp` over four cards is refused.

### Several requests at once

`--max-num-seqs N` is the one sizing decision to make. The most per model and mode:

| Model | one card | `tp` | `replica` | `replica-tp` |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 8 | 16 | 16 | 32 |
| Qwen3.8-Flash-Next | - | 16 | - | 32 |
| Qwen3.8-27B | 8 | 16 | 16 | 32 |
| Inkling 2 Mini | 8 | 16 | 16 | 32 |
| Muse Glimmer 1.5 | 8 | 16 | - | - |

- **One shared pool.** The requests share a pool of KV cache pages (2,048 tokens each). Any one may grow to the whole
  pool, up to `--max-len`, while the others are short or idle. Startup prints the pool: `kv pool: 66 pages of 2048 (135168
  tokens) shared by 4 requests; one request up to 135168`. Under `replica` each card has its own pool, and a request goes
  to the card that holds its conversation, else to the one with the most free pages. On Qwen3.8-27B, Inkling 2 Mini and
  Muse Glimmer 1.5, requests that start with the same tokens share the pages of that start.
- **Idle conversations.** A finished conversation keeps its pages until another request needs them. The one idle longest
  gives them back first, and its next turn comes back from the prefix cache in host memory.
- **A full pool.** On Qwen3.8-Flash-Next and Qwen4-35B-A3B the pool first grows into the memory that holds routed
  experts, which are then read from host memory until the pages go back. On Muse Glimmer 1.5 with `--prefill-backend l0` it
  grows into the memory that holds bf16 copies of weights, and prompts are read a little slower until the pages go back.
  When the pool is at its most, the newest request pauses: its state and KV rows wait in the prefix cache's host memory
  and it goes on when pages free (the log says `kv pool full with no idle session - ... paused`). Its answer is the one it
  gives without a pause. Where `--prefix-cache-gb` has no room for it, the prompt is read again and the answer so far
  goes through the decode step, an id at a time, which takes as long as writing it did. Without the prefix cache a request
  that needs one more page finishes with `length`.
- **Prompts beside decoding.** A long prompt is read in short calls between the decode steps of the running requests, so
  it slows them and does not stop them: a running answer waits about 200 ms for a call on Qwen4-35B-A3B and
  Qwen3.8-27B, 200 to 270 ms on Muse Glimmer 1.5, and up to 700 ms on Inkling 2 Mini and Qwen3.8-Flash-Next, whose
  calls cost more before their first row. Prompts that arrive together while nothing is
  being written share one prompt pass and end together. Beside a running answer, prompts that do not fit one call
  together are read in turn: the shortest first, those of about one length in the order they came, and the oldest
  always gets half of each call.
- **Output.** A request's ids are the ids it gets alone ([Reproducible output](#reproducible-output)).
- An explicit `--max-len` that does not fit is refused at startup, with the numbers.

### Connecting a client

Point opencode, or any other OpenAI-compatible client, at `http://<host>:8000/v1`. The server lists the model under its
repo id (or the snapshot directory's name; `--served-model-name` gives it another) and answers to any model name in a
request. It serves `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages`, and `/tokenize` (a `prompt`,
or chat `messages` rendered as a chat request's) and `/detokenize` (`tokens`), which follow vLLM's.

**Sampling defaults.** A request without `temperature`, `top_p` or `top_k` samples with the model's
`generation_config.json` (printed at startup). A field that file does not name takes Hugging Face's default: temperature
1.0, top-k 50, top-p 1.0. `--override-generation-config` puts its fields over the file's, and a request's own field wins
over both. `"temperature": 0` is greedy.

Sampled requests also get a built-in presence penalty against repetition loops: 1.5 on the Qwen models with thinking off,
0 with it on, and 0.5 on Inkling 2 Mini. The flag's or the request's `presence_penalty` replaces it, an explicit 0 too.
The server's own presence and frequency penalties skip the tokens inside a tool call, which legitimately repeats its keys
and names; a penalty the request sends applies everywhere, as in vLLM. The startup line `loop default:` prints the value
and its source.

Keep `top_k` at 64 or below for speed: the card then sends back only each token's 64 best candidates, with exactly the
same output. Presence, frequency and repetition penalties that lower a token's score (0 and above, 1 and above for
repetition) are decided on those candidates too, and the server reads the whole vocabulary row only for a token they
cannot decide. A larger `top_k`, `top_k: 0` or a penalty that raises scores makes it read the whole row for every sampled
token.

**Tools.** A chat request without tools gets any tool-call text the model writes back as content, with `finish_reason`
`stop`, as in vLLM. Every chat model's tool calls come back as OpenAI tool calls, and reasoning as `reasoning_content`.
Complete calls that end a reasoning the model never closed are tool calls too, and the server's log names the request.
The models that write a call's values as bare text (Qwen3.8, Qwen3.8-Flash-Next, Qwen4, Muse Glimmer 1.5) get them typed
by the tool's schema: its `type`, `enum`, `const`, `anyOf`, `oneOf`, `allOf`, a `$ref` into the schema and `nullable`;
where these contradict each other, `type` decides. Where the schema allows a string only, the value is the text as
written, so a file body that happens to be JSON stays text. Where it allows a string or null, as an `Optional[str]`
parameter does, `null` is null and everything else is the text. Where it allows a string beside other types, or does not
type the parameter, the value is read as JSON when the text is one whole JSON value of an allowed type, and is the text
otherwise. Where it allows no string, the value is read as JSON, with `True` and `False` accepted for a boolean.
Python's `None` is null wherever the schema allows null and does not list that text. Beside `integer` without `number`,
a text with a fraction or an exponent stays the text, so a version such as `1.10` keeps its zero. A strict tool's
grammar follows the same reading: a parameter that is text is written as raw text, any other as a JSON literal. The raw
text holds the values the schema lists (`enum`, `const`), or is bounded by the string's `minLength` and `maxLength`,
counted in characters, up to 1,024 of them. A larger limit is not enforced on raw text, nor is one that would take the
request's grammar past 100,000 rules (a limit of 1,024 takes about 14,500, once for all of a tool's parameters with the
same limits); the server's log names such a parameter. `null` can be written wherever the schema allows it. A parameter
written twice holds its last value. The models whose calls are JSON (Inkling 2 Mini, Kolibri-1) return the values they
wrote; one that is no string where the schema allows a string only is returned as its JSON text, and a null stays null
where the schema allows null.

**Startup and status.** The port is open from startup: `GET /health` answers 503 `{"status":"loading"}` while the model
loads and 200 `{"status":"ok","model":"<id>"}` once requests are served; until then every other route but `GET /version`
answers 503. `GET /version` answers `{"version": "<version>"}`. `GET /v1/status` gives the requests running and waiting
and the KV page pool (`kv_pool`: its `pages`, those `free`, those `borrowed` from the experts' memory or the
weight copies', the `ceiling` it may grow to and the `page_positions` a page holds; zeros without a pool). Once the server listens it asks GitHub for the
latest release in the background and prints one line when a newer one is out; offline it prints nothing.

**Stopping.** A request stops when its client hangs up, at its next decode step or at the next chunk end of its prompt
pass; the chunk is stored in the prefix cache, so a retry of the same prompt resumes there. Ctrl-C or `SIGTERM` stops
every request the same way; a second Ctrl-C ends the server at once.

### Health, readiness and limits

What a load balancer or Kubernetes reads (the chart that sets it up: [kubernetes.md](kubernetes.md)):

- `GET /health` is liveness: 503 `{"status":"loading"}` while the model loads, then 200 for as long as the process
  answers, whatever its queue holds.
- `GET /ready` is readiness: 503 `{"status":"loading"}` while the model loads, then 200 `{"status":"ready"}` while a
  new request would be taken, and 503 `{"status":"full"}` while the queue would refuse it. Once loaded its answers
  carry `waiting`, the requests queued.
- A full queue refuses a request before it runs. Without `--max-queued-requests` four requests may wait beyond the
  running ones and the next gets 503 (`server_overloaded`; `overloaded_error` with status 529 on `/v1/messages`). With
  `--max-queued-requests N`, `N` may wait (`0`: none) and the next gets 429 with `Retry-After: 1`:
  `{"error": {"message": "server busy: N requests queued", "type": "rate_limit_exceeded", ...}}` on the OpenAI
  routes, `{"type": "error", "error": {"type": "rate_limit_error", ...}}` on `/v1/messages`.
- `--request-timeout S` counts from the request's arrival, so its wait in the queue is part of it. When the time is
  up the request stops at its next decode step (in the prompt pass at its next chunk end, as a hang-up does) and
  answers with what it has written: `finish_reason` `"timeout"` on the OpenAI routes, in the last chunk of a stream or
  the response body. A request whose time runs out while it still waits answers at once with no output and the same
  finish reason. On the Messages API its `stop_reason` is `max_tokens`

### API key

`--api-key KEY` is access control: every request to a route that serves the model must send the key, and one with a
wrong key or none is refused. The routes that serve the model (`/v1/chat/completions`, `/v1/completions`, `/v1/models`,
`/v1/messages` and its `count_tokens`, `/tokenize`, `/detokenize`, the control and status routes, and d1's routes) read
`Authorization: Bearer KEY`; `/v1/messages` and `count_tokens` also read `x-api-key: KEY`, the header Anthropic clients
send. A wrong key gets 401 with OpenAI's error, `{"error": {"message": "Incorrect API key provided.", "type":
"invalid_request_error", "param": null, "code": "invalid_api_key"}}`, or on the Messages routes `{"type": "error",
"error": {"type": "authentication_error", ...}}`. A request without a key gets the same 401, its message saying the key
is missing. `GET /health`, `/ready` and `/metrics` are never checked, so probes and scrapers need no key.

The server compares keys in constant time and never prints the key. To keep it out of the process list, set
`B70_API_KEY` in the environment instead of the flag; when both are given the flag wins. Without either, every request
is served whatever it sends, so clients that always send a token keep working. A key from a Secret:

```bash
B70_API_KEY=$(cat /run/secrets/b70-key) b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
```

### Per-user API keys

`--api-keys FILE` (or `B70_API_KEYS_FILE`) gives each user a key of their own, with a name and optional limits. The
file holds one key a line: the name (letters, digits, `.`, `_` and `-`), the key's SHA-256 in hex, then the limits.
Blank lines and lines that start with `#` are skipped. The file never holds a key itself, only its hash:

```text
# name   sha256 of the key                                                  limits
alice    3c9a0e6c1d7b1f0a8c2d4e6f8a0b2c4d6e8f0a1b3c5d7e9f1a3b5c7d9e1f3a5b  max_concurrent=2
ci-bot   9f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a39281706f5e4d3c2b1a0  tokens_per_minute=200000
```

Make a key and its line (the key goes to its user, the line into the file):

```bash
KEY=sk-$(head -c 24 /dev/urandom | base64 | tr -d '/+=')
echo "alice $(printf %s "$KEY" | sha256sum | cut -d' ' -f1) max_concurrent=2"
```

- Every request must send one of the keys, as with `--api-key`; `/metrics` needs one too, since the names are user
  data. `GET /health` and `/ready` stay open for the probes.
- `max_concurrent=N`: the key's requests running or waiting for a turn at once. One more is refused at once with
  429, `Retry-After: 1`, the same error as a full queue (`rate_limit_exceeded`, on `/v1/messages`
  `rate_limit_error`).
- `tokens_per_minute=N`: the prompt and output ids of the key's requests that ended in the last 60 seconds. Once they
  reach `N`, a new request gets the same 429, its `Retry-After` the seconds until they fall below `N` again. A
  request that starts under the limit runs to its end.
- The server reads the file again when its modification time or size changes, without a restart: a new key works
  from the next request, a removed one is refused, and a key's limits carry over by its name. A file that does not
  read at startup stops the server with the line that is wrong; one that does not read later keeps the keys in use
  and logs one warning.
- `--api-key` (or `B70_API_KEY`) and `--api-keys` (or `B70_API_KEYS_FILE`) together are refused at startup.
- The name shows where the request is reported: `key=<name>` at the end of the request's log line, `"key"` in its
  `--log-requests` record, a `key` label on the request, token, latency and drafter series of `/metrics`, and the
  `b70.api_key` attribute on the trace's request span. With `--api-key` the name is `-`, and `/metrics` keeps its
  series unlabelled.

### Claude Code and other Anthropic API clients

The server also speaks Anthropic's Messages API, the protocol Claude Code and the Anthropic SDKs use: `POST
/v1/messages`, plain and streamed, and `POST /v1/messages/count_tokens`. Point the client at the server with its base
URL. Claude Code wants a key or token to be set; without `--api-key` the server checks none, so any value works (with
it, set the server's key: `ANTHROPIC_AUTH_TOKEN` is sent as a Bearer token, `ANTHROPIC_API_KEY` as `x-api-key`):

```bash
export ANTHROPIC_BASE_URL=http://<host>:8000
export ANTHROPIC_AUTH_TOKEN=local
claude
```

Every model name a client sends reaches the one model the server holds, Claude Code's background requests included.
A Messages request is served as a chat completion is: the model's chat template, its tool calls, images, the prefix
cache and the sampling defaults above. Text, base64 images, `tool_use` and `tool_result` blocks, `tools`
with `input_schema`, `stop_sequences`, `max_tokens`, `temperature`, `top_p` and `top_k` are read as Anthropic
documents them. `tool_choice` is honoured, and so is the OpenAI `tool_choice` on chat completions (`required` and a
named function are `any` and `tool`). With `any` or `tool` the server writes the model's tool-call opener itself where
the answer starts, after the reasoning when there is one, followed by the tool's name for `tool`, and the model goes on
with the arguments. With `none` the tools stay in the prompt, so the prefix cache still hits, and the opener's token
is masked, so the model cannot open a call. The arguments follow `input_schema` only for a tool declared `strict`
(below, Structured output). Fields the server has no use for, such as `cache_control`, `metadata` and beta headers, are
ignored rather than refused. The prefix cache needs no hints: in the reply's `usage`, `cache_read_input_tokens` is
the part of the prompt it restored and `input_tokens` the rest.

`thinking` `disabled` turns the model's reasoning off, `enabled` sets `budget_tokens` as the reasoning budget, and
`adaptive` or no `thinking` field keep the model's default. The reasoning comes back as a thinking block with a
signature, an HMAC (a keyed hash) the server computes with a key it creates on first start. When the client sends
the block back in the next turn, the server checks the signature and puts the reasoning back into the prompt. On
Qwen4 it writes the exact token ids the model generated rather than re-encoding the text, so the prompt matches the
previous turn id for id and the prefix cache hits through it. A block whose signature does not check out, such as
one from another server, another model or a hosted Claude session, is left out of the prompt. With
`"thinking": {"display": "omitted"}` the reply carries the signature without the text, and the server restores the
text itself. Whether earlier turns keep their reasoning is the chat template's choice, as for OpenAI clients.

A reply's content blocks come in the order the model wrote them, streamed or not. A model that reasons again after
its first text (Muse Glimmer 1.5 between its messages, Inkling 2 Mini between its blocks) returns one thinking block
for each stretch of reasoning, each signed over its own tokens, so each comes back as itself.

An assistant turn sent back becomes what the model's chat template can write. Muse Glimmer 1.5's template writes a
turn as a row of messages, so every block stays where the model wrote it: reasoning, text, a call, more text, the
next call. The other templates hold one reasoning, one text and one list of calls a turn, so there the turn's
thinking blocks are joined, its text blocks are joined, and the text is read before the calls. A `tool_result` with
`is_error` has `Error: ` written before its text, since no template has a flag for it. An empty text block adds
nothing. A block type the server cannot render (`document`, `server_tool_use`, `search_result` and the like) and a
last message from the assistant are refused with a 400 that names them.

The key and the token ids of the signed blocks live in the server's state: `thinking` in the `--prefix-cache-disk`
directory when there is one, else `${XDG_STATE_HOME:-~/.local/state}/b70/thinking` (at most 256 MiB of ids, the
oldest dropped first). After the ids of a block are dropped, the block still comes back from its text as long as the
text is unchanged.

In Docker, keep that directory on a volume (`-v b70-state:/root/.local/state/b70`, or the `--prefix-cache-disk`
volume), or each restart makes a new key and every earlier thinking block is left out of the prompt.

Several servers behind one load balancer (replicas, Kubernetes pods) share one key with `--thinking-key-file F`
(`head -c 32 /dev/urandom > F`, mounted into each): a block one server signed verifies on every other, which restores
it from its text, since each server keeps only the ids it generated itself.

### Structured output

A chat completion with `response_format` gets an answer that parses as JSON: `{"type": "json_object"}` for any JSON
object, `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}, "strict": true}}` for one that follows
the schema. A tool with `"strict": true` in its `function` gets arguments that follow its `parameters`. The Messages
API has the same two: `output_config.format` (`{"type": "json_schema", "schema": {...}}`; `output_format`
is read too) and `"strict": true` on a tool. Text completions take `response_format` as well.

The server enforces it with a grammar on the logits, on the host: before a token is drawn, every token the grammar
cannot take next is masked, for greedy and sampled requests alike. The reasoning stays free; the grammar starts where
the answer starts, and the answer is the JSON value, then the end of the reply. Where the request may call tools the
answer may be calls instead; a call is left alone unless its tool is strict, and then its function name is one of the
tools' and its arguments follow the schema in the model's own call syntax. Speculative decoding stays on: every
drafted token is checked against the same grammar, a draft it refuses ends the drafts kept there, and the token in its
place is drawn from the masked distribution.

The schema keywords enforced are `type` (one or a list), `properties` (written in the schema's order), `required`,
`additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`,
`anyOf`, `allOf` of one schema, `$ref` into the schema with `$defs` (recursion too) and `nullable`; annotations such as
`title`, `description` and `default` are read past. An object without `additionalProperties` takes no members beside
its properties. A strict schema that uses anything else that constrains a value (`pattern`, `format`, `minimum`,
`maximum`, `multipleOf`, `oneOf`, `not`, `uniqueItems`, ...) is refused with a 400 that names the keyword and where it
is; a schema that is not strict is enforced without it. Whitespace between JSON tokens is a space or a newline with
up to 40 characters of indent, and numbers have at most 20 digits before and after the point, so a model cannot loop
inside the JSON on blanks or digits. A schema that refers to itself needs a way out: one for which no value can ever
be finished (a `$ref` to itself, references that only lead back to each other, an array or object that must hold
itself) is refused with a 400, strict or not, and so is a schema nested more than 512 schemas deep (what a
`$ref` points at counts as inside the schema that names it), one with more than 64,512 entries in an `enum`, an
`anyOf` or `properties`, and one whose grammar would pass 250,000 rules or 2,000,000 elements (a bounded string or
array takes one for each character or item of its bounds; the strings of a schema with the same bounds share theirs).
A request body, and a tool call's arguments in it, may nest JSON 256 levels deep. A reply cut by `max_tokens` or a stop string is cut JSON. On Inkling 2
Mini and Muse Glimmer 1.5, which write a reply as several messages, the JSON is the only content of the reply.

### Metrics

`--metrics` serves `GET /metrics` in the Prometheus text format, under vLLM's metric names, labels and histogram
buckets, so a Prometheus that scrapes vLLM scrapes this server unchanged, and vLLM's Grafana dashboard works as is:
[grafana.json](https://github.com/vllm-project/vllm/blob/main/examples/observability/prometheus_grafana/grafana.json),
with the Prometheus config `prometheus.yaml` in the same folder (point its target at this server's port). The startup
log says where the route is. Every series carries `model_name` (the name `/v1/models` lists, which the dashboard's
model picker reads) and `engine="0"`; with `--api-keys`, every series but the gauges and `b70:info` also carries
`key`, the name of the request's key ([Per-user API keys](#per-user-api-keys)). Without the flag there is no route and
nothing is recorded.

- Gauges: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` - with several
  requests (`--max-num-seqs` above 1, `--parallel replica`) the share of the KV page pools the running requests hold
  (an idle session's pages count as free, as vLLM's cached blocks do), or without a pool the share of their
  own positions. With one request at a time: its share of the context.
- Counters: `vllm:prompt_tokens_total` (cached ids included, as vLLM's), `vllm:generation_tokens_total`,
  `vllm:request_success_total{finished_reason}` (`stop`, `length`, `abort` for a client that hung up or a server
  stopping, `error` for an engine failure, `repetition` for an answer the loop guard stopped), `vllm:prefix_cache_queries_total`
  and `vllm:prefix_cache_hits_total` (prompt ids asked and restored, while the prefix cache is on),
  `vllm:spec_decode_num_drafts_total`, `vllm:spec_decode_num_draft_tokens_total`,
  `vllm:spec_decode_num_accepted_tokens_total` and `vllm:spec_decode_num_accepted_tokens_per_pos_total{position}`
  (every proposer: the MTP head, DFlash, DSpine, prompt lookup).
- Histograms: `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds` (one a decode step: the ids of
  a speculative step come together), `vllm:request_time_per_output_token_seconds`, `vllm:e2e_request_latency_seconds`,
  `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`,
  `vllm:request_inference_time_seconds`, `vllm:request_prompt_tokens`, `vllm:request_generation_tokens`,
  `vllm:request_max_num_generation_tokens`, `vllm:request_params_max_tokens`, `vllm:request_params_n`.
- `b70:info{mode, parallel, version} 1`: the mode as resolved (`1 card`, `tp`, `replica`, `replica-tp`) and the
  engine's version.

A request refused before it runs (a 400, or a 503 or 429 for a full queue) is not counted, as vLLM counts only the requests
its engine took. d1-Omni-2B and d1-2B serve `/metrics` too: see [d1-Omni-2B](#d1-omni-2b).

### Traces

`--otlp-traces-endpoint URL`, beside `--metrics`, sends one OpenTelemetry trace a chat or completions request to an
OTLP/HTTP collector, JSON-encoded: `http://localhost:4318/v1/traces` for a local OpenTelemetry Collector, Jaeger or
Tempo (a URL without a path gets `/v1/traces`). Without `--metrics` the flag is refused at startup, and so it is for d1-Omni-2B and d1-2B,
whose own routes export no traces; without the flag nothing is traced and no exporter runs. A request that carries a W3C `traceparent` header joins that trace, its span
the header's child; otherwise it starts a new trace.

- The request span (`chat <model>` or `text_completion <model>`, kind server) carries the GenAI conventions' names:
  `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.request.max_tokens`,
  `gen_ai.request.temperature` (`0` greedy) and `gen_ai.request.top_p`, `gen_ai.usage.input_tokens`,
  `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`; and `b70.mode` (`1 card`, `tp`, `replica`,
  `replica-tp`), `b70.slot`, and with a key the key's name, `b70.api_key` (`-` for `--api-key`'s). An engine failure is the request span alone, its status an error with the reason.
- `queue`: from arrival to admission.
- `prompt`: to the first id - `b70.prompt.ids`, `b70.prompt.computed_ids` (the ids the pass ran),
  `b70.prefix_cache.on`, `b70.prefix_cache.hit`, `b70.prefix_cache.reused_ids`.
- `decode`: from the first id to the last - `b70.decode.ids`, `b70.finish_reason` (the `/metrics` reason: `stop`,
  `length`, `abort`, `repetition`), and where a drafter ran `b70.spec.rounds`, `b70.spec.drafted_ids` and
  `b70.spec.accepted_ids`.

The spans reuse the times `/metrics` takes; a request's spans are queued when it finishes, and one background thread
sends them. A collector that falls behind fills the queue (4096 spans): further requests' spans are dropped and counted
in `b70:trace_spans_dropped_total`; an export that fails is said once on the log, and again when the collector answers.

### Switching settings without a reload

`POST /v1/control/reconfigure` switches the settings that only change how the loaded model runs, like
`nginx -s reload`: the requests already running or queued finish, the change is applied, one log line says what changed
(`b70-serve: reconfigured in place: --spec mtp -> off`), and the requests after it are served with the new setting -
the same output as a server started with it. The prefix cache starts empty, as at startup. The keys are the flags
without `--`, the values as on the command line:

| Key | Switches |
|---|---|
| `spec` | the proposer the server started with (`mtp`, `dflash`; `auto` when it started with `auto`) and `off`. The MTP head or the draft model stays loaded while off; switching to another proposer needs a restart. |
| `spec-max` | the proposer's drafts per iteration, from 1 up to the value it started with |
| `host-experts` | `auto`, `gpu`, `cpu` (Qwen3.8-Flash-Next with experts in host memory, started with `auto` or `cpu`) |
| `prefix-cache-gb` | the prefix cache's size, from 0 (off) up to the size it started with (`auto`: that size) |
| `prefix-cache-disk-gb` | the disk tier's cap, from 1 up (`auto`: the cap it started with); a server started without `--prefix-cache-disk` refuses it |
| `prefill-chunk` | the most prompt ids one request gets in a prefill call and the rows of a prompt pass, a multiple of 64 up to the width the engine planned (`auto`) |
| `spec-fixed-k` | `true` / `false`, as `--spec-fixed-k` |

```sh
curl -s localhost:8000/v1/control/reconfigure -d '{"spec": "off"}'
# {"applied":[{"from":"mtp","setting":"spec","to":"off"}],"refused":[]}
curl -s localhost:8000/v1/control/reconfigure -d '{"spec": "mtp", "kv-cache": "int8"}'
# {"applied":[{"from":"off","setting":"spec","to":"mtp"}],
#  "refused":[{"reason":"needs a restart: it changes the memory plan","setting":"kv-cache"}]}
```

Every other flag (`--kv-cache`, `--max-len`, `--max-num-seqs`, `--parallel`, `--prefill-backend`, the model, ...) is
refused with the reason it needs a restart; the other keys of the same request still apply. `--prefill-backend` too:
the prompt pass's buffers (and with `l0-int8` the KV cache's form) are planned for the pass the server started with.
The change waits until every
running request has finished, then every sequence goes back to the state the load left. `spec` off keeps
the drafter loaded and its step layout; to measure or run without speculative decoding, start the server with `--spec
off`. The route answers clients on the same machine only (a loopback address; 403 otherwise).

`POST /v1/control/reset` puts the server back to the state the load left: every session reset, the
prefix cache and prompt lookup's history emptied. A timed run then starts cold without a reload. It answers 409 while a
request runs, and 403 to other machines.

### New chats with the same system prompt

Chats that open with the same system prompt and tools share them: from the third such chat on the prefix cache restores
that part and only the rest of the prompt is read, with at most 63 of the shared tokens read again (Muse Glimmer 1.5
restores at a multiple of 2,048 tokens inside the shared part). The second chat
stores the snapshot the others start from, so a system prompt that only one chat has costs nothing. This holds across
the OpenAI and Anthropic routes and needs no setting. It applies to a system prompt and tools of 512 tokens or more;
a shorter one is read again in about the time the extra snapshot takes. The system prompt has to be the same token for
token, so a date or a working directory written into it ends the match there. With `--prefill-backend l0-int8` on
Qwen3.8-27B and no `--deterministic`, the restart is at a multiple of 2,048 tokens inside the shared part.

### `--prefix-split-last` for agentic sessions

Chat clients that drop the model's reasoning from the history (opencode does) change the prompt right after the last
turn. `--prefix-split-last` makes each next turn a prefix cache hit exactly where it diverges. Use it for agentic
sessions and leave it off for benchmarks.

### Images

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, [Inkling 2 Mini](#images-inkling-2-mini) and
[Muse Glimmer 1.5](#muse-glimmer-15) read images in chat requests with their own vision tower. Image input is off by default, so a plain start keeps its whole context. `--vision on` loads
the checkpoint's tower on card 0; `--vision P` loads the tower of another checkpoint, for one that ships without its own:
`--vision Qwen/Qwen3.8-27B`

It works in every mode (one card, `tp`, `replica`, `replica-tp`), with several requests, both prompt passes, both KV
cache forms and every drafter. A request sends each image as a content part, in any of the forms OpenAI-style clients
use:

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}}
```

`input_image` and transformers' `{"type": "image", "image": ...}` are taken the same way. The URL is a `data:` URL or
bare base64; the server fetches nothing, so an `http(s)` URL is refused. PNG, JPEG, WebP, GIF (its first frame) and BMP
decode. Animated WebP, TIFF, AVIF, video and audio are refused by name. WebP needs libwebp 7 on the host
(`libwebp.so.7`; the Docker image carries it): without it the server starts, says so, and answers a WebP image with a 400.

- **What the model sees.** The image is preprocessed as the model's transformers image processor does. Its size is
  rounded to multiples of 32 between 65,536 pixels and `--vision-max-pixels`, and each 32 x 32 square is one token of the
  prompt: a 1,920 x 1,080 page is about 2,000 tokens. `--vision-min-pixels N` scales a smaller picture up to N pixels,
  which helps with small text. Muse Glimmer 1.5's processor has its own rule: a token is 28 x 28 pixels, the picture
  is scaled to the grid of tokens nearest its shape with no smallest size and at most 4,096 tokens, and a
  1,920 x 1,080 page is 2,691 tokens. A picture too long and thin for any such grid (200,000 x 1) is refused with a 400.
- **Limits.** A request is refused with a 400, before any of its images is decoded, when it holds more than
  `--limit-mm-per-prompt` images (64 by default), more than 400 megapixels together, an image of more than 100 megapixels,
  a JPEG of more than 100 scans, or more image tokens than the context has room for. A request may spend 30 s decoding
  images. A 400 names the image at fault.
- **Other requests.** Images are decoded on their request's own thread, so text requests do not wait behind them. Only
  the tower run itself is one at a time across the server. The images in flight hold at most 2.4 GB of host memory.
- **Memory.** The tower takes about 1.2 GB of card 0 at the default 4,194,304 pixels, and 1.8 GB at 16,777,216; a
  smaller `--vision-max-pixels` shrinks it. The plan sets it aside before the context is sized, so `--max-len auto` gives
  a shorter context on Qwen3.8-27B. An explicit `--max-len` that does not fit beside it is refused with the tower's share named.
- **Repeats.** A chat client sends the whole history every turn. The server keeps the features of the images it has seen
  (512 MB; 60 pages of 1,920 x 1,080, 2.1 GB of host memory, on Muse Glimmer 1.5, whose rows are wider), so an
  earlier image is neither decoded nor encoded again. The prefix cache restores past an image only when
  the image is the same one, keyed by its sha256.
- **Checking a server.** `tools/bench/vision_check.py --url http://localhost:8000` draws its own images, sends them and
  checks the answers and each request's image token count.

### Host memory

The prefix cache, Flash-Next's n-gram table and the experts kept in host memory are buffers the cards read directly. When
the machine runs short of memory, the graphics driver may move such buffers to swap, and it stops the server's work on a
card until they are back. The server keeps clear of that:

- **At the start** it counts what is really free: `MemAvailable`, which includes the file cache, and under a memory
  limit (a container, a systemd unit) what the limit leaves. `--prefix-cache-gb auto` takes less when less is free, and
  the `prefix cache:` line says so. A size you give that leaves under 8 GiB free is kept, with a warning that names the
  size that fits.
- **While it runs**, once less than 4 GiB are free, or less than 8 GiB while the machine swaps, the prefix cache gives
  its memory back 2 GiB at a time, the entries used longest ago first. The log says `prefix cache: only 3.6 GiB of host
  memory are free - gave 2.0 GiB back to the machine`. What running and paused requests use stays. With 12 GiB free the
  cache grows back, 2 GiB at a time.
- **On two cards**, a card that is stopped for up to about a second is waited for. After that the step fails, and the
  server computes the requests in it again, once: it keeps the ids already sent and the answers go on where they stood.
  The log says `is computed again`. A request this happens to twice ends with an error that names what to change.

If the log shows these lines often, give the server a smaller `--prefix-cache-gb` or run fewer programs beside it. A
machine that only serves models can also run without swap: the driver moves buffers only while there is swap to move them
to.

### The disk tier

`--prefix-cache-disk DIR` keeps a copy of every prefix cache entry in `DIR`, written in the background while the server
answers. An entry the RAM tier has evicted, or one from before a restart, is read back into RAM and restored from there.
The start line names the directory, the cap, and what it found:

```
prefix cache disk: /mnt/kvcache (namespace 3f9c01aa), cap 68.7 GB (auto: 64 GiB at most, of the 220 GB the filesystem can give it); 412 entries, 38.50 GB found
```

A request that read entries from disk logs `prefix: read N entries (X MB) back from disk in Y ms`

- **Sizing.** An entry has the size it has in RAM: a 32k-token session on Qwen3.8-27B takes about 5 GB. The cap covers
  the whole directory, so one `DIR` can serve several models; when it is over, the files used longest ago go first,
  whichever model wrote them. `auto` takes half of the filesystem's free space, at most 64 GiB; `--prefix-cache-disk-gb
  N` gives it more. The RAM tier limits how much of a session comes back at once: size `--prefix-cache-gb` for the
  longest session to restore whole.
- **What survives a restart.** Every complete entry written by the same model files, `--kv-cache`, drafter,
  `--prefill-backend`, card layout, vision settings and engine build. A server started with another of them keeps its
  entries in another subdirectory of `DIR`, so neither an upgrade nor a settings change needs a cleanup: files no server
  reads any more age out under the cap. A damaged or incomplete file is deleted. Stop the server with `SIGTERM` to let it
  finish the writes it has queued.
- **Several requests.** A restore from disk is read as the request is admitted, and the running requests pause for it: a
  70,000-token session reads 1.5 GB, about 0.6 s from an NVMe drive. A restore from RAM pauses nothing.
- **A slow or full disk.** A store never waits for the disk: the entry stays in RAM only and the log says so once. The
  tier keeps 64 MB of the filesystem free.
- **Reset.** `POST /v1/control/reset` deletes this model's files too.
- One server per directory: a second server on the same `DIR` is refused (`another server uses DIR`).

## Speculative decoding

In speculative decoding a drafter guesses the next few tokens and the main model checks them all in one pass. Every
correct guess is a token almost for free, and a wrong one is discarded, so the model's own choice decides every token.
`--spec` picks the drafter:

| `--spec` | what drafts | drafts a step |
|---|---|---|
| `auto` (the default) | the model's DFlash 2 drafter when it is in the Hugging Face cache, else its own head | as below |
| `mtp` | the model's own head: the MTP head of the Qwen models, the DSpark drafter of Inkling 2 Mini | up to 3; DSpark up to 7 |
| `dflash` | a separate draft model: DFlash 2, or DSpine for Qwen3.8-27B | up to 7; DSpine and Muse Glimmer 1.5 up to 15 |
| `off` | nothing | |

The engine picks how many drafts to check in each step from the request's recent acceptance and the measured cost of a
step; `--spec-max` caps it. The startup line `spec:` names the drafter. DSpark drafts for one request at a time: with
several requests Inkling 2 Mini takes DFlash 2, and decodes without a drafter when DFlash 2 is not downloaded.

| Model | drafter for `--spec auto` | size |
|---|---|---:|
| Qwen4-35B-A3B | `urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound` | 0.4 GB |
| Qwen3.8-Flash-Next | `urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound` | 0.5 GB |
| Qwen3.8-27B | `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` | 1.2 GB |
| Inkling 2 Mini | `urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound` | 0.4 GB |
| Muse Glimmer 1.5 | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` | 1.75 GB |

The bf16 releases these were made from (`incoai/Qwen4-35B-A3B-DFlash2`, `incoai/Qwen3.8-Flash-Next-DFlash2`,
`z-lab/Qwen3.8-27B-DFlash2`) load too, as int8. A draft model's weights and its state per request come out of the
context's memory; `--spec mtp` leaves the longest context on Qwen3.8-27B.

**Prompt lookup.** Where the answer repeats 8 or more tokens of earlier text (12 at first inside a DFlash 2 or DSpine
drafter), the tokens that followed that text last time are checked instead of the drafter's guesses, up to 63 at a time in
long copied runs. It is part of the drafter and has no switch. It runs inside the MTP head on every model that has one
and inside the drafters, for one request and for several at once. Qwen3.8-27B's drafters have it with one request, or one
a card on `replica`.

## Reproducible output

The same request gives the same token ids: alone or beside other requests, with the drafter on or off, cold
or after a prefix cache hit on an earlier prompt. Greedy requests repeat as they are, sampled requests when they carry a
`seed`. The guarantee per model and mode, its limits, and the tool that checks it are in
[19-reproducibility.md](19-reproducibility.md).

- `--deterministic` extends the guarantee to follow-up turns over an earlier answer and to the few paths that trade it
  for speed by default. On Qwen4-35B-A3B a 377-token answer then adds 48 ms to the next turn's first token.
- `tp` and one card add their partial sums in different orders, so each repeats itself and the two differ from each
  other.
- Every chat and completions response carries a `system_fingerprint`, `b70-<version>-<digest>`. The digest covers the
  export's `config.json` and weight index, the card layout, and the flags that change the numbers: `--parallel`,
  `--max-num-seqs`, `--max-len`, `--kv-cache`, `--prefill-backend`, `--prefill-chunk`, `--layers`, `--spec`, `--spec-max`,
  `--spec-fixed-k`, `--draft-model`, `--deterministic`, `--session-lookup`, `--prefix-split-last`, `--reasoning-budget`,
  `--override-generation-config`, `--vision`, its pixel limits and `--limit-mm-per-prompt`. A restart with the same setup
  keeps it, and `POST /v1/control/reconfigure` updates it. Two answers can be compared when their fingerprints match.

## Which models, and what each supports

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B | Inkling 2 Mini | Muse Glimmer 1.5 | d1-Omni-2B, d1-2B |
|---|---|---|---|---|---|---|
| cards | 1, 2 or 4 | 2 or 4 | 1, 2 or 4 | 1, 2 or 4 | 1 or 2 | 1 |
| `tp` | yes | yes | yes | yes | yes | no |
| `replica` | yes | no | yes | yes | no | no |
| `--spec mtp` | MTP head | MTP head | MTP head | DSpark | none | none |
| `--spec dflash` | DFlash 2 | DFlash 2 | DFlash 2, DSpine | DFlash 2 | DFlash 2 | none |
| `--kv-cache int8` | yes | yes | yes | yes | no: its own 4-bit cache | no KV cache |
| `--prefill-backend l0-int8` | yes | yes | yes | yes | yes | d1-Omni-2B |
| images | yes | yes | yes | yes | yes | no |
| structured output | yes | yes | yes | yes | yes | own answer types |
| trained context | 1,048,576 | 262,144 | 262,144 | 1,048,576 | 1,048,576 | 65,536 |
| KV cache per position, bf16 | 20.18 KiB | 24.21 KiB | 64 KiB | 32 KiB | 4.06 KiB (4-bit) | - |

A checkpoint of another model is refused at startup by name.

## Qwen4-35B-A3B

Qwen4-35B-A3B (`model_type qwen4_moe`) is a mixture-of-experts model: 40 layers (30 gated delta-net layers and 10 sparse-
attention layers), 256 experts per layer with 8 routed per token, 4-stream hyper-connections in place of a single
residual stream, a per-layer n-gram embedding table, an MTP head and a DFlash 2 drafter.

```sh
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ      # 43 GB with the n-gram table
hf download urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound   # the drafter
Q4=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ

# one card, 262,144 tokens of context
b70-serve $Q4 --parallel 1 --prefix-split-last
# one card, 524,288 tokens
b70-serve $Q4 --parallel 1 --kv-cache int8 --prefix-split-last
# one card, 8 requests
b70-serve $Q4 --parallel 1 --max-num-seqs 8
# two cards, one model split over both, up to 1,048,576 tokens
b70-serve $Q4 --parallel tp --kv-cache int8
# two cards, a model copy each, 16 requests
b70-serve $Q4 --parallel replica --max-num-seqs 16
# four cards, two pairs, 32 requests
b70-serve $Q4 --parallel replica-tp --max-num-seqs 32
# the faster prompt pass
b70-serve $Q4 --parallel 1 --prefill-backend l0-int8
```

| `--parallel` | requests | context at `--max-len auto` |
|---|---|---|
| `1` | 1 to 8 | 262,144 (bf16 cache), 524,288 (int8); at 8 requests 131,072 / 262,144 |
| `tp` | 1 to 16 | up to 1,048,576; at 16 requests 524,288 (bf16 cache) |
| `replica` | 2 to 16 | as one card |
| `replica-tp` | 2 to 32 | as `tp` |

- **High precision.** `urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ` (61 GB, two cards) keeps every quantised weight in
  int8. It takes the same flags and drafter.
- **The n-gram table** is read from the model's drive (`--n-gram-location ssd`, the default), so the drive should be a
  fast NVMe; `ram` pins the table in host memory. A step waits up to 2 seconds for its rows. When they take longer, the
  server computes the requests in it again, once, and the answers go on where they stood.
- **Reasoning.** `reasoning_effort` per request is `xhigh`, `high` (the default), `low` or `off`; `medium` is refused.
  Earlier turns' reasoning stays in the prompt unless `chat_template_kwargs.preserve_thinking` is false.
- **One card, more than 4 requests:** a `--max-len` at which the bf16 KV cache would leave the card short of its experts
  is refused at startup; `--kv-cache int8` starts it.
- **Memory.** At 262,144 tokens one card holds 28.3 of its 32.5 GB, 19.5 GB of it the model.

Speeds: [benchmarks.md](benchmarks.md#qwen4-35b-a3b)

## Qwen3-8B

For a Qwen3-8B (`Qwen3ForCausalLM`, e.g. Goedel Prover V2 8B) GPTQ W4A16-g64 checkpoint, use the directory
containing `config.json` and the safetensors index. Use `--max-len auto` to fit the context to the card's
VRAM and slot count. The default kernel target builds for Arc Pro B70 (`bmg-g31`); pass
`-DB70_OCLOC_DEVICE=bmg-g21` when targeting an Arc B580 directly.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DB70_QWEN3=ON
# Add -DB70_OCLOC_DEVICE=bmg-g21 on Intel Arc B580.
cmake --build build --target b70-serve
build/src/cli/b70-serve "$HOME/models/goedel-prover-v2-8b-w4g64" --host 127.0.0.1 --max-len auto --max-num-seqs 2
```

Qwen3-8B uses one card, bf16 KV and Level Zero prefill, with one to eight slots. The server compares prompt
token IDs and replays at least the last prompt token to get fresh logits. Generated tokens are excluded.
With multiple idle slots, a short shared chat header no longer wins over a free slot at the expense of a long prompt.

For a short interruption such as generating a title, set a realistic `max_tokens`. A slot with a prompt of
at least 256 tokens can keep it while serving a request whose prompt and output budget together are at most
half its length and fit in the unused space. The engine copies just the rows at risk to the end of the same
slot. A larger interruption can displace the saved prompt. This needs no extra KV allocation, pinned RAM or
disk snapshots.

A positive `--prefix-cache-gb` and the default `auto` both enable reuse. Pass `--prefix-cache-gb 0` to turn
it off, including on shared servers where clients should not learn about prefix matches through timing or the
cached token count.

For the 151,669-token vocabulary, unpenalised sampling with top-k from 1 through 64 reads the best 64 IDs and
logits back from the GPU. The host still applies the sampling filters and makes the seeded draw. Penalties,
uncapped or larger top-k and other vocabulary sizes use the full row. See the [B580 measurements](benchmarks.md#qwen3-8b-on-arc-b580).

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next (`model_type qwen4_exp`) is a large mixture-of-experts model of the same family: 48 layers (36 gated
delta-net and 12 sparse-attention), 512 experts per layer with 10 routed per token, and a 51.8 GB n-gram embedding table.
It runs on two cards (`tp`) or four (`replica-tp`).

```sh
hf download urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ          # 111 GB
hf download urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound    # the drafter
FN=urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ

# two cards, 65,536 tokens of context
b70-serve $FN --prefix-split-last
# a longer context: up to 262,144
b70-serve $FN --max-len 131072 --prefix-split-last
# 16 requests
b70-serve $FN --max-num-seqs 16
# faster restarts: the repacked weights kept on disk
b70-serve $FN --weights-cache /mnt/nvme/b70-weights
```

The export holds the routed experts in int3 and every other quantised weight in int4, group 64. Against the bf16
original its KL divergence is 0.295, with the same top token 88.1 % of the time.

- **Host.** At least 64 GB of RAM and the model on a fast NVMe; 128 GB with `--n-gram-location ram`, which pins the
  n-gram table in host memory. Keep other memory-hungry programs off the machine.
- **Context.** `--max-len auto` takes the longest of 65,536, 131,072 and 262,144 that keeps decode within 1 % of the
  speed at 65,536. `--kv-cache int8` stores a position in 12.8 KiB instead of 24.2 KiB at the same speed.
- **Reasoning** is `<think>` text and tool calls are XML, as for Qwen3.8-27B. `reasoning_effort` has no effect.

### Preparing a snapshot

The published export is ready to serve. Another export of the model needs three files:

1. The n-gram table in int8, as `ple-int8/` inside the snapshot or `<snapshot>-ple-int8/` beside it (51.8 GB). The
   [quantizer repository](https://github.com/urakozz/intel-arc-inference-server-quantizer) converts it:

   ```sh
   python3 tools/quantize/qwen4exp/ple_int8.py <snapshot> <snapshot>-ple-int8/
   ```

2. `Qwen/Qwen3.8-Flash-Next`'s own `tokenizer.json`. Qwen3.8-27B's is refused.
3. Optionally a routing profile, `expert-profile.safetensors` inside the snapshot or
   `<snapshot>-expert-profile.safetensors` beside it: how often each expert is used, so that the most-used ones stay on
   the cards. Set `B70_Q4_PROFILE_PATH` to override both paths for whole-model MoE loads. Without a profile,
   experts are kept by id.

The first load of an n-gram table compares sampled rows with its files and records the result under
`~/.cache/b70/`; later loads of the same files skip the check.

### Memory: the expert tier

When the routed experts do not all fit in the cards' memory (a long context, or an export with int4 experts) the engine
keeps the most-used ones on the cards and serves the rest from pinned host memory. The placement is made at load from the
routing profile. `--host-experts` picks how the experts in host memory are served:

- `auto` (the default) computes them on the CPU or reads them over PCIe into the card, whichever a measurement at
  startup and during serving shows to be faster;
- `gpu` always reads them over PCIe; `cpu` always computes them on the CPU.

The output is the same either way. A CPU busy with other work slows this path. A start that would leave less than 16 GiB
of host memory free is refused with the numbers. With `--vision on` the vision tower's 1.2 GB comes off card 0, which
then holds fewer experts; the context `--max-len auto` picks stays the same.

## Qwen3.8-27B

A dense model: 64 layers, 48 of them gated delta-net and 16 full attention.

```sh
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --exclude "*-of-00004.safetensors"   # 20 GB
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound   # the drafter
Q=urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ

# one card
b70-serve $Q --parallel 1 --prefix-split-last
# one card, the full 262,144 tokens
b70-serve $Q --parallel 1 --spec mtp --kv-cache int8 --prefix-split-last
# one card, the faster prompt pass
b70-serve $Q --parallel 1 --prefill-backend l0-int8 --prefix-split-last
# one card, 8 requests
b70-serve $Q --parallel 1 --max-num-seqs 8 --kv-cache int8
# two cards, one model split over both
b70-serve $Q --parallel tp --prefix-split-last
# two cards, split over both, 16 requests
b70-serve $Q --parallel tp --max-num-seqs 16 --kv-cache int8
# two cards, a model copy each, 16 requests
b70-serve $Q --parallel replica --max-num-seqs 16 --kv-cache int8
```

| recipe | context at `--max-len auto` |
|---|---|
| one card, bf16 KV cache | about 160,000 |
| one card, int8 KV cache | 262,144 |
| one card, `--prefill-backend l0-int8` with the drafter | about 245,000; `--max-len 262144` for the full context |
| two cards, `tp` | 262,144 |
| two cards, `tp`, 16 requests, bf16 KV cache | 528,384 shared, one request up to 262,144 |
| two cards, `replica` | as one card, on each |

The startup log prints the exact figure for the setup. The int8 prompt pass turns `--kv-cache int8` on, and an explicit
`--kv-cache bf16` beside it is refused.

### Hemmingway 1.5

[michmill/Hemmingway-1.5-W4A16-g64](https://huggingface.co/michmill/Hemmingway-1.5-W4A16-g64) is a fine-tune of
Qwen3.8-27B for writing prose, in the same format. It takes the flags above and the same DFlash 2 drafter. The export has
no image part, so `--vision on` does not apply. Its license allows non-commercial use (CC BY-NC 4.0).

```sh
hf download michmill/Hemmingway-1.5-W4A16-g64   # 19 GB
b70-serve michmill/Hemmingway-1.5-W4A16-g64 --parallel 1 --prefix-split-last
```

### The DFlash draft model

`--spec auto` takes `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` in every mode when it is downloaded. Naming it by
hand needs both flags:

```sh
b70-serve $Q --spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound
```

Each request keeps its own drafter state, and the prefix cache stores it with the prompt's, so a restored conversation
drafts as an unbroken one does.

### The DSpine draft model

DSpine, Tencent's drafter for Qwen3.8-27B, drafts up to 15 tokens a step. It is faster than DFlash 2 on structured
output and slower on prose (BetterBench standard profile, one card, t/s):

| drafter | JSON | file edits | code | prose | score |
|---|---:|---:|---:|---:|---:|
| DFlash 2 | 185 | 163 | 169 | 71 | 136 |
| DSpine | 230 | 212 | 168 | 58 | 142 |

```sh
hf download urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound
b70-serve $Q --parallel 1 --prefix-split-last \
    --spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound
```

It drafts more than 7 tokens a step with one request and the bf16 KV cache, and up to 7 otherwise. It also runs with
several requests and under `tp`.

### Benchmarks and greedy runs

```sh
b70-decode $Q --bench --prefill-length 4096 --tg 256                                  # read 4096 tokens, write 256
b70-decode $Q --bench --prefill-length 4096 --tg 32 --parallel 1                      # on one card of two
b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --prefill --spec mtp > out.ids   # greedy, from token ids
```

`b70-decode` defaults to two cards where two are there, `--max-len 16384` and no speculative decoding. Its flags are in
[18-development.md](18-development.md).

To benchmark a running server with llama-benchy, start it without `--prefix-split-last`:

```sh
uvx llama-benchy --base-url http://<host>:8000/v1 --model <repo id> \
    --pp 4096 --tg 256 --concurrency 1 --depth 1 --no-cache --exact-tg --latency-mode generation \
    --extra-body temperature=0
```

Its `pp` and `tg` figures read the same way as against vLLM: the server sends the role frame with the first token, after
the prompt pass. `pp` includes HTTP; `b70-decode --bench --prefill-length` gives the time on the card.

`b70-decode --ids` takes whitespace-separated token ids made with the checkpoint's own tokenizer.
`tests/golden/prompts/{prose,code,cjk}.ids` are ready-made for Qwen3.8's. To make others, and to turn output ids back into
text (needs `transformers`; `<snapshot>` is the snapshot directory in the cache):

```sh
python3 tools/oracle/tokenize.py <snapshot> encode prompt.txt > prompt.ids
python3 tools/oracle/tokenize.py <snapshot> decode $(cat out.ids)
```

## Inkling 2 Mini

Thinking Machines' Inkling 2 Mini (`model_type inkling2_loop`, Apache-2.0) is a looped mixture-of-experts model: 24
layers run as 48 visits, 128 experts with 8 routed per token, 20 sliding-window layers (1,024 tokens) and 4
full-attention layers. It runs from the original release, with the experts in their own NVFP4 / MXFP8 codes.

```sh
hf download thinkingmachines/Inkling-2-Mini                       # 20 GB, its DSpark drafter included
hf download urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound    # the DFlash 2 drafter
I=thinkingmachines/Inkling-2-Mini

# one card
b70-serve $I --parallel 1 --prefix-split-last
# one card, about 1.8 times the context
b70-serve $I --parallel 1 --kv-cache int8
# one card, 8 requests
b70-serve $I --parallel 1 --max-num-seqs 8 --kv-cache int8
# two cards, split over both, up to 1,048,576 tokens
b70-serve $I --parallel tp
# two cards, split over both, 16 requests
b70-serve $I --parallel tp --max-num-seqs 16 --kv-cache int8
# two cards, a model copy each, 16 requests
b70-serve $I --parallel replica --max-num-seqs 16 --kv-cache int8
```

| `--max-num-seqs` | mode | shared context (DFlash 2) |
|---|---|---|
| 4 | one card | 264,192 tokens (bf16 cache), 522,240 (int8) |
| 8 | one card | 178,176 tokens (bf16 cache), 350,208 (int8) |
| 16 | `replica` | as 8 on one card, on each |
| 8 | `tp` | 1,697,792 tokens (int8), one request up to 1,048,576 |
| 16 | `tp` | 675,840 tokens (bf16 cache), any one request up to all of it |

- **Reasoning.** `reasoning_effort` is `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`, `max`, or a
  number from 0 to 0.99. `none`, `enable_thinking: false` and `"thinking": {"type": "disabled"}` turn it off. The
  reasoning comes back as `reasoning_content`, counted in `usage.completion_tokens_details.reasoning_tokens`
- **Tool calls** come back as OpenAI tool calls, several a turn.
- **Several requests beside a long prompt.** The prompt is read in short calls with one decode step of the other
  requests between them ([Several requests at once](#several-requests-at-once)).
- **Memory.** The weights take 17.8 GB on the card and the DSpark drafter 1.9 GB. The model loads in 22 to 29 s.
- Audio input is refused.

### Images (Inkling 2 Mini)

`--vision on` runs the release's own vision tower on card 0. Requests, limits and caching are those of the Qwen models
([above](#images)), with these differences:

- The image processor cuts the picture into 40 x 40 pixel tiles at its own size and never rescales it. Each tile is one
  token: a w x h image takes ceil(w / 40) x ceil(h / 40) tokens, a 1,024 x 1,024 image 676.
- `--vision-max-pixels` is a limit in tiles, `max_pixels / 1600` (2,621 at the default). A larger image is refused with a
  400. Edge tiles are padded, so a 2,048 x 2,048 image (2,704 tiles) is over the default limit. `--vision-min-pixels` is
  refused.
- The chat template takes images in user and tool messages; one in a system or assistant message is refused.
- The tower takes 0.81 GB of card 0 at the default limit, which comes out of the context: up to 49,152 tokens on one card
  and 83,968 on `tp` at `--max-len auto`.

```sh
b70-serve $I --vision on
b70-serve $I --vision on --parallel tp --kv-cache int8 --max-len 1048576   # a million tokens
```

## d1-Omni-2B

LiquidAI's d1-Omni-2B (`model_type lfm3_omni`) and d1-2B (`lfm3_vl`) answer typed questions about a text in one prompt
pass, without generating. Both have a 24-layer LFM3 text model of hidden size 2048. d1-Omni-2B also reads audio through
its own encoder. The vision tower and the audio decoder of the checkpoints are not loaded.

```sh
hf download LiquidAI/d1-Omni-2B
hf download urakozz/d1-Omni-2B-W8A8-AutoRound          # only for --prefill-backend l0-int8

b70-serve LiquidAI/d1-Omni-2B                                  # bf16, 3.54 GB of weights
b70-serve LiquidAI/d1-Omni-2B --prefill-backend l0-int8        # W8A8, 2.11 GB, the faster pass
b70-serve LiquidAI/d1-2B                                       # bf16
b70-decode LiquidAI/d1-Omni-2B --bench --prefill-length 200,1024,4096
b70-decode LiquidAI/d1-Omni-2B --bench --audio-seconds 10,60,600     # the audio encoder and pass
```

- One card, up to 65,536 tokens a sequence. Sequences that wait for the card share the next pass, up to 8 of them and
  65,536 tokens together. A sequence's answer is bitwise the answer of a pass over it alone.
- `POST /v1/decisions` (also at `POST /v1/systemone`) answers d1's own requests: the engine writes the prompts,
  packs the questions, reads the answers at their slots and parses the values, as d1's own code does.

  ```sh
  curl http://localhost:8000/v1/decisions -H 'Content-Type: application/json' -d '{
    "model": "LiquidAI/d1-Omni-2B",
    "state": "Order A-58213 arrived broken. I paid 12,50 EUR on 03/04/2026 and want my money back.",
    "questions": {
      "refund":  {"type": "noul", "instructions": "Is this a refund request?"},
      "team":    {"type": "choice", "instructions": "Which team handles it?",
                  "criteria": {"billing": "Charges and refunds", "shipping": "Delivery and damage"}},
      "topics":  {"type": "choice", "multiple": true, "instructions": "Which topics come up?",
                  "criteria": {"damage": null, "payment": null, "login": null}},
      "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "Today", "Now"]},
      "items":   {"type": "number", "instructions": "How many items are affected?", "range": [0, 10], "step": 1},
      "order":   {"type": "text", "instructions": "The order number"},
      "paid":    {"type": "number", "instructions": "The amount paid"},
      "date":    {"type": "date", "instructions": "When was it paid?"}
    }
  }'
  ```

  It answers `{"model", "answers": {name: answer}, "usage": {"input_tokens", "output_tokens": 0}}`. The state is a
  string, any JSON value (written as indented JSON; a text read from it then also names its `path`) or `null`. The
  types: `noul` (P(yes)), `choice` (one option, its confidence and every option's probability; with `"multiple":
  true` each option a yes or no of its own), `score` (2 to 10 levels, lowest first: the median level, or
  `read_kwargs.score_readout` `mean` / `argmax`), `number` with a `range` (and `step`) a distribution on its grid
  (the median and the central 80 % interval), and `text`, `number` and `date` without one a read from the state
  (its text, span and found probability; a number parsed with its unit, a date in ISO form). `read_kwargs` takes
  `set_size` (questions in one sequence after the state, the checkpoint's `d1_set_size`, 16, by default),
  `score_readout` and `abstain_below` (a choice falls back to its "I don't know" option below that share). A JSON
  array of requests is answered by an array in the same order.
- d1-Omni-2B takes audio. A request's `media` (a list of clips) heads the state, and a question's `instructions` may
  be a clip (a spoken question). A clip is an OpenAI `input_audio` part, `{"type": "input_audio", "input_audio":
  {"data": <base64 of the file>, "format": "wav" | "mp3" | "flac"}}`, or d1's decoded waveform, `{"type": "audio",
  "audio": [samples] or [[channel samples], ...], "sampling_rate": N}`. WAV is read as PCM 8, 16, 24 or 32-bit or
  32-bit float, MP3 with its encoder delay and padding trimmed as ffmpeg trims them, FLAC 16 or 24-bit; the channels
  are averaged and the clip resampled to 16 kHz with d1's own filter, and its 128-bin log-mel features made on the
  host. Each clip is encoded once a request, on its own, about 12.5 rows a second of audio (a 10 s clip is 125 rows),
  and every sequence that reads it shares its rows. `usage.input_tokens` counts a clip's rows and its two markers.

  ```sh
  curl http://localhost:8000/v1/decisions -H 'Content-Type: application/json' -d '{
    "state": null,
    "media": [{"type": "input_audio", "input_audio": {"data": "'"$(base64 < call.wav | tr -d '\n')"'", "format": "wav"}}],
    "questions": {
      "refund": {"type": "noul", "instructions": "Does the caller ask for a refund?"},
      "beeps":  {"type": "number", "instructions": "How many beeps are there?", "range": [0, 10], "step": 1}
    }
  }'
  ```

  Audio limits: 600 s a clip, 30 minutes of audio a request, a request body of 256 MiB, and 2 GiB of decoded audio
  (16 kHz fp32 samples) held by the requests being answered together; a request past that budget is answered 503
  with `Retry-After`. Refused with a 400 naming why: a clip given as a `path` (the server reads no files), pictures
  and video, a format other than WAV, MP3 and FLAC (Ogg, Opus, AAC, M4A), bytes that do not decode as their format,
  bad base64, an empty clip, a rate outside 8,000 to 192,000 Hz, more than 8 channels, a NaN or infinite sample, and
  any audio on d1-2B (it has no audio encoder).
- Refused with a 400 naming why: `box` and `boxes` questions, more than 512 questions a request or 256 options a
  choice, a sequence past 65,536 tokens (a shorter state or a smaller `set_size`), an unknown `read_kwargs` key, and every question d1 itself
  refuses (a choice without `criteria`, a `step` without a `range`, a range its step does not divide, ...). In a
  batch the first refused request names its index and none is run.
- `POST /v1/d1/slots` takes `ids`, `state_len` (the state's tokens come first), `question` (each token's question,
  `-1` on the state), and the rows wanted back: `slot_rows`, `head_rows`, `state_rows`. It answers `slot_hidden`,
  `logits` and `state_hidden` as base64 little-endian bf16 (`[rows][2048]`, `[head rows][vocab]`), and `ms`, the
  whole pass on the card, for a client that runs d1's own host code (prompts, packing, pointer reads, calibration).
  On d1-Omni-2B it also takes `media`: the clips, in the order of the ids' `<|audio|>` runs, each as above. Each run
  must be as long as its clip's rows and there must be one run a clip, or the request is
  refused with a 400 naming the run; the answer adds `audio_ms`, the encodes on the card.
  `GET /health` answers 503 while the model loads and 200 after, `GET /ready` the same and 503 while
  `--max-queued-requests` requests already wait for the pass running (one more gets 429 with `Retry-After: 1`); the
  chat routes are not served, and `--vision` and `--request-timeout` are refused.
- `head_ids` (one list of token ids a head row) asks for those ids' logits alone: `logits` then holds each head
  row's ids in order, the same values as the whole vocabulary's at those ids. d1's answers need no more than that; a
  log-probability needs the whole vocabulary, so leave `head_ids` out for those.
- `--prefill-backend l0-int8` loads the model's W8A8 export, `urakozz/d1-Omni-2B-W8A8-AutoRound`, beside the bf16
  checkpoint. The export names the checkpoint and revision it was made from, and an export of another model is refused.
  d1-2B runs the bf16 pass.
- `--metrics` serves `GET /metrics` as the chat server does ([Metrics](#metrics)): `vllm:e2e_request_latency_seconds`,
  `vllm:prompt_tokens_total` (the tokens read), `vllm:request_success_total` (`stop` when answered, `error` when the card
  failed), `b70:d1_questions_total`, `b70:d1_requests_total{route, status}` (refused requests are counted here only), and
  on d1-Omni-2B `b70:d1_audio_clips_total` and `b70:d1_audio_seconds_total`
- `b70-decode` runs only `--bench`: each length with 1 and 16 questions, the median of five passes, and with
  `--audio-seconds` the audio encoder and the pass over a noise clip of each length.

## Muse Glimmer 1.5

Meta's dense 30B hybrid sliding/global model (`meta-models/Muse-Glimmer-1.5-30B-INT4`, `model_type: muse_glimmer`) runs
on one B70 card, or split over two (`--parallel tp`), with its trained QAT recipe (int4 g256 `fractional_q4` weights, per-token int8 activations, 4-bit
interleaved K/V on the 13 global layers and bf16 rings on the 39 sliding layers):

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant

./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --spec off
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --prefill-backend l0-int8
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --vision on
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --parallel 1
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --max-num-seqs 8
./build/src/cli/b70-serve meta-models/Muse-Glimmer-1.5-30B-INT4 --max-num-seqs 16
./build/src/cli/b70-decode meta-models/Muse-Glimmer-1.5-30B-INT4 --bench --prefill-length 4096,32768 --tg 512
./build/src/cli/b70-decode meta-models/Muse-Glimmer-1.5-30B-INT4 --ids tests/golden/prompts/muse_code.ids --prefill --n 128 --spec dflash
```

- **Context and memory:** 14.36 GB of text weights, 327.2 MB of sliding-window rings a request, and 4,160 bytes a token
  of 4-bit global K/V fit the full trained 1,048,576-token context on a single 32 GB card. `--max-len` is what one request
  may grow to, and `auto` is the trained 1,048,576 with one request and with several: a request has no context set aside,
  it takes pages of the [shared pool](#several-requests-at-once) as it grows.

  Every request may use 1,048,576 tokens, but not all of them to the last token at the same moment: sixteen such contexts
  are 69.8 GB of cached context, more than two cards hold beside the model. The pool with the drafter loaded, in tokens
  for all requests together (startup prints it for the flags given):

  | Requests | one card, `l0` | one card, `l0-int8` | two cards, `l0` | two cards, `l0-int8` |
  |---|---:|---:|---:|---:|
  | 1 | 1,048,576 | 1,048,576 | 1,048,576 | 1,048,576 |
  | 8 | 2,359,296 | 2,492,416 | 8,388,608 | 8,388,608 |
  | 16 | - | - | 8,585,216 | 8,714,240 |

  Under `--prefill-backend l0` bf16 copies of weights, which make that prompt pass faster, hold the memory past the pool's
  first 524,288 tokens. The pool takes it 65,536 tokens at a time as the requests need it, and gives it back when they end
- **Speculative decoding (DFlash 2):** `--spec auto` (default in `b70-serve`) attaches
  `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (~1.96 GB on one card; on two cards each holds its half of the drafter's layers; `K <= 15`) when cached, or pass
  `--spec dflash` (with optional `--draft-model` and `--spec-max 1..15`) or `--spec off` to decode plain. The answers
  carry the same ids with and without drafts, greedy and seeded. When several requests write at once the server drafts
  only where that is faster than writing without drafts. Without the drafter one card writes
  36.1 t/s at 4k and 35.5 t/s at 32k, two cards 61.9 and 60.6 t/s.
- **Prompt pass:** `--prefill-backend l0` (default) reads a prompt at 1,998 t/s (4k) and 1,885 t/s (32k), two cards at
  3,693 and 3,661 t/s. `--prefill-backend l0-int8` reads it at 3,805 and 3,057 t/s, two cards at 5,976 and 5,318 t/s.
  Add `--deterministic` with `l0-int8` so that a prefix cache hit gives a cold run's ids
  ([19-reproducibility.md](19-reproducibility.md)).
- **Prefix cache:** enabled by default (`--prefix-cache-gb auto`): a snapshot takes 81.75 MB (92 MB
  with the drafter), and the cached context 4,160 bytes a position.
- **Chat and reasoning:** the server writes the prompt as the checkpoint's `chat_template.jinja` does and stops at
  `<|eot|>` or `<|end_of_text|>`. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (the default), in the
  request or in `chat_template_kwargs`. The model answers in messages, each to a recipient: its reasoning (returned as
  `reasoning_content`), a commentary and the answer (both `content`), or a tool. The template has no switch that turns
  the reasoning off. `enable_thinking` false does two things: the prompt states the effort `low` unless the request
  names one, and without tools the server opens the answer's message itself and the prompt does not offer the model
  its private reasoning channel. With tools it leaves the recipient to the model, so that a call can come first, and
  a message's header may then name only a tool of the request, a commentary or the answer; nothing is refused
  anywhere else. A reasoning budget (`reasoning_budget_tokens`, or `thinking.budget_tokens` on the Messages API) ends
  the reasoning the same way: a call or the answer follows. A greedy request (`temperature` 0) that carries such a
  rule takes its tokens on the host
- **Tool calls:** on `/v1/chat/completions` and `/v1/messages`, streamed or not. The model writes one call a message,
  and several messages for several calls; each comes back as a call of its own with its own id. A call's values are
  typed by the tool's JSON schema: a string is passed as written, anything else is read as JSON. The format's markers
  are read as tokens, never as text, so a value may spell out `<|eot|>` or a whole rendered turn, and it may quote
  call markup whose tags are balanced (a parameter, a whole call): it stays that value. A parameter the tool's
  schema does not name comes back as a parameter of the call, and of one written twice the last value. A call's
  message that the token limit cuts returns no call and no text (`finish_reason` `length`); a message to a tool that
  does not read as calls to its end is returned as content, never as a call. The server's default presence penalty does not act inside a call
- **Sessions and the prefix cache:** a follow-up request's prompt begins with the tokens of the turn before it, so the
  prefix cache continues from there, when the client sends that turn back whole: its `reasoning_content`, its content
  and its calls. It parts earlier in these cases: the client leaves the reasoning out (at the turn's start); a turn
  held two content messages, such as a commentary and the answer with no call between them (they come back as one
  content, parted by an empty line); an object or array argument was written with other spacing than `{"a": 1, "b":
  [1, 2]}` (inside that value); two calls were written in one message (the template writes one a message); a text
  contains `<|`, `<image>` or `<video>` (the template writes `< |`, `< image>`, `< video>`). The system turn holds the
  current date, so every prefix parts at local midnight: on `/v1/chat/completions` `chat_template_kwargs.current_date`
  (`YYYY-MM-DD`) pins it; `/v1/messages` takes no `chat_template_kwargs`
- **Vision:** `--vision on` loads the 50-layer quantized vision tower (2.08 GB on card 0) and accepts image parts on
  the `/v1/chat/completions` and `/v1/messages` routes, as [Images](#images) describes: 28 x 28 pixels a token, at
  most 4,096 tokens an image, 2,691 for a 1,920 x 1,080 page. Without `--vision on`, image parts are refused with a
  clear message; video parts are always refused.
- **Two cards and several requests:** `--parallel tp` splits every layer over two cards, and `--parallel auto` takes
  it wherever two cards are there. `--max-num-seqs` serves up to 8
  requests at once on one card and 16 on two. On two cards the inputs of `o_proj` and `down_proj` take their per-token int8 scale from each card's half of
  the row (16 of the 32 heads, 9,984 of the 19,968 SwiGLU values), where one card takes it from the whole row, so `tp`
  answers are not one card's bit for bit.
- **Tool choice and structured output:** `tool_choice` `auto`, `none`, `required` and a named tool are served. For a
  named tool the server writes the call's header and the model its parameters; `required` with one tool is that tool
  named. Under `required` with several tools the model, until it has sent a message to a tool, can neither end its
  turn nor address the user: a message's header names a tool of the request, the reasoning or a commentary, written
  as the template writes it, and nothing else. That does not make a call certain: a message to a tool that does not
  read as a call is returned as content, and the token limit can end the turn first. Under `none` the answer's
  message is opened with `enable_thinking` false, and a message the model still sends to a tool is returned as
  content.
- **Refused flags:** `--parallel replica` / `replica-tp`, `--max-num-seqs` above 8 on one card or 16 on two,
  `--spec mtp` / `lookup`, `--kv-cache`, `--layers`, `--host-experts`, `--vision-min-pixels` and `--vision-sidecar`
  are refused by name.
