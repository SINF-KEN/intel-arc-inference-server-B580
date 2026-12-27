# Running the models

This is the practical guide to running the engine. For each model it gives the commands, the context length you get
and how fast it runs. Read it if you want to serve a model; read [04-architecture.md](04-architecture.md) if you want
to know how the engine works.

Qwen3.8-27B comes first, because everything is tuned for it. Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini,
Kolibri-1 and d1-Omni-2B follow.
Every `b70-serve` flag is listed below, `b70-decode`'s in [18-development.md](18-development.md), and environment variables in
[environment-variables.md](environment-variables.md).

## How to read the numbers

- Prefill (reading the prompt) speeds are the prompt pass alone, on a 4,096-token prompt unless a row says otherwise.
- Decode (writing the answer) speeds use MTP speculative decoding with prompt lookup on, which are the defaults. They
  are measured on the golden code, prose and tool-call prompts, 256 generated tokens each, and given as
  `code / prose / tool calls`
- With several requests at once, the figure is their total.
- Context lengths are what the memory planner gives per card with the MTP head loaded, at the default 1 GB reserve
  on the 32.53 GB card.

The headline numbers are the same as in the [README](../README.md#performance).

## b70-serve flags

`b70-serve`:

| flag | default | what it does |
|---|---|---|
| `<snapshot-or-repo>` | required | a Hugging Face repo id in the local cache, or a snapshot directory; never downloads |
| `--max-num-seqs N` | `1` | how many requests run at once. They share the card's KV cache, and any one may use all of it; two cards run a model copy each, with its own cache. Up to 4 per card. `--parallel tp`: up to 8 (4 with `--spec dflash`) on one model copy and one KV cache split over both cards. Qwen3.8-Flash-Next: 2 to 16, on `tp`. Qwen4-35B-A3B: up to 8 on one card, 16 on two cards (`tp` or `replica`), 32 on four (`replica-tp`); on one card past 4 requests, a `--max-len` at which the bf16 KV cache would move experts off the card needs `--kv-cache int8`. Inkling 2 Mini: up to 4 a card; `tp` 8 (4 with its DFlash 2 drafter); `replica-tp` 3 to 16; with that drafter or none |
| `--max-len auto\|L` | `auto` | context length (the most one request may use with `--max-num-seqs`). `auto`: the largest that fits, up to the model's trained context |
| `--parallel auto\|1\|tp\|replica\|replica-tp` | `auto` | `tp`: every layer split over both cards (one request; needs peer-to-peer between them). `replica`: a model copy per card. `replica-tp` (four cards): two pairs of cards behind one server, each pair `tp`. `1`: one card. `auto`: Qwen3.8 on two cards runs `tp` at one request and `replica` above one; Qwen3.8-Flash-Next and Qwen4-35B-A3B on two cards run `tp` (on four cards `replica-tp` above one request); Qwen3.8-Flash-Next runs on two cards only (`tp`, or `replica-tp` on four): one card, `1` and `replica` are refused at start; otherwise a model that fits one card with the asked context runs on one, else `tp` |
| `--spec auto\|off\|mtp\|dflash` | `auto` | speculative decoding: a proposer guesses tokens, the model checks them all in one pass; the output never changes. `auto` is the model's MTP head (no extra memory); for Qwen3.8-27B and Inkling 2 Mini it is their DFlash 2 drafter when it is downloaded (taken from the Hugging Face cache; Qwen3.8-27B keeps MTP above 4 requests a card), for Qwen3.8-Flash-Next its DFlash 2 drafter on `--parallel tp`, for Qwen4-35B-A3B its DFlash 2 drafter in every mode, also with several requests (up to 4 a card, 8 on two cards); above the drafter's 4 requests a card (Flash-Next `tp`: 4 in all) `auto` keeps MTP, which serves them - the startup line says which. `dflash` (with `--draft-model`) names the draft model: faster, but its weights take ~1.2 GB of the context's memory; it also copies repeats of earlier text |
| `--spec-max K` | the most | the proposer's cap on guesses per step: 1 to 3 with `mtp`; with `dflash` up to the drafter's block less one (7 for DFlash 2, 15 for a block of 16) |
| `--draft-model PATH` | none; required with `--spec dflash` for Qwen3.8 (`--spec auto` finds it) | the draft model: `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` (our packed int4 drafter, 1.21 GB of the context's memory), or `urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound` ([DSpine](#the-dspine-draft-model), up to 15 drafts a step). Qwen3.8-Flash-Next and Qwen4-35B-A3B take their drafter from the Hugging Face cache when it is not named: `urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound`, `urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound` (our int4 exports), else the bf16 release each was made from (int8 at load) |
| `--kv-cache bf16\|int8` | `bf16` | how the context is stored; `int8` halves it (more context, more requests) |
| `--prefill-backend l0\|l0-int8` | `l0` | the prompt pass: bf16, or int8 on the matrix engines (faster; Qwen3.8, Qwen3.8-Flash-Next and Qwen4-35B-A3B). On Qwen3.8 `int8` means every prompt linear, the context (it implies `--kv-cache int8`) and the attention scores in int8: 40-47 % faster prompts; measured against the bf16 pass, the most likely next token differs at 3 of 585 positions and 0 of 12 long exact-copy tool calls changed |
| `--prefix-cache-gb auto\|N` | `auto` | the prefix cache in pinned system RAM, locked against swap when `ulimit -l` covers it; `auto` = the smallest of 32 GiB, half the RAM and what is free minus 8 GiB, off below 4 GiB; `0` = off |
| `--prefix-cache-disk DIR` | off | also keep the prefix cache's entries in `DIR`: they outlive their eviction from RAM and a restart, and a long session pushed out of RAM comes back from the disk instead of being read again. Needs the RAM cache (not `--prefix-cache-gb 0`); see [the disk tier](#the-disk-tier) |
| `--prefix-cache-disk-gb auto\|N` | `auto` | the most `DIR` may hold, GiB, counting every model's files in it (the oldest used go first); `auto` = half of what the filesystem can give it, at most 64 GiB; refused below 1 GiB |
| `--thinking-key-file F` | off | sign `/v1/messages` thinking blocks with the key in `F` (32 bytes or more), shared by several servers behind one load balancer so a block one signed verifies on another; refused at start when `F` cannot be read. Off, each server makes and keeps its own key; see [Claude Code and other Anthropic API clients](#claude-code-and-other-anthropic-api-clients) |
| `--prefix-split-last` | off | for chat clients that drop the reasoning (opencode): the next turn is a prefix cache hit exactly where it diverges. On for agentic sessions, off for benchmarks |
| `--reasoning-budget N` | `-1` | chat requests: the most tokens of reasoning before the server writes the close of the reasoning and the model answers (llama.cpp's flag). `-1`: no cap, `0`: no reasoning at all. A request's own `reasoning_budget_tokens` (llama.cpp), `thinking_budget_tokens` (its alias) or `thinking_token_budget` (vLLM) wins; `-1` there means the flag's value |
| `--override-generation-config JSON` | none | vLLM's flag: sampling defaults over the model's `generation_config.json`, e.g. `'{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}'`; also `min_p`, `repetition_penalty`, `frequency_penalty`, each checked as a request's field. A temperature above 0 samples, `0` is greedy. A request's own fields win. Any penalty, or a `top_k` above 64, reads each token's whole vocabulary row back (slower decode, below). Its `presence_penalty` replaces the built-in loop default (below; `0` turns it off) |
| `--host H`, `--port P` | `0.0.0.0`, `8000` | where it listens |
| `--served-model-name NAME` | none | the name `/v1/models` lists the model under (vLLM's flag); without it the model's own - the repo id, or the snapshot directory's name |
| `--log-requests DIR` | off | one JSON file per request: timings, body, ids, text (with reasoning: its ids and the time its last id came) |
| `--metrics` | off | `GET /metrics`: Prometheus text under vLLM's metric names, so vLLM's Grafana dashboard reads it as is; see [Metrics](#metrics) |
| `--otlp-traces-endpoint URL` | off | with `--metrics`: one OpenTelemetry trace a request, sent as OTLP/HTTP JSON to `URL` (vLLM's flag); refused without `--metrics`; see [Traces](#traces) |
| `--max-queued-requests N` | 4 may wait, then 503 | the most requests that may wait for a turn beyond the ones running (with `--parallel replica-tp`, a pair's each); one more gets 429 with `Retry-After: 1`, an OpenAI error (`rate_limit_exceeded`) on the OpenAI routes and a `rate_limit_error` on `/v1/messages`, and `GET /ready` answers 503 while the queue is full; see [Health, readiness and limits](#health-readiness-and-limits) |
| `--request-timeout S` | no limit | a request still running `S` seconds after it arrived, its wait in the queue counted, ends with the output it has and `finish_reason` `"timeout"`, streamed or not; on `/v1/messages` its `stop_reason` is `max_tokens`. d1-Omni-2B and d1-2B refuse it |
| `--api-key KEY` | off | a request that sends a key must send this one: `Authorization: Bearer KEY`, or on `/v1/messages` also `x-api-key: KEY`. A request with a wrong key is refused with 401; one without a key is served. `GET /health`, `/ready` and `/metrics` are never checked. Without the flag, `B70_API_KEY` from the environment when it is set; see [API key](#api-key) |
| `--session-record` | off | record each request's token ids under `~/.cache/b70/session-lookup` (at most 256 MiB per vocabulary, oldest first); nothing leaves the machine. For a server one person uses: on a shared server one user's speed can reveal whether a text was in another's sessions |
| `--session-lookup` | off | draft repeats from earlier recordings and tracked files named with `b70-lookup add-tree`, wherever the drafter supports prompt lookup. Works independently of `--session-record`. The server builds and refreshes the store while idle. |
| `--layers N` | - | Qwen3.8-Flash-Next only: serve its first N layers (on `tp`) |
| `--host-experts auto\|gpu\|cpu` | `auto` | Qwen3.8-Flash-Next: how experts held in host RAM are served. `auto` picks per step from a startup measurement, `gpu` reads them over PCIe into the card, `cpu` computes them on the CPU. Same output either way |
| `--weights-cache DIR` | off | Qwen3.8-Flash-Next: keep its repacked weights in `DIR` (52.5 GB for the int3 export under `--parallel tp`, 67.6 GB for the int4 one), so a later load of the same checkpoint and layout reads them instead of repacking every layer. On a PCIe 3.0 NVMe a tp load takes 42 s instead of 70 s (67 s instead of 78 s with `--n-gram-location ram`, which reads its table from the same drive). The first load writes the entry and takes longer (about 5 minutes on a drive that writes ~400 MB/s). Each checkpoint keeps its own entry, so switching between the int3 and int4 exports reads both; a new engine version whose repacking changed writes a new entry in place of that checkpoint's old one. Other models load in 10-20 s and ignore it |
| `--stream-bf16 auto\|serial` | off | Qwen3.8-27B BF16: stream the original BF16 checkpoint from VRAM, RAM and SSD on one card (`auto` uses lossless 3-bit+escape compression, hybrid CPU AVX-512 + GPU XMX execution, async copy and speculative decoding; `serial` waits for each uncompressed read) |
| `--vision off\|on\|P` | `off` | image input: the model's vision tower on card 0 (Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B share one design; Inkling 2 Mini has its own). `off` refuses image parts and holds no VRAM for them; `on` loads the checkpoint's own tower (`model.visual.*`); `P` names another checkpoint whose tower and image processor run (a directory or HF repo id, e.g. `Qwen/Qwen3.8-27B`). The tower's VRAM comes out of the context. See [images](#images) |
| `--vision-max-pixels N` | `4194304` | the largest image; a larger one is scaled down to it as the image processor does (2048 x 2048: 4,096 image tokens). Inkling 2 Mini's processor cuts 40 x 40 pixel tiles at the image's own size and never rescales, so there a larger image is refused (4,194,304: 2,621 tiles). The tower's scratch on card 0 grows with it |
| `--vision-min-pixels N` | checkpoint's own | the smallest image; a smaller one is scaled up to it as the image processor does (the checkpoint's own is 65,536 pixels; vLLM's `--mm-processor-kwargs '{"min_pixels": 524288}'`: a 512 x 208 picture is 96 image tokens at 65,536 and 540 at 524,288). At most `--vision-max-pixels`, so the tower's scratch and the plan do not change. Inkling 2 Mini's processor never rescales, so it refuses the flag |
| `--limit-mm-per-prompt JSON` | `{"image": 64}` | vLLM's flag: the most images one request may hold, `'{"image": N}'` (images are the only kind this server reads; another kind is taken at 0, e.g. `'{"image": 4, "video": 0}'`, and refused above it). A request of more is refused (400) before any of its images is read. 64: about the 60 screenshots of 1,920 x 1,080 whose features the server keeps (an agent sends every earlier screenshot each turn) and the 71 a one-card Qwen3.8-27B context holds with the tower; a request's images are also limited to 400 MP together and 30 s of decoding. See [images](#images) |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: where the n-gram table is kept (Flash-Next's is 51.8 GB). `ssd` leaves it in the model's `ple-int8/` folder and pins only its scales and a row cache; each step reads the rows it needs from the drive, so it wants a fast NVMe (on a PCIe 3.0 x4 NVMe prompts run within about 1 % of `ram`, decode past 32k about 5 % slower, and 51 GB less host memory is pinned). `ram` pins it in host memory. `auto` takes `ram` when host memory holds the table, the experts and a 16 GiB margin, else `ssd`. Same output either way. A rotational disk is refused under `ssd` |
| `--deterministic` | off | a request's ids are a cold run's on every prefix cache hit: a follow-up turn over an earlier answer restores the prompt pass's snapshot before the answer and computes the answer again (Qwen4-35B-A3B one card: a 377-id answer adds 48 ms to the next turn's first id). See [Reproducible output](#reproducible-output) |
| `--spec-fixed-k` | off | developer: draft `--spec-max` ids every round and verify them all, instead of the count the measured round costs pick; for A/B ratios only ([18-development.md](18-development.md)) |
| `--prefill-chunk auto\|4k\|8k\|16k` | `auto` | the prompt pass's chunk width, on every model that takes a prompt pass (below the table) |
| `--m5-int4-head` | off | Mistral 5: quantize the output projection to INT4 g64 (changes logits) |
| `--m5-funnel-head` | off | Mistral 5: two-stage 2-bit Lloyd-Max funnel output projection with CPU INT8 Stage-2 rescore (193 MiB VRAM, 769 MiB RAM) |
| `--m5-int8-gate` | off | Mistral 5: quantize the router to INT8 (can change expert choices) |
| `--m5-cpu-threads N` | physical cores (0) | Mistral 5 uses N expert workers, physical cores first. The caller keeps its CPU affinity and handles the work itself when N is 1. |
| `--ram-gb GB` | automatic (0) | Mistral 5 host budget in decimal GB, including expert weights and the prefix cache. An explicit value overrides the automatic reserve. See [sizing host memory](mistral5.md#reduce-expert-reads-on-new-prompts) |

`--prefill-chunk` trades memory for prompt speed: a wider chunk reads every weight slab fewer times (the int8 pass
requantises its weights once a chunk), and its scratch takes the memory of the expert cache, the resident slabs or the
context. `auto` is the planner's choice for the model, the pass and the context and never shrinks the context
`--max-len auto` gives; a width (`4k`, `8k`, `16k`, or a number of rows) plans that scratch and is refused at startup, with
one line saying why, when the model's binaries are not built that wide or the plan does not fit. With several requests
(`--max-num-seqs` above 1, `--parallel replica`) it is also the most prompt ids one request gets in a prefill call.

`b70-decode` (benchmarks, profiles, decoding from token ids) and the environment variables: [docs/18-development.md](18-development.md).

## Before you start

Build as in the README (`cmake`, then `ctest`). The engine never downloads anything, so fetch each checkpoint into the
Hugging Face cache once:

```sh
hf download <org>/<name>
```

There are two command-line tools:

| tool | what it does |
|---|---|
| `b70-serve` | the OpenAI-compatible server |
| `b70-decode` | greedy decoding from token ids, benchmarks and profiles |

Both take either a repo id, looked up under `$HF_HOME` (default `~/.cache/huggingface`), or a snapshot directory.

### Hardware

The engine runs on one or two Intel Arc Pro B70 cards (PCI id 0xE223); an Arc Pro B65 or B60 runs with a note that
it is untested. The B60 is another die and takes its own build, the `-bmg-g21` image or tarball (docs/01-hardware.md). Before reading any weight, a hardware check confirms the vendor, the device id, the Xe-core count and, with
two cards, that they are the same model with peer access. Peer access means one card can write straight into the
other's memory; tensor parallel depends on it. Mixed card models are refused.

One card is device 0, and two cards are devices 0 and 1 of what `ZE_AFFINITY_MASK` exposes. So
`ZE_AFFINITY_MASK=1` runs on the second card alone.

### One process, one model

One server process serves one model. The prefix cache belongs to that process. It keeps the state of earlier prompts
in host memory, so a conversation's next turn does not reprocess its whole history.

### Connecting a client

Point opencode, or any other OpenAI-compatible client, at `http://<host>:8000/v1`. The server lists the model under its
repo id (or the snapshot directory's name; `--served-model-name` gives it another) and answers to any model name in a request.
A request without `temperature`, `top_p` or `top_k` samples with the model's `generation_config.json` defaults
(printed at startup); a request's own fields win, and `"temperature": 0` is greedy. A field the file does not name
takes Hugging Face's default: temperature 1.0, top-k 50, top-p 1.0. `--override-generation-config` (vLLM's flag)
puts its fields over the file's; a request's own field still wins.

Between the file and the flag sits a built-in loop default, a presence penalty from the model cards' recommended
settings: 1.5 on Qwen3.8, Qwen3.8-Flash-Next and Qwen4 with thinking off and 0 with it on, and 0.5 on Kolibri-1 and
Inkling 2 Mini, whose cards name none. It applies to sampled requests only; a greedy request (`"temperature": 0`)
never gets it, so its ids stay the same. Each field is layered on its own: the flag's or the request's
`presence_penalty` (an explicit 0 too) replaces it, and a `repetition_penalty` or `frequency_penalty` does not cancel
it. The server's presence and frequency penalties (the built-in one and the flag's) skip the ids inside a tool call,
which legitimately repeats its keys and names; a penalty the request sends applies everywhere, as in vLLM. The startup
line `loop default:` prints the value and where it came from.

A chat request without tools (none named, `null` or an empty list) gets any tool-call text the model writes back as
content, with `finish_reason` `stop` (a text block and `end_turn` on `/v1/messages`), as vLLM does.

Keep `top_k` at 64 or below for speed. Then the card sends back only each token's 64 best candidates, not the whole
vocabulary's scores, and the output is exactly the same. A larger `top_k`, `top_k: 0` (off), or any repetition,
presence or frequency penalty (the loop default too) makes the server read the whole row for every sampled token. The
short read is a few percent faster on most models, up to 16 % on Qwen4-35B-A3B under `tp`, and up to 1.5 times as fast
on Inkling 2 Mini. Every model's default top-k qualifies.

The port is open from startup: `GET /health` answers 503 `{"status":"loading"}` while the model loads and 200
`{"status":"ok","model":"<id>"}` once requests are served (the default readiness check of llama-swap and similar);
until then every other route but `GET /version` answers 503. `GET /ready` adds the queue; see
[Health, readiness and limits](#health-readiness-and-limits). `GET /v1/status` gives the requests running and
waiting and the KV page pool (`kv_pool`: its `pages`, those `free`, those `borrowed` from the expert cache, the
`ceiling` it may grow to and the `page_positions` a page holds; zeros without a pool). Once the server listens, it asks GitHub for the latest
release in the background and prints one line when a newer one is out; offline, or on any failure, it prints nothing
(there is no flag). `POST /tokenize` (a `prompt`, or chat `messages`
rendered as a chat request's) and `POST /detokenize` (`tokens`) follow vLLM's.

A request stops when its client hangs up, and every request stops when the server is stopped (Ctrl-C or `SIGTERM`):
at its next decode step, or in the prompt pass at its next chunk end once that chunk is stored in the prefix cache,
so a retry of the same prompt resumes there. The work already sent to the card finishes first. With the prefix cache
off (`--prefix-cache-gb 0`) and one request at a time, the prompt pass has no such stop and runs to its end. A second
Ctrl-C ends the server at once.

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
  routes, `{"type": "error", "error": {"type": "rate_limit_error", ...}}` on `/v1/messages`. One second is the shortest
  wait that can help, a place frees as soon as one running request ends; the client's own back-off grows from there.
- `--request-timeout S` counts from the request's arrival, so its wait in the queue is part of it. When the time is
  up the request stops at its next decode step (in the prompt pass at its next chunk end, as a hang-up does) and
  answers with what it has written: `finish_reason` `"timeout"` on the OpenAI routes, in the last chunk of a stream or
  the response body. A request whose time runs out while it still waits answers at once with no output and the same
  finish reason. The Messages API has no such reason; it gets `stop_reason` `max_tokens`, the reason clients already
  handle as output cut short by a server limit. `pause_turn` reads closer, but clients send a paused turn back
  unchanged at once, which would run the request on past its limit.

### API key

`--api-key KEY` makes the server check the key a client sends. A request with a wrong key is refused; one without a key
is served. So the key keeps out clients set up with another server's key, and it is not access control: anyone who
reaches the port can still send requests without one. The routes that serve the model (`/v1/chat/completions`,
`/v1/completions`, `/v1/models`, `/v1/messages` and its `count_tokens`, `/tokenize`, `/detokenize`, the control and
status routes, and d1's routes) read `Authorization: Bearer KEY`; `/v1/messages` and `count_tokens` also read
`x-api-key: KEY`, the header Anthropic clients send. A wrong key gets 401 with OpenAI's error,
`{"error": {"message": "Incorrect API key provided.", "type": "invalid_request_error", "param": null, "code":
"invalid_api_key"}}`, or on the Messages routes `{"type": "error", "error": {"type": "authentication_error", ...}}`.
`GET /health`, `/ready` and `/metrics` are never checked, so probes and scrapers need no key.

The server compares keys in constant time and never prints the key. To keep it out of the process list, set
`B70_API_KEY` in the environment instead of the flag; when both are given the flag wins. Without either, every request
is served whatever it sends, so clients that always send a token keep working:

```bash
B70_API_KEY=$(cat /run/secrets/b70-key) b70-serve urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
```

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
A Messages request runs the same path as a chat completion: the model's chat template, its tool-call parser, images,
the prefix cache and the sampling defaults above. Text, base64 images, `tool_use` and `tool_result` blocks, `tools`
with `input_schema`, `stop_sequences`, `max_tokens`, `temperature`, `top_p` and `top_k` are read as Anthropic
documents them. `tool_choice` is honoured, and so is the OpenAI `tool_choice` on chat completions (`required` and a
named function are `any` and `tool`). With `any` or `tool` the server writes the model's tool-call opener itself where
the answer starts, after the reasoning when there is one, followed by the tool's name for `tool`, and the model goes on
with the arguments. With `none` the tools stay in the prompt, so the prefix cache still hits, and the opener's token
is masked, so the model cannot open a call. The arguments follow `input_schema` only for a tool declared `strict`
(below, Structured output). A greedy request
with `none` keeps the device's greedy path and its drafter where the engine redraws a masked token from its own logits
row: on Qwen4-35B-A3B, Inkling 2 Mini, Qwen3.8 and Qwen3.8-Flash-Next, in every mode, alone or beside other
requests. Elsewhere it picks its
tokens on the host with the mask, as a request with a penalty does; so does `any` on Inkling 2 Mini, where a call
block starts with a header that every block shares and the other blocks' markers are masked after it. Fields the server has no use for, such as `cache_control`, `metadata` and beta headers, are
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
API has the same two: `output_config.format` (`{"type": "json_schema", "schema": {...}}`; the earlier `output_format`
is read too) and `"strict": true` on a tool. Text completions take `response_format` as well.

The server enforces it with a grammar on the logits, on the host: before a token is drawn, every token the grammar
cannot take next is masked, for greedy and sampled requests alike. The reasoning stays free; the grammar starts where
the answer starts, and the answer is the JSON value, then the end of the reply. Where the request may call tools the
answer may be calls instead; a call is left alone unless its tool is strict, and then its function name is one of the
tools' and its arguments follow the schema in the model's own call syntax. Speculative decoding stays on: every
drafted token is checked against the same grammar, a draft it refuses ends the drafts kept there, and the token in its
place is drawn from the masked distribution. A greedy request picks its tokens on the host with the mask (the best
token the grammar allows), as a request with a penalty does. The token table is read once per server and each grammar
is compiled once per schema; a token's check is a table walk, about 0.5 us for the 64 candidates a row reads, and a
whole row's mask on Qwen4-35B-A3B's 248,077 tokens takes 0.2 to 0.7 ms where a few tokens are allowed and 7 ms inside
a string, once per grammar state of a request.

The schema keywords enforced are `type` (one or a list), `properties` (written in the schema's order), `required`,
`additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, `enum`, `const`,
`anyOf`, `allOf` of one schema, `$ref` into the schema with `$defs` (recursion too) and `nullable`; annotations such as
`title`, `description` and `default` are read past. An object without `additionalProperties` takes no members beside
its properties. A strict schema that uses anything else that constrains a value (`pattern`, `format`, `minimum`,
`maximum`, `multipleOf`, `oneOf`, `not`, `uniqueItems`, ...) is refused with a 400 that names the keyword and where it
is; a schema that is not strict is enforced without it. Whitespace between JSON tokens is a space or a newline with
up to 40 characters of indent, and numbers have at most 20 digits before and after the point, so a model cannot loop
inside the JSON on blanks or digits. A reply cut by `max_tokens` or a stop string is cut JSON. On Inkling 2 Mini a
`response_format` is refused and a strict tool's arguments are not checked: its answers and calls are blocks the
grammar does not model.

### Metrics

`--metrics` serves `GET /metrics` in the Prometheus text format, under vLLM's metric names, labels and histogram
buckets, so a Prometheus that scrapes vLLM scrapes this server unchanged, and vLLM's Grafana dashboard works as is:
[grafana.json](https://github.com/vllm-project/vllm/blob/main/examples/observability/prometheus_grafana/grafana.json),
with the Prometheus config `prometheus.yaml` in the same folder (point its target at this server's port). The startup
log says where the route is. Every series carries `model_name` (the name `/v1/models` lists, which the dashboard's
model picker reads) and `engine="0"`. Without the flag there is no route and nothing is recorded.

- Gauges: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` - with several
  requests (`--max-num-seqs` above 1, `--parallel replica`) the share of the KV page pools the running requests hold
  (an idle session's pages count as free, as vLLM's cached blocks do), or without a pool their positions of their
  slots; one request at a time, its positions of the context.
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
  `replica-tp`) and `b70.slot`. An engine failure is the request span alone, its status an error with the reason.
- `queue`: from arrival to the turn or slot it got.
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
| `prefill-chunk` | several requests only: the most prompt ids one request gets in a prefill call and the rows of a prompt pass, a multiple of 64 up to the width the engine planned (`auto`) |
| `spec-fixed-k` | several requests only: `true` / `false`, as `--spec-fixed-k` |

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
On a server of several requests at once (`--max-num-seqs` above 1, `--parallel replica`) the change waits until every
running request has finished, then every request slot goes back to the state the load left. There `spec` off keeps
the drafter's engine stepping without drafts, which is not a server started with `--spec off`: on Qwen3.8 (one card, 4
requests) 22 of 39 requests wrote other text and decode ran 9 % slower than such a server - start one for an off number. The route answers
clients on the same machine only (a loopback address; 403 otherwise), and 409 on Kolibri-1, which switches nothing in
place.

`POST /v1/control/reset` puts the server back to the state the load left: the session (every request slot) reset, the
prefix cache and prompt lookup's history emptied, and on Qwen3.8-Flash-Next the experts lent to the idle prefill
scratch as at load - a timed run starts cold without a reload. On Qwen4-35B-A3B the reset zeroes the KV, its scales and
the indexer keys at the positions that were written only. It answers 409 while a request runs, and 403 to other
machines.

### `--prefix-split-last` for agentic sessions

Chat clients that drop the model's reasoning from the history (opencode does) change the prompt right after the last
turn. `--prefix-split-last` makes each next turn a prefix cache hit exactly where it diverges. Use it for agentic
sessions and leave it off for benchmarks. Every agentic recipe below includes it.

### Images

Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B read images in chat requests, as the releases do: they
ship one vision tower design (only its merger's width follows the model). It is off by default, so a plain start keeps
its whole context: `--vision on` loads the checkpoint's own tower on card 0, `--vision P` the one in checkpoint P (a
checkpoint without `model.visual.*` takes the release's: `--vision Qwen/Qwen3.8-27B`; a tower whose output width is
not the model's hidden size is refused at the start). It works on one card, with
`--max-num-seqs`, and under `--parallel tp` and `replica` (card 1's requests take the features through host memory);
every request's images take effect through the prompt pass (`--prefill-backend l0` and `l0-int8`), the decode and
verify lists, both KV forms and the MTP and DFlash proposers. A request sends each image as a content part, in any of
the forms OpenAI-style clients use:

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}}
```

(`input_image`, and transformers' `{"type": "image", "image": ...}`, are taken the same way.) The URL is a `data:`
URL or bare base64; an `http(s)` URL is refused, since the server fetches nothing. PNG, JPEG, WebP, GIF (its first
frame) and BMP decode; animated WebP, TIFF and AVIF are refused by name. Video and audio parts are refused. WebP
decodes through libwebp 7 (`libwebp.so.7`), which b70-serve opens at run time: without it the server starts, says
`libwebp7 not found: WebP images will fail, install libwebp7` once the tower is loaded, and answers a WebP image with
a 400 that says so (the Docker image carries it; the tarball names it among the host's libraries).

- **What the model sees.** The image is decoded and preprocessed on the host as transformers' image processor does
  (`src/vision`): PNG, WebP (through libwebp, the library PIL decodes it with), GIF and BMP bit for bit, JPEG within 3
  levels of libjpeg-turbo's pixels. One picture differs on purpose: a 16-bit gray PNG keeps each sample's high byte, as
  every other 16-bit PNG does, where PIL clips it at 255 and the model would see a white page. Its size is rounded to
  multiples of 32 between 65,536 pixels and `--vision-max-pixels`; each 32 x 32 square is one token of the prompt, at
  the three-axis positions transformers gives it (tests/server/qwen4_mrope_cases.json is transformers' own layout).
  `--vision-min-pixels N` raises the smallest image: a smaller picture is scaled up to N pixels, as vLLM's
  `--mm-processor-kwargs '{"min_pixels": N}'` does (524288 for a 512 x 208 picture of digits: 540 image tokens, 96 at
  the checkpoint's own 65,536, which is the default). Rounding up to the 32-pixel grid can put a picture a little over
  `--vision-max-pixels` when the two are close; that picture is refused (400).
- **Limits.** A request is refused (400) before any of its images is decoded when it holds more than
  `--limit-mm-per-prompt` images (64 by default), when an image's header is refused (its format, size, a JPEG of more
  than 100 scans, more tiles than Inkling's limit), when its images hold more than 400 MP together (4 of the largest,
  100 MP; 64 screenshots of 1,920 x 1,080 are 133 MP), or when the images' tokens, counted from their headers, take the
  prompt past the context; once its images have spent 30 s decoding, the next one is refused (400) undecoded; `/tokenize` counts them from the headers alone, with nothing decoded and no tower run. A JPEG
  of more than 100 scans is refused because stb_image and libjpeg-turbo put no limit on a progressive file's scans and
  each one walks every block (a 485 KB file of 2,000 scans at 10,000 x 10,000 decoded for 112 s), where an encoder's
  progressive file has about 10. An image's own fault is a 400 that names the image; a host allocation that fails is a
  503 (the host's state: the image's peak was charged within the limits; retry), a tower failure a 500.
- **Other requests.** A request's images are decoded and preprocessed on its own thread before it takes a place in the
  queue (or the serial server's turn), holding one of as many image places as the queue has (the slots, or one, and
  `--queue-depth` more; with every one taken it is a 503 before any image is decoded), so text requests are not held
  behind images, and only the tower run itself is one at a time across the server: a large image delays other
  requests' tower runs by its own run, not by its decode. The decodes in flight
  hold at most 2.4 GB of host memory, each charged its decode's and preprocess's peak from its header (up to 18 bytes
  a pixel: a 1,920 x 1,080 screenshot 37 MB, the largest, 100 MP, 1.8 GB); the ones waiting for room go first come,
  first served, and a request whose client has gone stops before its next image and before each tower run.
- **Memory.** The tower takes 0.94 GB of card 0 for its weights and 11.5 KB a patch of scratch at the default 4,194,304
  pixels: 1.248 GB on Qwen3.8-27B (merger width 5120), 1.21 GB on Qwen3.8-Flash-Next (2560) and 1.2 GB on Qwen4-35B-A3B
  (2048); 1.77 GB at the processor's 16,777,216. With `--vision on` the plan keeps it off card 0 before the context and
  the experts are sized (the startup chart counts it in card 0's reserve; `--vision-max-pixels` shrinks its scratch);
  without it none of it is held. Only card 0 runs the tower. On one card and under `tp` card 0's plan gives up its bytes
  (`tp`'s two cards hold one context, the one card 0 leaves room for). Under `replica` Qwen3.8-27B's card 1 plans the
  text alone, a context of its own, while Qwen4-35B-A3B's and Qwen3.8-Flash-Next's card 1 loads card 0's plan, made with
  the tower's bytes kept off card 0, and leaves those bytes free. Under `replica-tp` Qwen3.8-27B's second pair plans the
  text alone; Qwen4-35B-A3B's and Qwen3.8-Flash-Next's two pairs load one plan, made with the tower's bytes kept off
  each pair's first card. What it costs `--max-len auto` on Qwen3.8-27B (qwen_vision_plan_test, through b70-serve's own
  planners on the planner's 32.53 GB card, 4,096-row chunks): on one card at the defaults (bf16 KV, MTP) 163,072
  positions become 145,152 (`replica`'s card 1 keeps 163,072); the full 262,144 fits only with `--kv-cache int8`,
  and still does with it and no proposer or MTP (with the DFlash 2 drafter's int4 export: 250,624 positions with the
  tower, 247,552 on `l0-int8`; DSpine 227,840 and 224,768). Four requests on one card's pool lose about 10 % of the pool
  (186,368 to 167,936 positions, bf16 KV, no proposer). An explicit `--max-len 262144` that starts without the tower is
  refused with it on one card (and `replica`'s card 0) beside a drafter, or four requests with MTP, on the int8 cache;
  the refusal names the tower's share and `--vision off`. `tp` keeps 262,144 in every combination. Qwen4-35B-A3B keeps
  its context on one card (qwen4exp_plan_test). Qwen3.8-Flash-Next keeps `--max-len auto` on `tp` and moves experts to
  the host tier instead; see [Memory: the expert tier](#memory-the-expert-tier). The memory a plan leaves free, where
  Qwen3.8-27B's prompt pass keeps its linears' slabs for the session, is counted after the tower on card 0: with
  `--vision on` it may keep fewer of them there and make the rest again each chunk, with the same bytes out.
- **Without `--vision`.** No tower is loaded and no VRAM is held for images, so the planned context is what it is
  without image input, and the three Qwen models bind their plain text kernels: the attention preps (and the indexer
  preps of Qwen4-35B-A3B and Qwen3.8-Flash-Next). Only a start with the tower binds their M-RoPE builds (`_MR`), where
  a text request's three positions are its index and the `_MR` builds give the plain builds' bits.
  [12-kernels.md](12-kernels.md#m-rope-the-_mr-twins) lists the binaries and what was compared.
- **Repeats.** A chat client sends the whole history every turn. The last 512 MB of image features are kept by the
  sha256 of the image's URL, so an image already seen is not decoded or encoded again; the prefix cache keys an image's
  tokens by the digest of what the tower saw, so a prompt restores past an image only when the image is the same one.
  Each token's key is a 31-bit word of that digest, and the 8 keys before the image take 31 bits each of a sha256 of
  it: a restore past an image's first token compares 248 bits of it whatever its token count (a one-token image too),
  in RAM, on disk and in a slot's own session. Another image in its place restores no further than 8 tokens before it.
- **Checking a server.** `tools/bench/vision_check.py --url http://localhost:8000` draws its own images (digits, a
  colour grid, a 1,920 x 1,080 page, two images in one request), sends them and checks the answers and each request's
  image token count.

The tower, its kernels and the engines' image paths have been checked on the CPU against transformers
(docs/12-kernels.md, "Vision tower kernels", "M-RoPE: the `_MR` twins"), and on a B70: `qwen4_vision_test` holds
Qwen4-35B-A3B's tower to the same oracle (an encode takes 140 ms for a 5,040-patch screenshot and 309 ms for a 1,920 x
1,080 page), and `qwen_media_test` and `qwen4exp_media_test` pass on Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next.

### The disk tier

`--prefix-cache-disk DIR` keeps a copy of every prefix cache entry in `DIR`, written in the background while the
server answers. RAM stays the way in and out: an entry the RAM tier has evicted, or one from before a restart, is read
from `DIR` back into the pinned RAM (pushing out the entries used least) and restored from there, and a restore larger
than the RAM tier is cut to the part that fits. The start line names the directory, the cap, and the entries and bytes
it found:

```
prefix cache disk: /mnt/kvcache (namespace 3f9c01aa), cap 68.7 GB (auto: 64 GiB at most, of the 220 GB the filesystem can give it); 412 entries, 38.50 GB found
```

A request that read entries from disk logs `prefix: read N entries (X MB) back from disk in Y ms` after its `prefix:`
line. Without the flag nothing changes: no thread, no file, no check.

- **Sizing.** An entry is the size it has in RAM: for Qwen3.8-27B with a bf16 cache a 2048-position block is 142.6 MB
  and a snapshot 182.5 MB, and a session keeps a snapshot at every block end, so a 32k-id session takes about 5 GB
  (computed from those sizes). The cap is for the whole directory, so one `DIR` can serve several models and builds:
  when it is over, the files with the oldest last use go first, down to 90 % of the cap, whichever model wrote them.
  Give it the space you can spare: `auto` takes half of the filesystem's free space at the start, at most 64 GiB (about
  24 sessions of a 70,925-id prompt on Qwen4-35B-A3B), so a disk that also holds the models keeps the rest; on a disk of
  its own, `--prefix-cache-disk-gb N` gives it more. The RAM tier sets how much of a session comes back at once: size
  `--prefix-cache-gb` for the longest session you want restored whole.
- **What survives a restart.** Every entry whose file was complete, as long as the model (the snapshot path, so the
  revision, and its files' names, sizes and modification times, so weights exported again into the same directory are
  another model), `--kv-cache`, the drafter, `--prefill-backend`, whether the server runs tensor parallel (`tp`, or
  `replica-tp`'s pairs; `replica` shares one card's files), with `--vision` the tower's checkpoint (its path and its
  files' names, sizes and modification times, as the model's) and the image processor's pixel limits (a start without
  `--vision` adds nothing to the namespace), and the build (the executable and every compiled kernel, byte for byte)
  are the ones that wrote it. A server started with another of them reads and writes
  another subdirectory of `DIR` and never uses these files, so neither an upgrade nor a settings change needs a cleanup:
  the files no server reads any more age out under the cap. A file that is damaged, truncated or not complete is deleted
  at the start or when it is first read, and costs one earlier restore point. The write is to a temporary name, synced
  and renamed, so killing the server leaves no half file. Stop the server with `SIGTERM` to let it finish the writes it
  has queued: at most what the RAM tier holds, several GB right after a long prompt.
- **Several requests.** With `--max-num-seqs` above 1 (and under `replica`) a request that is restored from disk reads
  its entries on the scheduler's thread as it is admitted, so the requests already running pause for that read: 0.61 s
  for the 35 entries (1.54 GB) a 70,925-id prompt read back from an NVMe drive. A restore from RAM reads nothing from
  the disk and pauses nothing.
- **Not blocking.** A store never waits for the disk. When the writer is behind or the disk is full the entry stays in RAM
  only and the log says so once; the next store that passes over the entry offers it again. An entry is not written when
  it would leave the filesystem under 64 MB free (until the pruner or you free some space).
- **Memlock.** The reads and writes go between the files and the same pinned pieces as the RAM tier (the page cache is
  told to drop them), so the disk tier adds no locked memory; the `ulimit -l` note of `--prefix-cache-gb` applies as
  before.
- **Reset and reconfigure.** `POST /v1/control/reset` deletes this model's files too (the next run is cold, as it is
  without the tier). A reconfigure that changes the prefix cache rebuilds the RAM tier empty; it reads the files again.
- One server per directory: a server started on a `DIR` another one uses is refused ("another server uses DIR"), since
  two on the same model and settings would write the same files; the cap and the oldest-first deletion are about the
  directory, not the server.

## Qwen3.8-27B

```sh
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
Q=urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
```

### One card

| recipe | context | speed |
|---|---:|---|
| default, bf16 KV cache (sized for 4096-row prompt chunks, the faster prompt pass) | 146,944 | 138 / 57 / 100 t/s, prefill 1,908 t/s at 3,931 tokens, MTP on |
| full context: int8 KV cache | 262,144 | not measured |
| faster prefill (opt-in): int8 prompt pass (brings the int8 cache; sized for 4096-row prompt chunks, `--max-len 262144` for the full context) | 245,504 with the DFlash drafter | prefill 2,947 t/s at 3,909 tokens, DFlash |
| four requests at once: `--max-num-seqs 4` | one pool of 118,784 (bf16 cache) or about 219k (int8 cache, computed) shared by the four; any one may use all of it | 74 / 111 / 134 t/s total at 1 / 2 / 4 requests (int8 cache) |

```sh
./build/src/cli/b70-serve $Q --parallel 1 --prefix-split-last                                 # default
./build/src/cli/b70-serve $Q --parallel 1 --kv-cache int8 --prefix-split-last                 # full context
./build/src/cli/b70-serve $Q --parallel 1 --prefill-backend l0-int8 --prefix-split-last       # faster prefill (opt-in)
./build/src/cli/b70-serve $Q --parallel 1 --max-num-seqs 4 --kv-cache int8 --prefix-split-last # 4 requests
```

On a machine with one card, `--parallel 1` can be left out.

The int8 prompt pass runs every prompt linear, the context (the KV cache) and the prompt's attention scores in
int8, and prints its measured cost at startup: on long tool calls that copy exact text, none of 12 differed from the
bf16 pass, and the most likely next token differed at 3 of 585 positions ([16-int8-prefill.md](16-int8-prefill.md)).
It turns `--kv-cache int8` on; an explicit `--kv-cache bf16` beside it is refused.

### Two cards

| recipe | mode | context | speed |
|---|---|---:|---|
| one session, fastest (the default) | `tp`: every layer split over both cards; needs peer access | 262,144 (bf16 cache) | 123 / 74 / 115 t/s; prefill served with DFlash 2 (4k) 2,500 t/s, 2,564 with `--prefill-backend l0-int8` (2,958 at 32k) |
| two sessions at full context: `--max-num-seqs 2` | `replica`: a model copy per card, one request each | 146,944 (bf16) or 262,144 (int8) each | 164 / 108 / 144 t/s total |
| most requests at once: `--max-num-seqs 8` | `replica`, 4 requests per card | a pool per card: 118,784 (bf16) or about 219k (int8, computed) shared by its four | 342 / 300 / 233 t/s total at 8 requests, 282 / 189 / 206 at 4 |
| most KV room: `--parallel tp --max-num-seqs N` (2..8) | `tp`: one model copy split over both cards, the requests on one KV cache split by heads over them | one pool for all N, the planner's size (about 497k positions at N = 4 with MTP, bf16 cache, computed) | not measured |

```sh
./build/src/cli/b70-serve $Q --prefix-split-last                                    # one session, tp
./build/src/cli/b70-serve $Q --max-num-seqs 2 --kv-cache int8 --prefix-split-last   # two sessions, full context each
./build/src/cli/b70-serve $Q --max-num-seqs 8 --kv-cache int8 --prefix-split-last   # up to 8 requests
```

How several requests share a card with `--max-num-seqs N`:

- The requests share one pool of KV cache pages (2,048 tokens each). Any one request may grow to the whole pool, up
  to the model's 262,144 tokens or `--max-len`, while the others are short or idle. Startup prints the pool, for
  example `kv pool: 66 pages of 2048 (135168 tokens) shared by 4 requests; one request up to 135168`.
- A finished conversation keeps its pages until a new request needs them. Then the one idle longest gives them back
  first; its next turn comes back from the prefix cache (a 123,000-token session in about 1 s) instead of being read
  again.
- On Qwen3.8-Flash-Next and Qwen4-35B-A3B the pool can grow into the expert cache (the routed experts held in VRAM).
  With every request running and no page left, the pool borrows a segment of 16 pages from it before anyone pauses
  (the log says `kv pool full with no idle session - it grew into the expert cache`). The experts that segment held
  are read from host memory meanwhile. The segment goes back when a request ends and none waits; an idle session
  holding one of its pages leaves the card for it, and its next turn comes back from the prefix cache. Its experts
  are copied in again while the other requests decode, and read from VRAM once the copy has landed. The cache
  keeps at least its floor, the two buffers a prompt streams one layer's experts through (where every expert fits
  beside the rest, the pool takes only the VRAM left over). Startup prints how far the pool may grow (the `kv pool: ...
  growing into the expert cache by up to N segments of 16 pages` line), and `GET /v1/status` gives the pool's pages now, those free, those borrowed and the most it may grow to.
- With every request running, no page left and the pool at its most, the newest request pauses: its state goes to
  the prefix cache, its pages back to the pool, and it resumes from there when pages free (the log says `kv pool full
  with no idle session - ... paused`). Without the prefix cache the request that needs one more finishes with `length`, and the
  log says `kv pool full: ... --kv-cache int8 or a smaller --max-num-seqs gives a request more`.
- Requests that start with the same tokens read the same pages for that start (the prefix cache's blocks) instead of
  copying them; a request that writes into such a page gets its own copy first.
- On two cards each card has its own pool, card 0 taking the odd request. A request goes to the card holding its
  conversation, else to the card with the most free pages. Under `--parallel tp` there is one pool for both cards:
  every page holds the same positions on each card, each card its half of the KV heads.
- A prompt read while other requests decode runs in calls of about 200 ms between their steps, so a long prompt slows
  the running requests instead of stopping them; the engine measures its own prompt calls to size them. A call also
  costs a fixed time whatever its rows (about 130 ms on Qwen4-35B-A3B under `--parallel tp`), so a call is at least
  four times that long: the fixed time stays at or under a quarter of each call, where 200 ms calls on tp spent half
  their time on it and halved the prompt's speed. Under `--parallel tp` a call runs as two passes in
  flight, one on each card's half of the pipeline at a time, as a whole prompt does. On Qwen3.8-27B with
  `--prefill-backend l0-int8` every pass keeps at least 704 rows, past the 640 rows up to which that pass runs its
  linears in bf16. A prompt with nothing else running takes the whole prompt pass. The
  ids are the same either way; on Qwen3.8-27B with `--prefill-backend l0-int8` that needs `--deterministic`, as a
  prefix cache hit does.
- Beside the DFlash drafter (`--spec dflash`) the requests share the pool the same way; every request has its own
  drafter session of a fixed size, whatever its length.
- An explicit `--max-len` that does not fit is refused at startup, with the numbers.
- Each card steps on its own: a card whose request runs one id a step does not wait for the other card's longer
  verify.
- Greedy output under `replica` can differ from run to run with MTP: the head's per-step draft choice learns its
  calibration on each card from the requests that card served, and which card serves a request depends on timing.
  Each request is still exactly what that card's engine gives it.
- `tp` serves one request at a time.

### The DFlash draft model

DFlash is a small separate draft model. Each step it drafts a block of up to 7 tokens from Qwen3.8's own hidden states
(the outputs of layers 5, 19, 33, 47 and 61), and the main model then checks them. Its weights take memory the
context would otherwise use; `--spec mtp` keeps the MTP head for the longest context.

`b70-serve --spec auto` (the default) takes it when it is in the Hugging Face cache (the int4 export first), in every
mode, up to 4 requests a card. `--spec dflash` needs an explicit `--draft-model`; without one, `b70-serve` and
`b70-decode` refuse and name the recommended drafter:

| `--draft-model` | size | notes |
|---|---:|---|
| `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` | 1.21 GB | our int4 export, loaded as shipped; the recommended one. Draft pass 4.41 ms at a 4,096-token context |
| `z-lab/Qwen3.8-27B-DFlash2` | 2.05 GB | the bf16 original, quantised to int8 at load. Draft pass 6.20 ms |

The int4 drafter accepts slightly fewer tokens per round than the int8 one (0.016 fewer, pooled over the test
prompts) and is faster overall.

```sh
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound   # once
D=urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound

# one card, with prompt lookup inside
./build/src/cli/b70-serve $Q --parallel 1 --prefix-split-last --spec dflash --draft-model $D
# one card with the int8 KV cache
./build/src/cli/b70-serve $Q --parallel 1 --spec dflash --kv-cache int8 --draft-model $D
# one card, up to four requests at once, sharing the card's KV cache
./build/src/cli/b70-serve $Q --parallel 1 --max-num-seqs 4 --kv-cache int8 --spec dflash --draft-model $D
# two cards, two sessions: a drafter on each card
./build/src/cli/b70-serve $Q --max-num-seqs 2 --spec dflash --draft-model $D
# two cards, tensor parallel: the drafter split over both cards
./build/src/cli/b70-serve $Q --parallel tp --spec dflash --draft-model $D
# greedy without the server (one card)
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/code.ids --n 256 --prefill \
    --spec dflash --spec-max 7 --draft-model $D
```

| setup | code / prose / tool calls, t/s |
|---|---|
| one card, one request | 164 / 65 / 111 |
| two cards `replica`, two requests (total) | 317 / 127 / 191 |

Under `--parallel tp` one session runs faster than on one card (both rows in docs/benchmarks.md).

Context with the drafter loaded:

| drafter | bf16 KV cache | int8 KV cache |
|---|---:|---:|
| int4 (recommended) | 169,984 | 262,144 |
| int8 | 145,664 | 254,976 |

Several requests on a card (`--max-num-seqs`, up to 4 per card):

- Each request keeps its own drafter context.
- A request alone drafts up to 7 tokens, as with one slot. Several share one draft pass of 8 rows: 3 tokens each for
  two requests, 1 each for four.
- Against `--spec mtp` in the same mode (one card, int8 KV cache) it is 1.15x with one request, 1.12x with two and
  0.97x with four.
- The requests share the card's KV cache pages as without the drafter: any one may grow to the whole pool.
- This multi-request DFlash mode supports Qwen3.8 with up to four requests per card.

The prefix cache keeps the drafter's context (41.9 MB) with every snapshot. A conversation that gets a prefix cache
hit at the end of a prompt or of a request therefore drafts exactly as an unbroken one would. A hit at a snapshot
inside a long prompt drafts worse, never differently, until 2,048 new positions have refilled the drafter's window.

How the drafter's acceptance was measured, and how to repeat it: [tools/oracle/README.md](../tools/oracle/README.md),
section "The DFlash P0".

### The DSpine draft model

DSpine, Tencent's drafter for Qwen3.8-27B, drafts a block of 16: up to 15 tokens a step, refined row by row from each
row's 16 candidates. It is opt-in, named with `--draft-model`; `--spec auto` keeps DFlash 2. It pays on structured
output and loses on prose (BetterBench standard profile, one card, t/s):

| drafter | JSON | file edits | code | prose | weighted |
|---|---:|---:|---:|---:|---:|
| DFlash 2 | 185 | 163 | 169 | 71 | 136 |
| DSpine | 230 | 212 | 168 | 58 | 142 |

```sh
hf download urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound   # once
./build/src/cli/b70-serve $Q --parallel 1 --prefix-split-last \
    --spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound
```

- 1 to 7 drafts are checked in the 8-row lists, 8 to 15 in one 16-row list. That list needs one request and the bf16
  KV cache; otherwise DSpine drafts at most 7.
- On one card a round at 8 or more drafts may check a draft tree instead of a chain: 15 nodes, best first by the
  drafter's own probabilities, taken when its expected kept tokens per millisecond beat the chain's, greedy or
  sampled. The output is the same either way.
- Under `--parallel tp` with one request it splits over both cards and checks chains.

### Benchmarks and greedy runs

```sh
./build/src/cli/b70-decode $Q --bench --prefill-length 4096 --tg 256           # prefill 4096, then decode 256
./build/src/cli/b70-decode $Q --bench --prefill-length 4096 --tg 32 --parallel tp
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --prefill --spec mtp > out.ids
./build/src/cli/b70-decode $Q --profile --depth 4096 --steps 32 --repeats 5    # per-launch decode timing
# greedy ids, then the engine reset to its loaded state and the bench, on one load (ids first on stdout, then the rows)
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --bench --prefill-length 4096 --tg 256
```

`b70-decode` defaults to one card, `--max-len 16384` and no speculative decoding, so its rows stay comparable over
time. [15-step-anatomy.md](15-step-anatomy.md) explains how to read `--profile`

To benchmark a running server with llama-benchy, start it without `--prefix-split-last` (that flag is for sessions):

```sh
uvx llama-benchy --base-url http://<host>:8000/v1 --model <repo id> \
    --pp 4096 --tg 256 --concurrency 1 --depth 1 --no-cache --exact-tg --latency-mode generation \
    --extra-body temperature=0
```

Its `tg` and `pp` figures read the same way as against vLLM, because the server sends the role frame with the first
token, after prefill, as vLLM does. Its `pp` includes HTTP; `b70-decode --bench --prefill-length` gives the
device-side prefill time.

`b70-decode --ids` takes whitespace-separated token ids made with the checkpoint's own tokenizer. To make them, and to
turn output ids back into text (needs `transformers`; `<snapshot>` is the snapshot directory in the cache):

```sh
python3 tools/oracle/tokenize.py <snapshot> encode prompt.txt > prompt.ids
python3 tools/oracle/tokenize.py <snapshot> decode $(cat out.ids)
```

`tests/golden/prompts/{prose,code,cjk}.ids` are ready-made ids for Qwen3.8's tokenizer.

## Speculative decoding

In speculative decoding a proposer guesses the next few tokens, and the main model checks them all in one pass (a
verify step of several rows). Every correct guess is a token almost for free, and the output does not change. `--spec`
picks the proposer:

| `--spec` | what proposes | where |
|---|---|---|
| `auto` (the default) | the model's own MTP head where it has one (Qwen3.8, Flash-Next); Inkling 2 Mini's drafter; off for Kolibri-1 | every run mode |
| `mtp` | the MTP head, up to 3 tokens a step | every run mode |
| `dflash` | DFlash, a small draft model, up to 7 tokens a step (Qwen3.8, or up to 15 with DSpine; Kolibri-1 with its DSpark drafter); Qwen3.8-Flash-Next's and Qwen4-35B-A3B's DFlash 2 drafters, up to 7 | one card, `replica`, `tp`; needs `--draft-model` for Qwen3.8 (Qwen3.8-Flash-Next: `tp`; Qwen4-35B-A3B: one card, `replica` and `tp`; both take the drafter from the HF cache) |
| `off` | nothing | |

MTP (multi-token prediction) is a small head built into the model that predicts the following tokens. `auto` uses it
because it costs no extra memory, so the full context stays available. The adaptive form picks, per request, how many
tokens to draft from that request's recent acceptance; `--spec-max` caps it.

### Prompt lookup

Prompt lookup copies repeats of earlier text. Where the answer repeats 8 or more tokens of earlier text, the tokens
that followed that text last time are checked instead of the proposer's guesses:

- up to 3 tokens inside MTP, up to 7 inside DFlash (where the repeat must lie outside the drafter's own 2,048-token
  window);
- it runs inside MTP on one card (with several requests too), on each card of `--parallel replica` and for
  Qwen3.8-Flash-Next on `--parallel tp`; inside DFlash on one
  card with one request at a time, under `--parallel tp`, and on each card of `--parallel replica` with one request per
  card; elsewhere the proposer drafts as usual.

On one card inside MTP, a long copied run is checked in lists of 16, 32 or 64 rows, chosen as the copy goes. Pure
copying runs at 636-650 t/s, against 356-364 with 16 rows only. Prompts that edit or copy code run 1.173x the 16-row
speed, with identical output ids.

Lookup is always on inside the proposer; it has no value or switch of its own.

### How speculative output is judged

On one card, Qwen3.8's, Qwen4-35B-A3B's and Inkling 2 Mini's plain step runs the same kernel forms as the verify
rows, so greedy speculative output is the plain greedy output, bit for bit, and the tests check it so.

Elsewhere the verify rows run other kernels than a plain step: under `tp`, for example, the small-batch GEMM
`gemm_sm` and a DPAS (the card's matrix-multiply instruction) attention kernel at depth, where the plain step runs
the one-row forms. These round the last bf16 digit differently, so there speculative output is not compared bit for
bit with plain decoding. The f32 judge grades it (`tests/server/spec_judge.h`, see [14-golden-gate.md](14-golden-gate.md)). A
speculative stream passes when it is no further from a float32 reference than plain decoding on the same context, or
when every miss is a near-miss, within 10 bf16 ulps of the reference's top choice. Plain code paths are still checked
bitwise.

## Reproducible output

On one card a request's output ids depend on the request and the server's setup, not on what else the server is
doing. The same prompt with the same sampling fields gives the same ids:

- alone, or with other requests in the same step (`--max-num-seqs`), in whatever slot it lands;
- with the speculative proposer or with `--spec off`. Greedy, the verify rows run the plain step's kernels. Sampled,
  each id is the model's own draw at its position, `argmax(log p + g)` with Gumbel noise `g` keyed by the request's
  `seed`, the position and the token id. A drafted id is kept only where that draw picks it, so the drafts change
  the speed and never the ids;
- cold, or after a prefix cache hit on an earlier prompt. The linear-attention layers compute the prompt in
  64-position sub-chunks counted from where a prompt pass starts, so the prompt pass stores a snapshot at the last
  multiple of 64 inside each prompt (beside the block ends), and a hit on a prompt-pass snapshot restores only at a
  multiple of 64: the rest of the prompt is then computed as a cold run computes it, at the price of up to 63
  positions computed again. The same prompt again restores its whole prompt end and computes nothing. Qwen3.8-27B's
  attention adds a row's keys in fixed spans of 2,048 keys whatever the chunk, so a short chunk deep in the cache,
  which splits those spans over the card, gives each row the bits it has inside a longer chunk, and its hits restore
  on the 64-grid by default on `--prefill-backend l0`. On `--prefill-backend l0-int8` a short chunk's linears run in
  bf16 for speed, so there its hits stay at the block ends and prompt ends unless `--deterministic` keeps the int8
  linears at every chunk size; then they restore on the 64-grid as above.

Sampled output repeats only with a `seed` in the request. Without one the server picks a random key for each request.

What can change the ids:

- **`tp` against one card.** The two modes add their partial sums in different orders, so their outputs part after
  a few dozen ids.
- **Qwen3.8-27B under `tp`.** Its lists take one form at every row count, always: the cards' sums cross in bf16 at
  every step (the plain step too), gate||up keeps its split at 32 rows, and one request's lists take the
  several-request attention form. Every verify row is then the plain step's bits at every list width, so the guarantee
  above holds under `tp` with the proposer on or off, as on one card. It costs about 2 % of decode speed (one request
  with the DFlash 2 drafter, 36 tool-call requests on the same text: x0.984), kept for the guarantee. Qwen4-35B-A3B's
  `tp` lists take one form at every row count as well.
- **A prefix cache hit inside an earlier answer, without `--deterministic`.** A follow-up turn that resends an answer
  continues from the state decode wrote at the end of that answer, its rows computed by decode, not by the prompt
  pass. That keeps an agentic session's turns fast, and its ids can part from a cold run's within the first few
  dozen. `--prefix-split-last` puts the last prompt id through decode too, so its hits are outside the guarantee as
  well. With `--deterministic` no hit resumes from state decode wrote: the turn restores the prompt pass's snapshot
  before the answer (the earlier prompt's grid point) and the prompt pass computes the answer's ids again, so the
  follow-up gives a cold run's ids. That costs the answer's ids in the prompt pass, about 0.17 ms an id on
  Qwen4-35B-A3B one card: a 377-id answer adds 48 ms to the next turn's first id, about 3 % of a turn that writes 320
  ids. A server reset (`POST /v1/control/reset`) or `--prefix-cache-gb 0` makes every request cold.
- **Another export, version or setting that changes the numbers.** Every chat and completions response carries a
  `system_fingerprint`, `b70-<version>-<digest>`. The digest covers the export's `config.json` and weight index, the run
  mode, and the flags that change the numbers (`--parallel`, `--max-num-seqs`, `--max-len`, `--kv-cache`,
  `--prefill-backend`, `--prefill-chunk`, `--spec` and its limits, `--deterministic`, `--draft-model`, `--layers`,
  `--prefix-split-last`, `--reasoning-budget`, `--override-generation-config`). A restart with the same setup keeps it,
  and a switch through `POST /v1/control/reconfigure` updates it. Two answers can be compared only when their
  fingerprints match.

`tools/serve/determinism.py <b70-serve> <model> --out DIR [--parallel 1|tp|replica]` checks this on a model. It
sends greedy and seeded requests alone, again, after a prefix cache hit, and 2, 4 and 8 at once, both with the
default proposer and with `--spec off`. It prints, for each cell, whether every request holds and, if not, the id
where each one first parts.

## Which models, and what each supports

- Qwen3.8-27B is the model in focus, with every feature and every measured row: prefill, decode, depth, prefix
  cache, MTP, DFlash, tensor parallel.
- Qwen3.8-Flash-Next is served whole on two cards from our own export, with its routed experts partly in host memory
  (the expert tier). Tensor parallel is the default.
- Qwen4-35B-A3B is served on one card, as `tp` and `replica`, from our own int4 export with its DFlash 2 drafter,
  with several requests at once and up to 1,048,576 positions on two cards.
- Inkling 2 Mini is served on one card, as `replica` and as `tp` (two cards, one faster session), from the release's own expert codes, with its own drafter.
- Kolibri-1 is not served: it ran only with its layers split over two cards, a mode this engine does not have;
  it returns with a tensor-parallel engine. Its kernels stay, and it had no speed rows.
- d1-Omni-2B and d1-2B are served on one card, one prompt pass a sequence with no decode, through their own decision
  routes (below).
- Muse-Glimmer and Agnes 3.0 Flash are not supported. A `config.json` naming `AgnesForConditionalGeneration` is
  refused by name.

A passing test on the GPU machine shows a configuration runs and is correct; it is not a speed row. The full
validation (golden sets, serving, prefix cache, speculative decoding) runs on `main` on demand.

| | Qwen3.8-27B | Kolibri-1 | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|---|---|
| checkpoint | published (ours, int4 g64) | published (ours, int4 g64) | ours (int4 g64, not published) | published (ours, int4 g64) |
| `b70-serve` | yes | not served | the whole model on two cards (`--parallel auto` = tp), experts partly in pinned host memory | one card, `tp`, `replica` (`--parallel auto` on two cards: `tp`; four cards above one request: `replica-tp`) |
| `--parallel tp` | yes | refused | its default for the whole model | yes |
| `replica`, `--max-num-seqs` | yes | refused | up to 16 requests on `tp` sharing a KV page pool (below); `replica` refused | up to 8 requests on one card; up to 16 on two cards under `tp` or `replica` (8 a card) |
| `b70-decode` | yes | not served | decode and prefill, the whole model or `--layers N` | decode and prefill, no MTP |
| MTP head (`--spec mtp`; `--spec auto` = adaptive MTP) | yes | none (`auto` = off) | `b70-serve`: adaptive MTP by default, `--spec-max` 1 to 3; `b70-decode` decodes plain | as Qwen3.8-Flash-Next |
| `--spec dflash` | yes: one card (with prompt lookup inside), up to 4 requests per card, `replica` or `tp`, bf16 or int8 KV; `b70-serve --spec auto` takes it when the drafter is downloaded | `b70-serve`: the DSpark drafter (below); `b70-decode` refuses | the DFlash 2 drafter on `tp`; `--spec auto` takes it there when downloaded | the DFlash 2 drafter on one card, `replica` and `tp`; `--spec auto` takes it on one card and `replica`, and with one request on `tp` |
| `--kv-cache int8` | yes | refused | yes, `tp`: decode and prefill within 2 % of bf16, 12.84 KiB a position | yes, in every mode |
| prefill backends | `l0` (default), `l0-int8` | `l0` only | `l0` (default), `l0-int8` opt-in (`tp`) | `l0` (default), `l0-int8` opt-in |
| KV cache per position (bf16) | 64 KiB | 20 KiB (+ 335.5 MB of sliding-window rings) | 24.21 KiB (12 QSA layers: K + V 2 KiB + 18 B of indexer keys each) | 20.18 KiB (10 QSA layers) |
| `--max-len auto`, one card, int8 head | 146,944 with MTP (the default; the context is sized for 4096-row prompt chunks); about 190k with `--spec off` (computed) | 262,144 on two cards | not served whole on one card; see below | 262,144 |
| with `--kv-cache int8` | 262,144, with or without MTP | - | - | 524,288 |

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

Qwen's `Qwen3.8-Flash-Next` (`model_type qwen4_exp`) is a large MoE model:

- 48 layers: 36 gated delta-net layers with a sigmoid output gate, and 12 QSA (sparse-attention) layers that attend to
  the top 512 blocks of 4 positions plus the open block;
- a 512-expert, top-10 MoE in every layer;
- 4-stream hyper-connections in place of a single residual stream;
- a per-layer n-gram embedding (PLE) whose 51.8 GB int8 table lives in host memory and is read by the card directly.

Two checkpoints load. Our own g64 exports are served whole: `urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ`, the
one to download, has every routed expert in int3 (GPTQ on inputs rotated by a 128-wide Hadamard transform,
`tools/quantize/qwen4exp/gptq_experts.py`) and every other tensor of the int4 export
`urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ` (`tools/quantize/quantize_qwen4exp.sh`), which still loads. The
int3 experts fit both cards whole at the default context, run under `--parallel tp` only, and score within a few
percent of the int4 export against the bf16 original (KL 0.295 against 0.271, the same top token 88.1 % against
87.4 %). The repo carries only what the engine reads: the n-gram table as int8 rows in `ple-int8/`, without the
original bf16 copy, about 112 GB in all:

```sh
hf download urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ
```

### Preparing a snapshot

Two files have to sit beside the weights before the engine will load Flash-Next.

1. The n-gram table in int8. Our model repo ships it as `ple-int8/` inside the snapshot. For another export, convert it
   once (about 51.8 GB next to the snapshot, so check free disk space first). The engine looks for
   `<snapshot>/ple-int8/`, then `<snapshot>-ple-int8/`, and if both are missing refuses with this command:

   ```sh
   python3 tools/quantize/qwen4exp/ple_int8.py <snapshot> <snapshot>-ple-int8/
   ```

2. The original model's tokenizer: `Qwen/Qwen3.8-Flash-Next`'s `tokenizer.json`, whose pre-tokenizer split adds
   `\p{M}`. It is read from the snapshot directory, and our export ships it. `b70-serve` refuses a snapshot whose
   `tokenizer.json` is Qwen3.8's (no `\p{M}`).

The stop ids come from the snapshot's `generation_config.json` (`<|im_end|>` and `<|endoftext|>`).

The first load of an n-gram table compares sampled rows with its files after reading them (about 28 s on a slow drive),
then writes a small record (the engine version and each file's path, size, modification time and inode) to
`~/.cache/b70/ple-checked-<hash>` (`$XDG_CACHE_HOME/b70/` when that is set). Later loads whose files match the record
skip the comparison; a re-download or a new file runs it again. The load line says whether it ran.

### Speed

Our export, two cards, at about 1-4k context:

| | `tp` |
|---|---:|
| prefill served (DFlash 2, cold), 32,768-token prompt | 5.61 s (5,840 t/s; 5.29 s, 6,198 t/s with `l0-int8`) |
| prefill served (DFlash 2, cold), 65,545-token prompt | 11.25 s (5,825 t/s; 10.64 s, 6,163 t/s with `l0-int8`) |
| the prompt pass alone (`b70-decode`), 32k-token prompt | 6,571 t/s (6,865 with `l0-int8`) |
| the prompt pass alone (`b70-decode`), 128k-token prompt | 5,434 t/s (5,815 with `l0-int8`) |
| first token, 38-61-token prompt (cold) | 0.15-0.19 s |
| decode, MTP off (code / prose / tool calls) | 59-66 / 49-55 / 54-70 t/s |
| decode, MTP (code / prose / tool calls) | 109 / 76 / 98-121 t/s |
| decode, DFlash 2 (code / prose / tool calls) | 180 / 89 / 109-207 t/s |

`--max-len auto` gives 65,536. Passkey retrieval is 3 of 3 at 61,955 ids. A prefix cache hit on a prompt the prompt pass
read gives the cold run's output; a hit inside an earlier reply reuses the state decode wrote, so its answer can be
worded differently from a cold run's (same content).

### Memory: the expert tier

The whole model does not fit two B70s: its routed experts alone are 64.17 GB at int4 g64. So when the model is served
whole (no `--layers`):

- Each card keeps the most-routed experts its VRAM has room for after the rest of the plan, the same count in every
  layer.
- The kernels read the rest in place from pinned host memory: one range per layer, about 12.4 GB (beside the 51.8 GB
  n-gram table under `--n-gram-location ram`). A miss costs its bytes at about 11.2 GB/s on top of the VRAM time.
- Which experts are most routed comes from a routing profile made by `tools/oracle/offload_curve.py profile`. Our model
  repo ships it as `expert-profile.safetensors` inside the snapshot; for another export, put it beside the snapshot as
  `<snapshot>-expert-profile.safetensors`, or point `B70_Q4_PROFILE_PATH` at an explicit file to override both for
  whole-model MoE loads. The engine looks inside first (unless `B70_Q4_PROFILE_PATH` is set), and the startup line
  names the file it read. Without one, experts are kept by id. Ours counts 42 routing traces of the export itself:
  the 36 tool-call conversations, an agentic transcript and 7.5 % prose (repository docs, a novel, the golden prose
  prompts). It gives a computed 81 % of expert reads served from VRAM on two cards at 32,768.
- `--max-len auto` takes the longest of 65,536, 131,072 and 262,144 whose projected decode speed stays within 1 % of
  65,536's, and never less than 65,536.
- The placement is static; experts are not swapped while serving.
- With images on (`--vision on`, [Images](#images))
  card 0 also holds the vision tower, 1.21 GB at the default `--vision-max-pixels`, and the plan takes it off card 0
  first, so card 0 keeps fewer experts (and, on one card with `--layers`, fewer layers or less context). Planned
  (qwen4exp_plan_test, over `l0` / `l0-int8`, both KV caches, 1 to 4 requests, MTP and DFlash, at 65,536 and the longest
  context): under `tp` card 0 keeps 21 experts a layer fewer and card 1 none. For `l0`, bf16 KV, one request and MTP at
  65,536 that is 422 -> 401 experts a layer resident on card 0 (projected decode 15.44 -> 17.68 ms a token).
  `--max-len auto` picks the same context with the tower as without in all 24 combinations. Without `--vision on` none
  of this is held.
- `--host-experts auto` (the default) computes the experts in host memory on the CPU wherever a startup measurement
  says that beats reading them over PCIe, per number of rows a step (1 for a plain step, 2-4 for a verify), and
  re-decides from the observed CPU time while serving. Under `tp` each card's halves go to the CPU, both cards' in one
  batch. `gpu` reads them over PCIe, `cpu` computes all of them on the CPU. The output is the same either way. The CPU
  is shared: a busy CPU slows decode.

With the n-gram table on the drive (`--n-gram-location ssd`, the default) the load pins 26.5 GB of host memory under
`tp` at 65,536 (the experts 24.4 GB, the embedding 1.3 GB, the table's scales and row cache 0.8 GB), and the planner
refuses a start with less than that plus 16 GiB (43.7 GB) of MemAvailable; the prefix cache then takes what is left
(`--prefix-cache-gb auto`), so the model needs at least 64 GB of system RAM. With `--n-gram-location ram` the load pins
77.5 GB and the server holds about 104 GB with the prefix cache, so it needs 128 GB. Run nothing else memory-hungry beside it: when RAM runs short the
kernel can move the server's host memory to swap, and the experts read from it then come back from disk.

### Truncated runs: `--layers`

`--layers N` loads the first N layers, then the final mixer and the head. It is a development mode. `--layers auto`
takes the planner's N for the cards and `--max-len`.

The prefill scratch is about 1.5 GB per card (the 512 MiB expert weight batch and score rows that grow with
`--max-len`). It is planned into `--layers auto` and `--max-len auto` when a run prefills. With `--vision on` the vision
tower's 1.21 GB comes off card 0 before either is sized: `--layers auto` at the smallest context takes one layer fewer
in every combination, and `--max-len auto` for those layers does not fall (`l0`, bf16 KV, MTP: 32,512 positions at 20
layers without it, 52,992 at 19 with it).

Launch counts (computed): 779 per decode token at 48 layers, 75 at `--layers 4`. Prefill runs the prompt in chunks of
up to 2048 (`--prefill-chunk C`) on the `l0` backend: flash attention for positions that see at most 2051 others,
then the indexer's own block selection and a sparse flash attention past them. That is 358, 361 or 360 launches per
chunk at `--layers 4` (all dense, straddling position 2050, all sparse) and about 3,950 at 48 layers.

### Serving

`b70-serve <checkpoint>` serves the whole model on two cards, or with `--layers N` a truncated one on one card or two,
as OpenAI chat through the Qwen chat path. The template is Qwen3.8's (the original's newer revision adds
`{% generation %}` markers, which render nothing). Tool calls are XML and reasoning is `<think>`, as for Qwen3.8.
Sampling defaults are the checkpoint's `generation_config.json` (1.0 / 0.95 / 20); `"temperature": 0` is greedy.

The prefix cache keeps this family's state with each snapshot: 115.7 MB for the 36 GDN states and convolution rows,
the PLE history and the QSA open block's raw keys, plus 21 KB with the head. Each position takes 24,792 B in its blocks
(plus 2,066 with the head), in one layout on one card or two.

MTP in `b70-serve`:

- `--spec auto` (the default) and `--spec mtp --spec-max K` (K from 1 to 3) draft with the MTP head and verify K + 1
  rows in one list (790-795 launches at 48 layers, 86-91 at `--layers 4`, computed).
- The head uses vLLM's form, with `pre_fc_norm_hidden` as one RMSNorm over the 4 streams. Draft steps after the first
  reuse step 0's sparse-attention
  selection. Its bf16 experts are quantised to int4 g64 at load.
- On two cards it runs on the second and reads the first card's embedding over peer access.
- Each request picks its drafts one at a time. Every draft step ends with the head's probability for its token, and a
  greedy request keeps drafting, up to 3, only while that probability makes the next draft pay over the model's cost
  table (under `tp` each card's half of the vocabulary is summed on the host). Sampled requests pick their number of
  drafts, 0 to 3, from their own acceptance.
- In a verify of several rows each distinct expert is read once and applied to every row that chose it.
- Prompt lookup runs inside MTP on one card. A long copied run is checked 16 rows at a time (one verify costs about 3.6
  plain steps at 4k and at 32k context), a short one in the head's own 4-row list. A lookup verify is taken only
  where it expects more tokens a plain step than the head's own round would give, from each one's acceptance in
  this request and the server's measured costs. Prompts that edit or copy code run 1.24x faster than with 4-row
  lookup verifies (quoting 1.36-1.37x, re-emitting 1.42-1.43x, renaming 0.95-1.02x); tool calls 1.00x, prose 1.00x,
  code 1.04x, every output identical.
- `--spec dflash` drafts with the DFlash 2 drafter instead of the head, on one card or `tp` (with `--max-num-seqs`
  each request drafts with its own drafter session: its ring and taps, 43 MB a request):
  `urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound` (our int4 export, 0.5 GB) from the HF cache, else
  `incoai/Qwen3.8-Flash-Next-DFlash2` (int8 at load), unless `--draft-model` names one. One drafter pass (about 2 ms)
  drafts 7 tokens; a round checks as many of them as give the most tokens for the time, from each draft's own
  probability and the server's measured costs - 1 to 3 in the 4-row lists, 4 to 7 in 8-row lists built the way the
  16-row lookup list is (5 to 8 rows cost 1.4-1.9 plain steps at 4k context). The drafter reads the average of the four
  hidden streams after layers 5, 15, 25, 35 and 45, and a 2-bit copy of the int8 head picks 64 candidates a row for
  it. Under `tp` the drafter runs whole on the second card beside a copy of the whole int8 head
  (0.64 GB more there) and checks up to 7 drafts, 4 to 7 in 8-row lists built the way the 16-row lookup
  list is (5 to 8 rows cost 1.2-1.6 plain steps at 4k context). Against the drafter at 3 drafts a round: tool calls
  1.17x, prose 1.07x; against the head: tool calls 1.18x, prose 0.99x. The 8-row lists add up their rows in another
  order than a plain step, so some outputs take the other side of a near tie (code from its 29th token); `--spec
  auto` takes the drafter under `tp`.
- Under `tp` prompt lookup runs inside MTP too, with the same 16-row list on both cards. There the head's own 4-row
  verify costs about 1.6 plain steps and the 16-row one about 3.8 (58 ms against a 15.2 ms plain step at 4k
  context, 3.7 at 32k), and the same rule picks between them. Prompts that edit or copy code run 1.21x faster than
  with 4-row lookup verifies (re-emitting 1.45-1.51x, quoting 1.12x, renaming 0.98-1.07x); tool calls 1.00x, code
  1.00x, prose 1.05x, every output identical but one 32k quoting prompt, which writes another text from its 14th
  token.

### Four cards: two pairs behind one server

With four B70s visible, `--parallel replica-tp` runs the model on two pairs of cards, each
pair `tp` as on two cards, and split the requests over the pairs (`--max-num-seqs N` up to twice what one pair
takes, rounded up for the first pair). Each pair has its own KV page pool and its own drafter; the second pair's load
reuses the first's host tables (the n-gram table, the embedding, the experts' host mirrors) and CPU expert pool, so host
memory holds one copy of the model. A lone request runs on the first pair and leaves the second idle.

```
# Qwen4-35B-A3B and Qwen3.8-Flash-Next: two tp pairs (what --parallel auto picks from --max-num-seqs 2 up on four cards)
./build/src/cli/b70-serve $Q4 --parallel replica-tp --max-num-seqs 8
```

The gate picks the pairs from the cards' peer access and a bandwidth probe (the three ways to split four cards into two
pairs; the pair with the better of its slower direction wins, canonical order within 2 %), and prints the pairing. With
three visible cards it uses the best pair and says so; with more than four it refuses and names `ZE_AFFINITY_MASK`.
`--parallel tp` across four cards is refused (use `replica-tp`). Two pairs of cards have been checked on a two-card machine only, as two pairs on the same two cards one request
at a time (tests `same_cards_replica_tp_test`, `same_cards_replica_q4_test`, `qwen4exp_shared_host_test`): two pairs
running at once on the same two cards cannot be compared there, because their crossing kernels wait for partners on the
other pair's busy card.

### Several requests at once: `--max-num-seqs N`

`--max-num-seqs 2` to `4` serves several requests at once on `tp` (one card does not hold the model). The
requests share one KV cache the size of one request's context, kept in pages: any request grows into the free pages,
and a request that finds none left ends with `length`. Each request keeps its own recurrent state, scratch and MTP
drafts, or its own DFlash 2 drafter session (43 MB a request); `--spec auto` takes the drafter here as with one
request. While a request slot is idle its own buffers hold experts in VRAM, and a request that starts takes them back,
zeroed.

A request alone on such a server runs at nearly its `--max-num-seqs 1` speed. One request on a `--max-num-seqs 4`
server against a `--max-num-seqs 1` server, golden and tool-call sets, 256 tokens, same text:

| | `tp` tool calls |
|---|---:|
| DFlash 2 | x0.97 |
| MTP | x0.98 |

Several requests are not faster in total: the experts that do not fit the cards are read on the CPU or over PCIe for
each request, and the requests share few of them. Use it when a second session must not wait for the first to finish.

```sh
./build/src/cli/b70-serve $O --max-num-seqs 4     # up to four requests at once
```

### `tp`

`--parallel tp` (what `b70-serve`'s `--parallel auto` picks for the whole model on two cards; one card when only one
is visible) gives each card half of every layer: half the attention and gated delta-net heads, half of every
expert (each card keeps its own experts' halves resident and reads the rest from host memory), and half the
lm_head's vocabulary. The MTP head is whole on the second card. The two halves are summed after each mixer and each
MoE block by peer writes.

Both cards still run their own hyper-connections and part of the indexer's block
scoring (the scoring itself is split across the cards). `tp` needs `--layers N` rather than `--layers auto`.

```sh
# every command below needs the PLE int8 file beside the snapshot (<snapshot>-ple-int8/)
O=<our export>   # the whole model; experts that do not fit VRAM in pinned host memory (63.2 GB pinned with the PLE)
./build/src/cli/b70-serve $O                     # two cards: tp
./build/src/cli/b70-decode $O --parallel tp --bench --depth 4096 --tg 256
./build/src/cli/b70-decode $O --parallel tp --bench --prefill-length 4096 --tg 32
./build/src/cli/b70-decode $O --parallel tp --bench --prefill-length 2048,8192,32768,65536 --tg 64 --max-len 65792
#   every length on one load, each from the loaded state (a load is ~2.5-3 min)

# truncated (development mode)
./build/src/cli/b70-decode $O --layers 18 --ids tests/golden/prompts/q4exp_short.ids --n 32
./build/src/cli/b70-decode $O --layers 38 --parallel tp --bench --depth 4096 --tg 256
./build/src/cli/b70-decode $O --layers auto --max-len auto --ids tests/golden/prompts/q4exp_short.ids --n 8
# the prompt prefilled in chunks (l0 only), then decode; and the prefill bench row
./build/src/cli/b70-decode $O --layers 18 --ids tests/golden/prompts/q4exp_4k.ids --n 32 --prefill
./build/src/cli/b70-decode $O --layers 37 --parallel tp --bench --prefill-length 32768 --tg 16 --max-len 33024

# served truncated, MTP K = 2, one card / two
./build/src/cli/b70-serve $O --layers 18 --spec mtp --spec-max 2
ZE_AFFINITY_MASK=0,1 ./build/src/cli/b70-serve $O --layers 37 --parallel tp --spec mtp --spec-max 2
```

### Prefill on two cards

- Prefill runs on `l0` by default. `--prefill-backend l0-int8` is opt-in, under `tp`: the four int4 dense
  linears (GDN qkv||z and out_proj, attention q||gate||k||v and o_proj) run on the rotated int8 walk (K 2560
  zero-padded to three 1024-wide Hadamard blocks); the experts, hyper-connections, PLE and indexer stay bf16. It is
  lossy (against `l0` the last logits' cosine about 0.993 on 18 layers) and measured 0.5-1.4 % faster, since most of
  this model's prompt time is in the experts and hyper-connections. It runs beside `--kv-cache int8`. `tp` runs 2048-row chunks (a 4k
  prompt in one 4096-row chunk has nothing to overlap with); `--prefill-chunk` is at most 4096.
- Two chunks are in flight, each one's sums crossing on the copy engine beside the other's
  compute.
- Each layer's experts that live in host memory are copied onto the card on the copy engine while the layers before
  it compute. A short chunk (any chunk that runs alone) reads them in place
  instead.
- Between prefills the idle prefill scratch is lent to the expert cache, so decode keeps more experts resident. A
  prompt under 1,280 tokens does not use the copy buffers, so the most-routed of the lent experts (about 200 a card,
  in those buffers) stay resident through it.

### Limits

- Four requests at once at most, on `tp` (`--max-num-seqs 4`), further requests wait their turn.
- At least 64 GB of system RAM and the model on a fast NVMe (128 GB with `--n-gram-location ram`).
- MTP in `b70-serve` only: `b70-decode --spec mtp` is refused.
- `--kv-cache int8` (opt-in) stores the 12 sparse-attention layers' K and V rotated in int8 with one fp16 scale a head
  and position: 13,152 B a position against 25,344 B (the indexer keys stay as they are). Measured served with MTP,
  generation and prefill within 2 % of bf16, the most likely next token the same as the fp32 reference's
  at every judged position. `--max-len auto` picks 65,536 with either cache.
- `reasoning_effort` is not forwarded to the template, as for Qwen3.8.
- No `--profile`. Context is capped at the trained 262,144.

Variables for tests and timing only:

| variable | values | what it does |
|---|---|---|
| `B70_Q4_TIE_TOL`, `B70_Q4_SEL_TOL` | a float | the golden test's routing and selection near-tie tolerances (1e-3 proposed) |
| `B70_Q4_RESIDENT` | `all` \| `none` \| `random:<f>:<seed>` \| `adversarial` | a test placement of the routed experts, at any layer count |

## Qwen4-35B-A3B

Qwen4-35B-A3B (`model_type qwen4_moe`) is Qwen3.8-Flash-Next's design at a smaller width:

- 40 layers: 30 gated delta-net layers and 10 QSA (sparse-attention) layers whose indexer picks the blocks each token
  attends to;
- 256 experts of width 512 in every layer, 8 routed per token;
- 4-stream hyper-connections in place of a single residual stream, their mixers in int8;
- a per-layer n-gram embedding (PLE) table, an MTP head, and a DFlash 2 drafter.

It runs from our int4 g64 export. The download is about 41 GB with the n-gram table; the drafter is a second
repository:

```sh
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound   # the DFlash 2 drafter, our int4 export
```

The n-gram table is read as for Qwen3.8-Flash-Next: `--n-gram-location ssd` (the default) leaves its rows in the
model's `ple-int8/` folder and reads the ones each step needs from the drive, so the model's drive should be a fast
NVMe; `ram` pins the table in host memory. `--weights-cache DIR` keeps the repacked weights in `DIR` as for Flash-Next.
`--max-len auto` keeps every routed expert on the cards. The chat format is the release's own: tool calls, reasoning, and
`reasoning_effort` per request (`xhigh`, `high` the default, `low` or `off`; `medium` is refused). Earlier turns'
reasoning stays in the prompt unless `chat_template_kwargs.preserve_thinking` is false.

```sh
Q4=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
# one card: the DFlash 2 drafter once it is downloaded (else the MTP head), 262,144 positions
./build/src/cli/b70-serve $Q4 --parallel 1 --prefix-split-last
# the int8 KV cache: 524,288 positions on one card
./build/src/cli/b70-serve $Q4 --parallel 1 --kv-cache int8 --prefix-split-last
# two cards, one session: every layer split over both (what `--parallel auto` picks), up to 1,048,576 positions
./build/src/cli/b70-serve $Q4 --parallel tp --kv-cache int8
# two cards, a model copy each: up to 8 requests, 4 a card
./build/src/cli/b70-serve $Q4 --parallel replica --max-num-seqs 8
# one card, 4 requests sharing the card's KV page pool
./build/src/cli/b70-serve $Q4 --parallel 1 --max-num-seqs 4
# the faster prompt pass (opt-in)
./build/src/cli/b70-serve $Q4 --parallel 1 --prefill-backend l0-int8
```

### Modes

| `--parallel` | requests (`--max-num-seqs`) | context at `--max-len auto` |
|---|---|---|
| `1` | 1 to 8, sharing the card's KV page pool | 262,144 (bf16 cache), 524,288 (`--kv-cache int8`); at 8 requests 131,072 / 262,144 |
| `tp` (`auto` on two cards at one request) | 1, or 2 to 16 | up to the trained 1,048,576; at 16 requests 524,288 (bf16 cache) |
| `replica` | 2 to 16: a model copy a card, each with its own pool and engine | as one card |

On one card past 4 requests, a `--max-len` at which the bf16 KV cache leaves the card short of every routed expert
(the trained 1,048,576, with the MTP head or the drafter) starts only with `--kv-cache int8`; with the bf16 cache
`b70-serve` refuses it at startup and names the flag.

With `--max-num-seqs` above 1 on one card, name `--parallel 1`. The prefix cache works in every mode, to the full
1,048,576 positions. A hit on a prompt the prompt pass read answers as the cold run does; a hit inside an earlier
reply reuses the state decode wrote and can word its answer differently.

### Speculative decoding

`--spec auto` takes the DFlash 2 drafter when it is in the Hugging Face cache, and the MTP head otherwise (the startup
line says which): in every mode, also with several requests (up to 8 on one card, 16 on two cards under `tp` or
`replica`). Past 4 requests on one card or `tp` a step drafts and verifies in two groups of up to 4 requests, a
batched draft and a 16-row verify each. Past 8 requests on `tp` each request drafts and verifies on its own. The drafter drafts up to 7
ids a round (`--spec-max` 1 to 7; MTP 1 to 3); `tp` checks up to 7 drafts too. Several requests share one batched
draft a step and one verify, and the step's rows go where drafts are likeliest to be kept: two requests verify 4 rows
each in an 8-row list of their own (or 8 each in the 16-row list when their drafts are good enough to pay for it),
three requests give 8 rows to the likeliest and 4 to the others, four take 4 each. This holds on one card, `tp`
and `replica`.

The drafter's served speed against MTP on the same server and text (golden code, prose and tool-call sets; the figures
and their sources are in [benchmarks.md](benchmarks.md#qwen4-35b-a3b)): on `replica` (one request a card) code x1.71, prose x1.03, tool calls x1.02; on `tp` code x1.98, prose
x0.97, tool calls x1.16. On one card with 2 requests: code x1.85, prose x1.17, tool calls x0.99; with 4: code x1.36,
prose x1.11, tool calls x1.03. The golden code answers repeat their programs, which favours the drafter; tool calls
are the plainer measure.

### Speed and memory

Served, one request, greedy (`code / prose / tool calls`, the DFlash 2 drafter):

| | prefill | decode, t/s |
|---|---:|---|
| one card | 7,889 t/s (32k prompt) | 289 / 179 / 191 |
| two cards `tp` | 9,898 t/s (32k prompt) | 303 / 179 / 206 |
| two cards `replica`, 2 requests (total) | 12,967 t/s (4k prompt) | 579 / 355 / 359 |

`--prefill-backend l0-int8` is opt-in (the four int4 dense linears on the int8 walk): one card 8,050 t/s at 32k. It
runs beside `--kv-cache int8`. Four requests sent together on one card write 1.12x the total of the same four one at a
time. With MTP off, one card decodes 144 t/s at a 4k prompt, 132 t/s after 128k (bf16 cache) and 125 t/s after 512k
(`--kv-cache int8`); two cards `tp` with `--kv-cache int8` find a passkey in a 1,039,547-token prompt, reading it at
5,980 t/s. At 262,144 positions the card holds 28.3 of its 32.5 GB, the model 19.5 GB of it. More rows, and how they
were measured: [benchmarks.md](benchmarks.md#qwen4-35b-a3b).

### Limits

- Up to 8 requests on one card, 16 under `tp` or `replica` (8 a card).
- `b70-decode` runs the model without MTP (`--spec mtp` is refused there); the MTP head and the drafter are
  `b70-serve`'s.
- The model's own n-gram table needs a fast drive under `--n-gram-location ssd`, or host memory for the table under
  `ram`.

## Inkling 2 Mini

Thinking Machines' Inkling 2 Mini (`model_type inkling2_loop`, Apache-2.0) is a looped MoE model:

- 24 layers run as 48 visits: layers 6-17 run three times, the later passes steered by loop controllers;
- 20 sliding-window layers (1,024 keys) and 4 full-attention layers without RoPE (a relative bias, short convolutions
  on K and V, per-token sinks, a gate) - the full layers are visited 8 times, so they hold 32 KiB of cache a position;
- 128 experts, top 8, hidden size 2304, about 3.4 B parameters active a token;
- its own speculative drafter (DSpark: three draft layers and a recurrent Markov head), shipped as `mtp.safetensors`.

It runs from the release itself: the experts in their own NVFP4 / MXFP8 codes, decoded exactly in the kernels; the
attention, gate and output projections int8 at load. It reads images in chat requests ([below](#images-inkling-2-mini));
audio is refused (no encoder is loaded).

```sh
I=thinkingmachines/Inkling-2-Mini
hf download $I                 # 20.2 GB, the drafter included

# one card: the drafter on (it ships in the checkpoint), prompt lookup inside it, the prefix cache across turns
./build/src/cli/b70-serve $I
# two sessions at once on two cards (replica: a full copy a card, each with its drafter)
./build/src/cli/b70-serve $I --max-num-seqs 2
# the int8 cache for the full-attention visits: about 1.8x the context
./build/src/cli/b70-serve $I --kv-cache int8
# one faster session on two cards: every visit's heads and experts split between them
./build/src/cli/b70-serve $I --parallel tp

./build/src/cli/b70-decode $I --plan
./build/src/cli/b70-decode $I --ids prompt.ids --n 256 --prefill
./build/src/cli/b70-decode $I --profile --depth 4096
```

What it supports:

- `--spec auto` (the default) runs the drafter with a K each request's acceptance picks, up to `--spec-max` (1 to 7);
  `--spec off` decodes one id a step. Greedy output on one card is the drafter-off output, bit for bit; under `tp`
  it is where no verify width flips a near-tie.
- The reasoning effort is the request's `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`): `none`,
  `minimal`, `low`, `medium`, `high` (the default, 0.9), `xhigh`, `max`, or a number from 0 to 0.99. `none` (or
  `enable_thinking: false`, or `"thinking": {"type": "disabled"}`) is thinking off: the template writes effort 0, at which the model still opens its answers
  with a reasoning block, so the server also ends the prompt in an open text block and the reply is the answer (a tool
  call may follow it). Its reasoning comes back as `reasoning_content` and its ids are counted in
  `usage.completion_tokens_details.reasoning_tokens`; its tool calls come back as OpenAI tool calls (several a turn).
- `--parallel 1`, `replica` and `tp`. `--max-num-seqs N` runs several requests at once (below): up to 4 on one
  card, 8 under `replica` (4 a card) and under `tp` 4 with the drafter, 8 without it (`--spec auto` above 4 decodes
  plain).
- `--parallel replica` (`--max-num-seqs 2` on two cards): a full engine a card, each with its drafter and prompt lookup
  inside it; each request's ids are the one-card server's.
- `--parallel tp` gives each card half of every visit's heads (12 q / 4 kv) and half of every expert's width (576 of
  1,152 columns), and the drafter's three layers split the same way; the walk's mixes, controllers and norms, the head
  and the drafter's Markov head run whole on both cards, and two all-reduces a visit (96 a token, six more a draft
  pass) add the cards' halves. Its output is judged against the f32 reference (the halves' sums are added in another
  order than one card's), and both cards' ids are checked equal every step. It holds the trained 1,048,576 positions
  with the drafter, in bf16 and with `--kv-cache int8`. Decoding is 1.16x one card
  (4k, drafter off) and 1.2-1.5x served with the drafter (code, prose, tool calls); a 4k prompt reads 1.25x one
  card's (the walk's glue runs whole on both cards under `tp`).
- `--kv-cache int8` is opt-in, and so is the int8 prompt pass, `--prefill-backend l0-int8` (it runs on the int8 cache).
- The prefix cache keeps each snapshot's window rows (the last 1,023 positions of the 40 window visits), the
  convolution histories and the drafter's state: about 188 MB, plus the full visits' cache, 36 KiB a position (bf16)
  or 20.25 KiB (int8). A restore continues bitwise.
- `--max-len auto`: 262,144 positions on one card with the drafter (bf16 cache).

Several requests at once (`--max-num-seqs N`): the requests share the full-attention visits' cache in pages of 2,048
positions (any one may use all of it); each has its own window rows, convolution histories and drafter state. Each
request's steps are its own until two or more decode: then their rows run in one step (each request's anchor and
drafts) of up to 8 rows for two requests and up to 16 from three (four requests on one card, DFlash 2: 114.0 -> 125.4
t/s in all, the golden and tool-call sets four at a time), and with the DFlash 2 drafter (packed int4) one card drafts up to four requests in one pass; under
`tp` each request drafts with its own pass. DSpark (`--spec mtp`) serves one request, so `--spec auto` with several
takes DFlash 2 when it is downloaded and decodes plain otherwise (the log says how to get it). A request alone decodes
as with `--max-num-seqs 1`. A long prompt reads in chunks of 4,096 ids with one step of the decoding requests between
chunks, so they slow while it reads: under `tp`, three short requests beside a 131,072-id prompt answered 64 ids in
about 34 s, the long prompt's own time.

| `--max-num-seqs` | where | the pool (DFlash 2) |
|---|---|---|
| 4, one card | one model copy | 114 pages (233,472 positions, bf16 cache) or 224 (458,752, `--kv-cache int8`) |
| 8, `replica` | a copy a card, 4 requests each | a pool a card, as one card's |
| 4, `--parallel tp` | one copy split over both cards | 842 pages (1,724,416 positions, `--kv-cache int8`); one request up to 1,048,576 |

```sh
./build/src/cli/b70-serve $I --max-num-seqs 4 --kv-cache int8                  # one card, 4 requests
./build/src/cli/b70-serve $I --max-num-seqs 8 --kv-cache int8                  # replica, 8 requests
./build/src/cli/b70-serve $I --parallel tp --max-num-seqs 4 --kv-cache int8    # tp, 4 requests, 1M one request
```

### Speed and memory

| | one card | two cards `tp` |
|---|---:|---:|
| prefill, 4k prompt (`b70-decode`, `l0-int8`) | 4,932 t/s | 6,173 t/s |
| prefill, 32k prompt (`b70-decode`, `l0-int8`) | 3,939 t/s | 5,794 t/s |
| prefill, 64k prompt (`b70-decode`, `l0-int8`) | 3,137 t/s | 4,801 t/s |
| decode at 4k (`b70-decode`, drafter off) | 69.5 t/s | 80.6 t/s |
| decode with the drafter, served: code / prose at ~4k ids | 100.5 / 157.9 t/s | 134.4 / 203.3 t/s |
| the same at ~32k ids | 94.5 / 120.7 t/s | 180.1 / 144.9 t/s |
| the same, 36 tool calls (geometric mean) | 131.2 t/s | 161.3 t/s |
| two cards `replica`, 2 requests at once (golden + 36 tool calls, total) | 84.4 t/s |
| first id of a 200-id follow-up turn at 32k (a prefix cache hit), served | 0.27 s (restore 16 ms + prefill 230 ms) |
| a recorded 21-turn coding session (13k-107k prompts): time to first ids, the prefix cache on / off | 58.5 / 400.6 s |
| load | 22-26 s (28.7 s from a cold page cache) |

The two columns' decode and served rows are one build's, side by side (one request at a time, the prefix cache on).

The drafter pays where the text is predictable: at 4k on one card a verify of 2 rows costs 1.14 plain steps and one
of 8 rows 1.99 (the drafter's pass 0.28), so the server drafts only while a request's acceptance pays for it and falls
back to one id a step otherwise. The drafter's pass grows with the context (its full-attention layer reads every
position): 0.41 plain steps at 128k on one card, 0.43 at 128k and 0.59 at 512k under `tp`; the server's K reads the
measured costs at the request's depth. Weights are 17.8 GB on the card, the drafter 1.9 GB.

### Images (Inkling 2 Mini)

The release's checkpoint holds its vision tower (`model.visual.backbone.*`, 23 layers of width 1024, 636.5 MB), and
b70-serve runs it on card 0 under `--vision on` (`--vision P` runs another checkpoint's tower and image processor; the
default, `off`, refuses image parts and holds no VRAM for them). A request sends images as for Qwen4-35B-A3B
([above](#images)): `image_url`, `input_image` or transformers' `image` parts, a `data:` URL or bare base64. The image
processor cuts the image into 40 x 40 pixel tiles at its own size (never rescaled) and each tile is one token: an image
of w x h pixels takes ceil(w / 40) x ceil(h / 40) tiles. `--vision-max-pixels` is a limit in tiles, max_pixels / 1,600
(2,621 at the default 4,194,304), which also sizes the tower's scratch; an image of more tiles is refused with a 400,
not scaled down. The edge tiles are padded, so a picture within the pixel count can still be over: 2,048 x 2,048
(4,194,304 pixels) is 52 x 52 = 2,704 tiles and is refused at the default.

- **What the prompt holds.** The release's chat template writes each image part as its own message,
  `<|message_user|><|content_image|><|unused_200054|><|end_message|>` (user and tool messages only; the template refuses
  an image in a system or assistant message), and the processor expands the one `<|unused_200054|>` to the image's
  `ceil(height / 40) x ceil(width / 40)` tokens, a 1,024 x 1,024 image 26 x 26 = 676. Nothing else wraps them. The
  server does the same expansion, in the client's order; a text part that holds the image token itself is refused.
- **Positions.** Inkling's text attention has a relative position bias and `position_ids` is `arange`: an image's tokens
  are ordinary positions, with no M-RoPE and nothing shifted after them. The only change an image makes is the
  tokens' embeddings: transformers' `masked_scatter` puts the tower's rows over the output of `embed_tokens` (the
  table's row through the embedding norm), so the engine copies the rows over the normed embedding of those tokens, in
  fp32 (bf16 widened exactly), in every prompt pass: one card, `replica` and `--max-num-seqs` slots and `tp` (both
  cards), chunk cuts through an image, and a prefix cache restart that begins inside or after one. The rows of a pass
  wait in host memory, 9.2 KB an image token, until the pass ends.
- **The drafters.** DFlash 2 and DSpark read the target's tap rows, which come from the injected embeddings; they embed
  only the anchor (a generated token). transformers has no drafter or MTP head for Inkling, so there is nothing else to
  match. A step (verify, append, the `--prefix-split-last` ingest) takes the table's row: only a prompt pass reads
  image rows, and a chat prompt ends in text.
- **The prefix cache** keys an image's tokens by its digest (the same rule as Qwen4's, the 8 keys before it included),
  so a turn restores past an unchanged image and no further than 8 tokens before another.
- **Limits and other requests** are as for the Qwen models ([above](#images)): a request's images are counted against
  the context and `--limit-mm-per-prompt` from their headers before any is decoded (an image of more tiles than the
  limit is refused from its header too), a JPEG of more than 100 scans is refused, and images are decoded on their
  requests' threads after admission, with only the tower run one at a time across the server.
- **The tower's attention** is `vis_flash_attn_hd64`, the matrix-engine kernel the Qwen tower runs at head size 72 built
  for Inkling's 16 heads of 64 (`vis_attn_hd64`, the plain kernel, is built as its reference). It has no spill, and on
  the CPU through an emulation of the Intel extensions it is within 3 bf16 ulps of the fp32 attention (mean 0.03) on 33
  to 321 rows ([12-kernels.md](12-kernels.md#vis_flash_attn_hd64)). On a B70 the whole tower is within
  `inkling_vision_test`'s bars of transformers, and an encode takes 4.0 ms at 8 tokens and 5.0-8.4 ms at 78.
- **Memory.** The plan keeps the tower's bytes off card 0 in every mode (0.81 GB at the default `--vision-max-pixels`:
  636.5 MB of weights and the scratch for 2,621 tiles; `b70-serve` prints a refusal that names it). Under `replica` card
  1 plans the text alone; under `replica-tp` the two pairs take one pool shape, made with the tower's bytes kept off
  each pair's first card. Context lost at `--max-len auto`, the largest over every prompt pass, KV form and drafter
  (inkling2_pool_plan_test): one card (and replica's card 0) 49,152 positions, tp 83,968; the tower stops 1,048,576
  under `tp` only with the int8 prompt pass: for 7 or 8 requests with the DFlash 2 drafter, whose pool holds one
  request up to 1,009,664 / 964,608 with it, and for one request with the DSpark drafter, up to 1,005,824 (without
  `--vision on` none of it is held).

```sh
./build/src/cli/b70-serve $I --vision on           # the tower on card 0
./build/src/cli/b70-serve $I --vision on --parallel tp --kv-cache int8 --max-len 1048576   # a million positions
./build/src/cli/b70-serve $I                       # no tower, no VRAM held (the default)
```

## Kolibri-1

Aleph Alpha's Kolibri-1 (`model_type kolibri1`) is an MoE model:

- 50 MoE layers: 384 experts, top 6, plus an ungated shared expert;
- hidden size 2560, 48 query and 4 KV heads of 128;
- 40 sliding-window layers (513 keys, with RoPE) and 10 full layers without position encoding (NoPE);
- sandwich norms, a 128,000-id vocabulary and a trained context of 262,144.

Our int4 checkpoint is `urakozz/Kolibri-1-W4A16-g64-AutoRound-GPTQ` (AutoRound g64 symmetric, every routed and shared
expert in int4; the engine reads the shared expert as one more int4 block). `tools/quantize/kolibri/make_synth.py`
makes a small synthetic checkpoint in the same form.

Kolibri-1 is not served: it ran only with its layers split over two cards, a mode this engine does not have;
it returns with a tensor-parallel engine. `b70-serve` and `b70-decode` refuse it with that line. Its kernels stay.

## d1-Omni-2B

LiquidAI's d1-Omni-2B (`model_type lfm3_omni`) and d1-2B (`lfm3_vl`) answer questions about a text at slot rows in
one pass, with no decode. Both carry the same LFM3 text model (other trained weights; d1-2B adds a vision tower where
d1-Omni-2B has audio): 24 layers of short convolutions, full attention and sliding-window attention (256 keys), hidden
size 2048, the embedding tied to the head. d1-Omni-2B also reads audio: its audio encoder and projector (a
convolution downsampler, 17 LFM2 layers of width 768 and a two-layer projector, 0.23 GB) run on the card, and a
clip's rows take its placeholders' places in the same pass. The vision tower and the audio decoder are not read.

```sh
hf download LiquidAI/d1-Omni-2B
hf download urakozz/d1-Omni-2B-W8A8-AutoRound          # only for --prefill-backend l0-int8

./build/src/cli/b70-serve LiquidAI/d1-Omni-2B                                  # bf16, 3.54 GB of weights
./build/src/cli/b70-serve LiquidAI/d1-Omni-2B --prefill-backend l0-int8        # W8A8, 2.11 GB
./build/src/cli/b70-decode LiquidAI/d1-Omni-2B --bench --prefill-length 200,1024,4096
./build/src/cli/b70-decode LiquidAI/d1-Omni-2B --bench --audio-seconds 10,60,600     # the audio encoder and pass
./build/src/cli/b70-serve LiquidAI/d1-2B                                       # bf16
```

- One card, one pass a sequence (sequences queue for it), up to 65,536 tokens a sequence.
- `POST /v1/decisions` (also at `POST /v1/systemone`) answers d1's own requests: the engine writes the prompts,
  packs the questions, reads the answers at their slots and parses the values, as d1's code at the checkpoint's
  pinned revision does.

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
  pass on the card, for a client that runs d1's own host code (prompts, packing, pointer reads, calibration).
  On d1-Omni-2B it also takes `media`: the clips, in the order of the ids' `<|audio|>` runs, each as above. Each run
  must be as long as its clip's rows and there must be one run a clip (d1's placeholder check), or the request is
  refused with a 400 naming the run; the answer adds `audio_ms`, the encodes on the card.
  `GET /health` answers 503 while the model loads and 200 after, `GET /ready` the same and 503 while
  `--max-queued-requests` requests already wait for the pass running (one more gets 429 with `Retry-After: 1`); the
  chat routes are not served, and `--vision` and `--request-timeout` are refused.
- `head_ids` (one list of token ids a head row) asks for those ids' logits alone: `logits` then holds each head
  row's ids in order, the same values as the whole vocabulary's at those ids, and the head reads only their
  embedding rows. That is all d1's answers read (an option's probability is a softmax over its options' ids); a
  log-probability needs the vocabulary's logsumexp, so leave `head_ids` out for those.
- `--prefill-backend l0-int8` loads the model's own W8A8 export (`d1-w8a8.safetensors`, AutoRound INT8 over the
  rotated model) beside the bf16 checkpoint: every layer linear int8 x int8, the attention, norms, convolution taps
  and head bf16. d1-Omni-2B's is `urakozz/d1-Omni-2B-W8A8-AutoRound`; d1-2B's is `urakozz/d1-2B-W8A8-AutoRound`,
  not published yet, so d1-2B with `l0-int8` stops with the `hf download` line of its repo. The export's header
  names the checkpoint and revision it was quantised from, and an export of the other model is refused.
- `tools/quantize/quantize_d1.sh` makes the export (`MODEL=LiquidAI/d1-2B` for d1-2B), and the reference tools
  (`tools/oracle/d1_ref.py`, `d1_golden.py`, `d1_serve_check.py`) take either model: each reads the model from the
  snapshot's `model_type` and runs that checkpoint's own d1 code at its pinned revision.
  `d1_serve_check.py decide` holds `/v1/decisions` to d1's runner over the same server on the golden set, and
  `tools/oracle/d1_decide_fixture.py` writes the host test's fixture (`d1_decide_test`: every question type's
  sequences and answers against d1's code, no card).
- `--metrics` serves `GET /metrics` as the chat server does ([Metrics](#metrics)): the decision requests'
  `vllm:e2e_request_latency_seconds`, `vllm:prompt_tokens_total` (the tokens read) and
  `vllm:request_success_total` (`stop` when answered, `error` when the card failed), `b70:d1_questions_total`, and
  `b70:d1_requests_total{route, status}` for each of the three routes (a refused request is counted there only),
  and on d1-Omni-2B `b70:d1_audio_clips_total` and `b70:d1_audio_seconds_total`.
- `b70-decode` runs only `--bench`: each length with 1 and 16 questions, the median of five passes. With
  `--audio-seconds 10,60,600` (d1-Omni-2B) it times a seeded noise clip of each length instead: the host's log-mel
  features, the encode on the card and the pass with the clip's rows heading the state.
