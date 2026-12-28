# Architecture

This page describes how the engine is built and how it runs a request: the source tree, how a token is generated, how a
prompt is read, how cards and requests are shared, the prefix cache and the server.

## Overview

`b70-serve` is one Linux process written in C++26. It loads a model from the local Hugging Face cache, plans the memory of
the cards, and serves OpenAI's and Anthropic's HTTP APIs. All GPU work goes through Level Zero, Intel's low-level GPU
runtime. The kernels are written in OpenCL C and compiled ahead of time with `ocloc` for one card type, so a server starts
without a compiler. There is no Python on the serving path.

The engine never downloads a model. `hf download <repo>` puts it in the Hugging Face cache, and the engine takes the repo
id or a snapshot directory. A missing snapshot is an error that names the path.

Each model family has its own engine and memory planner on shared foundations: the Level Zero wrappers, the kernel
library, the loader and the server. The family is read from the checkpoint's `config.json`. The models are described in
[03-models.md](03-models.md).

## Source tree

```
src/
  loader/      reads safetensors, checks the format, converts to the on-card layout, uploads
  model/       the model descriptions: layer types, shapes, weight names
  kernels/     OpenCL C kernels; kernels/prefill/ holds the prompt pass's
  l0/          the Level Zero wrappers: context, memory, modules, command lists, events
  runtime/     the engines: captured decode lists, the prompt pass, the KV cache, tensor parallel
  vision/      image decoding and the vision towers' host side
  audio/       audio decoding and features for d1-Omni-2B
  cpu/         the experts computed on the host
  common/      JSON, reflection and small helpers
  server/      HTTP, the API schemas, the scheduler, the prefix cache
  tokenizer/   BPE encoding and decoding, chat templates
  cli/         b70-serve and b70-decode: flags, the hardware check, the memory plan
third_party/   cpp-httplib, nlohmann/json, minja, stb_image and dr_libs: header-only and pinned
tools/         checkpoint tools, the CPU reference, benchmarks and probes
```

C++26's static reflection maps the models' `config.json` onto descriptors (`src/common/json_reflect.h`), the API requests
and responses onto structs (`src/server/json_struct.h`), and each binary's flags onto one struct that generates its parser
and `--help` (`src/cli/flags.h`).

## Two kinds of work

Reading a prompt and writing an answer use the card differently, and the engine has separate kernels for each
([12-kernels.md](12-kernels.md)).

| | Prompt pass (prefill) | Decode |
|---|---|---|
| Rows processed at once | thousands | 1, or 2 to 64 with speculative decoding and several requests |
| Bound by | matrix compute | memory bandwidth |
| Weights | reused by every row | read once per step |
| Arithmetic | the matrix engine (DPAS) over tiles | weights streamed from memory, dequantised as they are read |

Decode reads every active weight once per step, so memory bandwidth sets an upper bound on plain decode speed: bandwidth
divided by the bytes read per token. Checking several tokens in one step shares that read between them. Speculative
decoding and several requests at once both work this way.

### Decode

A decode step is recorded once into a Level Zero command list and replayed for every token. Buffer addresses, kernel
arguments and dispatch sizes are fixed when the list is recorded. The values that change per token (the position, the
sequence length and the current token id) live in a small control block in card memory that the kernels read and the
sampler writes. Per token the host submits the list, waits on a fence and reads the new id.

A kernel in a recorded list allocates nothing, waits for nothing on the host and keeps no state between replays, so a list
replayed twice from the same state gives the same bits. `tests/runtime/replay_determinism_test` checks it.

### Speculative decoding

A drafter proposes the next tokens and the model verifies them in one step of several rows. Rows are checked in order, and
the first wrong draft ends the run. Every kernel role computes the same bits at every row count, whichever binary runs, so
a verified row has the bits of the plain step at that position and greedy output does not depend on the drafter. The
drafters per model and their limits are in [17-running-models.md](17-running-models.md#speculative-decoding).

### The prompt pass

A prompt is read in chunks of up to 4,096 tokens by default (`--prefill-chunk`), on one asynchronous command list with
no host waits inside a chunk; a barrier keeps two launches in order. The int4 weights are converted to bf16 and
multiplied on the matrix engine; `--prefill-backend l0-int8` multiplies in int8 instead
([16-int8-prefill.md](16-int8-prefill.md)). Short chunks read the int4 weights directly.

## Several cards

- **One card**: the whole engine on one card.
- **Tensor parallel** (`tp`): each layer is split over two cards, with half the attention heads and half the MLP, or half
  of every expert, on each. After each split layer the cards add their halves by writing into each other's memory over
  PCIe, without the host. Every transfer carries a sequence stamp and every wait has a time limit, so a late or stale half
  fails the step instead of giving a wrong result. The requests in that step are then computed again once, from the
  prefix cache or their prompt, and go on after the ids they have already sent.
- **Replica**: a full copy of the model on each card with its own KV cache and worker thread. A request goes to the card
  that holds its prefix, otherwise to the one with the most room. A failure on one card fails only that card's requests.
- **Replica of pairs** (`replica-tp`): two tensor-parallel pairs on four cards.

What `--parallel auto` picks per model is in [17-running-models.md](17-running-models.md#two-cards). Before any weight is
read, the hardware check verifies the card models, their number and the access between them
([01-hardware.md](01-hardware.md#two-and-four-cards)).

## Several requests

With `--max-num-seqs` above 1 the requests on a card share one pool of KV cache pages of 2,048 positions. Each request has
its own recurrent state, control block and drafter state. Any request may grow to the whole pool, up to `--max-len`.

- **Admission.** A request is admitted when a sequence is free and the pool covers its prompt plus a page. `max_tokens` is
  not reserved.
- **Idle conversations** keep their pages until a new request needs them. The one idle longest leaves the card first, and
  its next turn is restored from the prefix cache.
- **A full pool.** A running request that needs a page takes it from an idle conversation first. With none idle, the
  newest running request pauses: its state and KV rows are copied to the prefix cache's host memory as they are, and put
  back when pages free. Its next id goes through the decode step, so the pause does not change its answer. Without the
  prefix cache, or when it is the only request, it ends with `finish_reason` `length`.
- **Shared starts.** On Qwen3.8-27B, Inkling 2 Mini and Muse Glimmer 1.5, requests that begin with the same text share
  those pages, read-only. On Qwen4-35B-A3B and Qwen3.8-Flash-Next each request has its own pages, filled from the prefix
  cache.
- **Scheduling.** Each tick runs at most one prompt call, then one decode step over every decoding request, so a long
  prompt does not stop the others. With nothing decoding, waiting prompts share the call's rows and end together; beside
  a decoding request, prompts that do not fit one call together are read in turn, the shortest first and at least half
  of the rows for the oldest. Drafts share the step's rows, which go first to the requests whose drafts are most
  likely to be kept.

Requests do not affect each other's output ([19-reproducibility.md](19-reproducibility.md)).

On Qwen4-35B-A3B and Qwen3.8-Flash-Next the pool grows into the memory of the expert cache when requests need more
context, and gives it back when they end. Experts that leave the card are served from host memory with the same results.
On Muse Glimmer 1.5 with `--prefill-backend l0` it grows into the memory of the bf16 weight copies the prompt pass keeps;
a weight without its copy is unpacked again for every chunk of a prompt, with the same results.

## Prefix cache

An agentic session sends the same long prefix with every request: the system prompt, the tools, the conversation so far.
The prefix cache skips the part of a prompt the engine has already read.

| Tier | Holds | Flag |
|---|---|---|
| card | the sessions resident in the KV cache | |
| host RAM | KV blocks of 2,048 positions and snapshots of the recurrent state | `--prefix-cache-gb` (`auto`: up to 32 GiB) |
| disk | a copy of every entry of the RAM tier | `--prefix-cache-disk`, off by default |

A request that continues a resident session goes on from it. Otherwise the engine restores the deepest snapshot whose
token ids are a prefix of the prompt and reads only the rest. Entries are keyed by exact token ids. Attention layers can
be cut at any position; the recurrent state of the delta-net layers can not, so snapshots are taken at block ends, near
the end of every prompt, at the end of every request and, on every model but Muse Glimmer 1.5, at the end of a system
prompt and tools that a second chat brings, where the next chats with them start.

A full RAM tier first drops the earlier snapshots of its chats, those unused for longest first: a chat goes on from its
last ones. The last two of every chat stay, and so do a snapshot where two chats part and the one at the end of a shared
system prompt. The snapshot just before the last prompt's end, where a turn that rewrites its last message starts, goes
after all the other earlier ones. When no earlier snapshot is left, the entries unused for longest leave, KV blocks
included.

When the machine runs short of memory the RAM tier gives its memory back in pieces, the entries used longest ago first,
and grows again later ([host memory](17-running-models.md#host-memory)).
`usage.prompt_tokens_details.cached_tokens` reports how much of a prompt was restored. Under `replica` both cards share one store.

The disk tier writes in the background and reads back through RAM. Each entry is one file with a header (format version,
token ids, sizes) and checksums over header and payload; it is written under a temporary name, synced and renamed. Files
live in a subdirectory named by a hash of everything their bytes depend on: the model files, the KV cache form, the
drafter, the prompt pass, the card layout and the engine build. A file that fails a check is deleted and the prompt is
read normally. Sizing and operation are in [17-running-models.md](17-running-models.md#the-disk-tier).

## Server

The server provides OpenAI's chat completions and completions, Anthropic's Messages API, tokenisation, status and health
routes, and Prometheus metrics ([17-running-models.md](17-running-models.md)). d1-Omni-2B and d1-2B are served through
their own decision routes ([d1-Omni-2B](17-running-models.md#d1-omni-2b)).

Tokenisation, chat templates, streaming and response parsing run on the host beside the card's work
([11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md)).

### Sampling

Greedy requests take the card's argmax. Sampled requests read the best candidates of a row from the card and are filtered
and drawn on the host, in this order:

1. `repetition_penalty` (over the prompt and the output; 1.0 is off)
2. `presence_penalty` and `frequency_penalty` (over the generated ids only, each in [-2, 2]; 0 is off)
3. `temperature`
4. `min_p` (in [0, 1]; 0 is off)
5. `top_k`, then `top_p`

A request without `temperature` takes the default, `temperature` 0 is greedy, and a value out of range is refused with
a 400. A request's penalties apply to every generated id. Defaults come from the model's `generation_config.json`, then
the server's built-in presence penalty for sampled chat requests, then `--override-generation-config`, then the request.
The server's own penalties do not count or penalise the ids inside a tool call.
