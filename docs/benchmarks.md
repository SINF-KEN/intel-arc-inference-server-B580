# Benchmarks

Every speed the [README](../README.md) quotes, and the rest, per model and setup. Measured on the owner's PCIe 3.0
workstation (DDR4-2133, two Intel Arc Pro B70 with peer-to-peer). Greedy decoding unless a line says sampled; served
through `b70-serve` unless a row says otherwise. How the sets are built and timed: [17-running-models.md](17-running-models.md#how-to-read-the-numbers).

**Prefill** is the model reading your prompt, **decode** is the model writing its answer

For the single-card Qwen4-35B-A3B offload experiments, see [Arc B580 placement and routing](qwen4-b580.md).

Served decode since 1.6.1 is measured with BetterBench (below). The code / prose / tool-call tables further down
(Qwen3.8-Flash-Next's MTP rows among them) and the served prefill tables come from the repository's own sets
(`tools/bench/served_bench.py`) and llama-benchy and are not re-measured with BetterBench.

## Served decode: BetterBench

[BetterBench](https://github.com/GGZ14/BetterBench) 0.6.1 (corpus v1: 29 chat prompts in 8 categories, up to 800 ids
each), thinking off, the drafter on as each row's default (`--spec auto`). Each category's figure is the median of its
20 measured requests (after 3 warm-up ones), decode only (the ids after the first over the time from the first to the
last); **weighted** is BetterBench's combined score (code 0.3, reasoning 0.2, prose 0.15, json 0.15, file_edit 0.1,
summarization 0.1). **standard** is its default profile, sampled (temperature 0.7, top-p 0.95, top-k 20), **greedy**
the same at temperature 0. `b70-serve` streams each id as its own update: BetterBench reads 1.00 ids a stream update
on every Qwen row and 1.00-1.01 on Inkling 2 Mini. Every answer was read back
from the server's records (`--log-requests`): none loops (more than 30 % of its 16-id windows seen before in it); the
four Inkling file_edit answers near that mark are unified diffs that copy the module, not loops.

Qwen4-35B-A3B, one request, t/s:

| setup | profile | weighted | code | file_edit | json | reasoning | summarization | prose | chat | math |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one card, DFlash 2 | standard | 323 | 380 | 342 | 479 | 230 | 297 | 184 | 294 | 414 |
| one card, DFlash 2 | greedy | 315 | 367 | 313 | 491 | 232 | 275 | 177 | 317 | 429 |
| two cards `tp`, DFlash 2 | standard | 372 | 433 | 394 | 571 | 277 | 313 | 205 | 370 | 501 |
| two cards `tp`, DFlash 2 | greedy | **347** | **411** | **336** | **531** | **264** | **304** | **183** | **349** | **456** |

The standard rows are the current build's with the drafter made from `incoai/Qwen4-35B-A3B-DFlash2` (every category: 160 measured requests a row, 42 of them on one card and 47 on `tp` stop at the prompt's `max_tokens`); the greedy rows were measured for 1.6.1 with the earlier drafter.

The drafter made from `incoai/Qwen4-35B-A3B-DFlash2` (`RadixArk/Qwen4-35B-A3B-Dflash2` fine-tuned on long context)
against the earlier export made from RadixArk's, the same server and BetterBench run (warm-up, then one run each):
weighted on one card 315 -> 323, code 368 -> 387, file_edit 313 -> 333, chat 297 -> 316, reasoning 232 -> 227; on
`tp` 377 -> 372 (the warm-up run gave 368), chat 349 -> 370, prose 197 -> 205, json 599 -> 571. Over the repository's
own greedy sets on one card (the bf16 releases loaded as int8, the same text) it accepts 4.20 ids a round on tool
calls against 3.06 and 3.28 on a 12k agentic session against 2.64; code, prose and plain 4k / 32k continuations are
level.

Several requests at once, in three lanes. The server runs with `--max-num-seqs` set to the largest N in the row and
the drafter on (`--spec auto`). One run a level, and every answer was read: none loops.

**BetterBench, greedy.** Its corpus (29 prompts in 8 categories), 48 requests a level sent at most N at a time,
temperature 0. The total is all their ids over the level's wall time, in t/s. Each row runs `--max-num-seqs 8
--kv-cache int8` (Flash-Next also `--n-gram-location ssd --weights-cache`), levels 1 and 8 on one load after a warm-up
sweep on the same load, with the CPU queue idle:

| setup | 1 request | 8 requests |
|---|---:|---:|
| Qwen4-35B-A3B, one card | 301 | 592 |
| Qwen4-35B-A3B, two cards `tp` | 344 | 627 |
| Qwen3.8-Flash-Next, two cards `tp` | 206 | 371 |

These are the README's cells (48 of 48 requests at every level). The warm-up sweep gave 305 / 597 on one card, 338 /
615 on `tp` and 206 / 369 on Flash-Next. Each request's median decode and the median time to its first id, by level
(1 / 8):

| setup | each request's decode t/s | first id, ms |
|---|---|---|
| Qwen4-35B-A3B, one card | 392 / 95 | 66 / 92 |
| Qwen4-35B-A3B, two cards `tp` | 484 / 106 | 107 / 131 |
| Qwen3.8-Flash-Next, two cards `tp` | 285 / 60 | 209 / 248 |

No answer loops (more than 30 % of its 16-id windows seen before in it), at either level or in the warm-up. BetterBench
tags each prompt per run, so no prompt has the same ids at 1 and at 8 requests and their texts may part: read request
by request (`served_compare.py`), 20 of 48 requests write the same text at both levels on one card, 21 on `tp` and 38
on Flash-Next, each at x0.22-0.23 of its one-request speed. Two runs at the same level part as often (the warm-up
against the measured sweep, one card: 24 and 26 of 48 on the same text, x1.005 and x0.989).

The `replica` row (a model copy per card, `--max-num-seqs 8`, bf16 KV) was measured for 1.11.0 over levels 1 / 2 / 4 /
8, together with the one-card and `tp` rows of that build:

| setup | 1 request | 2 requests | 4 requests | 8 requests |
|---|---:|---:|---:|---:|
| one card | 289 | 380 | 456 | 555 |
| two cards `tp` | 332 | 409 | 493 | 597 |
| two cards `replica` | 277 | 506 | 643 | **802** |

Each request's median decode and first id on that build, by level (1 / 2 / 4 / 8): one card 367 / 242 / 147 / 92 and
66 / 75 / 84 / 94 ms, `tp` 459 / 280 / 164 / 102 and 106 / 109 / 117 / 126 ms, `replica` 362 / 362 / 235 / 139 and 94 /
97 / 130 / 158 ms.

The same sweep with the bf16 KV cache (the default), one card at `--max-num-seqs 4` and `tp` at 8, gives 293 / 379 /
465 on one card and 326 / 411 / 497 / 595 on `tp`. Request by request (`served_compare.py`), the requests that write
the same text decode x0.985-1.020 as fast with the int8 cache on one card and x0.979-1.018 on `tp`: level.

**BetterBench, standard profile (sampled).** The same corpus, requests and levels at its default sampling:
temperature 0.7, top-p 0.95, top-k 20, no fixed seed. Total t/s:

| setup | 1 request | 2 requests | 4 requests | 8 requests |
|---|---:|---:|---:|---:|
| one card | 254 | 324 | 387 | |
| two cards `tp` | 261 | 309 | 364 | 413 |
| two cards `replica` | 274 | 506 | 572 | **750** |

48 of 48 requests at every level. Each request's median decode by level is 327 / 203 / 121 t/s on one card and
336 / 192 / 116 / 71 on `tp`; the first id comes after a median 66 / 75 / 85 ms on one card and 108 / 115 / 127 / 138
on `tp`. The `replica` row was measured on an earlier build, each cell the faster of two runs. The figures below were
measured for 1.6.1: on `replica` with 8 requests, code alone writes 835 t/s in total (963 greedy) and prose 448 (484
greedy); each request gets about 108 t/s (121 greedy). With 2 requests on a `replica` server for 2 the total is 449
(499 greedy), code 606 and prose 317.

**Own concurrency set, sampled T 1.0.** The repository's prose, code and cjk prompts (`tests/golden/prompts`) and its
36 tool-call requests (`tests/golden/toolcall-qwen4`), 39 requests of at most 256 ids, N sent together, at the
model's own sampling settings (temperature 1.0, top-p 0.95, top-k 20) with seed 1234, levels 1 / 2 / 4 on one card
and 1 / 2 / 4 / 8 on two. The total is all their ids over the requests' summed decode time, times N. One server load a
setup: a warm-up pass of the set at the top level, then each level from the server's loaded state (its prefix cache
empty). Total t/s:

| setup | 1 request | 2 requests | 4 requests | 8 requests |
|---|---:|---:|---:|---:|
| one card | 247 | 363 | 498 | |
| two cards `tp` | 296 | 444 | 592 | 680 |

At every level 30 of the 36 tool-call requests end in a tool call. Greedy on the same set, measured on an earlier build
(one load a level, after a warm-up run), the totals were 324 / 507 / 665 on one card and 380 / 575 / 766 / 835 on
`tp`.

Qwen3.8-Flash-Next, two cards `tp`, DFlash 2 (`--weights-cache`, the n-gram table on the drive), t/s. The int3 rows are
the int3-experts export on the current build (58 of its 160 standard requests stop at the prompt's `max_tokens`); the
int4 rows are the W4A16 export on an earlier build:

| setup | profile | weighted | code | file_edit | json | reasoning | summarization | prose | chat | math |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| two cards `tp`, DFlash 2, int3 experts | standard | **256** | **308** | **308** | **348** | **183** | **215** | **147** | **225** | **315** |
| two cards `tp`, DFlash 2, int4 | standard | 160 | 215 | 192 | 185 | 109 | 112 | 105 | 108 | 206 |
| two cards `tp`, DFlash 2, int4 | greedy | 147 | 190 | 178 | 170 | 102 | 105 | 104 | 97 | 188 |

The README's projected PCIe 5.0 + DDR5 + AVX-512 row applies the `tp` shares below to these: decode x1.07-1.15, the
prompt pass x1.05-1.13.

Inkling 2 Mini (thinking off: the prompt ends in an open text block, so every reply is the answer; 17 of its 160
standard requests on one card and 15 on `tp` stop at the prompt's `max_tokens`; the greedy rows count reasoning ids
too, measured while thinking off still reasoned first), t/s:

| setup | profile | weighted | code | file_edit | json | reasoning | summarization | prose | chat | math |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one card, DFlash 2 | standard | 191 | 216 | 216 | 247 | 140 | 195 | 131 | 133 | 220 |
| one card, DFlash 2 | greedy | 181 | 185 | 199 | 233 | 140 | 209 | 144 | 175 | 241 |
| two cards `tp`, DFlash 2 | standard | 249 | 276 | 259 | 325 | 193 | 273 | 171 | 171 | 296 |
| two cards `tp`, DFlash 2 | greedy | **235** | **245** | **258** | **297** | **184** | **272** | **178** | **234** | **309** |
| one card, DSpark | standard | 141 | 152 | 201 | 183 | 94 | 153 | 93 | 106 | 140 |
| two cards `tp`, DSpark | standard | 187 | 207 | 252 | 253 | 127 | 192 | 115 | 129 | 210 |

The DSpark rows (`--spec mtp`, the release's own drafter, up to 7 drafts a step) are the current build's: a request
keeps 48.5 % of its drafts on one card and 47.1 % on `tp` on average (11 and 13 of the 160 requests stop at the
prompt's `max_tokens`).

| setup | profile | total at 1 / 2 / 4 / 8 | code at 8 | prose at 8 | each request at 8 (median) |
|---|---|---|---:|---:|---:|
| two cards `tp`, 8 requests (drafter off) | standard | 89 / 128 / 169 / 206 | 216 | 218 | 28 |
| two cards `tp`, 8 requests (drafter off) | greedy | 118 / 169 / 250 / 336 | 358 | 373 | 47 |

Qwen3.8-27B, t/s:

| setup | profile | weighted | code | file_edit | json | reasoning | summarization | prose | chat | math |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one card, DFlash | standard | 136 | 169 | 163 | 185 | 95 | 113 | 71 | 112 | 170 |
| one card, DFlash | greedy | 133 | 161 | 162 | 184 | 98 | 108 | 71 | 152 | 168 |
| one card, DSpine | standard | 142 | 168 | 212 | 230 | 87 | 102 | 58 | 123 | 170 |
| two cards `tp`, DFlash | standard | 180 | 216 | 210 | 245 | 137 | 144 | 106 | 158 | 239 |
| two cards `tp`, DFlash | greedy | **169** | **210** | **195** | **226** | **124** | **136** | **95** | **200** | **215** |

The DSpine row (`--spec dflash --draft-model urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound`, up to 15 drafts a
step) and the `tp` standard row are the current build's (63 of each row's 160 requests stop at the prompt's
`max_tokens`); the one-card DFlash rows and the `tp` greedy row predate them.

| setup | profile | total at 1 / 2 / 4 / 8 | code at 8 | prose at 8 | each request at 8 (median) |
|---|---|---|---:|---:|---:|
| two cards `tp`, 8 requests (MTP) | standard | 93 / 132 / 185 / 236 | 281 | 228 | 34 |
| two cards `tp`, 8 requests (MTP) | greedy | 100 / 157 / 238 / 334 | 390 | 287 | 55 |

### Qwen3.8-Flash-Next

Prefill served (`b70-serve`, DFlash 2, prefix cache on, a cold prompt): time to the first token, and the prompt's
tokens a second over it. The 65,537-token column runs with `--max-len 131072`:

| setup | 32,769-token prompt | 65,537-token prompt |
|---|---:|---:|
| two cards `tp` | 5.34 s (6,141 t/s) | 11.25 s (5,826 t/s) |
| two cards `tp`, int8 prompt pass + int8 KV (`--prefill-backend l0-int8 --kv-cache int8`) | **4.68 s (7,003 t/s)** | **9.82 s (6,675 t/s)** |

The prompt pass alone (`b70-decode`: no drafter, no prefix cache), t/s:

| setup | 4k-token prompt | 32k-token prompt | 128k-token prompt |
|---|---:|---:|---:|
| two cards `tp`, int3 experts | 5,882 | 6,261 | |
| two cards `tp`, int3 experts, int8 prompt pass + int8 KV | **6,592** | 7,357 | |
| two cards `tp`, int4 | 4,833 | 6,754 | 5,434 |
| two cards `tp`, int4, int8 prompt pass + int8 KV | 5,704 | **7,578** | 5,815 |
| two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | - | ~7,600-8,200 `l0-int8` | |

The int3 rows are the current build's (`b70-decode --bench --prefill-length 4096,32768 --max-len 33280`); at 32k they
run in 4096-row chunks where the int4 export takes 8192 (the wider scratch would move int3 experts off the cards). The
int4 rows and the 128k column are an earlier build's.

A short prompt (38-61 tokens, cold) gets its first token in 0.15-0.19 s on `tp`

Generation, t/s:

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| MTP, two cards `tp` | 109 | 76 | 98-121 |
| DFlash 2, two cards `tp` (`--spec auto`) | **183** (160-201) | 97 | **151** (110-219) |
| DFlash 2, two cards `tp`, PCIe 5.0 x16 + DDR5 (projected) | ~193-207 | ~95-102 | ~156-168 |

Both DFlash 2 rows use `--weights-cache`.
The `tp` decode row uses the default prompt pass and bf16 KV cache.

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash 2, two cards `tp` 102 / 67 / 95-141.

One request alone on a `--max-num-seqs 4` server against a `--max-num-seqs 1` server, DFlash 2 on both (each request its
own drafter session), golden and tool-call sets, 256 tokens, same text: `tp` tool calls x0.974, golden cjk x0.895 (code
and prose take other text from their 6th / 9th token: the round's K, chosen from each server's own measured costs; at a
fixed K 7 the same text and the same rounds, x0.900-0.933). With `--host-experts gpu` (no CPU route): `tp` tool calls x0.991, prose x0.853, cjk x0.879

Prompts that edit or copy code (8k and 32k tokens, MTP with prompt lookup, two cards `tp`): 119 t/s quoting (8k),
196-223 re-emitting, 100-120 renaming - 1.21x the 4-row lookup verify (re-emitting 1.45-1.51x, quoting 1.12x, renaming
0.98-1.07x); tool calls 1.00x, code 1.00x, prose 1.05x

The DFlash 2 drafter (up to 7 tokens a round; `--spec auto` on two cards `tp`) against MTP on the same prompts: on
`tp` (`--spec dflash`) tool calls 1.18x, prose 0.99x

`--kv-cache int8` halves Flash-Next's context (12.8 KiB a position against 24.2 KiB) at the same speed: generation and
prefill within 2 % of bf16.

Flash-Next needs at least 64 GB of system RAM with its n-gram table read from the drive (`--n-gram-location ssd`, the
default; a fast NVMe): the experts that do not fit VRAM and the embedding pin 26.5 GB, and the planner keeps 16 GiB
free beside them and the prefix cache. With the table in host memory (`--n-gram-location ram`, 77.5 GB pinned) it
needs 128 GB: with the prefix cache that takes about 104 GB. Measured with `tp` at 65,536 on a PCIe 3.0 x4 NVMe
(3.4 GB/s), the drive against host memory: prefill at 2k / 8k / 32k / 64k 1,240 / 4,557 / 5,422 / 5,292 against
1,254 / 4,550 / 5,450 / 5,324 t/s, the next 64 ids (MTP off) 62.4 / 65.1 / 45.3 / 44.7 against 62.0 / 64.7 / 47.9 /
46.8 t/s

The PCIe 5.0 rows: the host-RAM experts (13-21 % of a DFlash round, 9-13 % of an MTP round) run 2.1-2.6x faster with
PCIe 5.0 x16, DDR5 and an AVX-512 CPU; prefill gains up to ~1.25x. The `tp` rows apply the same shares to `tp`'s served numbers (decode x1.07-1.15, prefill x1.05-1.13); `tp`'s own host-expert share was not measured for this

### Inkling 2 Mini

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| one card | 212.6 (180.3-260.1) | 154.4 (117.6-289.7) | 234.3 (160.3-338.7) |
| two cards `tp` | **291.2** (270.9-334.7) | 165.4 | **304.7** (217.2-459.0) |
| 2 requests, two cards `replica` (total) | 351 | 452 | 286 |

The one-card and `tp` rows time the answer after the model's reasoning block (Inkling 2 Mini at effort 0 still
reasons first: 0-381 ids before a tool call, 173-1,109 before prose, 526-5,907 before code). Code is four of the five
tasks: the duration parser's reasoning runs past 8,192 ids on both; `tp` prose is four: the speech's reasoning loops.
The `replica` row is not re-measured this way.

Sampled at the model's own settings (generation_config.json names temperature 1.0; top_p 0.95, top_k 50; 8 seeds a prompt, 256 tokens): DFlash 2, one card code 138 / prose 93 / tool calls 114-135 t/s, two cards `tp` 164 / 99 / 137-160.

Several requests at once (`served_bench.py --concurrency N`: N clients, each walking code, prose and the 36 tool
calls in order; greedy; default flags otherwise; measured beside the CPU queue, the `tp` row with it paused). Inkling 2 Mini reasons before every
answer, so the total counts every id the server generated, reasoning included, over the run's wall time; each
request's own speed is its answer's, timed from the server's record of it:

| setup | total, t/s | code total | prose total | tool-call total | each request: code / prose / tool calls (median) | first token (median) |
|---|---:|---:|---:|---:|---|---:|
| 4 requests, one card, DFlash 2 | 247 | 277 | 164 | 121 | 78.2 / 53.3 / 66.3 | 0.39 s |
| 1 request on the same server, DFlash 2 | 165 | 187 | 137 | 115 | 211.7 / 147.5 / 225.0 | 0.35 s |
| 8 requests, two cards `replica`, DFlash 2 | 304 | 328 | 223 | 181 | 51.8 / 32.3 / 45.5 | 0.46 s |
| 8 requests, two cards `tp`, drafter off | **452** | **511** | **535** | **183** | 63.2 / 68.6 / 23.9 | 0.52 s |

- `tp --max-num-seqs 8` starts with the drafter off (`spec: off - under --parallel tp the DFlash 2 drafter serves up
  to 4 requests at once`); its pool: 418 pages of 2,048 (856,064 tokens), one request up to 856,064. One card N 4:
  113 pages (231,424 tokens); `replica` N 8: 113 pages a card.
- A set's total is its ids over the time from its first request to its last answer; the copies drift apart, so the
  sets overlap at their edges. Counting answer ids only, the run totals are 54 / 102 / 101 t/s.
- Spreads, each request (answer t/s): one card code 38.9-92.6, prose 14.6-91.2, tool calls 19.2-306.6; `replica`
  19.6-127.2 / 12.6-110.8 / 10.3-286.7; `tp` 44.7-55.3 / 47.5-59.1 / 9.3-52.0. First token at most 1.52 s on one card,
  1.09 s on `tp`, 1.58 s on `replica` (258 / 278 requests on the two cards). Before each card's next step waited one
  tick for a waiting request, `replica` placed a new request only once a card had no request left decoding: first
  token up to 116 s, 288 t/s in all, every request faster alone (67.5 / 52.9 / 58.3) with the cards half empty.
- No request failed. Left out: the duration parser on every copy (its reasoning runs past 8,192 ids, as with one
  request), on `tp` also the speech (its reasoning loops, as with one request). Every request wrote the same text on
  one card and `tp` (or parted after id 32); under `replica` every prompt's eight copies wrote one text.

The prompt pass alone (`b70-decode --bench --prefill-length 4096,16384,32768,65536`: no drafter, no prefix cache),
t/s:

| setup | 4k | 16k | 32k | 64k |
|---|---:|---:|---:|---:|
| one card (bf16) | 5,110 | 4,808 | 4,429 | 3,838 |
| one card, `--prefill-backend l0-int8 --kv-cache int8` | **5,417** | **5,029** | **4,648** | **3,915** |
| two cards `tp`, `--prefill-backend l0-int8 --kv-cache int8` | **8,514** | **8,397** | **8,102** | **6,817** |

On two cards `l0-int8` runs the experts' gate||up on a 4-bit copy made at load (3.6 GB a card on `tp`). The int8 rows'
4k and 32k figures are the current build's (`--prefill-length 4096,32768 --max-len 33280`); their 16k and 64k columns
and the bf16 row predate them.

### Qwen3.8-27B

The prompt pass alone (`b70-decode --bench --prefill-length 4096,32768`: no drafter, no prefix cache), t/s:

| setup | 4k prompt | 32k prompt |
|---|---:|---:|
| one card (bf16) | 2,042 | 1,671 |
| one card, `--prefill-backend l0-int8 --kv-cache int8` (opt-in) | **3,329** | **2,761** |
| two cards `tp` (bf16) | 3,034 | 2,436 |
| two cards `tp`, `--prefill-backend l0-int8 --kv-cache int8` (opt-in) | **5,146** | **4,321** |

With `--prefill-backend l0-int8`, `--max-len auto` sizes one card's context for 4096-row prompt chunks (245,504 with
the DFlash drafter and the int8 cache; `--max-len 262144` for the full context at 2048-row chunks) and runs them to
the prompt's end. Measured served, one card, `--spec auto` (DFlash), one run each against the 2048-row chunks, beside
the CPU queue: cold prompts' first token 3,909 ids 1.49 -> 1.33 s (2,619 -> 2,947 t/s), 15,078 ids 6.20 -> 5.57 s
(2,432 -> 2,705), 30,845 ids 13.61 -> 12.45 s (2,266 -> 2,477); decode on the same text level (code 141 / 141, prose
75 / 75, tool calls x0.996). The bf16 pass (the default) runs its
4096-row chunks to the prompt's end too (it kept 2048-row chunks over a prompt's last 6,144+ positions): the default
server, one card, one run each, beside the CPU queue: cold first token 3,909 ids 2.18 -> 2.04 s (1,791 -> 1,919 t/s),
15,078 ids 8.55 -> 8.51 s, 30,845 ids 18.64 -> 18.87 s; decode on the same text level (code 136 / 136, prose 72 / 72,
tool calls x0.996). On two cards `tp` runs 4096-row chunks a card for one request, the context still 262,144.
Measured served, the default `tp` server (DFlash), both cards, one run each against 2048 rows: cold first token 3,909
ids 1.62 -> 1.61 s, 15,078 ids 6.06 -> 5.69 s (2,490 -> 2,649 t/s), 30,845 ids 13.28 -> 12.31 s (2,323 -> 2,505); decode
on the same text level (code 169 / 170, prose 98 / 98, tool calls x1.001). `b70-decode` (`l0`, `--spec off`): tp 4k
3,009 -> 2,985, 32k 2,444 -> 2,635 t/s.

Generation on the repository's own sets (`tools/bench/served_bench.py`, greedy), t/s (several requests: the total):

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| MTP, 1 request, one card | 135 | 50 | 102 |
| MTP, 1 request, two cards `tp` | 138 | 74 | 115 |
| MTP, 4 requests, one card | 237 | 140 | 122 |
| MTP, 2 requests, two cards `replica` | 168 | 99 | 144 |
| MTP, 4 requests, two cards `replica` | 283 | 172 | 168 |
| MTP, 8 requests, two cards `replica` | 435 | 268 | 206 |
| DFlash, 1 request, one card | 139 (109-170) | 75 | 149 (115-199) |
| DFlash, 1 request, two cards `tp` | 178 (139-217) | 97 | 181 (139-257) |
| DFlash, 2 requests, one card | 233 | 98 | 114 |
| DFlash, 4 requests, one card | **343** | 156 | 128 |
| DFlash, 2 requests, two cards `replica` | 304 | 126 | 151 |
| DFlash, 4 requests, two cards `replica` | 433 | 189 | 199 |
| DFlash, 8 requests, two cards `replica` | **553** | **311** | **189** |

DFlash is `--spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound`

The 8-request `replica` row: eight different code (prose) completion prompts sent together on `/v1/completions`, 256
ids each, `--prefix-cache-gb 4 --max-len auto`, the second of two rounds, its ids over the time from the first request
to the last answer; the tool calls are the 36 requests 8 at a time. Re-measured beside the CPU queue: the prompts now
tokenize one id shorter than when the row read 626 / 281 / 211, and every answer is a different text from id 0, so the
two are not the same measurement. The other several-request rows (2 and 4 requests, one card and `replica`, and the MTP
rows) are from 1.2.0, before the per-card stepping of 1.2.2 and the placement fix that followed it; they are re-measured
with the next full table, by the same method.

Several requests on one card and on two cards, default flags (`--spec auto`), measured beside the CPU queue, the `tp` 8-request row with it paused (`served_bench.py
--concurrency N`: N clients, each walking code, prose and the 36 tool calls in order; a set's total is its ids
over the time from its first request to its last answer):

| setup | total, t/s | code total | prose total | tool-call total | each request: code / prose / tool calls (median) | first token (median) |
|---|---:|---:|---:|---:|---|---:|
| `--parallel tp --max-num-seqs 8` (MTP) | 147 | 387 | 324 | 94 | 55.7 / 44.6 / 22.7 | 2.16 s |
| `--parallel replica --max-num-seqs 8` (DFlash) | **197** | **486** | **298** | **134** | 72.5 / 40.5 / 26.0 | 1.89 s |
| `--parallel tp --max-num-seqs 4` (DFlash), 4 requests | 113 | 297 | 166 | 75 | 86.1 / 51.4 / 25.4 | 1.08 s |
| `--parallel replica --max-num-seqs 4` (DFlash), 4 requests | 153 | 335 | 191 | 111 | **98.8** / **51.6** / **49.0** | 0.95 s |
| one card, `--max-num-seqs 4` (DFlash), 4 requests | 104 | 247 | 150 | 72 | 73.2 / 42.5 / 21.0 | 0.97 s |

- `tp` at 8 requests starts with MTP (`spec: auto -> mtp (--max-num-seqs gives a card 8 requests at once; the DFlash 2
  drafter serves up to 4)`); its steps carry up to 32 rows (8 requests at up to 3 drafts each), its drafts one head pass
  a draft index for all eight; its pool: 219 pages of 2,048 (448,512 tokens), one request up to 262,144. At 4
  requests `tp` runs the DFlash 2 drafter, every request's block in one batched draft pass and up to 32 rows a step;
  its pool 244 pages (499,712 tokens). `replica` at 8: 69 pages a card (141,312 tokens), one request up to 141,312.
- One request alone on a server started with `--max-num-seqs 4` decodes as fast as on a one-request server: one card
  code / prose / tool calls 145.5 / 75.6 / 147.9 t/s against 145.8 / 75.6 / 148.4, `tp` 184.2 / 96.8 / 173.9 against
  185.0 / 94.4 / 168.3 (the same text).
- A tool call's decode under several requests is slowed by the other requests' prompt passes (each prompt chunk stops
  every decoding request on the cards that run it): on `tp` every prompt stops all of them, on `replica` only its card's.
- Spreads, each request: `tp` 8 code 45.4-56.1, prose 29.0-44.4, tool calls 3.7-70.2; `tp` 4 64.1-100.6 / 28.4-55.2 /
  9.8-181.5; `replica` 8 55.3-90.9 / 37.0-44.3 / 8.4-139.3; `replica` 4 74.3-122.8 / 45.0-55.2 / 14.1-146.6; one card 4
  56.2-86.2 / 33.2-48.2 / 7.6-106.1.
- No request failed or looped. The two rename tool calls run to
  the 256-id cap inside their call in every run.

Several requests' prompts in one prompt pass (one card, `--max-num-seqs 4`, DFlash): every prefilling request's next
rows go into one pass, the pass's rows shared among them so prompts sent together end in the same pass and then decode
together. llama-benchy `--pp 2048 --tg 128 --depth 4096 --concurrency 1 4` (cold 6,145-id prompts sent together; its
total is the generated ids over the first request's first token to the last request's last id), measured beside the
CPU queue, one run each:

| setup | llama-benchy total at 1 / N, t/s | first token at N: mean / last |
|---|---:|---:|
| one card, 4 requests: one prompt after another (before) | 128.1 / 38.7 | 9.16 s / 14.69 s |
| one card, 4 requests: one pass, shared (now) | 112.0 / **225.0** | 13.45 s / 13.54 s |
| one card, 4 requests: one pass, the oldest prompt first | - / 41.3 | 10.08 s / 14.54 s |
| two cards `tp`, 8 requests (MTP): one prompt after another / one pass | 94.2 / 52.1 -> 107.8 / **276.3** | 10.95 / 19.56 s -> 18.27 / 18.43 s |
| two cards `tp`, 4 requests (DFlash): before / one pass | 122.7 / 55.8 -> 137.9 / **292.9** | 6.17 / 9.83 s -> 9.20 / 9.27 s |
| two cards `replica`, 8 requests: before / one pass a card | 121.7 / 59.0 -> 100.8 / **405.9** | 10.93 / 18.52 s -> 13.43 / 13.62 s |
| Inkling 2 Mini one card, 4 requests: before / one pass | 175.8 / 83.2 -> 143.4 / **257.0** | 3.77 / 5.66 s -> 5.49 / 5.45 s |
| Inkling 2 Mini two cards `tp`, 8 requests: before / one pass | 113.6 / 94.1 -> 113.7 / **170.2** | 5.18 / 9.26 s -> 9.43 / 9.86 s |
| Qwen4-35B-A3B one card, 4 requests (DFlash 2): before / one pass | 175.0 / 123.1 -> 177.9 / **288.2** | 2.24 / 3.61 s -> 3.50 / 3.52 s |
| Qwen4-35B-A3B two cards `tp`, 4 requests (DFlash 2): before / up to four passes in flight | 209.8 / 133.2 -> 188.8 / **254.1** | 1.86 / 2.93 s -> 2.66 / 2.68 s |
| Qwen3.8-Flash-Next two cards `tp`, 4 requests (DFlash 2): a request a thread, no shared pass | 111.3 / 54.2 | 4.56 / 6.62 s |

The 1-request figures are different book texts of llama-benchy's (it draws its prompt at random). Sharing the pass
moves every first token to the end of the burst (the mean rises) and brings the last one earlier; the tool-call set of
`served_bench.py --concurrency 4` decodes x1.21 (geomean over the 36 requests, each request's median 46.7 -> 62.5 t/s),
33 of 36 on the same text; on `tp` at 8 requests x1.46 (36 of 36 on the same text), code x1.30, prose x1.08; `replica` at 8 x1.11, code x1.08,
prose x1.18; Inkling `tp` at 8 x1.18, code x1.15, prose x1.05, one card at 4 x1.08.

Qwen4-35B-A3B (quiet box, `--spec auto`): beside the drafter each request's taps of its own rows go to its own drafter
session, and an idle server holds the first request while it still renders others it received (prompts are rendered
one at a time: four 6k-id prompts sent within 3 ms reach the scheduler 15-25 ms apart; granted alone, the first took a
whole call on `tp` and decoded alone while the others' prompts ran). A request alone keeps its first token
(0.92 s one card, 0.78 s `tp`). `served_bench.py --concurrency 4` against main, all 49 requests on the same text: one
card code x1.08, prose x1.10; `tp` code x1.06, prose x1.19; tool calls valid in 100 of
144 answers on both sides (their stream speeds are not readable: a call's arguments arrive in one or two chunks).
Qwen3.8-Flash-Next's several requests have no shared step (its drafter's batched draft is not built, its experts run on
the CPU), so `tp` keeps a request a thread and its prompts are not shared.

Sampled at the model's own settings (each model's generation_config.json: temperature 1.0, top_p 0.95, top_k 20; 8 seeds a prompt, 256 tokens): DFlash, one card code 132 / prose 60 / tool calls 90-176 t/s, two cards `tp` 152 / 82 / 107-178.

### Qwen4-35B-A3B

Prefill, t/s. `b70-decode --bench --prefill-length` runs one untimed prompt pass of the first length and its `--tg`
ids before the timed ones, so the 4k pass is not timed on a card still at idle clocks.

| setup | 4k prompt | 32k prompt |
|---|---:|---:|
| one card, prompt pass (`b70-decode --bench`, 4,096 / 32,768 ids, bf16) | 9,690 | 8,836 |
| one card, prompt pass, `--prefill-backend l0-int8`, `--max-len 33280` | 11,537 | 10,723 |
| two cards `tp`, prompt pass (`b70-decode --bench`, 4,096 / 32,768 ids, bf16), `--max-len 65536` | 13,416 | 15,320 |
| two cards `tp`, prompt pass, `--prefill-backend l0-int8`, `--max-len 33280` | 14,602 | **17,431** |
| two cards `replica`, 2 prompts sent together (total), DFlash 2 | 16,773 | |
| two cards `replica`, 8 prompts sent together (total), DFlash 2 | 13,457 | |
| two cards `tp`, 4 prompts sent together (total), DFlash 2 | 9,389 | |

The two-card prompt-pass rows use `--max-len 65536` (bf16) and `--max-len 33280` (int8): up to 98k context the planner takes 8192-row chunks for a 32k
prompt (4096-row ones past 5,120 ids); at `--max-len auto` (1M) it keeps 4096-row chunks.

The prompts sent together are served (llama-benchy through `tools/bench/benchy_n.py`, cold), measured for 1.6.0: the
prompt pass has not changed since.

#### Several requests: one row budget a step

Beside the DFlash 2 drafter, a step of several requests verifies all their drafts in one list. The step now has one
budget of rows and spends it where drafts are likeliest to be kept:

- Two requests verify 4 rows each in an 8-row list of their own. They move to the 16-row list only when their drafts
  are good enough to pay for it.
- Three requests share the 16-row list. The request likeliest to keep its drafts gets 8 rows, the other two 4 each.
- Four requests take 4 rows each.

Before, two requests verified 8 rows each in the 16-row list. The 8-row list costs much less than the 16-row step
(`qwen4_dflash_rounds`, 4k prompt, int8 cache):

| setup | 8-row list, ms | 16-row step, ms |
|---|---:|---:|
| one card | 15.4 | 23.1 |
| two cards `tp` | 13.0 | 22.4 |

Served, BetterBench's concurrency sweep (standard profile, thinking off, 48 requests a level), total t/s before and
after:

| setup | requests | before | after |
|---|---:|---:|---:|
| one card | 1 | 245 | 249 |
| one card | 2 | 268 | **300** |
| one card | 4 | 355 | 343 |
| two cards `tp` | 1 | 285 | 284 |
| two cards `tp` | 2 | 207 | **306** |
| two cards `tp` | 4 | 313 | **354** |
| two cards `tp` | 8 | 336 | **369** |

Two requests used to write less in total than one request alone on `tp`. Now they write more. No answer
looped on either side.

A lone request on a server started for several now verifies its drafts as a one-request server does: the drafter's
confidence in each draft, calibrated by position on the model's own logged rounds, decides how many of them the step
checks. Before, it checked every draft its K asked for. After the draft pass a step of several requests checks each
request's drafts by the same odds, so two requests whose drafts fade past the third take the 8-row list. Two or three
requests left in different row groups of an 8-request server (`tp`) run correctly. Same sweep, total t/s before
and after:

| setup | requests | before | after |
|---|---:|---:|---:|
| one card | 1 | 248 | **261** |
| one card | 2 | 302 | 309 |
| one card | 4 | 351 | 354 |
| two cards `tp` | 1 | 286 | **301** |
| two cards `tp` | 2 | 312 | 315 |
| two cards `tp` | 4 | 351 | 350 |
| two cards `tp` | 8 | 347 | 350 |

The 36 tool calls (greedy, one card, 2 at once) wrote
the same text on both sides: 29 valid calls, none invalid. No answer looped.

Measured for 1.6.1, before the row budget, the same sweep per category (t/s; "each request" is the median request at
the top level):

| setup | profile | code, total | prose, total | each request |
|---|---|---:|---:|---:|
| two cards `tp`, 4 requests | standard | 396 | 195 | 103 |
| two cards `tp`, 4 requests | greedy | 497 | 223 | 124 |
| two cards `tp`, 8 requests | standard | 392 | 191 | 49 |
| two cards `tp`, 8 requests | greedy | 484 | 217 | 63 |

#### Generation on the repository's own sets

Greedy, `tools/bench/served_bench.py`, measured for 1.6.0, t/s. With several requests the figure is the total. The
DFlash 2 rows use the int4 drafter `urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound` in every mode. Code is 3 of its
5 tasks: code-queue and code-cli repeat themselves and are left out.

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| 1 request, one card, DFlash 2 | 307 | 186 | 211 |
| 1 request, one card, MTP | 164 | 142 | 191 |
| 1 request, two cards `tp`, DFlash 2 | 333 | 177 | 226 |
| 4 requests, one card, MTP | 274 | 226 | 160 |
| 2 requests, two cards `replica` (one a card), DFlash 2 | 620 | 372 | 425 |
| 8 requests, two cards `replica`, MTP | 372 | 327 | 248 |
| 8 requests, two cards `replica`, DFlash 2 | 972 | 586 | 438 |
| 4 requests, two cards `tp`, DFlash 2 | 452 | 255 | 179 |
| 8 requests, two cards `tp`, DFlash 2 | 464 | 218 | |

The slowest and the fastest prompt or request in each cell above, t/s:

| setup | code, slowest | code, fastest | prose, slowest | prose, fastest | tool calls, slowest | tool calls, fastest |
|---|---:|---:|---:|---:|---:|---:|
| 1 request, one card, DFlash 2 | 260 | 343 | 169 | 197 | 131 | 320 |
| 1 request, one card, MTP | 159 | 167 | 128 | 154 | 154 | 275 |
| 1 request, two cards `tp`, DFlash 2 | 292 | 395 | 148 | 199 | 125 | 358 |
| 2 requests, `replica`, DFlash 2 (a request) | 266 | 352 | 169 | 199 | 133 | 320 |
| 8 requests, `replica`, DFlash 2 (a request) | 107 | 142 | 57 | 87 | 19 | 185 |
| 4 requests, `tp`, DFlash 2 (a request) | 105 | 128 | 54 | 78 | 21 | 121 |
| 8 requests, `tp`, DFlash 2 (a request) | 52 | 65 | 19 | 39 | | |

On one card the int4 drafter writes 4 % more tool-call text and 6 % more prose than the bf16 release
`RadixArk/Qwen4-35B-A3B-Dflash2` on the same text. Code is level.

#### The drafter against the MTP head

The same server and text, golden and tool-call sets. Each figure is the drafter's speed divided by MTP's, so above 1
means the drafter is faster. The golden code answers repeat their Python and Go programs, which favours the drafter;
tool calls are the plainer measure. `--spec auto` takes the drafter in every mode below, with one request or several.

| setup | code | prose | tool calls |
|---|---:|---:|---:|
| 1 request, two cards `replica` (345 against 201) | 1.71 | 1.03 | 1.02 |
| 1 request, two cards `tp`, up to 7 drafts a round (392 against 198) | 1.98 | 0.97 | 1.16 |
| 2 requests, one card, 8 rows each | 1.85 | 1.17 | 0.99 |
| 2 requests, one card, 4 rows each | 1.44 | 1.09 | 1.02 |
| 4 requests, one card | 1.36 | 1.11 | 1.03 |
| 2 requests, two cards `tp` | 1.67 | | 1.09 |
| 4 requests, two cards `tp` | 1.91 | | 1.46 |
| 8 requests, two cards `tp` | 1.94 | | 1.17 |
| 4 requests, two cards `replica` | 1.48 | 1.02 | 1.02 |
| 8 requests, two cards `replica` | 1.30 | 0.88 | 0.92 |

The rows with several requests were measured before the shared row budget above, when two requests verified 8 rows
each unless the row says otherwise. A tool-call figure is the geometric mean over the requests both sides wrote the same
text for, at least 28 of the 36. Blank cells were not compared: there the two sides wrote different text early on.

#### Plain decode and long context

The next ids with MTP off, after a 4k prompt (`b70-decode`, one card):

| setup | t/s |
|---|---:|
| one card, bf16 cache | 144 |
| one card, int8 cache | 149 |
| two cards `tp`, int8 cache (the round probe `qwen4_dflash_rounds`) | 175 |
| one card, after a 128k prompt, bf16 cache | 132 |
| one card, after a 512k prompt, `--kv-cache int8` | 125 |

Two cards `tp` with `--kv-cache int8` find a passkey in a 1,039,547-token prompt at 5 %, 50 % and 95 % of its depth.
The prompt reads at 5,980 t/s, then the answer writes at 113 t/s.

Four requests sent together on one card (`--max-num-seqs 4`) write 12 % more in total than the same four sent one at
a time.

At `--max-len auto` one card plans 262,144 tokens with the bf16 cache and 524,288 with `--kv-cache int8`. At 262,144
the card holds 28.3 of its 32.5 GB, 19.5 GB of it the model. The n-gram table is read from the model's drive
(`--n-gram-location ssd`, the default), as for Qwen3.8-Flash-Next.

Sampled at the model's own settings (generation_config.json; 8 seeds a prompt, 256 tokens), MTP on one card: code 147,
prose 132, tool calls 166 t/s.

## d1-Omni-2B: one pass a request

d1-Omni-2B generates nothing: a request is one prompt pass, and its answers are read at the question rows. The table is
the pass on the card in milliseconds, one card, one question, the median of five passes:

```sh
b70-decode LiquidAI/d1-Omni-2B --bench --prefill-length 200,1024,4096,16384 [--prefill-backend l0-int8]
```

| Pass | 200 tokens | 1k tokens | 4k tokens | 16k tokens |
|---|---:|---:|---:|---:|
| W8A8 (`--prefill-backend l0-int8`) | 7.09 | 17.89 | 89.40 | 577.08 |
| bf16 | 16.04 | 67.31 | 136.58 | 928.16 |

- With `head_ids` (only the options' ids at the head), 200 tokens with 16 questions take 6.16 ms on the W8A8 pass.
- Answers against an fp32 run of the same model on 60 recorded requests (288 questions): 5 decisions differ on the
  W8A8 pass, 3 on bf16.

## Decode changes, before and after

Each table compares one run before the change with one run after it, on the same flags.

### Sampled requests read only the top candidates

A sampled request used to copy each row's whole vocabulary of scores to the host. Now the card finds the row's 64
best ids and sends back only those (128 on a model whose default top-k is above 64). The output is exactly the same:
the same ids with the same seed. It applies whenever the request's top-k is at most 64 and it sets no penalty.

Served, sampled (temperature 0.7, top-p 0.95, top-k 20, seed 1234, 512 ids, a fixed number of drafts), tool-call set,
t/s:

| model and setup | before | after |
|---|---:|---:|
| Qwen4-35B-A3B, one card, DFlash 2 | 201 | 214 |
| Qwen4-35B-A3B, two cards `tp`, DFlash 2 | 215 | 248 |
| Qwen4-35B-A3B, one card, MTP | 188 | 213 |
| Qwen4-35B-A3B, one card, MTP, 4 requests | 90 | 95 |
| Qwen3.8-27B, one card, DFlash 2 | 105 | 107 |
| Qwen3.8-27B, one card, MTP | 85 | 87 |
| Qwen3.8-27B, two cards `tp`, DFlash 2 | 136 | 140 |
| Inkling 2 Mini, one card, DSpark | 113 | 167 |
| Inkling 2 Mini, one card, DFlash 2 | 128 | 182 |
| Inkling 2 Mini, two cards `tp`, DFlash 2 | 155 | 249 |
| Inkling 2 Mini, one card, no drafter | 76 | 89 |

Inkling gained most: its old path also capped all 200,064 scores on the host. With DFlash 2 the cheaper verify also
let it draft deeper, so its texts differ between the two runs; every other row wrote the same text on both sides.
Qwen3.8-Flash-Next shares Qwen4-35B-A3B's code and was not timed separately.

### The two-card crossing through a mailbox

Under `tp` the cards add their halves by writing into each other's memory. On the MoE models the experts' sum now
crosses inside the launch that combines it, with a ready flag in every word, and Inkling's all-reduce runs as one
launch instead of two ([04-architecture.md](04-architecture.md)).

| model and measure | before | after |
|---|---:|---:|
| Qwen4-35B-A3B `tp`, plain decode, t/s (4k prompt, int8 cache) | 163 | 175 |
| Qwen4-35B-A3B `tp`, 8-row verify, ms | 11.29 | 10.50 |
| Qwen3.8-Flash-Next `tp`, plain decode, t/s (`b70-decode`, 4k prompt) | 79.8 | 85.7 |
| Inkling 2 Mini `tp`, plain decode, t/s (`b70-decode`, 4k prompt) | 113.5 | 116.1 |
| Inkling 2 Mini `tp`, 8-row step, ms | 16.19 | 15.61 |

Qwen4-35B-A3B and Inkling wrote the same ids on both sides. Flash-Next's ids part at the 30th, a near-tie decided by
the new order of the fp32 sum.

### The hyper-connection down on the matrix engine

Qwen4-35B-A3B and Qwen3.8-Flash-Next mix their four residual streams through an int8 "down" projection. It now sums
on the bf16 matrix engine at every row count. The plain step is level; the verify of a drafter's 7 drafts gets
cheaper (`qwen4_dflash_rounds`, 4k prompt, int8 cache), ms:

| model and setup | before | after |
|---|---:|---:|
| Qwen4-35B-A3B, one card | 12.85 | 12.60 |
| Qwen4-35B-A3B, two cards `tp` | 11.57 | 11.28 |
| Qwen3.8-Flash-Next, two cards `tp` | 21.34 | 21.14 |

Plain decode, t/s: Qwen4-35B-A3B one card 149.1 before and 149.6 after, Qwen3.8-Flash-Next `tp` 80.8 and 81.2.

## Arc Pro B60

Measured by a contributor on their Arc Pro B60 (one card, a 64 GB host), not on the owner's workstation: Qwen4-35B-A3B
with DFlash 2 (up to 7 drafts a round), a 131,072-token context, the int8 KV cache, 2048-row prompt chunks,
`--n-gram-location ram`, thinking off. The prompt pass is `--prefill-backend l0-int8` unless a row says `l0`.

| What | Result |
|---|---|
| Decode, prose | 126-160 t/s |
| Decode, code | 266-280 t/s |
| Decode at a 64k context | 112-175 t/s |
| Plain decode, no drafter | 116 t/s |
| Prompt, 4k (`b70-decode`) | 6,300 t/s, 0.65 s; 17 % over `l0` |
| Prompt, 16k | 5,500 t/s, 2.9 s |
| Prompt, 64k | 5,200 t/s, 12.3 s |
| Prompt, 110k, `l0` | 4,500 t/s, 24 s |
| Time to first token, short prompt | 0.07-0.12 s |
| VRAM | 21.05 of 23.91 GiB: all 10,240 experts resident, none in host memory; `l0-int8`'s int8 mixer slabs 1.28 GB |

## Reproducing these numbers

Start the server for the row, wait until `GET /health` answers 200, then run the clients one after the other, nothing
else on the cards.

**Served decode: [BetterBench](https://github.com/GGZ14/BetterBench)** (`pip install -e .` from its checkout; Python
3.10+). BetterBench sends no `chat_template_kwargs`, so a few lines turn thinking off on every request (Inkling 2 Mini:
its lowest effort):

```sh
cat > bb_nothink.py <<'PY'
import sys
import betterbench.client as client
from betterbench.cli import main
_build = client._build_payload
def _payload(*args, **kwargs):
    p = _build(*args, **kwargs)
    p.setdefault("chat_template_kwargs", {"enable_thinking": False})
    return p
client._build_payload = _payload
sys.exit(main())
PY
M=$(curl -s localhost:8000/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
# one request: the standard profile (the README), then greedy
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --decode --out std.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --decode --greedy --out greedy.json
# several requests (N = the server's --max-num-seqs): the sweep over every category, then code and prose at N
echo '{"concurrency_levels": [1, 2, 4, 8]}' > levels-all.json   # up to N
echo '{"concurrency_levels": [8]}' > levels-n.json               # N
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --config levels-all.json --out all.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --config levels-n.json --categories code --out code.json
python3 bb_nothink.py run --endpoint http://localhost:8000/v1 --model "$M" --concurrency --config levels-n.json --categories prose --out prose.json
# add --greedy to each for the greedy profile
```

The README's **BetterBench** cell is `std.json`'s combined (weighted) decode, **code** and **prose** its categories;
for several requests the cells are the aggregate t/s at N of `all.json`, `code.json` and `prose.json`.

**Prefill: the prompt pass alone**, one load for both lengths; the cell is the faster of the default pass and
`--prefill-backend l0-int8 --kv-cache int8` at the row's size (`int8` in the label for the latter):

```sh
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280
b70-decode <repo> --parallel 1 --bench --prefill-length 4096,32768 --tg 64 --max-len 33280 --prefill-backend l0-int8 --kv-cache int8
```

`b70-decode --bench --prefill-length` runs one untimed prompt pass of the first length and its `--tg` ids before the
timed ones, so the 4k pass is not timed on a card still at idle clocks. Inkling 2 Mini's table above uses
`--prefill-length 4096,16384,32768,65536 --max-len 66560`.

The server and prompt pass per README row (`b70-serve` as in the README's Run section; one card: `--parallel 1`, or a
host with one B70):

| README row | `b70-serve` | prefill |
|---|---|---|
| Qwen4-35B-A3B, one card | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel 1` | `b70-decode` as above |
| Qwen4-35B-A3B, two cards `tp` | the same with `--parallel tp` | `b70-decode` with `--parallel tp` |
| Qwen4-35B-A3B, two cards `replica`, 2 / 8 requests | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel replica --max-num-seqs 2` / `8` | N prompts together (below) |
| Qwen4-35B-A3B, two cards `tp`, 4 / 8 requests | `urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ --parallel tp --max-num-seqs 4` / `8` | N prompts together (4 requests) |
| Inkling 2 Mini, one card | `thinkingmachines/Inkling-2-Mini --parallel 1` | `b70-decode` as above |
| Inkling 2 Mini, two cards `tp` | `thinkingmachines/Inkling-2-Mini --parallel tp` | `b70-decode` with `--parallel tp` (the cell: 32k) |
| Inkling 2 Mini, two cards `tp`, 8 requests | `thinkingmachines/Inkling-2-Mini --parallel tp --max-num-seqs 8` | - |
| Qwen3.8-27B, one card | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel 1 --spec dflash --draft-model urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` | `b70-decode` as above |
| Qwen3.8-27B, two cards `tp` | the same with `--parallel tp` | `b70-decode` with `--parallel tp` |
| Qwen3.8-27B, two cards `tp`, 8 requests, MTP | `urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --parallel tp --max-num-seqs 8` | - |
| Qwen3.8-Flash-Next, two cards `tp` | `urakozz/Qwen3.8-Flash-Next-int3-experts-g64-GPTQ --parallel tp --n-gram-location ssd --weights-cache <DIR>` | `b70-decode` with `--parallel tp --weights-cache <DIR>` (the cell: 32k) |

Everything else stays at its default: `--spec auto` (it takes the DFlash 2 drafter where one is downloaded; the
startup line `spec: ...` names the proposer), `--max-len auto`, `--max-num-seqs 1`, `--kv-cache bf16` and
`--prefill-backend l0` unless the row adds them. The projected row is a projection for other hardware, not a
measurement.

**N prompts sent together** (the prefill cell of the rows with several requests): `tools/bench/benchy_n.py --url
http://localhost:8000 --tokenizer <repo> --log-dir DIR --out OUT --concurrency N --pp 4096 --depth 0 --tg 16`, the
server started with `--log-requests DIR`: N x 4,096 over the prompt phase (the first request's start to the last
first token).

**The repository's own sets** (code, prose and tool calls; one request at a time,
greedy, at most 256 ids each; from a checkout of this repository, the server started with `--log-requests DIR`):

```sh
python3 tools/bench/served_bench.py --url http://localhost:8000 --server-log DIR
```

It prints one line a request and three columns, each the geometric mean over its requests with the slowest and
fastest request in brackets: code and prose are five chat tasks each (`tests/golden/bench/`), tool calls the 36
tool-call conversations (`tests/golden/toolcall/`), all with thinking off. Code and prose run to exactly 256 ids; a
tool call ends where the model ends its answer. An answer of fewer than 8 ids is too short to time, and an answer that
is largely a repeat of itself (more than 30 % of its 16-token windows appeared earlier in it) is left out; the table
says how many were. Each speed is decode only, the ids after the first over the time from the first id to the last,
taken from the server's own record of each request. With `--concurrency N` it runs N clients, each walking the sets.

## Mistral 5 Nano on Arc B580

### Short requests and expert residency

The 95B Nano checkpoint ran on a 12 GB Arc B580 and a Ryzen 5 7600 with 30.5 GiB of usable RAM.
These comparisons use MXFP4 experts, INT4 dense weights, BF16 KV and router, 8,192 positions, a
32-row prompt chunk and the same routing profile. The baseline used the three-draft decoder before
adaptive drafting and the host expert changes. The updated CLI runs differ only in `--ram-gb`

Each cell is one fresh process with tracing off, 193 greedy output IDs and 192 timed decode steps.
All 193 IDs matched within each row. The optional funnel head can change the output, so it has its
own baseline. The two prompt backends use different questions.

| Request and prompt backend | Baseline at 24.85 GB (tok/s) | Updated at 24.85 GB (tok/s) | Updated at 27.5 GB (tok/s) | Baseline → 27.5 GB (ms/token) |
|---|---:|---:|---:|---:|
| Merge sorted lists, 36 tokens, l0 | 53.16 | 64.48 | 71.62 | 18.81 → 13.96 |
| Explain a sunset, 32 tokens, l0-int8 | 41.92 | 56.66 | 60.75 | 23.85 → 16.46 |
| Merge sorted lists, l0 with funnel | 62.93 | 72.48 | 80.71 | 15.89 → 12.39 |

The INT8 head left 2,352 GPU experts in all three runs. On the code request the target verified
156 drafts instead of 230. At the original budget, 6,916 warm experts gave 1,508 decode misses, down
from 1,645. At 27.5 GB, 7,700 warm experts cut this to 946. Model loading took 14.6, 15.8 and 16.8 s.
Prompt ingestion took 363.5, 266.5 and 187.6 ms. The funnel option held 2,548 experts on the GPU.

The streamed HTTP request asked about refrigeration, with 49 prompt tokens, seed 2117, temperature
0.7, top-p 0.95 and a fresh 1 GiB prefix cache. All three responses had identical text and 193 output
tokens, including 192 reasoning tokens. Automatic sizing depends on available RAM at load time.

| Server | Warm experts | Decode (tok/s) | First token on server (ms) | First streamed text (ms) |
|---|---:|---:|---:|---:|
| Baseline, automatic | 6,664 | 34.6 | 722.1 | 778.8 |
| Updated, automatic | 6,496 | 47.3 | 695.5 | 751.9 |
| Updated, 27.5 GB | 7,392 | 51.0 | 537.5 | 586.7 |

The explicit server budget left as little as 2.43 GiB available and recorded 0 MiB of process swap.
Keep automatic sizing unless the machine has [enough headroom](mistral5.md#reduce-expert-reads-on-new-prompts).
The host used transparent huge pages in `always` mode. A separate pair of 49-token server traces with
6,664 warm experts showed 1,557 MiB of peak process swap before requesting small pages for the expert
slabs and zero afterwards. The first streamed text took 843 and 687 ms in those traces.

### Hardware traces for the code request

Separate [hardware traces](mistral5.md#compare-hardware-traces) generated 49 IDs and skipped the first
burst. The comparison covers the same 46 verified tokens with zero dropped events. GPU busy time
counts the union of Level Zero operations. Worker time counts any active AVX-512 expert worker,
including barriers inside promotion. I/O time runs from submission until the host collects completions.

| Measure | Baseline at 24.85 GB | Updated at 24.85 GB | Updated at 27.5 GB |
|---|---:|---:|---:|
| Decode window (ms) | 766.40 | 667.61 | 616.03 |
| GPU busy (%) | 62.68 | 66.38 | 72.15 |
| GPU idle (ms) | 286.03 | 224.44 | 171.54 |
| Internal gaps over 5 µs | 544 | 414 | 381 |
| Time in those gaps (ms) | 279.09 | 217.02 | 164.14 |
| Longest gap (µs) | 3,193.6 | 3,479.2 | 2,233.8 |
| Worker busy (ms) | 383.08 | 259.68 | 243.73 |
| Six workers combined (thread-ms) | 2,201.17 | 1,475.07 | 1,397.39 |
| NVMe pending (ms) | 223.45 | 200.62 | 119.58 |
| NVMe reads (MB) | 937.0 | 840.0 | 508.7 |
| GPU ∩ CPU ∩ I/O (ms) | 72.24 | 55.22 | 34.31 |

Worker activity coincided with 171.35 ms of baseline GPU gaps over 5 µs and 76.66 ms at 27.5 GB.
Three-way overlap fell as fewer experts needed reads. The output projection ran 60 times instead
of 74, taking 110.74 ms instead of 137.09 ms.

### Long prompt and worker scheduling

A 2,037-token inventory of 110 rooms crossed the 2,048-position attention boundary during generation.
At 24.85 GB with `l0`, untraced prefill went from 129.91 to 170.31 tok/s (15.68 to 11.96 s).
Decode went from 43.62 to 55.22 tok/s (22.93 to 18.11 ms/token). All 193 output IDs matched.
The traces below cover the entire prompt and 46 verified tokens after the first burst. Both prompt
runs read 4,649 experts. The time reads stayed pending includes CPU work before collection.

| Measure | Original prefill | Updated prefill | Original decode | Updated decode |
|---|---:|---:|---:|---:|
| GPU busy (%) | 25.91 | 32.59 | 46.01 | 50.14 |
| GPU idle (ms) | 11,387.44 | 8,216.27 | 534.17 | 437.98 |
| Worker busy (ms) | 13,138.33 | 9,837.03 | 618.32 | 412.68 |
| NVMe pending (ms) | 9,884.08 | 7,708.35 | 429.05 | 399.21 |
| GPU ∩ CPU ∩ I/O (ms) | 1,840.81 | 1,853.03 | 117.25 | 100.98 |

Keeping each band of weights on one core across groups of four rows raised prefill from 157.82 to
163.88 tok/s in a separate pair. Repacking the first projection on reuse and widening its unpack
indices each slowed the earlier 161.52 tok/s prefill to 158.42 and 156.74 tok/s respectively.
Both experiments kept identical IDs and were discarded.

Without speculation, the short code prompt went from 53.56 to 58.29 tok/s. An intermediate build
gave 9.40 tok/s and then 59.72 on a diagnostic retry. The discarded repacking run also gave 8.23
tok/s on that prompt with speculation. The causes of these two slow runs are unknown.

A separate 49-ID diagnostic restricted the CLI caller to a worker's logical CPU. Giving job zero its
own worker reduced GPU idle time from 613.17 to 253.29 ms in the traces. Untraced plain decode then
rose from 40.28 to 58.92 tok/s with identical IDs. The server leaves the caller's affinity unchanged.

The Mistral 5 expert layout, cache and draft head are specific to the single-card BF16 KV engine.
Qwen4-35B-A3B uses a pinned caller, and Qwen3.8-Flash-Next uses a different expert path. Qwen3-8B
and Goedel-8B are dense. The trace analyzer also handles Qwen worker and single-card or tensor-parallel
GPU tracks. These runs establish no speedup for those models.

### Mistral 5 routing and expert reads

On the Arc B580 and Ryzen 5 7600, both builds used a 27.5 GB host budget, INT4 dense weights,
the BF16 router, the INT8 output head and three adaptive drafts. Each timing covers 192 decode
steps in a fresh process with the same expert profile and tracing off. The updated build routes
experts in parallel, reduces four CPU dot products together and splits a lone disk miss into
four aligned reads.

| Request and prompt backend | Decode at `75d882bb` (tok/s) | Updated (tok/s) | GPU handoff wait (ms/token) | Host fetch wait (ms/token) |
|---|---:|---:|---:|---:|
| Merge sorted lists, 36 tokens, l0 | 80.18 | 82.18 | 1.51 → 1.31 | 1.64 → 1.54 |
| Explain a sunset, 32 tokens, l0-int8 | 63.43 | 64.82 | 1.35 → 1.13 | 2.13 → 2.03 |

Both builds had 902 disk misses on the code request and 1,174 on the sunset request. They accepted
107 of 161 and 82 of 136 drafts respectively. All 193 IDs matched for each prompt. All 262,144 FP32
logits matched byte for byte after ingestion and at the end of decoding. The sunset comparison
uses a fresh pair of runs after the CPU clock fell below 0.6 GHz during the first attempt.

### Short checkpoint and prefix checks

One Arc B580 and a Ryzen 5 7600, 8,192 positions, INT4 dense weights, a local routing profile and
32-row chunks. The [Mistral 5 checkpoint check](mistral5.md#check-a-checkpoint) used a 45-token Python prompt
and 24 greedy decode steps. The serial prompt ran before the chunked prompt and plain decoding ran before
speculation, warming the expert cache. These individual measurements include that ordering effect.

| Prompt backend, router, output head | Chunked prompt (tok/s) | Plain decode (tok/s) | Three drafts (tok/s) | Drafts accepted | Restore (ms) |
|---|---:|---:|---:|---:|---:|
| l0, BF16, INT8 | 119.19 | 31.94 | 45.00 | 15 of 26 | 2.26 |
| l0-int8, INT8, INT4 | 125.06 | 32.95 | 57.20 | 16 of 23 | 2.25 |

For both configurations the speculative run matched all 24 IDs and the final logits of its own plain run.
The optional formats can change the target's predictions. They freed space for 89 GPU experts per layer,
up from 84. The default prompt pass also matched the serial prompt logits.

A separate chat request to the default server used a 2,196-token room inventory, temperature 0.7, top-k 32,
seed 123 and a 10-token limit. The first token took 20.95 s (105 input tokens/s). Repeating the request
reused all 2,196 prompt tokens and produced the same output. Restore took 2.2 ms with the KV still on the
card and the first token arrived after 3.3 ms. A follow-up reused 2,206 of 2,215 tokens and took 171 ms to
the first token.

The single-card Mistral 5 path is the only engine here that combines these recurrent blocks, shortcut routing
and native MXFP4 expert layout. The other models use different kernels.

### Mistral 5 expert reads on new prompts

On a 12 GiB Arc B580 and Ryzen 5 7600 with 30.5 GiB of usable system RAM, raising the CLI host budget
from automatic to 27.5 GB increased the warm expert count from 7,252 to 7,980. The 2,072 GPU experts
stayed fixed. Both budgets used the [same quicksort preload profile](mistral5.md#reduce-expert-reads-on-new-prompts).
Neither test prompt contributed to that profile.

| Prompt | Host budget | Decode expert misses | Decode (tok/s) | ms/token | Prompt (ms) | Load (s) |
|---|---|---:|---:|---:|---:|---:|
| Merge sorted lists | Auto | 757 | 47.53 | 21.04 | 284.1 | 15.3 |
| Merge sorted lists | 27.5 GB | 472 | 49.75 | 20.10 | 288.5 | 16.0 |
| Explain sunset colors | Auto | 1,065 | 45.23 | 22.11 | 373.7 | 15.0 |
| Explain sunset colors | 27.5 GB | 773 | 46.47 | 21.52 | 398.0 | 15.8 |

Each row is one untraced process at `d6ac8fce` with INT8 dense weights, the funnel head, `l0-int8` prefill,
8,192 positions and speculation off. Decode covers 128 steps after the first token. The harness buffered
IDs until timing ended. All 129 IDs and all 14,336 expert counts matched within each pair. The second
prompt was “What causes the sky to turn red at sunset? Explain the physics in everyday language.”

In separate traces of the merge prompt, the first 23 steps after warm-up read 251.0 MB across 75 expert
misses with automatic sizing and 164.0 MB across 49 misses with the larger budget. GPU idle time fell
from 123.25 to 97.48 ms. The larger budget used up to 1.78 GiB of zram swap. Both requests finished
faster once the model was loaded, but the extra load time outweighed the savings for a single request.

## Qwen3-8B on Arc B580

One 12 GiB B580, Goedel Prover V2 8B W4G64 with the int4 head, Level Zero, bf16 KV, 12,288 positions per
slot. Release build with GCC 16.2.1, ocloc 26.44.40734 targeting `bmg-g21`. The control is `d69513d0`.
These are individual measurements on the B580. The other tables use different cards and models.

A local client warmed up the server, asked it to review `src/server/openai.cc`, retried the same question,
changed the last question and sampled from the edited prompt. It then ran the repository's LRU coding prompt
and repeated it with a presence penalty. Each answer had 16 tokens except the 128-token LRU answer.
The sampled requests used temperature 0.6, top-k 20, top-p 0.95 and seed 42. Each run matched its control's
208 output IDs exactly. Running the code and sampled review requests together also preserved all 144 IDs.

| Time to first token, ms | One slot before | One slot after | Two slots before | Two slots after | Reused / prompt tokens |
|---|---:|---:|---:|---:|---:|
| Source review | 2105.75 | 2103.50 | 2110.23 | 2110.31 | 3 / 5815 |
| Identical retry | 2103.59 | 14.39 | 2108.24 | 16.29 | 5814 / 5815 |
| Edited question | 2105.07 | 64.69 | 2107.86 | 64.55 | 5803 / 5815 |
| Seeded sample | 2103.13 | 37.84 | 2108.55 | 17.26 | 5814 / 5815 |
| LRU code | 96.95 | 75.83 | 97.31 | 75.69 | 3 / 161 |
| Presence penalty 0.5 | 96.88 | 12.01 | 97.47 | 12.05 | 160 / 161 |

The table uses the server's `timings.prompt_ms` for sequential requests. The control reported no cached tokens.
The one-slot retry took 2,327 ms end to end before and 239 ms after. The first sampled token included 23.4 ms
in the sampler on the first run, which loads the candidate kernel lazily. Long fresh prompts still cost about
2.1 seconds. LRU decode went from 88.3 to 88.1 tokens/s with one slot and from 87.6 to 86.9 with two.
The engine still reads about 4.02 GB of weights per single-row decode step.

| Process measurement | One slot before | One slot after | Two slots before | Two slots after |
|---|---:|---:|---:|---:|
| Six requests, total client wall time (s) | 11.130 | 4.834 | 11.171 | 4.852 |
| Six requests, server CPU time (ms) | 11130 | 90 | 11190 | 130 |
| Model load (s) | 3.4 | 2.5 | 3.3 | 2.5 |
| Peak RSS including startup (KiB) | 5774996 | 740880 | 5774840 | 740780 |
| RSS after six requests (KiB) | 191688 | 192652 | 192884 | 194168 |

CPU is the sum of user and system time from Linux `/proc/PID/stat` at 10 ms resolution, excluding startup
and warmup. The loader releases embedding pages as it goes, reads one layer ahead and stages the int4 output
head in 8.5 MiB slices. Peak host RSS fell 87.2%. Resident host memory after serving rose by about 1 MiB.
These figures exclude device memory. The bounded GPU waits trade some decode latency for CPU time.

**Concurrent streaming.** On a fresh two-slot process, the client submitted the 5,815-token sampled review
after the fourth content update of the LRU stream. With all other changes in place, switching from fixed
512-row prefill chunks to feedback from completed chunks reduced the nearest-rank p95 of 127 content gaps
from 232.1 to 120.0 ms. Both requests finished in 4.085 s versus 4.217 s. The review's first token took
2,816 ms versus 2,801 ms. The stream text hash and the review's output IDs matched. With a decoder active
the server starts at 256 rows and adjusts by 64 within 128–384 rows, aiming for 100 ms of prefill per turn.
A user-specified smaller cap still applies. Without contention the engine keeps its 2,048-row chunks.

**Bytes and launches.** The following counts are from buffer sizes, launch accounting and file sizes.

- Eligible sampling reads 512 bytes per logits row instead of 607,744 bytes, a 99.916% reduction in that
  GPU-to-host transfer. This excludes batch argmax, GPU weight reads and HTTP traffic. Penalties still use
  the full logits row.
- A reset skips 1,811,939,328 bytes of KV clears per slot at this context. Attention can only see positions
  already written. Short prefill chunks of up to 384 rows use the shared direct int4 kernels, reducing launch
  count from 2,990 to 398. Longer chunks keep the slab path.
- The clean `b70-serve` kernel directory went from 421,569,612 to 295,446,672 bytes of compiler outputs.
  SHA-256 matched all 4,722 existing native binaries. The new candidate binary adds 354,616 bytes. The savings
  come from omitting intermediate SPIR-V files, which the runtime image already discarded. Model size is unchanged.

The read buffer change applies to all loaders using `read_mapped`, and the AOT output change applies to every
model. Qwen3-8B uses the same prompt walk for every head and slot count. It has no int8 KV, int8 prefill or
two-card path. Its rewind relies on full attention with no recurrent or sliding state. Other engines retain their
own snapshot boundaries and scheduling. The top-k and direct int4 kernels are shared with other model families.

### Reproduce the comparison

Follow the [Qwen3-8B build instructions](17-running-models.md#qwen3-8b). Run the same client from
the same source tree for both binaries. Start each server fresh on loopback with `--max-len 12288` and
`--max-num-seqs 1` or `2`. Set `PID` to the server's process ID and use the matching port with `--url`.
Keep the model and slot count the same within each pair.

```sh
python3 tools/bench/qwen3_prefix.py --pid "$PID" > before.json
# After starting the updated server, use its PID.
python3 tools/bench/qwen3_prefix.py --pid "$PID" --reference before.json > after.json
```

Add `--concurrent` to the second command with two slots to compare simultaneous generation with sequential
generation. For the streaming measurement run `--stream-pair` on a fresh two-slot process for each build,
passing the first streaming JSON as `--reference` on the second. A reference mismatch fails the command.
Using the updated binary with `--prefix-cache-gb 0` provides a cold correctness control only. It retains the
new loader, kernels and waits.

### Interrupted reviews on the B580

Measured against `ce97e556` with Goedel Prover V2 8B W4G64 on one B580, bf16 KV, 12,288 positions
per slot and the prefix cache enabled. Each column is one run against a fresh server after a four-token
warmup. The client asked about request validation in `src/server/openai.cc` and its header, generated a title,
returned to the review, requested an LRU implementation, then changed the review question and sampled with
seed 42. A one-token classification and its retry finished the sequence. Each slot count reproduced all 122
control output IDs. These are individual timings, including request processing on loopback.

| First token (ms) | One slot before | One slot after | Two slots before | Two slots after |
|---|---:|---:|---:|---:|
| Initial review, 7,182 tokens | 2713.25 | 2516.94 | 2718.69 | 2519.30 |
| Title | 34.75 | 35.08 | 34.84 | 35.06 |
| Return after title | 2712.02 | 16.90 | 2720.53 | 17.99 |
| LRU code | 78.92 | 75.96 | 75.75 | 75.85 |
| Edited review after code | 2717.73 | 75.89 | 2720.13 | 75.05 |
| Classification | 73.02 | 74.42 | 74.67 | 71.91 |
| Classification retry | 15.21 | 15.04 | 20.02 | 18.18 |

With one slot the title needed room for 25 input and eight output tokens. Copying 33 rows to unused space
in that slot protected 7,181 reusable prompt rows. With two slots the title went to the idle slot. Previously
a three-token template match had displaced the review in both cases. The return's first token came 160×
and 151× faster respectively. The full 16-token return took 2951 → 241 ms and 2964 → 244 ms.

| Total client wall time (s) | Before | With KV reuse, fused SiLU and one-token shortcut | Skip the final prediction on longer answers too |
|---|---:|---:|---:|
| Seven requests, one slot | 9.910 | 4.339 | 4.279 |
| Seven requests, two slots | 9.946 | 4.371 | 4.294 |
| Original six requests, two slots | 4.859 | 4.711 | 4.636 |

The original workload above also matched all 208 IDs, plus 144 IDs checked against sequential generation
during simultaneous coding and sampled review. The final change saved another 1.4% and 1.8% of the
interrupted runs. It skips the prediction beyond the output limit when the server keeps only prompt KV.
The sustained cost of reading model weights for each required decode step remains.

For fresh prompts above 384 rows, Qwen3 now uses the shared gate/up GEMM's SiLU epilogue. A 2,048-row
chunk avoids writing and reading 192 MiB of fp32 gate/up results per layer. The largest partial buffer
falls from 192 to 48 MiB, plus a separate 128 KiB SiLU table. A slab chunk runs 2,954 launches after table
initialization. Short direct int4 chunks retain their 398 launches. All Qwen3 heads and slot counts use
this path. Qwen3.8 and Qwen4 already use fused SiLU for the corresponding slab work. Other models'
snapshot, recurrent or paged state cannot use Qwen3's in-place prompt rewind unchanged.

Use the same client and sources for both servers, as above. The interrupted run checks the return and
edited prefix lengths as well as output IDs. The optional NumPy probe reads the checkpoint and the generated
IDs on the CPU.

```sh
python3 tools/bench/qwen3_prefix.py --pid "$PID" --interrupted > before.json
# Start the updated server and use its PID.
python3 tools/bench/qwen3_prefix.py --pid "$PID" --interrupted --reference before.json > after.json
python3 tools/probe/qwen3_bfp.py "$HOME/models/goedel-prover-v2-8b-w4g64" before.json
```

**Block floating point.** The probe reconstructs first-layer RMSNorm inputs to the query projection.
It truncates to signed eight-bit mantissas with one exponent per 64 values. The eight signed bit-plane
contributions reproduced the integer dot products exactly across 7,808 groups. A packed row would take
4,160 bytes versus 8,192 in bf16. Relative L2 error was 2.90% on activations and 1.15% on the first query
head, including applying the weight scales after each group dot product. This is a precision check on
one head. It gives no device timing or model-level accuracy estimate. Production activation precision
is unchanged.
