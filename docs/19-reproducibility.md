# Reproducibility

The same request gives the same output. A prompt sent with the same sampling fields to a server with the same setup
returns the same token ids whatever else that server is doing: alone or beside other requests, with
the speculative proposer on or off, cold or after a prefix cache hit. Greedy requests repeat as they are; sampled
requests repeat when they carry a `seed`.

This page says what is guaranteed, on which model and mode, what it costs, and how to check it.

## What the guarantee covers

A request's ids do not depend on:

- **other requests.** Up to `--max-num-seqs` requests share each step; a request's rows give the same bits as the
  same request run alone, whatever the others' lengths, depths and draft counts.
- **the speculative proposer.** Drafts change how many ids a step accepts, never which ids. Greedy verify rows run
  the plain step's arithmetic; a sampled id is the model's own draw at its position, `argmax(log p + g)` with Gumbel
  noise keyed by the request's `seed`, the position and the token id, and a draft is kept only where that draw
  picks it.
- **the prefix cache.** A prompt that starts with an earlier prompt restores the cached state and computes the rest
  exactly as a cold run computes it: a hit restores at a multiple of 64 positions at least 8 before the earlier
  prompt's end, so up to 71 positions are computed again. With `--deterministic`, a follow-up turn that resends an
  earlier answer also gets a cold run's ids: the answer is computed again by the prompt pass instead of reusing the
  state decode wrote.

## Per model and mode

| Model | One card | Two cards, `tp` |
|---|---|---|
| Qwen4-35B-A3B | every case | every case |
| Qwen3.8-Flash-Next | (two cards only) | every case |
| Qwen3.8-27B | every case; with `--prefill-backend l0-int8`, prefix cache hits and prompts read beside other requests need `--deterministic` | the same |
| Inkling 2 Mini | every case; a verify deep in the cache (past 16,384 positions) needs `--deterministic` | the same |
| Muse Glimmer 1.5 | every case; with `--prefill-backend l0-int8`, prefix cache hits need `--deterministic` | the same |

`replica` runs one card's path on each card, so it holds as one card does. "Every case" means alone, again, beside
2, 4 and 8 other requests, after a prefix cache hit, greedy and seeded, with the proposer and with `--spec off`.
Follow-up turns over an earlier answer hold on every model with `--deterministic`.

## What `--deterministic` costs

`--deterministic` turns on the last few guarantees, where keeping them costs speed:

- **answers computed again.** A follow-up turn that resends an earlier answer runs that answer through the prompt
  pass: about 0.17 ms an answer id on Qwen4-35B-A3B one card, so a 377-id answer adds 48 ms to the next turn's first
  id.
- **Qwen3.8-27B on `--prefill-backend l0-int8`.** By default a prompt pass of 640 rows or fewer runs its linears in
  bf16 for speed, a longer one in int8, so a row's bits depend on the width of the pass it falls in: a prefix cache
  hit reads its tail in a shorter pass than a cold run, and prompts that arrive together share one pass. The flag keeps
  the int8 linears at every pass width. On the default `--prefill-backend l0` the guarantee holds without the flag.
- **Inkling 2 Mini deep verify.** Past 16,384 positions, verify rows by default take a faster split attention. The
  flag keeps the row attention there.
- **Muse Glimmer 1.5 prefix cache hits on `--prefill-backend l0-int8` and answer recomputation.** By default a
  chunk of up to 192 rows (384 on two cards) past 4,096 positions reads the global layers' keys in spans cut from
  the chunk's own length and depth, and a hit restores wherever a snapshot sits, so a hit's tail rounds differently
  from the same rows of a cold run. The flag keeps the one-pass attention at every chunk and restores on the
  64-position grid. Recomputing a 256-id answer from the prompt's 64-grid snapshot adds ~170 ms on `l0`
  (~0.61 ms/id) and ~40 ms on `l0-int8` (~0.39 ms/id). On the default `--prefill-backend l0`, prompt hits hold
  without the flag: every chunk takes the one-pass attention, whose rows depend on their position alone.

Muse Glimmer 1.5 on two cards is not one card's bits: each card takes the per-token int8 scale of the `o_proj` and
`down_proj` inputs from its own half of the row. Each mode repeats its own ids.

Everything else in the table holds by default. Qwen3.8-27B under `tp` always takes one kernel form at every row
count, which costs about 2 % of decode speed. Muse Glimmer 1.5's verify rows compute the one-row step's bits at every list
size.

## What changes the ids

- **One card against `tp`.** The two modes add partial sums in different orders. Each is reproducible; they are not
  the same as each other.
- **A sampled request without a `seed`.** The server then picks a random key per request.
- **Another export, engine version or setting.** Every chat and completions response carries a
  `system_fingerprint`, `b70-<version>-<digest>`. The digest covers the model export and every flag that changes the
  numbers (`--parallel`, `--max-num-seqs`, `--max-len`, `--kv-cache`, `--prefill-backend`, `--prefill-chunk`, `--spec`
  and its limits, `--deterministic`, `--draft-model`, and others listed in
  [17-running-models.md](17-running-models.md#reproducible-output)). Two answers are comparable when their fingerprints
  match.
- **A prefix cache hit inside an earlier answer, without `--deterministic`.** The turn continues from the state decode
  wrote, which keeps agentic sessions fast; its ids can part from a cold run's. The same holds for a request that
  begins with the text of another chat's answer and takes that answer's cached rows. `--prefix-split-last` puts the
  last prompt id through decode and is outside the guarantee the same way.

## Checking a model

```
tools/serve/determinism.py <b70-serve> <model> --out DIR [--parallel 1|tp|replica] [-- <b70-serve flags>]
```

It serves the model and sends eight prompts (code, prose, CJK and tool calls), greedy and seeded: each alone, again,
after a prefix cache hit, after a hit inside its own answer, and 2, 4 and 8 at once, with the default proposer and
with `--spec off`. For each cell it prints whether every request holds and, where one does not, the id where it
first parts.
