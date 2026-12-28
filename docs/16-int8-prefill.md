# The int8 prompt pass

The prompt pass reads the whole prompt before the first token is generated. It runs in bf16 by default.
`--prefill-backend l0-int8` computes its linear layers in int8, which the matrix engine multiplies at twice the bf16 rate.
This page covers what the option changes, its speed, its accuracy and its limits.

```sh
b70-serve urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ --prefill-backend l0-int8 --prefix-split-last
```

The checkpoint is the same. Decode is the same too: it reads the int4 weights and computes in bf16.

## Speed

Prompts of 4k and 32k ids read this much faster than with the bf16 pass:

| Model | One card | Two cards, `tp` |
|---|---|---|
| Qwen3.8-27B | 62 to 67 % | 66 to 76 % |
| Qwen4-35B-A3B | 17 to 22 % | 16 to 19 % |
| Qwen3.8-Flash-Next | - | 22 to 26 % |
| Inkling 2 Mini | 3 to 5 % | 27 to 34 % |
| Muse Glimmer 1.5 | 65 to 92 % | 47 to 64 % |

The gain is largest on Qwen3.8-27B and Muse Glimmer 1.5, whose dense layers are most of their prompt pass. [benchmarks.md](benchmarks.md#the-prompt-pass)
lists both passes for every model at 4k and 32k.

## Accuracy

The int8 pass is an approximation of the bf16 pass. Its results differ slightly more from the original model than bf16's,
so it is off by default. b70-serve prints what it changes on the model it serves when it starts.

Copying is where a small error shows: a wrong character in a path or a hash breaks a tool call. Each model was asked for 12
tool calls that copy about 500 tokens of a file (hashes, settings, source code) out of prompts of 3k to 32k tokens, on two
cards, and its choice for every token was compared with the right call. The table counts the tokens the bf16 pass copies
right:

| Model | Copied tokens | Wrong with the int8 pass | What changed |
|---|---:|---:|---|
| Qwen3.8-27B | 6,504 | 1 | the first space of a copy, a near tie for the bf16 pass too |
| Qwen4-35B-A3B | 6,505 | 0 | - |
| Qwen3.8-Flash-Next | 6,499 | 2 | the start of one copy, which began at another line of the file; one digit of a hash, a near tie for the bf16 pass too |
| Inkling 2 Mini | 6,170 | 0 | - |
| Muse Glimmer 1.5 | 5,035 | 1 | the end of a copy, set after a statement in the middle of the code; a near tie for the bf16 pass too |

The int8 KV cache alone changed no copied token on any of the four models that have it. Together with the int8 pass it adds
none on Qwen4-35B-A3B and one, the start of a second copy, on Qwen3.8-Flash-Next.

Where a copy starts was measured with 48 more calls, with thinking off. Each prompt of about 9k tokens holds five settings
files that look alike, and asks for a range of lines by their numbers alone, "Write lines 6 to 27 of" one file, without
naming what stands there:

| Model | Prompt pass | Calls that begin at the line asked for |
|---|---|---:|
| Qwen3.8-27B | bf16 | 41 of 48 |
| Qwen4-35B-A3B | bf16 | 34 of 48 |
| Qwen3.8-Flash-Next | bf16 | 31 of 48 |
| Qwen3.8-Flash-Next | int8 | 31 of 48 |

Finding a line by its number among many similar ones is hard for all three models, whichever pass reads the prompt: a
miss copies other lines of the files. The table says nothing about calls that name the text they want. On Flash-Next the
int8 pass finds the line in three calls the bf16 pass misses, and misses it in three others. Of the 438 tokens of these
first lines that the bf16 pass gets right, the int8 pass gets 5 wrong, in four calls.

On Qwen3.8-27B, compared with the bf16 pass:

| Check | Result |
|---|---|
| Most likely next token, 4k to 64k prompts | the same at 582 of 585 positions |
| Tool calls that copy exact text out of 8k to 99k prompts | 12 of 12 byte-identical |
| Long-prompt check against the CPU reference ([14-golden-gate.md](14-golden-gate.md)) | 32 of 32 rows |

On the mixture-of-experts models a small rounding difference can also change which expert a token is routed to. For the
closest match to the original model, use the default pass.

## What runs in int8

| Model | Linear layers | Experts | KV cache |
|---|---|---|---|
| Qwen3.8-27B | all, except the small `in_proj_a` and `in_proj_b` | - | int8, turned on by the option |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next | the attention and delta-net projections | int4 weights with int8 activations | as `--kv-cache` says |
| Inkling 2 Mini | all | the release's codes | int8, turned on by the option |
| d1-Omni-2B | all, from the W8A8 export | - | none |

The output head and the router keep their default forms.

Activations contain a few channels much larger than the rest, which a single int8 scale would represent poorly. The engine
therefore rotates activations and weights by the same orthogonal matrix, random signs times a Hadamard transform, before
quantising both to int8. The rotation spreads the large channels over all others and cancels in the product:
(x R)(Rᵀ W) = x W. The weights are rotated and quantised on the card from the int4 checkpoint, and kept there when the
memory plan has room.

On Qwen3.8-27B the prompt's attention scores are computed in int8 as well, from the int8 KV cache.

On two cards (`--parallel tp`) each card computes half of every layer's output and the halves are added. On Qwen4-35B-A3B
and Inkling 2 Mini the halves cross between the cards as int8, half the bytes of bf16, which shortens the wait for them:
5 % less time at 4k and 3 % at 32k on Qwen4-35B-A3B, 2 % at both on Inkling. Both cards add the same int8 halves, so they
stay bit-identical. The other models exchange bf16.

## Limits

- On Qwen3.8-27B and Inkling 2 Mini the option turns `--kv-cache int8` on, and an explicit `--kv-cache bf16` beside it is
  refused.
- Qwen3.8-27B reads chunks of 640 tokens or fewer in bf16, which is faster at that size. The result of a
  prompt can then depend on where its chunks are cut; `--deterministic` keeps int8 at every size
  ([19-reproducibility.md](19-reproducibility.md)).
- The pass needs memory for the rotated weights, so `--max-len auto` can give a shorter context than the bf16 pass with
  the int8 cache ([Qwen3.8-27B](17-running-models.md#qwen38-27b)).
- d1-2B runs the bf16 pass only.
- `POST /v1/control/reconfigure` cannot switch the pass; it needs a restart.

Speculative decoding, the prefix cache, images, several requests and `tp` work with either pass.
