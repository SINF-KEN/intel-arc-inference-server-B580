# Weight and activation formats

This page lists the checkpoint formats the engine loads, the number formats it computes in, and how a checkpoint must be
packed. Hardware rates per data type are in [01-hardware.md](01-hardware.md#the-matrix-engine).

## Checkpoint formats

| Format | Supported |
|---|---|
| int4 GPTQ packing, made by AutoRound or GPTQ | yes, symmetric, group 64 (Qwen3.8-27B: 64 or 128). The recommended format, and the one of our published exports |
| int8 in the same packing | yes, for Qwen4-35B-A3B (the W8A16 export) |
| int3 routed experts, group 64 | yes, for Qwen3.8-Flash-Next |
| int4 compressed-tensors (llm-compressor `pack-quantized`) | yes, symmetric, group 64 or 128, for Qwen3.8-27B |
| NVFP4 and MXFP8 | yes, for the experts of Inkling 2 Mini's own release |
| bf16 | yes, for d1-Omni-2B, d1-2B and the drafters |
| W8A8 with a runtime rotation | yes, for our d1-Omni-2B export with `--prefill-backend l0-int8` |
| asymmetric int4, activation-order permutations, AWQ packing, FP8 | no: refused by name at load |

## Compute formats

A weight format and an activation format are written together: W4A16 is int4 weights with 16-bit activations.

| | Default | Option |
|---|---|---|
| Decode (writing the answer) | W4A16 | |
| Prompt pass (reading the prompt) | W4A16 | `--prefill-backend l0-int8`: int8 activations and weights, from the same checkpoint ([16-int8-prefill.md](16-int8-prefill.md)) |
| Output head | int8 with one scale per row, made at load | |
| KV cache (the stored keys and values of earlier tokens) | bf16 | `--kv-cache int8`: about half the size |

One checkpoint serves every mode: nothing has to be exported again to change them.

## GPTQ packing

A quantised linear layer with K inputs and N outputs ships as four tensors:

| Tensor | dtype and shape | Use |
|---|---|---|
| `qweight` | I32 `[K/8, N]` | the int4 codes, eight to a word, the first in the lowest bits; the value is code - 8 |
| `scales` | F16 `[K/g, N]` | one scale per group of g weights |
| `qzeros` | I32 `[K/g, N/8]` | the constant 8 in a symmetric checkpoint; not kept in memory |
| `g_idx` | I32 `[K]` | the identity without activation ordering; checked at load and not kept |

AutoRound and GPTQ choose the codes differently and store them the same way. Both spellings of the config are read:

```
quant_method "gptq",        provider "auto-round", desc_act false, sym true, group_size 64
quant_method "auto-round",  packing_format "auto_round:auto_gptq", sym true, group_size 64
```

The loader decides a layer's format from the tensors it finds, not from the label in the config. An AWQ-packed AutoRound
checkpoint (`auto_round:auto_awq`) is refused.

### Mixed widths

A checkpoint may keep some layers in bf16 through `dynamic` rules, and the loader reads the width of each layer as data.
Qwen3.8-27B, for example, keeps its MTP head and the small `in_proj_a` and `in_proj_b` projections in bf16 and everything
else in int4.
Each model's loader states which layers may take which width, and refuses another combination by layer name.

## Group size

The scales are read together with the weights, so the group size sets the bytes per weight:

| Scheme | Bits per weight, scales included |
|---|---:|
| int4, group 128 | 4.125 |
| int4, group 64 | 4.25 |
| int4, group 32 | 4.5 |
| int8, group 64 | 8.25 |

Our exports use group 64.

## In memory

All supported formats are converted at load into one on-card layout with the scales stored beside the weights they belong
to ([13-loader.md](13-loader.md)). The kernels therefore read one layout, and the source format has no effect on speed.
Inkling 2 Mini's experts keep the codes and scales of the release, so its output is the release's.

## Forms per model

| Model | Weights | Kept in another form |
|---|---|---|
| Qwen3.8-27B | int4, group 64 | MTP head and `in_proj_a` / `in_proj_b` in bf16 |
| Qwen4-35B-A3B | int4, group 64, or int8, group 64 (the W8A16 export) | hyper-connection mixers in int8, made at load; n-gram table in int8 with a scale per row |
| Qwen3.8-Flash-Next | int4, group 64; routed experts int3, group 64 | as Qwen4-35B-A3B |
| Inkling 2 Mini | the release's: experts in NVFP4 and MXFP8 | attention, gate and output projections in int8, made at load |
| d1-Omni-2B | bf16, or W8A8 | |
| d1-2B | bf16 | |

Making such a checkpoint is covered by the
[quantizer repository](https://github.com/urakozz/intel-arc-inference-server-quantizer).
