# Kernels

This page is the reference for the engine's GPU kernels: what each family computes, where it runs, the formats it reads
and writes, and the guarantees it gives. It is for readers who integrate, port or audit the kernels. Current speeds are in
the [README](../README.md#performance).

The kernels are OpenCL C in `src/kernels/`, compiled ahead of time with `ocloc` for one card type. The host code that
launches them is in `src/runtime/`. [04-architecture.md](04-architecture.md) describes how the launches form a decode step
and a prompt pass.

**Contents**

- [Terms](#terms)
- [Overview](#overview)
- [Common contracts](#common-contracts), including [the rounding discipline](#rounding-discipline)
- [Decode linears](#decode-linears)
- [Kernels between the linears](#kernels-between-the-linears)
- [Token input and output](#token-input-and-output)
- [`gdn_step`](#gdn_step), the delta-net layer
- [Decode attention](#decode-attention), including M-RoPE and the int8 KV cache
- [Prefill kernels](#prefill-kernels), including [the MoE prompt pass](#the-moe-prompt-pass)
- [Vision tower kernels](#vision-tower-kernels) and [Inkling's vision tower](#inklings-vision-tower)
- [Kernels of the other models](#kernels-of-the-other-models), including
  [d1-Omni-2B's audio encoder](#d1-omni-2bs-audio-encoder)

## Terms

- *Xe-core*: one of the card's 32 compute blocks.
- *Sub-group*: 16 lanes that execute together (SIMD16).
- *Work-group*: a set of sub-groups scheduled together on one Xe-core.
- *SLM*: shared local memory, the scratch memory of one work-group.
- *GRF*: the general register file; a kernel is compiled for 128 or 256 registers a thread.
- *DPAS*: the matrix-engine instruction (dot product accumulate systolic).
- *GEMV / GEMM*: matrix times vector, matrix times matrix.
- *Split-K*: a dot product's long axis cut into slices that different threads sum; the partial sums are added afterwards.
- *GQA*: grouped-query attention, several query heads sharing one key/value head.
- *GDN*: gated delta-net, a linear-attention layer whose memory is a recurrent state of fixed size.
- *RNE*: round to nearest, ties to even; `rne_bf16(x)` below.
- *ulp*: unit in the last place, the distance between adjacent representable numbers.

## Overview

| part | kernels | what they do |
|---|---|---|
| decode linears | `gemm_sm`, `gemm_sm_wide`, `gemm_sm_i8w`, `gemv`, `gemv_i8w`, `gemv_bf16` | int4, int8 and bf16 weights times 1 to 64 rows |
| between the linears | `prep_*` | residual add, RMSNorm, activation, gated head |
| token input and output | `embed_gather`, `argmax_*`, `df_candidate_*` | the token's embedding; the greedy token; the best candidates of a sampled row |
| delta-net | `gdn_step*`, `gdn_ring_commit` | the recurrent layer of a decode step |
| decode attention | `attn_prep`, `attn_verify_dpas`, `attn_decode_v2`, `attn_reduce_v2` and their int8-KV forms | attention over the KV cache |
| prompt pass | `pf_*` | the same layers over a chunk of up to 4,096 rows |
| MoE | `moe.cl`, `pf_moe_*`, `qwen4exp/`, `inkling2/` | routing, experts, block-sparse attention, hyper-connections |
| drafters | `dflash/`, `qwen4exp/q4_mtp.cl` | DFlash 2, DSpine and the MTP heads |
| vision and audio | `vision/`, `lfm3/lfm3_audio_*` | the image towers and the audio encoder |
| two cards | `tp.cl`, `prefill/pf_tp.cl` | the card-to-card sums of tensor parallel |

A binary's name carries the shape it is built for: `_M<rows>`, `_K<inputs>`, `_N<outputs>`, `_S<split-K slices>`,
`_L<weight layout>`, `_D<hidden width>`, `_Q<q>KV<kv>` for attention heads, `_GK<k>V<v>` for delta-net heads, `_KV8` for the
int8 KV cache, `_MR` for M-RoPE and `_ROWS` for a step over several requests.

## Common contracts

- **Replay.** The decode kernels run from command lists that are recorded once and replayed for every token. A kernel has no
  atomics on floating-point data and no data-dependent reduction order, so a replayed list gives the same bits.
- **Row independence.** An output row depends only on its own input row. Every kernel role computes the same bits at every
  row count, whichever binary runs, so a row checked by speculative decoding, or computed beside other requests' rows, has
  the bits of the plain step at the same position. [19-reproducibility.md](19-reproducibility.md) states the guarantees
  and their conditions.
- **No clamping.** An index out of range is reported, not corrected: `embed_gather` writes nothing and sets
  `Control::debug_flag` to `0xDEAD0001`.
- **Alignment.** 2D block reads need a 64-byte aligned base, a width of at least 64 bytes and a pitch that is a multiple of
  16 bytes. The host checks these before a launch.

### Rounding discipline

The reference is PyTorch, which rounds after every operation: a linear's output is bf16, and an elementwise operation
widens to fp32 and rounds its result to bf16. The kernels round at the same points:

- a linear's split-K partials are summed in fp32 and rounded to bf16 once;
- the residual add is `rne_bf16(f32(resid) + f32(branch))`;
- a norm widens its bf16 input to fp32, multiplies by the fp32 weight `1 + w` and rounds to bf16 once;
- sums inside an operation stay in fp32, and their order is fixed by a pairwise tree that the kernel and its host
  reference state identically.

Three rules keep the results reproducible on the host, so that a test can require bit-exact equality:

1. `1.0f / sqrt(x)`, never `rsqrt(x)`, whose accuracy is implementation-defined.
2. A multiply-add is an explicit `fma` or two rounded operations, never left to the compiler's contraction.
3. Every kernel is built with `-cl-fp32-correctly-rounded-divide-sqrt`, the default in `cmake/ocloc.cmake`: OpenCL
   otherwise allows 2.5 ulp on both operations. `-cl-denorms-are-zero` is not allowed.

## Decode linears

All decode linears compute `out[m][n] = Σ_k x[m][k] · w[k][n]` for M rows of bf16 activations. They write fp32 partials
`[S][M][N]`, one per split-K slice, which the next `prep` kernel sums.

| kernel | weights | rows | used for |
|---|---|---|---|
| `gemm_sm` | int4, groups of 64 | 1 to 16 | the int4 linears of every decode and verify step |
| `gemm_sm_wide` | int4, groups of 64 | 32, 64 | the wide verify steps of prompt lookup |
| `gemm_sm_i8w` | int8, one scale per output | 1 to 64 | the int8 `lm_head` and the drafter's int8 linears |
| `gemv` | int4, groups of 64 | 1 to 8 | int4 shapes without a `gemm_sm` build |
| `gemv_i8w` | int8, one scale per output | 1 to 8 | an int8 `lm_head` without a `gemm_sm_i8w` build |
| `gemv_bf16` | bf16 | 1 to 8 | delta-net gates, MoE routers, MTP linears, a bf16 `lm_head` |

`runtime::gemv_kind` (`src/runtime/gemv_kind.h`) picks the kernel for a shape and a row count.

### `gemm_sm` and `gemm_sm_i8w`

`gemm_sm` reads each int4 weight tile once, converts it in registers and multiplies it with all M rows on the matrix
engine. The int4 value is `(q − 8) · scale`, with one fp16 scale per 64 inputs and output column. Each group of 64 inputs
is four DPAS from a zero accumulator, and `acc += group · scale` in fp32. The split-K width and the work-group shape are
set per weight shape in `kernels::kSmallMTuning` and do not depend on M, so row m has the same bits at every M
(`tests/kernels/gemm_sm_test.cc`). The build with `_nx20` in its name applies the RMSNorm to its input in the same launch, with
`prep_norm_finish`'s arithmetic (`tests/kernels/gemm_sm_norm_test.cc`).

`gemm_sm_wide` gives the same rows at 32 and 64. A work-group holds the row chunks that share a weight tile, so the
weights are read from memory once.

`gemm_sm_i8w` reads int8 weights in 256-byte tiles of 16 inputs by 16 outputs and applies the output's fp32 scale once to
the sum.

### `gemv`

`gemv` reads the same bytes and writes the same output layout as `gemm_sm`, one lane per output column. It supports two
weight layouts of the same 4.25 bits per weight:

- layout 0, the checkpoint's own: `qweight[K/8][N]` u32 and `scales[K/64][N]` fp16, mapped without a repack;
- layout 1, tiled: 544-byte blocks of 16 columns by 64 inputs with their 16 scales, repacked at load.

Which layout a tensor takes is part of the model description (`src/model/model_desc.cc`).

### `gemv_i8w`

The int8 `lm_head`. The loader quantises a bf16 head to int8 at load, with one fp32 scale per output column
(`src/loader/lm_head_int8.h`).

### `gemv_bf16`

bf16 weights in tiles of 16 outputs by 8 inputs, stored as `[n_tile][k_octet][8 k][16 n]`. `kernels::gemv_bf16_tiling(N)`
sets the number of columns a work-group owns and the number of sub-groups that split a tile's inputs. The slices are
merged through SLM with a fixed pairwise tree.

## Kernels between the linears

`src/kernels/prep.cl` holds everything between two linears of a decode step.

### `prep_res_fold` and `prep_norm_finish`

The residual add and RMSNorm, in two launches:

```
prep_res_fold      mixer_b     = rne_bf16(Σ_s partials[s][m][k])
                   resid[m][k] = rne_bf16(f32(resid[m][k]) + f32(mixer_b))
                   sumsq[g][m] = Σ_{k in chunk g} f32(resid[m][k])²

prep_norm_finish   rstd        = 1 / sqrt(Σ_g sumsq[g][m] / K + 1e-6)
                   x[m][k]     = rne_bf16(f32(resid[m][k]) · rstd · norm_w[k])
```

The number of chunks `g` is `runtime::DecodeBuffers::kNormGroups` and is part of both binary names.

### `prep_silu_mul`

The MLP activation: `x = rne_bf16(f32(rne_bf16(silu(gate))) · f32(up))`, with `silu(x) = x / (1 + exp(-x))`. The gate and up
columns are interleaved in blocks of 16 ([13-loader.md](13-loader.md)).

### `prep_gated_head`

The output head of the delta-net layer: RMSNorm of each head's output, the norm weight, then the product with
`silu(z)`. The norm weight is used as stored, without the `1 +` of the other norms.

`tests/kernels/prep_test.cc` compares these kernels with a host reference: the residual and norm kernels bit for bit, the
two activations within 2 bf16 ulp, because OpenCL allows `exp` 3 ulp.

## Token input and output

### `embed_gather`

Copies the embedding row of `Control::cur_token[m]` into the residual stream, bf16, without arithmetic. The id is read from
the control block in memory when the kernel runs, which is what lets one recorded list serve every token.

### `argmax`

`argmax_stage1` reduces each block of 1,024 logits to its best (value, index) pair. `argmax_stage2` folds the pairs, writes
`out_token`, sets `cur_token` and advances `pos` in the control block. The larger value wins and an exact tie goes to the
lower id, as in `torch.argmax`. Padding rows of the vocabulary are masked, so an id the tokenizer cannot decode is never
produced. Under tensor parallel, `tp_argmax_stage1` and `tp_argmax_stage2` reduce each card's half, and the host compares
the two results with the same rule.

### Candidates for sampling

`df_candidate_stage1` and `df_candidate_values` (`dflash/df_candidate.cl`) return the best 64 or 128 ids and logits of a
sampled row, best first. The host filters and draws from them ([04-architecture.md](04-architecture.md#sampling)).

## `gdn_step`

One kernel computes the delta-net mixer between its two linears: the depthwise convolution over the last four inputs and
its SiLU, the l2 norm of q and k, the decay and gate, and the update of the recurrent state. Per head h:

```
g      = -exp(A_log[h]) · softplus(a + dt_bias[h])
beta   = sigmoid(b)
S      = S · exp(g)
S[k,v] = S[k,v] + kf[k] · (v[v] − Σ_k S[k,v] · kf[k]) · beta
o[v]   = Σ_k qf[k] · S[k,v]
```

- The state is fp32, one 128 x 128 matrix per head, updated in place. The convolution history is a ring of bf16 rows. Both
  have the layout the prompt pass writes, so decode continues from a chunk without a conversion.
- The two contractions use a fixed tree of 16 bands. `tests/kernels/gdn_ref.h` states the same order, and
  `gdn_step_test` holds the state to a relative error of 1e-5, the output to 1e-3 and the ring bit for bit.
- `gdn_step_defer_M<M>` is the form for speculative decoding. It writes each row's recurrence inputs to a pending buffer
  instead of the state. Accepting j drafts sets a count, and the next launch replays those rows into the state first, so a
  sequence holds one state however many rows it verifies. The 32- and 64-row steps chain four links of this kernel, and
  `gdn_ring_commit` copies the accepted rows into the convolution ring.
- `_ROWS` builds run the rows of several requests, `TREE` builds the rows of a draft tree.

## Decode attention

A full-attention layer runs three kernels:

```
attn_prep           RMSNorm of q and k, RoPE over the first 64 of 256 dims, the output gate;
                    writes K and V into the cache at the row's position
attn_verify_dpas    softmax(q Kᵀ / 16) V over the row's keys, one partial result per block of keys
attn_reduce_v2      merges the blocks in ascending order, then
                    out = rne_bf16(f32(rne_bf16(acc / sum)) · sigmoid(gate))
```

- **Shapes.** Qwen3.8-27B has 24 query heads on 4 key/value heads of 256 dims, and 12 on 2 per card under tensor parallel.
  The bf16 cache is `[pos][kv heads][256]` for K and for V.
- **Causality.** Row m attends to the positions up to and including its own. A position past that bound never enters the
  arithmetic.
- **Softmax.** The online softmax runs in fp32 over blocks of keys in ascending order. A row's blocks depend only on its
  own key count, so its result does not depend on the other rows of the step.
- **Matrix engine.** `attn_verify_dpas` multiplies on DPAS. The queries and the softmax weights are carried as two bf16
  limbs each, about 16 significant bits. `runtime/verify_attn.h` states which form each list binds. `attn_decode_v2` is the
  fp32 vector form with the same partials.
- **RoPE.** The rotation is computed in fp32 from tables the loader computes in double precision, and K is rounded to bf16
  once, when it is stored.

`tests/kernels/attn_test.cc` and `attn_v2_test.cc` hold the norm, the RoPE and the cache bit-exact to the host reference and
the output to 2 bf16 ulp. `tests/kernels/attn_verify_dpas_test.cc` and the `verify_rows_bitwise_*` tests cover the matrix
form and its row independence.

### M-RoPE: the `_MR` twins

With `--vision`, an image token of Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B has three rotary positions: time,
height and width ([03-models.md](03-models.md)). The kernels that apply RoPE are built a second time with `-DMROPE`, and the
name carries `_MR`. `src/kernels/mrope.h` holds the rule that assigns each frequency to one of the three positions.

- The decode and verify forms rotate row p at `p + Control::rope_shift` on all three axes; the shift is set when a request
  carries images.
- The `_ROWS` forms take the shift from the request's own row (`runtime::BatchRow::shift`).
- The prompt-pass forms read a `u32 [rows][3]` table of positions that the host writes beside the chunk's ids.

When the three positions of a token are equal, the output is bit-identical to the plain build. A server started without
`--vision` binds the plain builds and refuses images.

### The int8 KV cache

`--kv-cache int8` stores K and V as int8 with one fp16 scale each per row and head, after an orthogonal rotation that
spreads the values evenly. It takes about half the memory of the bf16 cache. `src/kernels/kv8.cl` holds the writers
(`attn_prep_kv8`), the readers (`attn_decode_v2_kv8`, `attn_reduce_v2_kv8`, `pf_flash_attn_kv8`), and `kv8_widen`, which
widens a layer's cache exactly to bf16 for long prompt chunks. `attn_verify_dpas_kv8` is the matrix-engine form. The
output is rotated back before the gate.

## Prefill kernels

The prompt pass runs the same layers over a chunk of up to 4,096 rows. Sources are in `src/kernels/prefill/`. The row
count is a run-time argument, so one set of binaries serves every chunk width. All launches of a chunk are on one
command list in order, a barrier between two launches, without host waits. The walk is in `src/runtime/prefill/`, and
`B70_PREFILL_PROFILE=1` prints the time of each phase.

| kernels | what they compute |
|---|---|
| `pf_embed_gather`, `pf_res_fold`, `pf_norm_finish`, `pf_res_norm`, `pf_silu_mul`, `pf_gated_head`, `pf_ab_proj` | the decode kernels' arithmetic over a chunk's rows |
| `pf_dequant_slab` + `pf_gemm` | an int4 linear: 1,024 columns at a time converted to bf16, then multiplied on the matrix engine |
| `pf_gemm_small`, `pf_gemm_q4` | the same linear for short chunks; `pf_gemm_q4` converts the int4 weights in registers |
| `pf_quant_had`, `pf_requant_rot`, `pf_colmax_rot`, `pf_gemm_i8` | the int8 linears of `--prefill-backend l0-int8` ([16-int8-prefill.md](16-int8-prefill.md)) |
| `pf_attn_prep*` | `attn_prep` over a chunk |
| `pf_flash_attn*`, `pf_flash_merge` | the attention of a chunk over all earlier keys |
| `pf_attn_gate` | the output gate |
| `pf_gdn_*` | the delta-net layer over a chunk |

### `pf_gemm`

`C[l][m][n] = Σ_k A[l][m][k] · B[l][k][n]`, bf16 operands and an fp32 result, one 256 x 256 output tile per work-group. The
leading dimensions and the batch index `l` are arguments. The host pads rows and columns to 256 and K to 32; the padding is
computed and never read. `_T0` reads B as `[K][N]` and `_T1` as `[N][K]`. The `_SILU` build applies the MLP activation to
the interleaved gate and up columns and stores bf16.

`pf_gemm_small` (up to 1,024 rows) and `pf_gemm_q4` (up to 384 rows) give the same bits as the slab form, so the choice
between them affects speed only.

### `pf_attn_prep` and `pf_flash_attn`

`pf_attn_prep` writes the chunk's K and V into the cache and its rotated queries as bf16. `pf_flash_attn` computes the whole
attention of a layer in one launch: scores and the product with V on DPAS, the online softmax in fp32, and the weights
rounded to bf16. The `_pair` build gives the same bits for whole chunks, and the `_split` build with `pf_flash_merge`
spreads a short chunk over spans of 2,048 keys. A row's softmax folds at the same absolute key positions in every form, so
its bits do not depend on the chunk it is read in.

### `pf_gdn_*`

The delta rule over a chunk, computed 64 positions at a time in block form: convolution, l2 norm, gates, the triangular
solve inside each sub-chunk, then the sequential update of the state. The state stays in fp32, and its products on the
matrix engine use two bf16 limbs. `gdn_state` and the convolution ring are left exactly where `gdn_step` continues.
`pf_gdn_front` and `pf_gdn_intra` are the combined forms that the MoE models use.

### The MoE prompt pass

The routed expert block of a chunk (`src/kernels/prefill/pf_moe*.cl`):

1. **Route.** The router and the shared expert's gate run as one GEMM, then the top-k per token.
2. **Sort.** `pf_moe_sort_mw` groups the routed rows by expert on the card and writes the tile table of the next launch.
3. **Experts.** `pf_moe_q4gemm` runs every expert's tiles in one launch and reads the int4 expert weights directly. Gate and
   up take the SiLU in the same launch.
4. **Combine.** Each token's expert outputs are summed with their routing weights and added to the shared expert's.

`pf_moe_w4a8` and `pf_moe_i8` are the expert GEMMs of the int8 prompt pass.

## Vision tower kernels

`src/kernels/vision/` holds the image encoder's kernels, run by `runtime::vision::VisionTower` (`src/runtime/vision/`).
Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B share one design: 27 transformer blocks of width 1,152 with 16 heads of
72, and a merger that turns every four patches into one feature of the text model's width (5,120, 2,560 and 2,048). The
tower runs once per image, in bf16, on card 0, with its own command lists; images are encoded one at a time while other
requests keep decoding. Its linears are `pf_gemm` ([13-loader.md](13-loader.md#the-vision-towers-weights) gives the weight
layout).

| step of a block | kernels | rounds to bf16 |
|---|---|---|
| norm 1 | `vis_ln` | the output |
| q, k, v | `pf_gemm`, `vis_qkv` | the linear's output; q and k after the rotation |
| attention | `vis_flash_attn` | the softmax weights; the output |
| projection | `pf_gemm`, `vis_epi` (residual) | the linear's output; the sum |
| norm 2 | `vis_ln` | the output |
| MLP | `pf_gemm`, `vis_epi` (GELU), `pf_gemm`, `vis_epi` (residual) | each linear's output; the activation; the sum |

- `vis_embed_pos` adds the bias and the learned position embedding, a 48 x 48 table resampled bilinearly to the image's
  grid, to the patch embedding.
- `vis_ln` is LayerNorm with weight and bias, eps 1e-6, computed in fp32 and rounded once.
- `vis_qkv` adds the bias, applies the two-axis RoPE to q and k, and stores `[q, k, v][head][patch][72]`.
- `vis_epi` is the end of a linear in six builds: bias only, residual, tanh GELU, exact GELU, layer-scaled residual, and
  bias with SiLU.

### `vis_attn`

Attention over the patches of one frame, without a mask, in fp32 everywhere but the output, and in portable OpenCL C. It is
the reference that `vis_flash_attn` is tested against (`tests/runtime/vis_flash_attn_test.cc`).

### `vis_flash_attn`

The same attention on the matrix engine, with the same arguments and layout, one launch a frame. Scores, softmax and sums
are fp32; the softmax weights are rounded to bf16 as the operand of the product with V, as PyTorch's bf16 attention does.
Rows past the end of the frame are never read. `HD` sets the head size (72 by default, a multiple of 8).

### Accuracy

`tests/runtime/qwen4_vision_test.cc` compares the tower's features with the model's own code run in fp32
(`tools/oracle/qwen4_vision_ref.py`). On Qwen4-35B-A3B the mean cosine is 0.9996 on an 8 x 12 patch grid and 0.9974 on a
1,440 x 900 screenshot; the model's own bf16 run differs from fp32 by a similar amount. Encoding the screenshot (5,040
patches) takes 140 ms. A second encode of the same image is bit-identical.

## Inkling's vision tower

`runtime::vision::InklingTower` runs Inkling 2 Mini's encoder: 23 blocks of width 1,024 with 16 heads of 64, a layer scale
after each branch, a class token, and a projector of two linears (4,096 to 4,096 to 2,304). An image is padded to whole
tiles of 40 x 40 pixels without resizing, and each tile is one image token: 1,920 x 1,080 is 48 x 27 = 1,296 tokens. The
kernels are the sources above built with other defines (`src/kernels/vision/CMakeLists.txt`):

| | Qwen towers | Inkling 2 Mini | kernel |
|---|---|---|---|
| width, heads, norm eps | 1,152, 16 x 72, 1e-6 | 1,024, 16 x 64, 1e-5 | `vis_ln_1024` |
| rows | the patches | the class token, then the patches | |
| position table | 48 x 48, `align_corners=True` | 32 x 32, `align_corners=False` | `vis_embed_pos_halfpix` |
| RoPE | half rotation, row angles first | interleaved pairs, column angles first, positions from 1 | `vis_qkv_pairs` |
| residual | `y + h` | `y + bf16(gamma · h)` | `vis_epi_resid_scaled` |
| MLP activation | tanh GELU | exact GELU | `vis_epi_gelu_erf` |
| after the blocks | LayerNorm and the merger | the projector, without bias | `vis_epi_gelu_erf`, `vis_epi_bias` |

### `vis_flash_attn_hd64`

`vis_flash_attn` built for heads of 64. The whole image with its class token is one segment, so a layer is one launch.
`vis_attn_hd64` is its fp32 reference.

`tests/runtime/inkling_vision_test.cc` compares the tower with `tools/oracle/inkling2_vision_ref.py`. The features' mean
cosine to the fp32 run is 0.9998 on an 8-token image and 0.9994 or higher on 78-token pages.

## Kernels of the other models

The other models use the kernels above wherever they have the same layer, at their own widths. Their own kernels are:

| where | what |
|---|---|
| `moe.cl` | the mixture-of-experts block of a decode step: route, gate and up, down |
| `qwen4exp/` | Qwen3.8-Flash-Next and Qwen4-35B-A3B (below) |
| `inkling2/` | Inkling 2 Mini: the fp32 residual and depth mix, the rows into the attention cache, the int8 prompt linears, the drafter's inputs |
| `dflash/` | the DFlash 2 and DSpine drafters: attention over the context ring, the candidate lists, the selector walk and DSpine's code bridge |
| `lfm3/`, `kolibri/` | d1-Omni-2B and d1-2B: the short convolution, the attention prep and windowed attention, the norms, and the audio encoder ([below](#d1-omni-2bs-audio-encoder)) |
| `tp.cl`, `prefill/pf_tp.cl` | tensor parallel: the sum after each split linear by writes into the other card's memory, and each card's half of the argmax |
| `noop.cl`, `ctrl_read.cl`, `bw_sum.cl` | measurement helpers: launch cost, a control-block read, read bandwidth |

### Flash-Next and Qwen4-35B-A3B

Both models have a residual of 4 hyper-connection streams, delta-net layers beside block-sparse attention layers, an expert
MLP with a shared expert, per-layer n-gram embeddings and an MTP head. Shapes are defines in the binary's name:
Qwen4-35B-A3B has 256 experts of width 512 and 16 query heads on 2 key/value heads, Flash-Next 512 experts of width 640 and
24 on 2. The delta-net layers run `gdn_step` and `pf_gdn_*`.

| source | what it does |
|---|---|
| `q4_hc.cl` | the hyper-connections: combine and grouped norm, the down projection and the up-mix, with int8 weights |
| `q4_qsa.cl` | the attention indexer: rotated int4 queries and compressed keys, the block scores, and the choice of the best 512 blocks plus the open one |
| `q4_qsa_attn.cl` | decode attention over the chosen blocks, slices merged in ascending order |
| `q4_pf_attn.cl` | the prompt pass's attention, each row over its own blocks |
| `q4_moe.cl`, `q4_moe_union.cl` | the routing (exact ties to the lower id) and the expert block; the union form reads each distinct expert once for all rows that chose it, with the same bits |
| `q4_pf_moe.cl` | the routed experts over a prompt chunk |
| `q4_ple.cl`, `q4_pf_ple.cl` | the n-gram embedding: the gather from the int8 table and the block with its convolution ring |
| `q4_mtp.cl` | the MTP head's fusion of the embedding and the hidden state |
| `q4_expert_check.cl` | the integrity check of the expert blocks after loading |

### d1-Omni-2B's audio encoder

`runtime::lfm3::AudioEncoder` (`src/runtime/lfm3/audio_encoder.h`) turns a clip's log-mel features into the rows of its
`<|audio|>` run, in bf16 under both prompt backends. Its linears are `pf_gemm`. Every other kernel is bit-identical to its
host reference in `lfm3_kernels_test`.

| step | kernels |
|---|---|
| downsampler, 3 x 3 convolutions with stride 2 | `lfm3_audio_conv_in_C256`, `lfm3_audio_conv_dw_C256` |
| downsampler, 1 x 1 convolutions and the output linear | `pf_gemm`, `vis_epi_bias_silu`, `vis_epi_bias` |
| residual and norm | `pf_res_fold`, `lfm3_audio_norm` |
| convolution layer | `pf_gemm`, `lfm3_short_conv_D768_T3`, `pf_gemm` |
| attention layer, a causal window of 32 keys | `pf_gemm`, `lfm3_audio_attn_prep`, `lfm3_audio_flash_attn`, `pf_gemm` |
| MLP | `pf_gemm` with the SiLU, `pf_gemm` |
| projector | `lfm3_audio_ln_D768`, `pf_gemm`, `vis_epi_gelu_erf`, `pf_gemm`, `vis_epi_bias` |

The downsampler runs 256 output rows (2,048 frames) at a time, and each chunk carries the frames its first row needs, so
the result does not depend on the chunking.

### Muse Glimmer 1.5 (`muse/`)

Muse Glimmer 1.5 adds `GEMV_FQ4` (with `FQ4_SIGNED=1` and `GEMV_NCOL=2` on wide N) to `src/kernels/gemv.cl` and
`RASTER_G=8` to `src/kernels/prefill/pf_gemm.cl`, both gated behind `#if` defines so existing models' preprocessed
source and compiled binaries are byte-identical. Its model-specific kernels live under `src/kernels/muse/`:

| source | what it does |
|---|---|
| `gemv.cl` (`GEMV_FQ4=1`, `FQ4_SIGNED=1`, `GEMV_NCOL=2`) | Decode GEMV over layout-0 group-256 `fractional_q4` weights: exact `bf16((q + o) * s)` in registers (`intel_convert_bfloat16_as_ushort`), 2D block reads (`GEMV_BLOCK2D=8`), `GEMV_AHEAD=2/4`, and `GEMV_NCOL=2` on `gate\|up` and `lm_head` (528-565 GB/s across all five Muse shapes). |
| `muse/muse_prep.cl` | Every op between linears in decode (`M=1..16`) and prefill (`M=4096`): normed int4 embedding, sandwich centred norms (`1 + w`, `1e-5` / `1e-8`), per-token int8 activation quantization (both bf16 `QUANT_ROW` and vectorized 4-wide `OUT_I8=1` for `l0-int8`), q/k weightless norm + 3.87 scale + half-split RoPE (sliding) or 4-bit interleaved K/V pack (global), LUT-based sigmoid gate and SwiGLU, 3-phase multi-WG decode post-add (`ns=1` fast path, 0.93 ms across 104 sites) and single-WG vectorized `muse_swiglu_q_sg` (`WG=1024`, 0.27-0.42 ms across `M=1..16`), soft-capped fp32 head, `muse_dequant`, and `muse_kv_widen` (one-pass 4-bit to bf16 global K/V widener). The `_PG2048` builds write and read the global cache through the KV pool's page table |
| `muse/muse_attn.cl` | Decode attention at 32 query / 2 KV heads (GQA 16, head dim 128, `grid.z = M` row-parallel): 34-block split-KV over the 8,192-row bf16 sliding ring (`WINDOW=2048`) and split-KV in up to 128 blocks of at least 128 keys over packed 4-bit global K/V (`WINDOW=0`, `TGT=128`), with fp32 online softmax (first-tile rescale skip), single-WG fused `muse_attn_reduce_gate_q` (32 SGs = 32 Q heads, zero-SLM broadcast weights, direct int8 quant) |
| `muse/muse_pf_attn.cl` | Prompt-pass flash attention (PAIR RB=2, 2 SGs/row, KT=64, heavy-first causal triangle dispatch): fp32 `exp2` + hi/lo bf16 P, one binary for `l0` and `l0-int8`, zero register spills |
| `muse/muse_pf_gemm.cl` | Direct on-the-fly `fractional_q4` prefill GEMM for short chunks (`C <= 448` on one card, `C <= 320` on two, zero dequant, zero bf16 weight scratch), bitwise the `muse_dequant + pf_gemm_T0_B16_RG8` path |
| `muse/muse_pf_gemm_w4a8.cl` | Native group-256 W4A8 prefill GEMM (`--prefill-backend l0-int8`) using Battlemage `i8 x s4 k32` XMX DPAS on pre-flipped signed `fractional_q4` nibbles, `RASTER_G=8` L2 tiling, int32 group accumulation and fp32 group-256 rescale (`accf += xsum * ((o + 8) * s) + acci * s`), zero dequant, zero spills |
| `muse/muse_sm_fq4.cl` | Small-M (`M = 1..16`) XMX bf16 DPAS `fractional_q4` g256 (`AHEAD=2` 128-K pair loop, `as_uint((ushort2))` / `ushort16` pack, `FQ_KS=3` on `q|k|v|g` and `FQ_KS=4` on all other linears, `M8`/`M16` split, 128 GRF, 0 spills, 566 GB/s at `M=1` / 501 GB/s at `M=16`) and bf16 (`BF_KS=4`) GEMMs shared by Muse decode/verify (`M=1,2,4,8,16` bitwise row-independent) and the DFlash 2 drafter |
| `muse/muse_df_embed.cl` | DFlash 2 anchor raw `fractional_q4` embedding gather + mask row fill, target residual tap scatter (`[1, 13, 25, 37, 49]`), and fp32-to-bf16 / bf16-to-fp32 helpers (128 GRF, 0 spills) |
| `dflash/df_select.cl` (`MAXR=15`) | Shared DFlash 2 selector kernel extended under `#if MAXR > 8 && !defined(DSPINE)` for 16-row blocks (0 spills; existing `MAXR <= 8` binaries unchanged) |
| `vision/vis_muse.cl` | Muse Glimmer 1.5's vision tower, the kernels of its own: `int4_affine` and `int8_symmetric` gs=32 dequant, the patch embedding's interpolated position rows, the gather into window order and back, q, k and v with their biases and 2D RoPE, the 2x2 spatial merge and the weightless RMSNorm of the image tokens. Its LayerNorm (`vis_ln.cl`, `HIDDEN=1536`, eps 1e-5), GELU (`vis_epi.cl`) and window or full attention (`vis_flash_attn.cl`, 96 per head) are the towers' shared kernels |
