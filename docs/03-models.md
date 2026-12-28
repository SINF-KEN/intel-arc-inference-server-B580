# Supported models

This page describes the architecture of each supported model, and Qwen3.8-27B's layer math and memory use in detail. How
to run each model, with its limits and options, is in [17-running-models.md](17-running-models.md).

| Model | Type | Layers | Hidden size | Attention | MLP | Trained context |
|---|---|---|---:|---|---|---:|
| Qwen4-35B-A3B | mixture of experts | 40: 30 gated delta-net, 10 sparse attention | 2,048 | 16 query, 2 KV heads of 256 | 256 experts of width 512, 8 per token, plus a shared expert | 1,048,576 |
| Qwen3.8-Flash-Next | mixture of experts | 48: 36 gated delta-net, 12 sparse attention | 2,560 | 24 query, 2 KV heads of 256 | 512 experts of width 640, 10 per token, plus a shared expert | 262,144 |
| Qwen3.8-27B | dense | 64: 48 gated delta-net, 16 full attention | 5,120 | 24 query, 4 KV heads of 256 | dense, width 17,408 | 262,144 |
| Inkling 2 Mini | looped mixture of experts | 24, run as 48 visits: 20 sliding-window (1,024 tokens), 4 full attention | 2,304 | 24 query, 8 KV heads of 128 | 128 experts of width 1,152, 8 per token | 1,048,576 |
| Muse Glimmer 1.5 | dense | 52: 39 sliding-window (2,048 tokens), 13 full attention | 6,656 | 32 query, 2 KV heads of 128 | dense, width 19,968 | 1,048,576 |
| d1-Omni-2B, d1-2B | dense, one pass per request | 24: short convolutions, full attention, sliding-window attention (256 tokens) | 2,048 | 16 query, 4 KV heads of 128 | dense | 65,536 |

- A **gated delta-net (GDN)** layer is linear attention with a state of fixed size, so its memory does not grow with the
  context.
- **Sparse attention (QSA)** keeps a small index of the context and reads only the blocks of the KV cache each query
  selects.
- **Hyper-connections** (Qwen4-35B-A3B and Qwen3.8-Flash-Next) carry four residual streams between layers in place of
  one.
- The **n-gram embedding table** (the same two models) adds an embedding of the last tokens at one layer. It is 20.8 GB
  for Qwen4-35B-A3B and 51.8 GB for Qwen3.8-Flash-Next, and stays on the model's drive or in host memory.
- **Inkling 2 Mini** runs layers 6 to 17 three times, the later passes steered by loop controllers.
- **Muse Glimmer 1.5** runs the release's trained quantisation: int4 weights, int8 activations into every linear, and
  a 4-bit KV cache on its full-attention layers ([Muse Glimmer 1.5](#muse-glimmer-15) below).
- **d1** reads a prompt once and returns the rows the client asks for. It does not generate text.

## Qwen3.8-27B

### The checkpoint

`urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ`: int4 weights in GPTQ packing, symmetric, group 64. The output head and
the MTP head are bf16 in the file.

```
model_type              qwen3_5         architectures  Qwen3_5ForConditionalGeneration
num_hidden_layers       64
hidden_size             5120
intermediate_size       17408           dense MLP
vocab_size              248320          lm_head rows; the tokenizer has 248077
head_dim                256
num_attention_heads     24
num_key_value_heads     4               GQA 6:1
full_attention_interval 4
attn_output_gate        true            q_proj emits q and a gate: N = 2 x 24 x 256 = 12288
tie_word_embeddings     false
mtp_num_hidden_layers   1
max_position_embeddings 262144
rms_norm_eps            1e-6
dtype                   float16         every unquantised tensor is stored in BF16

linear_num_key_heads    16
linear_num_value_heads  48
linear_key_head_dim     128
linear_value_head_dim   128
linear_conv_kernel_dim  4
```

The layers repeat `[LA, LA, LA, FA] x 16`, with full attention (FA) at layers 3, 7, 11, …, 63 and linear attention (LA)
at the other 48. The linear-attention layers are GDN layers: each keeps a state matrix of fixed size that every token
updates. The full-attention layers are softmax attention with GQA (grouped-query attention: 24 query heads share 4
key/value heads).

### Tensors per layer

A GDN layer (layer 0, for example), K to N:

| Tensor | Shape / role | Bytes |
|---|---|---|
| `linear_attn.in_proj_qkv` | 5120 → 10240 = q 16x128 ‖ k 16x128 ‖ v 48x128, int4 | 26.2 MB + 1.6 MB scales |
| `linear_attn.in_proj_z` | 5120 → 6144 (output gate), int4 | 15.7 + 1.0 |
| `linear_attn.in_proj_a`, `in_proj_b` | 5120 → 48 each, bf16 (decay and beta per value head) | 0.5 + 0.5 |
| `linear_attn.conv1d.weight` | `[10240, 1, 4]` bf16, depthwise, 4 taps, over qkv | 0.08 |
| `linear_attn.A_log`, `dt_bias` | `[48]` each | - |
| `linear_attn.norm.weight` | `[128]`, gated RMSNorm per value head | - |
| `linear_attn.out_proj` | 6144 → 5120, int4 | 15.7 + 1.0 |
| `mlp.gate_proj`, `up_proj` | 5120 → 17408 each, int4 | 44.6 + 2.8 each |
| `mlp.down_proj` | 17408 → 5120, int4 | 44.6 + 2.8 |
| `input_layernorm`, `post_attention_layernorm` | `[5120]` | - |

That is about 204 MB per GDN layer, 9.8 GB for the 48.

A full-attention layer (layer 3, for example):

| Tensor | Shape / role | Bytes |
|---|---|---|
| `self_attn.q_proj` | 5120 → 12288 = 24 heads x 256 x (q ‖ gate), int4 | 31.5 + 2.0 |
| `self_attn.k_proj`, `v_proj` | 5120 → 1024 = 4 x 256 each, int4 | 2.6 + 0.2 each |
| `self_attn.q_norm`, `k_norm` | `[256]`, per-head RMSNorm before RoPE | - |
| `self_attn.o_proj` | 6144 → 5120, int4 | 15.7 + 1.0 |
| `mlp.*` | as above | 133.7 + 8.4 |

That is about 198 MB per full-attention layer, 3.2 GB for the 16.

At the top level, `embed_tokens` and `lm_head.weight` are BF16 `[248320, 5120]`, 2.54 GB each. One row of the embedding
is read per token, and the whole head.

The MTP head (multi-token prediction, a small extra layer that drafts the next tokens) is bf16, 0.85 GB: `mtp.fc`
`[5120, 10240]`, `pre_fc_norm_embedding`, `pre_fc_norm_hidden`, one transformer layer at the main model's shapes, and
`mtp.norm`. It shares `embed_tokens` and `lm_head` with the main model. It is loaded with `--spec mtp`, and with
`--spec auto` when the DFlash 2 drafter is not in the cache.

### Layer math

The math is that of `transformers` 5.15, `models/qwen3_5/modeling_qwen3_5.py`. The kernels and the CPU reference
([14-golden-gate.md](14-golden-gate.md)) both implement it. `x` is one token's hidden vector, `⊙` is elementwise
multiplication, and all norms run in fp32.

**RMSNorm is Gemma-style `(1 + w)`.** `Qwen3_5RMSNorm` (used for `input_layernorm`, `post_attention_layernorm`,
the final `norm`, `q_norm` and `k_norm`) computes `x · rsqrt(mean(x²) + 1e-6) ⊙ (1 + w)`. The `+1` is not in the
weights. The loader adds it and stores `1 + w` as fp32, the precision of the reference's product
([13-loader.md](13-loader.md)). `Qwen3_5RMSNormGated`, the GDN output norm, is plain `w` with no `+1`, and
multiplies by `silu(z)` after normalising.

**Decoder layer.** `x += mixer(norm₁(x)); x += mlp(norm₂(x))`, where `mlp(h) = W_down · (silu(W_gate h) ⊙ W_up h)`.
The mixer is GDN or full attention, depending on the layer.

**GDN layer** (`Qwen3_5GatedDeltaNet.forward`, decode path):

```
qkv  = W_qkv h                       # 10240 = q 16x128 | k 16x128 | v 48x128
z    = W_z   h                       # 6144  = 48x128
b, a = W_b h, W_a h                  # 48 each, bf16 weights
qkv  = silu(conv1d_4tap(qkv))        # depthwise over the last 4 tokens; state = previous 3; no bias
β    = sigmoid(b)                    # [48]
g    = -exp(A_log) ⊙ softplus(a + dt_bias)      # [48], fp32
q, k = repeat_interleave(q, 3), repeat_interleave(k, 3)   # v-head h uses k-head h // 3
q, k = l2norm(q), l2norm(k)          # per head, eps 1e-6;  q *= 1/sqrt(128)
per v-head h, state S_h in fp32[128 k x 128 v]:
  S_h  = S_h · exp(g_h)
  kv   = kᵀ S_h                      # [128 v]
  Δ    = (v - kv) ⊙ β_h
  S_h += k ⊗ Δ                       # rank-1 update
  o_h  = qᵀ S_h                      # [128 v]
o    = RMSNormGated(o, z)            # per head: w ⊙ (o · rsqrt(mean(o²)+eps)) ⊙ silu(z)
out  = W_out · o                     # 6144 → 5120
```

The recurrence is 48 independent 128x128 fp32 state updates per layer, 3 MB read and written. The prompt pass uses the
chunked form, which processes many tokens at once with matrix multiplies.

**Full-attention layer** (`Qwen3_5Attention.forward`):

```
qg = W_q h   viewed as 24 heads x [q 256 | gate 256]   # per-head interleaved, NOT two halves
k  = W_k h   →  4 x 256 ;  v = W_v h  →  4 x 256
q, k = RMSNorm_{1+w}(q), RMSNorm_{1+w}(k)                # over 256, per head
RoPE on the first 64 dims only (partial_rotary_factor 0.25), θ = 1e7,
  inv_freq_i = θ^(-2i/64), i < 32; rotate_half over the 64-slice (non-interleaved halves);
  dims 64..255 pass through
GQA 6:1: q-head j reads kv-head j // 6 ;  scores = q·k / sqrt(256) ; softmax in fp32
attn = softmax(scores) · v  →  24 x 256 = 6144
attn = attn ⊙ sigmoid(gate)                            # gate is 6144, head-major
out  = W_o · attn                                      # 6144 → 5120
```

RoPE (rotary position embedding) encodes each token's position by rotating pairs of query and key dimensions.
`rope_parameters` carries interleaved mRoPE (`mrope_section [11, 11, 10]`), a form with one position stream each for
time, height and width. A text token has the same position in all three, which makes it plain RoPE. The loader
precomputes `cos/sin[max_model_len, 64]` once.

**Head.** `logits = W_lm · RMSNorm_{1+w}(x)`. `lm_head` is a separate tensor (`tie_word_embeddings: false`), and only
the last token's logits are computed.

**State per request.** Per GDN layer, a convolution window `[10240 x 3]` in bf16 and `S[48 x 128 x 128]` in fp32; per
full-attention layer, the KV cache `[context x 4 x 256]` for keys and for values.

### Image positions

The vision tower of Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B is the same; only the output width of its merger
follows the model. The three models use interleaved mRoPE over 32 frequencies (`theta 1e7`,
`partial_rotary_factor 0.25`). Frequency `i` takes its angle from the height stream when `i % 3 == 1 and i < 33`, from the
width stream when `i % 3 == 2 and i < 30`, and from the time stream otherwise.

An image token at merged-grid row `r`, column `c`, after `s` positions, sits at `(s, s + r, s + c)`. Text after an image
continues at `s + max(rows, cols)`. Everything outside the rotary embedding keeps the plain index: the KV cache, the GDN
layers and the n-gram table, which sees the pad id. The drafters keep the plain index too; the model verifies what they
propose.

### Memory

The checkpoint holds 2,399 tensors in 6 files, 20.03 GB:

| Group | Tensors | GB |
|---|---|---|
| `model.language_model.*.qweight` (int4) | 400 | 12.163 |
| `model.language_model.*.scales` (f16, g64) | 400 | 0.760 |
| `model.language_model.*.qzeros` | 400 | 0.190, not loaded |
| `model.language_model.*.g_idx` | 400 | 0.012, not loaded |
| norms, conv1d, A_log, dt_bias, in_proj_a/b (bf16) | 449 | 0.052 |
| `lm_head.weight` (bf16) | 1 | 2.543 |
| `embed_tokens` (bf16, gathered) | 1 | 2.543 |
| `mtp.*` (bf16) | 15 | 0.849 |
| `model.visual.*`, loaded with `--vision on` | 333 | 0.921 |

The weights read per decoded token are 15.52 GB with the bf16 output head and 14.27 GB with the int8 head the engine
makes at load (1.27 GB). `python3 tools/probe/checkpoint_bytes.py <snapshot>` prints this accounting for a checkpoint from
its headers.

The KV cache takes 64 KiB per token of context in bf16: 1.07 GB at 16k. `--kv-cache int8` takes about half. The GDN
layers' state is 150 MB per request, whatever its length.

### Tokenizer

`Qwen2Tokenizer`, a byte-level BPE with 248,044 base and 33 added tokens. `lm_head` is padded to 248,320 rows, and the
sampler never returns an id at or above 248,077. `eos_token_id` is the list `[248046, 248044]`, that is `<|im_end|>` and
`<|endoftext|>`. The chat template and tools are described in
[11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md).

## Muse Glimmer 1.5

`meta-models/Muse-Glimmer-1.5-30B-INT4` (`model_type: muse_glimmer`, `architectures: MuseGlimmerForConditionalGeneration`,
revision `a40eef960bfbb0afd41ced4ba1fc168f46d968bf`): a dense 30B hybrid sliding/global text model with a 50-layer
vision tower. Every architecture fact below was verified against the checkpoint's `config.json`, `generation_config.json`,
`packed_quant_config.json`, `qat_quantization_spec.json`, `tokenizer.json` and `chat_template.jinja`, and pinned against
`transformers==5.27.1` (`transformers/models/muse_glimmer/configuration_muse_glimmer.py` and
`modeling_muse_glimmer.py`).

### Config and arithmetic (pinned to `transformers==5.27.1`)

```
model_type              muse_glimmer        configuration_muse_glimmer.py:80
num_hidden_layers       52                  39 sliding_attention + 13 full_attention ([s,s,s,f] x 13)
hidden_size             6656
intermediate_size       19968               dense SwiGLU MLP (no MoE)
vocab_size              202048              embed_tokens and lm_head untied (tie_word_embeddings: false)
head_dim                128
num_attention_heads     32
num_key_value_heads     2                   GQA 16:1
sliding_window          2048                2,048 keys inclusive of query (configuration_muse_glimmer.py:134)
max_position_embeddings 1048576             1M trained context
rms_norm_eps            1e-5                input / pre_feedforward / qk / embedding / final norms (line 125)
post_norm_eps           1e-8                post_attention / post_feedforward norms (line 141)
qk_scale_factor         3.87                applied to q after weightless RMSNorm (line 139)
output_multiplier       0.19611613513818404 1 / sqrt(26) on logits before softcap (line 140)
final_logit_softcapping 20.0                20 * tanh(logits * output_multiplier / 20) (line 136)
layer_rope_theta        500000.0 (sliding) / null (global: NoPE) (lines 142, 156-157)
```

Each block's arithmetic and source lines in `modeling_muse_glimmer.py`:

- **Embedding (`MuseGlimmerTextNormedEmbedding`, L415-426):** int4 `embed_tokens` lookup dequantised to bf16, followed
  by a weightless RMSNorm (`rms_norm_eps = 1e-5`) and cast to bf16.
- **Sandwich norms (`MuseGlimmerTextDecoderLayer`, L357-360; `MuseGlimmerTextCenteredRMSNorm`, L109-128):** four per
  layer (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`), all
  zero-centred with gain `1.0 + weight.float()` (L122). Pre-norms use `rms_norm_eps = 1e-5`; post-norms use
  `post_norm_eps = 1e-8`. Residual addition occurs in bf16 after each post-norm.
- **Final norm (`MuseGlimmerTextModel.norm`, L444; `MuseGlimmerRMSNorm`, L88-108):** plain weight `w` (NOT `1 + w`),
  `rms_norm_eps = 1e-5`.
- **Attention (`MuseGlimmerTextAttention`, L262-349):** `q_proj` (`32 x 128 = 4,096`), `k_proj` (`256`), `v_proj`
  (`256`), and per-channel `gate_proj` (`4,096`, L297). Weightless RMSNorm (`1e-5`) on every q and k head (L298), then
  `q = q * 3.87` (L299, L317). Sliding layers apply half-split `rotate_half` RoPE on all 128 dims after q/k norm with
  `theta = 500000.0` (L191, L219-220, L499-500) and a causal window of 2,048 keys including the query (`k in [pos -
  2047, pos]`, L340, L489); the 13 global layers (`l % 4 == 3`) use NoPE (no rotary embedding) and attend to all prior
  keys `[0, pos]`. Attention scores scale by `1 / sqrt(128)`. Before `o_proj`, the attention output is gated
  element-wise by `sigmoid(gate_proj(x))` (L345).
- **MLP (`MuseGlimmerTextMLP`, L129-144):** SwiGLU, `down_proj(silu(gate_proj(x)) * up_proj(x))` with
  `intermediate_size = 19,968`.
- **LM head and softcap (`MuseGlimmerForConditionalGeneration`, L1158-1163):** int4 `lm_head` (`6,656 -> 202,048`),
  then `logits = 20.0 * tanh((logits * 0.19611613513818404) / 20.0)` in fp32.

### Weights, vision formats and BF16 cross-check

From `packed_quant_config.json` and `model.safetensors.index.json` (2,772 total tensors across 4 shards: 1,463 language
model tensors in shards 1-3, 1,309 vision tensors in shard 4):

- **Language model (`fractional_q4`, 418 modules):** `embed_tokens`, `lm_head`, and all 8 linears per layer
  (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `o_proj`, `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) are packed as
  `weight_packed` (`uint8 [N, K/2]`, low nibble = even column, high nibble = odd column), `weight_scale` (`float16 [N,
  K/256]`) and `weight_offset` (`float16 [N, K/256]`, fractional zero point). Exact dequantisation:
  `bf16(((q.float() + offset.float()) * scale.float()))` per 256-element group along `K`. `q_proj` and `k_proj` rows
  (and their scale/offset rows) are stored in Hugging Face half-split (`rotate_half`) order. All 209 language-model
  norm weights are stored unquantised in bf16.
- **Vision tower (shard 4, 1,309 tensors):** 50-layer ViT (`hidden_size = 1536`, `intermediate_size = 8960`, 16 heads,
  patch 14x14, 2x2 spatial merge -> `vision_adapter` -> `vision_projection` to 6,656): 200 modules (`q_proj`, `k_proj`,
  `proj`, `fc1`) in `int4_affine` (`group_size = 32`, `weight_packed` + `weight_scale` + `weight_min`,
  `bf16(q * scale + min)`) and 100 modules (`v_proj`, `fc2`) in `int8_symmetric` (`group_size = 32`, `weight` int8 +
  `weight_scale` fp16).
- **Cross-check against the BF16 release (`meta-models/Muse-Glimmer-1.5-30B`, rev `4bc2b405`):** comparing all 627
  language-model tensors (`tools/oracle/muse_ref.py weights`) shows 0/627 byte-exact tensors: the BF16 release is the
  pre-QAT continuous checkpoint, whereas `Muse-Glimmer-1.5-30B-INT4` is QAT-trained from it (unquantised norms match to
  cos 0.999999 / max abs 0.03125; quantized linears match within ~0.5 step, worst cos 0.977729 on
  `layers.51.self_attn.v_proj`). Both checkpoints pass `muse_ref.py hfcheck` bitwise against `transformers==5.27.1`.

- **DFlash 2 drafter (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`):** 5-layer QAT `fractional_q4` g256 drafter
  (1.75 GB on disk, ~1.96 GB on card 0 including its 2,048-slot ring and scratch), block size 16 (`K <= 15` drafts per
  round), reading 5 target residual taps after layers `[1, 13, 25, 37, 49]`, raw un-normed `embed_tokens` + mask token
  `201818`, plain `w` RMSNorms, depthwise conv (`kernel_size = 7`) and bilinear selector (`dim = 256`), and raw target
  `lm_head` logits (`output_multiplier = 1.0`, no softcap).

### Trained QAT recipe and rounding points

From `qat_quantization_spec.json` and `tools/oracle/muse_ref.py`:

| Recipe component | Specification | Engine implementation |
|---|---|---|
| Int4 weights (`fractional_q4` g256) | `bf16((q + offset) * scale)` for all 418 text modules | Applied in every path (`gemv.cl` `GEMV_FQ4`, `muse_pf_gemm_fq4`, `muse_dequant`, `muse_pf_gemm_w4a8`) |
| Per-token int8 activations | Symmetric per-token `sq = f16(max(amax / 127, 2^-24))`, `q = clamp(round_even(x / sq), -127, 127)` before `q\|k\|v\|g`, `o_proj`, `gate\|up`, `down` and `lm_head` | Applied in decode (`muse_prep.cl` `QUANT_ROW`), default `l0` prefill (dequantised bf16 `q * sq`), and native int8 `l0-int8` prefill (`OUT_I8=1`, `muse_pf_gemm_w4a8`). On two cards (`--parallel tp`) the `o_proj` and `down` inputs take `amax` over each card's half of the row |
| 4-bit KV cache on global layers | Asymmetric uint4 per group of 32 dims with fp16 `scale` and `offset`, K in interleaved order (`16*j..16*j+15` paired with `64+16*j..64+16*j+15`), V contiguous (`32*j..32*j+31`); sliding layers stay bf16 | Applied in both decode and prefill (`muse_prep.cl` `WINDOW == 0`, `muse_attn.cl`, `muse_kv_widen`) |

Rounding points and fp32 operations of the `qat` reference (`tools/oracle/muse_ref.py`):

- Norm variance (`mean(x^2) + eps`), `rsqrt`, and gain multiplication run in fp32, rounded once to bf16 (RNE).
- Activation quantization scale `sq` rounds to fp16 (RNE, subnormals kept, floor `2^-24`); `rint(x / sq)` uses
  round-to-nearest-even; `q * sq` rounds to bf16 before bf16 GEMV/GEMM.
- RoPE cos/sin table is computed in fp64 and stored in fp32; rotation `(x1 * c - x2 * s, x1 * s + x2 * c)` runs in
  fp32 and rounds to bf16.
- Attention scores, softmax (`exp` and `sum`), weighted V accumulation, and `o / l` run in fp32, rounded to bf16
  before the sigmoid gate (`sigmoid(g)` in fp32, product rounded to bf16).
- SwiGLU computes `gt * sigmoid(gt) * up` in fp32 and rounds to bf16 before down-projection activation quantization.
- Linear dot products accumulate in fp32 across split-K slices and round once to bf16 (or remain fp32 into softcap
  at `lm_head`). Softcap `20 * tanh(logits * output_multiplier / 20)` runs in fp32.

### Tokenizer and chat template

- **Vocabulary:** 202,048 ids (`tokenizer.json`, byte-level BPE with regex pre-tokenizer, `tokenizer_config.json`
  `bos_token = <|begin_of_text|>` id `200000`, `eos_token_id = [200001, 200008]` = `<|end_of_text|>` and `<|eot|>`,
  `pad_token = <|finetune_right_pad|>` id `200018`). `tokenizer.json` has `"truncation": null` (no silent truncation).
- **Template and tool calls:** `chat_template.jinja` prepends `<|begin_of_text|>` (id `200000`) and writes one
  system turn: the model's identity, the knowledge cutoff, the current date, the request's system prompt, the tools
  as JSON schemas, `Reasoning strength: N` (`reasoning_effort` `low` 8, `medium` 32, `high` 256, `xhigh` 512) and
  the recipients a message may name. A turn is a list of messages, `<|start|>ROLE to=RECIPIENT<|message|>BODY`
  closed by `<|eom|>` (the same role goes on) or `<|eot|>` (the turn ends). The assistant addresses `self`
  (reasoning), `commentary` (text while it goes on working), `user` (the answer, which ends the turn) or a tool by
  its name, with the body
  `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`,
  one call a message. A tool's result is a `tool NAME` message in `<tool_output name="NAME">`. The generation prompt
  is `<|start|>assistant`: the model names the recipient. `src/server/chat_muse.h` renders it,
  `src/server/toolcall_muse.h` reads the output, and `tools/toolcall/score.py --format muse` scores recorded runs.
- **Default sampling (`generation_config.json`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`.

### Sizes

From `config.json` and `src/runtime/muse/muse_sizes.h`; the loader checks them against the loaded bytes:

| Quantity | Formula | Size |
|---|---|---|
| Per-layer int4 weights (`q\|k\|v\|g`, `o`, `gate\|up`, `down`) | `K * N * (1/2 + 4/256)` bytes across 8 linears | 249.56 MB / layer (12.977 GB for 52 layers) |
| `lm_head` (int4) | `6,656 * 202,048 * (1/2 + 4/256)` bytes | 693.47 MB |
| Norms (fp32 widened: 4 per layer + final) | `(52 * 4 + 1) * 6,656 * 4` bytes | 5.56 MB |
| Weights read per decode token (`W`) | 52 layers + `lm_head` + fp32 norms | **13.668 GB** |
| `embed_tokens` (int4, resident, gathered) | `202,048 * 6,656 * (1/2 + 4/256)` bytes | 693.47 MB |
| Total resident text weights | `W` + `embed_tokens` | **14.362 GB** |
| Sliding-window KV rings (fixed per request) | `39 layers * 8,192 slots * 2 KV heads * 128 * 2 (K,V) * 2 B` | **327.16 MB** (prefix snapshot keeps 2,047 rows = 81.75 MB) |
| Global KV cache per position (4-bit packed) | `13 layers * 2 KV heads * (128/2 * 2 + 8 * 4) B` = `13 * 320 B` | **4,160 B / pos** (4.36 GB at 1,048,576 positions) |
| RoPE table (fp32 cos/sin) | `max_len * 128 * 4 B` | 512 B / pos (536.9 MB at 1,048,576 positions) |
| Vision tower (when `--vision on`) | 50-layer quantized ViT + adapter + projection + scratch | 2.08 GB (depends on `--vision-max-pixels`) |

### Comparison with Qwen3.8-27B

| Block | Qwen3.8-27B | Muse Glimmer 1.5 | In the engine |
|---|---|---|---|
| Quantised weights | Int4 symmetric GPTQ g64 (`(q - 8) * s`) | `fractional_q4` g256 (`bf16((q + o) * s)`), incl. `embed_tokens` and `lm_head` | `src/common/fq4.h`, `src/loader/muse15_*`, `GEMV_FQ4` in `gemv.cl`, `muse_pf_gemm.cl`, `muse_pf_gemm_w4a8.cl` |
| Layer pattern | `[LA, LA, LA, FA]` (GDN + full) | 39 sliding (2,048 keys, RoPE 5e5) + 13 global (NoPE), dense 30B | Dedicated `src/runtime/muse/`, 8,192-row bf16 rings + 4-bit global KV |
| Norms & residual | Pre-norm `1 + w` | Sandwich `1 + w` (`1e-5` pre, `1e-8` post), plain `w` final norm, weightless embedding & q/k norms | `src/kernels/muse/muse_prep.cl` |
| Attention | GQA 6:1, partial RoPE, bf16/int8 KV | GQA 16:1 (32q / 2kv, hd 128), full 128-dim half-split RoPE, q scale 3.87, per-channel sigmoid gate, 4-bit interleaved global KV | `src/kernels/muse/muse_attn.cl`, `muse_pf_attn.cl`, `muse_kv_widen` |
| Activation quant | bf16 decode / opt-in int8 prefill | Trained per-token int8 into every linear and `lm_head` | Fused `QUANT_ROW` / `OUT_I8` in `muse_prep.cl` |
| Output head | Uncapped bf16/int8 `lm_head` | Int4 `lm_head`, `20 * tanh(logits * 0.196116... / 20)` | `muse_head` in `muse_prep.cl` |
| Chat / tool calls | Qwen XML in `<tool_call>` | messages to a recipient, a call as `<atem:function_calls>` in a message to the tool | `src/server/chat_muse.*`, `src/server/toolcall_muse.*`, `tools/toolcall/score.py --format muse` |
| Vision tower | Qwen VL | 50-layer quantized ViT (`int4_affine` + `int8_symmetric` gs=32) | `src/vision/muse_image.*`, `src/runtime/vision/muse_tower.*`, `src/cli/muse_vision_side.h` |
