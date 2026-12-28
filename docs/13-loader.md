# The loader

This page describes how the engine finds a checkpoint, what it requires of it, what it checks, and how the weights are
laid out on the card. It is for integrators who prepare checkpoints and for developers.

A checkpoint that does not meet the requirements is refused at load with a message that names the tensor or config
field. Everything decoding needs is on the card, in its final layout, when the load returns.

## Finding the snapshot

The model argument is a directory that holds `config.json`, or an `<org>/<name>` repo id. A repo id is looked up in the
Hugging Face cache (`$HF_HOME/hub`, or `~/.cache/huggingface/hub`) at the revision in `refs/main`. The engine never
downloads: a missing snapshot is an error that names the path and the `hf download` command.

`model.safetensors.index.json` is the list of tensors. Each tensor is read from the shard the index names, and its
offsets are checked against the file.

The model family is read from `config.json`. An unsupported architecture is refused by name.

| Models | Loader | Files in `src/loader/` |
|---|---|---|
| Qwen3.8-27B | `load`, and `load_tp` for two cards | `loader.cc` |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `load_qwen4exp` | `qwen4exp_*` |
| Inkling 2 Mini | `Inkling2Checkpoint` | `inkling2_*` |
| d1-Omni-2B, d1-2B | `Lfm3Checkpoint`, and `Lfm3W8a8` for the W8A8 export | `lfm3_loader.*` |
| DFlash 2 and DSpine drafters | `load_drafter` | `dflash_*` |

## Classification

`LinearSrc::classify` decides the format of a linear layer from the tensors under its name, not from the labels in
`config.json`:

| Found | Format | Requirements |
|---|---|---|
| `<name>.qweight` | GPTQ int4 | `.scales` present; `qweight` I32, `scales` F16; `scales` shape `[K/64][N]` or `[K/128][N]` |
| `<name>.weight_packed` | compressed-tensors int4 | `.weight_scale` and `.weight_shape` present, no `.weight_zero_point` |
| `<name>.weight` | bf16 | dtype BF16 |

The model description states which layers may be int4 and which bf16, and a layer in the other format is refused by
name.

`quantization_config` must describe int4 (int8 for the Qwen4-35B-A3B W8A16 export), symmetric, group size 64 or 128,
without activation ordering. Both config vocabularies are read:

| | GPTQ | AutoRound |
|---|---|---|
| `quant_method` | `gptq` | `auto-round` |
| `packing_format` | absent | `auto_round:auto_gptq` |
| `desc_act` | `false` | absent; accepted when the checkpoint ships no `g_idx` |
| layers kept in bf16 | `dynamic`, rules starting with `-:` | `extra_config`, modules with `bits: 16` |

A `+:` rule that changes a module's quantisation, an unknown `quant_method` or `packing_format`, and an `extra_config`
module packed in another way are refused.

### Data checks

Before any weight is converted the loader reads every `.qzeros`, `.g_idx` and `.scales` tensor in full:

- every `qzeros` word is `0x77777777`, the symmetric zero point 8 in GPTQ's encoding;
- every `g_idx[k]` is `k / group`, so the columns are in their stored order;
- every scale is a finite f16. Subnormal scales are valid, are counted in the report, and are used at their exact value.

`qzeros` and `g_idx` are not uploaded.

## g128 checkpoints

A symmetric int4 checkpoint with groups of 128 is accepted. The loader writes each scale twice, which gives a group-64
layer with exactly the same weights. It takes the memory of a group-64 checkpoint and runs at the same speed.

## compressed-tensors symmetric checkpoints

llm-compressor's `pack-quantized` format holds the same int4 codes as GPTQ, transposed:

```
qweight[r][n] = weight_packed[n][r]        the 32-bit words, transposed
scales[g][n]  = f16(weight_scale[n][g])    bf16 scales convert exactly, or are refused
```

The conversion is exact, and runs at load. The loader prints one line that names the conversion and recommends a
group-64 AutoRound export. `RedHatAI/Qwen3.8-27B-INT4` is an example of a checkpoint in this form.

Accepted: `format: pack-quantized`, `num_bits: 4`, `type: int`, `symmetric: true`, `strategy: group`, `group_size` 64 or
128, `actorder` null, `weight` or `static` (`group` and `dynamic` only when every `weight_g_idx` is the identity). A
`kv_cache_scheme` is accepted and its scales are not used.

Refused: asymmetric weights, other bit widths, group sizes and strategies, quantised activations, dynamic weights, a
`sparsity_config`, a `transform_config`, and a `weight_g_idx` that reorders columns.

## Qwen3.8-Flash-Next and Qwen4-35B-A3B

The descriptor is built from the config and the tensor names before a device is opened, and `--parallel`, `--max-len
auto` and `--layers` are planned from it. `model_type` is `qwen4_exp` for Qwen3.8-Flash-Next and `qwen4_moe` for
Qwen4-35B-A3B.

- **Linear layers.** The dense projections, the shared experts and the MTP head's experts are each int4, int8 or bf16 as a
  group. A mixed group is refused with the first odd tensor named. In the main model the dense projections and shared
  experts must be quantised at group 64.
- **Routed experts** are int4 or int3, group 64, per layer; int8 in the W8A16 export.
- **MTP head.** Its dense projections stay in bf16. Routed experts that ship in bf16 are converted to int4 at load; the head
  only drafts, so this does not change the output.
- **Hyper-connection mixers** are converted from bf16 to int8 at load, with a scale every 32 values.
- **The n-gram table** (20.8 GB for Qwen4-35B-A3B, 51.8 GB for Qwen3.8-Flash-Next) is read from an int8 file: `ple-int8/`
  inside the snapshot, or `<snapshot>-ple-int8/` beside it. A missing file is refused with the command that makes it.
  With `--n-gram-location ssd` its rows are read from the drive as needed; with `ram` it is pinned in host memory, which is
  refused when less than 16 GiB of host memory would stay free (`B70_HOST_MARGIN_GB`,
  [environment-variables.md](environment-variables.md)).
- **The tokenizer** must be the original model's. Qwen3.8-27B's `tokenizer.json` is refused for Qwen3.8-Flash-Next.
- **Expert placement.** When the routed experts do not all fit the cards' memory, the rest are pinned in host memory
  ([the expert tier](17-running-models.md#memory-the-expert-tier)). After the upload the engine reads sampled words of every
  expert block back from the card and compares them with the checkpoint.
- **`--weights-cache DIR`** keeps the converted weights on disk, keyed by the loader's format version, the checkpoint's file
  names, sizes and times, and the layout. A complete entry with the same key is read in place of converting; any other key
  replaces the entry.

## Drafters

A bf16 DFlash 2 or DSpine release is converted to int8 at load; our int4 exports load as they are. The drafter shares
the target's embedding and output head. Its shape is checked against the target's, and a drafter of another model is
refused.

## d1-Omni-2B's W8A8 export

`d1-w8a8.safetensors` names its format, its version and the checkpoint and revision it was made from. The loader checks
all of them against the bf16 checkpoint it is loaded beside, and refuses an export of another model.

## Layout on the card

### Fused layers

Layers that read the same input are stored as one, so they run as one kernel launch. For Qwen3.8-27B:

| Fused layer | K x N | Parts |
|---|---|---|
| `QkvZ` | 5120 x 16384 | `in_proj_qkv` (10240), `in_proj_z` (6144) |
| `AB` | 5120 x 128 | `in_proj_a` (48), `in_proj_b` (48), 32 zero rows of padding |
| `GateUp` | 5120 x 34816 | `gate_proj` and `up_proj`, interleaved in blocks of 16 columns |
| `Qkv` | 5120 x 14336 | `q_proj` (12288), `k_proj` (1024), `v_proj` (1024) |
| `OutProj`, `OProj` | 6144 x 5120 | one each |
| `Down` | 17408 x 5120 | one |
| `LmHead` | 5120 x 248320 | one |

The interleaving puts output column n of `gate_proj` 16 columns from column n of `up_proj` in one work-group, so their
product is formed in the kernel that computes them.

Weights are stored in one of two layouts, chosen per shape: layout 0 is GPTQ's own, with the scales in a second buffer;
layout 1 is tiled, 544 bytes per 16 outputs by 64 inputs, with the scales inline.

### What the loader bakes in

Constants are computed once, at load:

| Stored | From | Used by |
|---|---|---|
| `1 + w`, fp32 | `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, the final `norm` | RMSNorm ([03-models.md](03-models.md#layer-math)) |
| `w`, bf16 | `linear_attn.norm` | the gated RMSNorm, which has no `+1` |
| `-exp(A_log)`, fp32 | `A_log` | the delta-net decay |
| fp32 `[10240][4]` | `conv1d.weight` | the delta-net convolution |
| int8 with an fp32 scale per row | `lm_head.weight` | the output head. An int4 head is used as it ships |

A layer's small tensors share one or two blocks at fixed offsets (`src/loader/small_layout.h`):

```
norms  (both kinds, 40960 B)     [0]      input_layernorm       (1+w) fp32 [5120]
                                 [20480]  post_attention_ln     (1+w) fp32 [5120]

GDN    (164480 B)                [0]      conv1d                fp32 [10240][4]
                                 [163840] -exp(A_log)           fp32 [48]
                                 [164032] dt_bias               fp32 [48]
                                 [164224] linear_attn.norm      plain w bf16 [128]

FA     (2048 B)                  [0]      q_norm                (1+w) fp32 [256]
                                 [1024]   k_norm                (1+w) fp32 [256]
```

### The RoPE table

`rope[p][0][i] = cos(p·θ^(−2i/64))` and `rope[p][1][i] = sin(…)` for `i < 32`, in fp32, for every position below
`--max-len`. The angles are computed in double precision.

## The load report

The loader prints what it read and where every byte went. This is a load with the output head kept in bf16; the int8 head
is 1.272 GB:

```
loader: .../snapshots/<revision>/
  quant     int4 g64 sym desc_act=false, 98 dynamic exclusion rules
  tensors   2050 language-model + lm_head; skipped 333 visual, 15 mtp;
            dropped 400 qzeros + 400 g_idx (invariants asserted), 0 unconsumed
  scales    1658 subnormal f16 (exact on device and in f16_to_f32; not an error)
  linears   305 fused weights, 64 layers
  int4          12163481600 B   12.163 GB
  scales          760217600 B    0.760 GB
  bf16_linear      47185920 B    0.047 GB
  lm_head        2542796800 B    2.543 GB
  small            10569728 B    0.011 GB
  pad              15728640 B    0.016 GB
  read/token    15539980288 B   15.540 GB
  embed          2542796800 B    2.543 GB
  rope              4194304 B    0.004 GB
  total         18086971392 B   18.087 GB
```

`read/token` is what one decode step reads. The loader compares it with the figure computed from the model description
and refuses the checkpoint when they differ by more than 2 %. `unconsumed` counts tensors the loader does not know; it
is 0 for every supported checkpoint.

`tests/loader/load_checkpoint_test` loads a real checkpoint, reads weights back from the card and compares them with the
file.

## The vision tower's weights

The Qwen models' `model.visual.*` tensors (333, bf16, 0.893 GB on Qwen4-35B-A3B) are loaded with `--vision on` by
`runtime::vision::VisionTower` (`src/runtime/vision/vision_tower.cc`), from the same snapshot directory. Only the shards
that hold visual tensors are opened. Each tensor is checked by name, dtype (`BF16`) and shape; a missing or
mis-shaped one throws naming it. `vision_desc` first holds config.json's `vision_config` to the shapes the kernels are
built for (depth 27, width 1152, 16 heads, MLP 4,304, patch 16, temporal patch 2, merge 2, a 48 x 48 position table,
`gelu_pytorch_tanh`, axial RoPE theta 10,000, no deepstack layers) and throws naming the field that differs; the
merger's output width is read from `out_hidden_size`, any width (2,048 on Qwen4-35B-A3B, 2,560 on Qwen3.8-Flash-Next,
5,120 on Qwen3.8-27B). `has_vision` is true when `vision_config` is present and the index lists `model.visual.*`.

The 333 tensors are 27 blocks x 12 (norm1 and norm2 weight and bias, `attn.qkv`, `attn.proj`, `mlp.linear_fc1` and
`linear_fc2` weight and bias) + the patch embedding (weight, bias) + the position table + the merger (norm,
`linear_fc1`, `linear_fc2`, weight and bias each). The loader changes the layout of the linears only, to what `pf_gemm`
reads (`gemm_l0`'s untransposed form: B is `[K][N]`, N a multiple of 256, K a multiple of 32, 64-byte bases and 16-byte
pitches):

| tensor | checkpoint | on the device |
|---|---|---|
| each Linear weight | `[N][K]` | transposed to `[K][N padded to 256]`, the padding zero |
| `patch_embed.proj.weight` | `[1152][3][2][16][16]` | the Conv3d as a Linear of the patch's 1,536 values: `[1536][1280]` |
| `attn.qkv.weight` | `[3456][1152]` | `[1152][3584]` |
| `attn.proj.weight`, `linear_fc2` N | `[1152][1152]` | `[1152][1280]` |
| `mlp.linear_fc1.weight` | `[4304][1152]` | `[1152][4352]`; its bias padded with zeros to 4,320 |
| `mlp.linear_fc2.weight` | `[1152][4304]` | `[4320][1280]`: K padded to 4,320 with zero rows, so the zero activations of fc1's padded outputs add nothing |
| `merger.linear_fc1.weight` | `[4608][4608]` | `[4608][4608]` |
| `merger.linear_fc2.weight` | `[2048][4608]` | `[4608][2048]` |
| biases, norms | `[n]` | as they are |
| `pos_embed.weight` | `[2304][1152]` | as it is (the kernel resamples it a patch at a time) |
| RoPE `inv_freq` | not in the checkpoint | 18 floats, `1 / theta^(2j / 36)` |

Every tensor starts on a 256-byte offset of one device allocation. The bytes, from `runtime::vision::weight_bytes`
(`tests/runtime/qwen4_vision_plan_test.cc` recomputes them from the shapes): one block is 32,322,304 B (32,292,864 of
it the four linears), 27 blocks 872,702,208 B; the embedding 3,932,160 + 2,304 + the position table 5,308,416; the
merger 61,359,616 B; the table of `inv_freq` 256 B: **943,304,960 B** (899.6 MiB), padding and alignment included. The
host transposes each weight through a staging buffer while it loads, as large as the largest Linear on the device: the
merger's first, 4,608 x 4,608 (42.5 MB), at output widths 2,048 and 2,560; its last, 4,608 x 5,120 (47.2 MB), at 5,120.

The scratch is a second allocation, `runtime::vision::scratch_bytes(desc, max_patches)`: the residual stream, the norm
output (which the attention reuses for its output) and q, k, v head-major, 11,520 bytes a patch (rows padded to 256),
plus 71.3 MB for the GEMMs' 2,048-row chunks (fp32 sums, the MLP and merger activations, the features' staging, the
patches' staging). For 5,040 patches (a 1,440 x 900 screenshot) 130,285,568 B; 8,160 (1,920 x 1,080) 165,675,008 B;
65,536 (the processor's largest image) 826,277,888 B.

## Inkling's vision tower weights

Inkling 2 Mini's `model.visual.*` (422 tensors, bf16, 636,512,256 B inside the release's one
`model-00001-of-00001.safetensors`, beside the experts) is loaded with `--vision on` by `runtime::vision::InklingTower`
(`src/runtime/vision/inkling_tower.cc`). Each tensor is checked by name, dtype and shape; a missing or mis-shaped one
throws naming it. `inkling_vision_desc` first holds config.json's `vision_config` to what the kernels are built for
(`inkling2_vision`, 23 layers, width 1,024, 16 heads, `mlp_ratio` 4.0, native patch 20, merge 2, a 32 x 32 position
table, projection 4,096 with no bias, LayerNorm 1e-5, `gelu`, axial RoPE theta 10,000; the text width is the model's,
2,304 on Mini) and throws naming the field that differs. `has_inkling_vision` is true when `vision_config.model_type` is
`inkling2_vision` and the index lists `model.visual.*`.

The 422 tensors are the embeddings (`backbone.embeddings.class_embedding`, `cls_position_embedding`,
`patch_embedding.weight` `[1024][1200]`, `position_embedding` `[1024][1024]`), `backbone.ln_pre` (weight, bias), 23
blocks x 18 (`backbone.layers.N.`: `ln_1` and `ln_2` weight and bias, `ls_1.gamma` and `ls_2.gamma`, `mlp.c_fc` and
`mlp.c_proj` weight and bias, `self_attn.{q,k,v,out}_proj` weight and bias) and the projector (`proj_in.weight`
`[4096][4096]`, `proj_out.weight` `[2304][4096]`, no biases). Their transformers names differ (`ln_1` is
`layernorm_before`, `c_fc` is `fc1`, `ls_1.gamma` is `lambda_1`, `proj_in` is `merger.linear_1`);
`tools/oracle/inkling2_vision_ref.py` carries the mapping. As for the Qwen tower the loader changes the layout of the
linears only, to what `pf_gemm` reads:

| tensor | checkpoint | on the device |
|---|---|---|
| each Linear weight | `[N][K]` | transposed to `[K][N padded to 256]`, the padding zero (every N here is already a multiple of 256) |
| `patch_embedding.weight` | `[1024][1200]` | `[1216][1024]`: K padded to 1,216 (a multiple of 32) with zero rows; the host stages each patch row padded with zeros to match |
| `q_proj`, `k_proj`, `v_proj` weight and bias | 3 x `[1024][1024]`, 3 x `[1024]` | stacked into one `[1024][3072]` and one `[3072]`: columns (q, k, v) x (head, d) |
| `self_attn.out_proj.weight`, `mlp.c_proj` N | `[1024][1024]` | `[1024][1024]` |
| `mlp.c_fc.weight` | `[4096][1024]` | `[1024][4096]` |
| `mlp.c_proj.weight` | `[1024][4096]` | `[4096][1024]` |
| `proj_in.weight`, `proj_out.weight` | `[4096][4096]`, `[2304][4096]` | `[4096][4096]`, `[4096][2304]` |
| biases, norms, `ls_*.gamma` | `[n]` | as they are |
| `position_embedding` | `[1024][1024]` | as it is (the kernel resamples it a patch at a time) |
| `class_embedding`, `cls_position_embedding` | `[1024]` each | not uploaded: their bf16 sum is the class token's row, which the host writes into the residual stream |
| a zero vector | not in the checkpoint | 4,096 bf16: the bias of the patch embed and of both projector Linears, which have none |
| RoPE `inv_freq` | not in the checkpoint | 16 floats, `1 / theta^(2j / 32)` (equal to the model's own table) |

Every tensor starts on a 256-byte offset of one device allocation. The bytes, from
`runtime::vision::weight_bytes(InklingDesc)` (`tests/runtime/inkling_vision_plan_test.cc` recomputes them from the
shapes): one block is 25,196,544 B, 23 blocks 579,520,512 B; the embedding 2,490,368 + the position table 2,097,152 +
`ln_pre` 4,096 + the zero vector 8,192 + `inv_freq` 256; the projector 52,428,800 B: **636,549,376 B** (607.1 MiB).

The scratch is a second allocation, `runtime::vision::scratch_bytes(desc, max_patches)`: the residual stream (and the
projector's padded read of it), the norm output (which the attention reuses for its output) and q, k, v head-major,
10,240 bytes a row (rows padded to 256, one more row than patches for the class token), plus 64.7 MB for the GEMMs'
2,048-row chunks (fp32 sums, the MLP and projector activations, the features' staging, the patches' staging). The
patches of an image are 4 a token: 1,920 x 1,080 (1,296 tokens, 5,184 patches) 121,374,720 B, so the tower takes
757,924,096 B (722.8 MiB) on card 0; the largest image `--vision-max-pixels 4194304` takes (2,621 tokens, 10,484
patches) 173,803,520 B, 810,352,896 B in all (772.8 MiB); 65,536 patches 738,459,648 B.
`cli::InklingVisionSide::planned_bytes(dir, max_pixels)` is the sum the planner keeps off device 0.

## d1-Omni-2B's audio encoder weights

d1-Omni-2B's `model.audio_encoder.*` and `model.audio_projector.*` (115,278,144 parameters, bf16, in the checkpoint's
one `model.safetensors` beside the text model) are loaded by `runtime::lfm3::AudioEncoder`
(`src/runtime/lfm3/audio_encoder.cc`) through `Lfm3Checkpoint` at the tensor root `model.` (the
text model's root is `model.language_model.`), each tensor checked by name and shape. It first holds config.json's
`audio_encoder_config` to what the kernels are built for (128 mel bins, 256 channels, hidden 768, a window of 32; its
`text_config`: 17 layers of 768, 8 / 4 heads, a 3-tap short convolution, norm eps 1e-5, RoPE theta 1e6, 10 `conv`
and 7 `full_attention` layer types) and throws naming the field that differs. `has_audio` is true when config.json
has `audio_encoder_config` and the checkpoint holds the downsampler's and the projector's tensors; b70-serve loads the
encoder whenever it is true, with no flag. The layout changes, to what the kernels and `pf_gemm` read:

| tensor | checkpoint | on the device |
|---|---|---|
| each linear and 1x1 convolution weight | `[N][K]` (`[N][K][1][1]`, `[N][K][1]`) | transposed to `[K][N padded to 256]`, the padding zero |
| `downsample.lin_out.weight` | `[768][4096][1]`, input index c x 16 + f (channel-major) | its columns permuted to f x 256 + c (the maps are time-major, channels innermost), then transposed |
| `downsample.conv_{in,mid,end}.weight` | `[256][1][3][3]` | fp32 `[9][256]`: tap-major (tap 3 i + j: mel tap i, time tap j), one tap's channels contiguous |
| `conv.conv.weight` (short convolution) | `[768][1][3]` | fp32 `[3][768]`, tap-major |
| `self_attn.q_proj`, `k_proj`, `v_proj` | `[768][768]`, 2 x `[384][768]` | one `[768][1536]`: columns q, k, v |
| `feed_forward.w1`, `w3` | 2 x `[1792][768]` | one `[768][3584]`, w1 and w3 interleaved in blocks of 16 columns (the SiLU epilogue's pairs) |
| norms, `q_layernorm` / `k_layernorm`, the 3x3 convolutions' biases | `[n]` | fp32 |
| `lin_mid` / `lin_end` / `lin_out` / projector biases, the projector's LayerNorm | `[n]` | bf16, as they are |
| RoPE cos / sin | not in the checkpoint | fp32 `[7680][2][48]` (a clip's most rows, padded), each value rounded to bf16 (theta 1e6 over the whole head of 96) |

The bytes are `AudioEncoder::weights_bytes()`, 233.6 MB (`d1_audio_encoder_test` holds the uploads to it):
the 230.6 MB of the checkpoint's bf16 tensors, the fp32 taps and norms, and the RoPE table of 2.95 MB. The
`model.codebook_embedding.*` and `model.depth_decoder.*` tensors (the audio output) and the vision tower are not read.

## Muse Glimmer 1.5 loader

`src/loader/muse15_layout.h` and `src/loader/muse15_repack.{h,cc}` load `meta-models/Muse-Glimmer-1.5-30B-INT4`
(`fractional_q4`, group size 256) directly into the device's layout-0 weight representation:

- **Weight repack (`q ^ 8` pre-flip):** each `[N, K/2]` byte-packed uint4 tensor (`weight_packed`) is transposed into
  `[K/8][N]` u32 words (8 consecutive K nibbles per u32, low nibble first) with every nibble XOR'd by `0x8` into
  two's-complement signed 4-bit so W4A8 prefill DPAS runs with zero inner-loop XORs while `gemv.cl` (`FQ4_SIGNED=1`)
  and `muse_dequant` flip back once per word. Scales and offsets `[N, K/256]` transpose to `[K/256][N]` fp16. Per
  layer, `q_proj|k_proj|v_proj|gate_proj` fuse into one `6656 x 8704` linear and `mlp.gate_proj|mlp.up_proj` into one
  `6656 x 39936` linear; `embed_tokens` stays row-major `[202048][6656/2]` for row gathers.
- **3-stage overlapped upload:** 4 `O_DIRECT` disk readers stream shards one layer ahead into aligned staging; a
  parallel worker pool runs tiled cache-friendly transpose directly into pinned host staging; an asynchronous copy
  engine overlaps PCIe DMA with repacking of subsequent layers (~8.5 s total cold load for 14.36 GB of text weights).
- **Norms and RoPE:** all 4 per-layer zero-centred norms are baked to fp32 `1 + w` and packed into one contiguous
  per-layer buffer (`4 x 6656 x 4` B); `model.language_model.norm.weight` is widened as plain fp32 `w`. The sliding
  layers' RoPE table (`cos`, `sin` in fp32 for all 128 dims, `theta = 500000`) is computed in fp64 for `[0, max_len)`.
- **Accounting and vision skip:** the loader cross-checks uploaded bytes against `Muse15Desc::text_weight_bytes()`
  (`13.668 GB` read/token, `14.362 GB` total text weights) and counts skipped `model.vision_*` tensors (1,309 tensors
  in shard 4, loaded separately by `src/runtime/vision/muse_tower.cc` only when `--vision on` is given).

## Tensors that are not loaded

- `model.visual.*` without `--vision`
- `mtp.*` when the MTP head does not draft
- `*.qzeros` and `*.g_idx`, which are checked and hold constants
- the vision tower and the audio decoder of d1-Omni-2B and d1-2B
- Muse Glimmer 1.5's `model.vision_*` without `--vision on`
