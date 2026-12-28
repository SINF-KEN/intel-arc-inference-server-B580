#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-INT4`, model_type `muse_glimmer`) text reference.

A dense 52-layer decoder: hidden 6656, 32 query and 2 KV heads of 128, SwiGLU 19968, vocabulary 202048; layers
[sliding, sliding, sliding, full] repeating, the sliding ones with RoPE (theta 5e5) over a 2048-key window, the 13 full
ones NoPE. Layer at a time, weights by tensor name from the release's packed form (or bf16 `.weight` tensors, the
BF16 release), dequantised by packed_quant_config.json's rule. The vision tower is not read.

    muse_ref.py run <snapshot> --prompt <ids-file> --out <file.safetensors> [--gen 32] [--recipe qat] [--mode bf16]
                    [--prompt <ids-file> --out <file> ...] [--chunk N] [--taps all|resid|none] [--force <ids|golden>]
                    [--layers N] [--device xpu]
    muse_ref.py facts <snapshot-or-config.json>

`run` takes several --prompt / --out pairs: every pass loads each layer once for all of them (a greedy step costs one
dequant of the model, whatever the number of prompts). --chunk N cuts a prompt pass into N rows through the cache (a
global layer's scores are rows x keys per head: 15 GB at 10,782 rows in one piece). --taps resid keeps only the
residual taps (a long prompt's file: 52 x rows x 6656 values a tap kind), none only logits, tokens and nll. --force
teacher-forces ids (a file of ids, or another golden file's `tokens`) inside the prompt passes: the twin of a judge,
its rows in the judge's context. The file is written in place as the rows arrive (<out>.partial, renamed at the end),
so a run's memory does not grow with the prompt. --device xpu runs on a GPU (device.py pins and checks fp32): the
f32 mode, and the qat recipe's bf16 mode with its GEMMs as fp32 sums of the bf16 values rounded once, as cpu_bf16.py
does them on the CPU; the hf recipe's bf16 runs stay on the CPU. --split-scale N is a variant of the qat recipe, not the recipe: the inputs of
o_proj and down_proj are quantised with one int8 scale for each of N equal column ranges (the heads, the SwiGLU
intermediate) in place of one scale a row, which is what N cards that each hold a range compute without an exchange.

Semantics (HF = transformers 5.27.1 models/muse_glimmer/modeling_muse_glimmer.py; ET = Meta's ExecuTorch port,
pytorch/executorch examples/models/muse-glimmer/model/model.py, what muse-inference serves):

  embed      e = rms(dequant(embed_tokens)[id]), a weightless RMSNorm (eps rms_norm_eps); the embedding is int4 too
  layer      x += post_attention_layernorm(Attn(input_layernorm(x)))      eps rms_norm_eps / post_norm_eps (1e-8)
             x += post_feedforward_layernorm(MLP(pre_feedforward_layernorm(x)))
             the four layer norms are zero-centred: gain 1 + w
  attention  q, k, v, g = W x; q = rms(q) * qk_scale_factor, k = rms(k), weightless per head over head_dim;
             RoPE (rotate_half on HF's row order) on sliding layers only; scale 128^-0.5; GQA head h reads KV head
             h // 16; key j visible to query i iff i - 2048 < j <= i on sliding layers (the window includes the
             query: HF's sliding_window_overlay, ET's delta < window); o = o_proj(o * sigmoid(g)), g per element
  MLP        down(silu(gate x) * up x)
  head       logits = cap * tanh(lm_head(norm(x)) * output_multiplier / cap), cap 20; the final norm has a PLAIN gain

Two recipes:

  hf   transformers' forward on the dequantised weights (W4A16): every op in bf16 where HF rounds, eager attention
       (scores bf16, softmax fp32 -> bf16, P V bf16), the head's multiplier, tanh and cap in bf16. Bitwise
       transformers' MuseGlimmerForConditionalGeneration in bf16 and fp32 (test_muse_ref.py).
  qat  what the model was trained for and ET serves (qat_quantization_spec.json): INT4 weights x INT8 activations and
       a 4-bit K/V cache on the 13 global layers, with ET's roundings -
         * every linear's input (q/k/v/gate share one, o_proj, gate/up share one, down, lm_head) is rounded to bf16 and
           quantised per token: s = fp16(max(amax * fp32(1/127), 2^-24)), c = rtne(x / s) in [-127, 127]; the GEMM
           reads bf16(c * s) (ET's torchao_8da4w_reference.py; c * s needs up to 18 bits, so this rounds - an
           integer GEMM on c and the codes differs from it by that rounding of the activation only);
         * the global layers' K (after the norm) and V round-trip 4-bit fractional groups of 32 along head_dim:
           s = fp16(max(span * fp32(1/15), 2^-24)), o = fp16(min / s), c = rtne(x / s - o) in [0, 15],
           x' = (c + o) * s. K's groups run in ET's INTERLEAVED head_dim order (its converter interleaves the q/k
           rows the HF release stores half-split): group j of K holds HF dims 16j..16j+15 and 64+16j..64+16j+15;
         * the zero-centred gains are bf16(w + 1) held in fp32, each norm runs in fp32 (F.rms_norm) and rounds once;
           the weightless norms are F.rms_norm on the bf16 tensor;
         * the query scale is applied in fp32 and rounded; RoPE rotates in fp32 and rounds once;
         * attention: fp32 scores, softmax and P V, rounded once (ET calls SDPA here; test_muse_ref.py runs ET's
           model with this function in SDPA's place and is bitwise everywhere else);
         * SwiGLU in fp32, silu as g * sigmoid(g), rounded once; o * sigmoid(g) in bf16;
         * the head's multiplier, tanh and cap in fp32 on the bf16 logits.
       Bitwise ET's MuseGlimmerModel built as its converter builds it for 1.5 (test_muse_ref.py).

Modes: "bf16" (default) rounds where the recipe rounds; "f32" never rounds activations (the judge). In f32 the qat
recipe still quantises (the activation codes and the K/V codes are the model), but the GEMM reads c * s unrounded.

The cache keeps every position for global layers and the last 2047 for sliding ones, so a cached decode reads exactly
what a full forward reads.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

# tools/oracle/cpu_bf16.py: fp32 GEMMs rounded to bf16 on a CPU without bf16 units (loaded by path: _HERE is off sys.path)
_spec = importlib.util.spec_from_file_location("cpu_bf16", os.path.join(_HERE, "cpu_bf16.py"))
cpu_bf16 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cpu_bf16)

RECIPES = ("hf", "qat")
PINNED_TRANSFORMERS = "5.27.1"
LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
TEXT = "model.language_model."
_stream = None


def check_transformers_pin():
    import transformers
    if transformers.__version__ != PINNED_TRANSFORMERS:
        raise SystemExit(f"muse_ref.py requires transformers=={PINNED_TRANSFORMERS}, got {transformers.__version__}")
    return transformers


def stream_mod():
    global _stream
    if _stream is None:
        spec = importlib.util.spec_from_file_location("muse_oracle_stream", os.path.join(_HERE, "stream.py"))
        _stream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_stream)
    return _stream


# --------------------------------------------------------------------------------------------
# config

@dataclass
class MConfig:
    """config.json's text_config (the fields the semantics read), with the 30B's values as defaults."""
    vocab_size: int = 202048
    hidden_size: int = 6656
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    intermediate_size: int = 19968
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    rope_theta: float = 500000.0
    sliding_window: int = 2048
    layer_types: list = field(default_factory=list)
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    bos_token_id: int | None = None
    eos_token_ids: list = field(default_factory=list)
    group_size: int | None = None      # packed fractional_q4 group size; None for bf16 weights
    kv_group_size: int = 32            # qat_quantization_spec.json kv_cache.group_size

    @classmethod
    def from_dict(cls, d: dict, qat_spec: dict | None = None) -> "MConfig":
        if d.get("model_type") != "muse_glimmer":
            raise ValueError(f"model_type {d.get('model_type')!r} is not muse_glimmer")
        t = d["text_config"]
        if t.get("hidden_activation", "silu") != "silu":
            raise ValueError(f"hidden_activation {t.get('hidden_activation')!r}: the MLP is SwiGLU")
        if t.get("attention_bias"):
            raise ValueError("attention_bias: Muse Glimmer has none")
        if t.get("tie_word_embeddings"):
            raise ValueError("tie_word_embeddings: the release's head is its own tensor")
        rp = t.get("rope_parameters") or {}
        if rp.get("rope_type", "default") != "default":
            raise ValueError(f"rope_type {rp.get('rope_type')!r}: only 'default' is implemented")
        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in t.items() if k in names}
        kw["rope_theta"] = float(rp.get("rope_theta", 500000.0))
        eos = t.get("eos_token_id")
        kw["eos_token_ids"] = list(eos) if isinstance(eos, list) else ([] if eos is None else [eos])
        q = d.get("quantization_config")
        if q:
            if (q.get("quant_method"), q.get("format"), q.get("bits")) != ("fractional_q4", "packed", 4):
                raise ValueError(f"quantization_config: only packed 4-bit fractional_q4, got {q}")
            kw["group_size"] = int(q.get("group_size", 256))
        if qat_spec:
            kv = qat_spec["kv_cache"]
            # the release's layer_scope is a sentence: "global_nope_only (13 layers: 3,7,11,...,51; ...)"
            if (kv.get("format"), kv.get("bits")) != ("fractional_q4", 4) or \
                    not str(kv.get("layer_scope", "")).startswith("global_nope_only"):
                raise ValueError(f"qat spec kv_cache: only 4-bit fractional_q4 on the global layers, got {kv}")
            kw["kv_group_size"] = int(kv["group_size"])
        c = cls(**kw)
        L = c.num_hidden_layers
        if len(c.layer_types) != L or set(c.layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError(f"layer_types: {c.layer_types}")
        thetas = t.get("layer_rope_theta") or [c.rope_theta if c.is_sliding(i) else 0 for i in range(L)]
        if [bool(x) for x in thetas] != [c.is_sliding(i) for i in range(L)] or \
                any(x and float(x) != c.rope_theta for x in thetas):
            raise ValueError(f"layer_rope_theta {thetas}: RoPE at rope_theta on the sliding layers, NoPE on the full")
        if qat_spec and sorted(qat_spec["kv_cache"]["layer_indices"]) != c.global_layers():
            raise ValueError(f"qat spec K/V layers {qat_spec['kv_cache']['layer_indices']} are not the full layers")
        if c.num_attention_heads % c.num_key_value_heads or c.head_dim % 2 or c.head_dim % c.kv_group_size:
            raise ValueError("heads / head_dim / K/V group size do not divide")
        return c

    @classmethod
    def from_path(cls, path: str) -> "MConfig":
        snap = path if os.path.isdir(path) else os.path.dirname(path)
        with open(os.path.join(snap, "config.json") if os.path.isdir(path) else path, encoding="utf-8") as f:
            d = json.load(f)
        spec_path = os.path.join(snap, "qat_quantization_spec.json")
        spec = None
        if os.path.exists(spec_path):
            with open(spec_path, encoding="utf-8") as f:
                spec = json.load(f)
        return cls.from_dict(d, spec)

    @property
    def n_rep(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def is_sliding(self, i: int) -> bool:
        return self.layer_types[i] == "sliding_attention"

    def global_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_sliding(i)]


def expected_bases(c: MConfig) -> list[str]:
    """Every text tensor of the checkpoint by base name: linears (packed or `.weight`) and norms (`.weight`)."""
    out = [TEXT + "embed_tokens", "lm_head", TEXT + "norm"]
    for i in range(c.num_hidden_layers):
        out += [f"{TEXT}layers.{i}.{n}" for n in LINEARS + NORMS]
    return out


# --------------------------------------------------------------------------------------------
# the stored formats

def unpack_u4(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] -> codes [N, K] in 0..15, low nibble the even column (packed_quant_config's packing_order)."""
    return torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(packed.shape[0], -1)


def dequant_fq4(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor, gs: int) -> torch.Tensor:
    """packed_quant_config.json's language-model dequant: ((q + offset) * scale) per group of gs, fp32, one bf16
    cast. The release says every module lands on the trained bf16 values exactly."""
    q = unpack_u4(packed)
    N, K = q.shape
    w = (q.float().view(N, K // gs, gs) + offset.float()[..., None]) * scale.float()[..., None]
    return w.view(N, K).to(torch.bfloat16)


def quant_fq4(w: torch.Tensor, gs: int):
    """qat_quantization_spec.json's weight formula (the tiny checkpoint's writer): -> (packed, scale, offset)."""
    N, K = w.shape
    rows = w.float().view(N, K // gs, gs)
    low, high = rows.amin(-1), rows.amax(-1)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15.0).clamp_min(2 ** -24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    q = torch.round(rows / scale.float()[..., None] - offset.float()[..., None]).clamp(0, 15).to(torch.uint8)
    q = q.view(N, K)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), scale, offset


def quant_act_int8(x: torch.Tensor, round_bf16: bool = True):
    """Per-token symmetric INT8 along the last dim, ET's quantize_per_token_int8: (codes as fp32, fp16 scale as
    fp32 [..., 1]). The input is rounded to bf16 first (bf16 mode)."""
    x = x.bfloat16().float() if round_bf16 else x.float()
    scale = (x.abs().amax(-1, keepdim=True) * (1 / 127)).clamp_min(2 ** -24).half().float()
    return (x / scale).round().clamp(-127, 127), scale


def qdq_fq4(x: torch.Tensor, gs: int) -> torch.Tensor:
    """ET's fractional_q4_qdq: 4-bit fractional quantize-dequantize in groups of gs along the last dim, in x's dtype."""
    rows = x.float().unflatten(-1, (x.shape[-1] // gs, gs))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2 ** -24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2).to(x.dtype)


def interleave_perm(d: int) -> torch.Tensor:
    """HF head_dim index of each interleaved slot: slot 2i is HF dim i, slot 2i + 1 is HF dim d/2 + i."""
    return torch.stack([torch.arange(d // 2), torch.arange(d // 2) + d // 2], dim=-1).flatten()


def qdq_k_interleaved(k: torch.Tensor, gs: int) -> torch.Tensor:
    """K's 4-bit round trip in ET's head_dim order, k in HF's order on the last dim."""
    p = interleave_perm(k.shape[-1]).to(k.device)
    out = torch.empty_like(k)
    out[..., p] = qdq_fq4(k[..., p], gs)
    return out


# --------------------------------------------------------------------------------------------
# weights

class DictSource:
    """Tensors by checkpoint name from an in-memory dict (tests)."""

    def __init__(self, sd: dict, cfg: MConfig):
        self.sd, self.cfg = sd, cfg

    def has(self, name: str) -> bool:
        return name in self.sd

    def tensor(self, name: str) -> torch.Tensor:
        return self.sd[name]


class Checkpoint:
    """Tensors by name over model.safetensors.index.json's shards."""

    def __init__(self, snapshot: str):
        from safetensors import safe_open
        self.snapshot = snapshot
        idx = os.path.join(snapshot, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                self.wm = json.load(f)["weight_map"]
        else:
            fn = "model.safetensors"
            with safe_open(os.path.join(snapshot, fn), framework="pt", device="cpu") as h:
                self.wm = {k: fn for k in h.keys()}
        self.handles = {fn: safe_open(os.path.join(snapshot, fn), framework="pt", device="cpu")
                        for fn in sorted(set(self.wm.values()))}
        self.cfg = MConfig.from_path(snapshot)

    def has(self, name: str) -> bool:
        return name in self.wm

    def tensor(self, name: str) -> torch.Tensor:
        return self.handles[self.wm[name]].get_tensor(name)


def linear_weight(src, base: str, rows=None, device=None) -> torch.Tensor:
    """The [out, in] bf16 weight of `base` (only `rows` of it, if given): `.weight` as stored, or the packed codes
    dequantised. With a GPU `device` the codes cross to it packed and are dequantised there."""
    if src.has(base + ".weight"):
        w = src.tensor(base + ".weight")
        return w if rows is None else w[rows]
    if not src.has(base + ".weight_packed"):
        raise KeyError(f"{base}: neither .weight nor .weight_packed in the checkpoint")
    p, s, o = (src.tensor(base + n) for n in (".weight_packed", ".weight_scale", ".weight_offset"))
    if rows is not None:
        p, s, o = p[rows], s[rows], o[rows]
    gs = src.cfg.group_size or 256
    if device is not None and device.type != "cpu":
        return dequant_fq4(p.to(device), s.to(device), o.to(device), gs)
    if p.shape[0] <= 256:
        return dequant_fq4(p, s, o, gs)
    # 256 rows at a time: the fp32 temporaries stay in the cache (the same values, a third of the time)
    w = torch.empty(p.shape[0], p.shape[1] * 2, dtype=torch.bfloat16)
    for r in range(0, p.shape[0], 256):
        w[r:r + 256] = dequant_fq4(p[r:r + 256], s[r:r + 256], o[r:r + 256], gs)
    return w


def load_layer(src, c: MConfig, i: int, device=None) -> dict:
    """Layer i's tensors, keys relative to the layer."""
    p = f"{TEXT}layers.{i}."
    d = {n: linear_weight(src, p + n, device=device) for n in LINEARS}
    d.update({n: src.tensor(p + n + ".weight") for n in NORMS})
    return d


# --------------------------------------------------------------------------------------------
# arithmetic

class Ops:
    """Recipe, activation dtype and device."""

    def __init__(self, recipe: str = "qat", mode: str = "bf16", device: str = "cpu", split_scale: int = 1):
        if recipe not in RECIPES or mode not in ("bf16", "f32"):
            raise ValueError(f"recipe {recipe!r} / mode {mode!r}")
        self.recipe, self.mode, self.device = recipe, mode, torch.device(device)
        self.split_scale = split_scale
        self.dt = torch.bfloat16 if mode == "bf16" else torch.float32
        self.qat = recipe == "qat"

    def w(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(device=self.device, dtype=self.dt)

    def linear(self, x: torch.Tensor, w: torch.Tensor, split: bool = False) -> torch.Tensor:
        """`split`: an input whose columns several cards produce (o_proj's heads, down's intermediate); with
        split_scale N each of its N equal column ranges takes its own int8 scale."""
        if not self.qat:
            return F.linear(x, self.w(w))
        if split and self.split_scale > 1:
            xh = torch.cat([c * s for c, s in (quant_act_int8(part, self.mode == "bf16")
                                               for part in x.chunk(self.split_scale, dim=-1))], dim=-1)
        else:
            codes, scale = quant_act_int8(x, self.mode == "bf16")
            xh = codes * scale
        if self.mode == "f32":
            return F.linear(xh, w.to(device=self.device, dtype=torch.float32))
        xh = xh.bfloat16()
        w = w.to(device=self.device, dtype=torch.bfloat16)
        if self.device.type != "cpu":
            # the CPU's bf16 GEMM (cpu_bf16.py) spelled out: the bf16 values' fp32 sums, rounded once
            return F.linear(xh.float(), w.float()).bfloat16()
        # ET's packed linear runs output tiles of 128 rows
        return torch.cat([F.linear(xh, w[r:r + 128]) for r in range(0, w.shape[0], 128)], dim=-1)

    # norms
    def norm(self, x: torch.Tensor, w: torch.Tensor | None, eps: float, centred: bool) -> torch.Tensor:
        """A layer norm (centred, gain 1 + w), the final norm (plain gain) or a weightless one (w None)."""
        if self.qat:
            if w is None:
                return F.rms_norm(x, (x.shape[-1],), None, eps)
            gain = (w.to(torch.bfloat16) + (1.0 if centred else 0.0)).float().to(self.device)
            return F.rms_norm(x.float(), (x.shape[-1],), gain, eps).to(self.dt)
        h = x.float()
        if centred:                                   # MuseGlimmerTextCenteredRMSNorm
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
            return (h * (1.0 + w.float().to(self.device))).to(self.dt)
        h = h * torch.pow(h.pow(2).mean(-1, keepdim=True) + eps, -0.5)    # MuseGlimmerRMSNorm
        if w is not None:
            h = h * w.float().to(self.device)
        return h.to(self.dt)


def rope_cos_sin(ops: Ops, positions: torch.Tensor, head_dim: int, theta: float):
    """[T, head_dim / 2] fp32 each: f = pos * theta^(-2i/d)."""
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=ops.device) / head_dim))
    f = torch.outer(positions.to(ops.device).float(), inv)
    return torch.cos(f), torch.sin(f)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(ops: Ops, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, H, T, d] in HF's half-split order. hf: x * cos + rotate_half(x) * sin with cos/sin rounded to the
    activation dtype (HF's rotary embedding and apply_rotary_pos_emb); qat: ET's rotation in fp32, rounded once."""
    if not ops.qat:
        c, s = torch.cat((cos, cos), -1).to(ops.dt), torch.cat((sin, sin), -1).to(ops.dt)
        return (x * c) + (rotate_half(x) * s)
    h = x.shape[-1] // 2
    xc = x.float()
    x1, x2 = xc[..., :h], xc[..., h:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).to(x.dtype)


def visible(q_idx: torch.Tensor, k_idx: torch.Tensor, window: int | None) -> torch.Tensor:
    """[Tq, Tk] bool: causal, and inside the window when there is one: q - W < k <= q."""
    ok = k_idx[None, :] <= q_idx[:, None]
    if window is not None:
        ok = ok & ((q_idx[:, None] - k_idx[None, :]) < window)
    return ok


def attention_hf(q, k, v, ok, n_rep: int, scaling: float):
    """transformers' eager_attention_forward: q [B, H, T, d], k/v [B, Hkv, L, d], ok bool [.., Tq, Tk]."""
    kk = k.repeat_interleave(n_rep, dim=1)
    vv = v.repeat_interleave(n_rep, dim=1)
    s = torch.matmul(q, kk.transpose(2, 3)) * scaling
    s = s + torch.where(ok, 0.0, torch.finfo(s.dtype).min).to(s.dtype)
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(p, vv)


def attention_f32(q, k, v, ok, n_rep: int, scaling: float):
    """The qat recipe's attention: fp32 scores, softmax and P V, rounded once to q's dtype. Same arguments."""
    kk = k.float().repeat_interleave(n_rep, dim=1)
    vv = v.float().repeat_interleave(n_rep, dim=1)
    s = torch.matmul(q.float(), kk.transpose(2, 3)) * scaling
    s = s.masked_fill(~ok, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1), vv).to(q.dtype)


# --------------------------------------------------------------------------------------------
# the model

class Recorder:
    """What a forward leaves behind, in the golden layout (the other references' names). With `sink` (a GoldenFile)
    the prompt rows of the taps it holds go straight into the file; without, everything is kept in memory."""

    def __init__(self, prompt_len: int, sink=None):
        self.prompt_len = prompt_len
        self.t: dict[str, list] = {}
        self.sink = sink
        self.rows: dict[str, int] = {}

    def add(self, name: str, x: torch.Tensor) -> None:
        if self.sink is None:
            self.t.setdefault(name, []).append(x.detach().cpu().clone())
            return
        r = self.rows.get(name, 0)
        self.rows[name] = r + x.shape[0]
        n = min(x.shape[0], self.prompt_len - r)
        if n > 0 and name in self.sink.specs:
            self.sink.put(name, r, x[:n])


TAP_KINDS = {"all": ("embed", "mixer.", "mlp.", "resid."), "resid": ("resid.",), "none": ()}
_ST = {torch.float32: "F32", torch.bfloat16: "BF16", torch.int32: "I32"}
_ST_BYTES = {"F32": 4, "BF16": 2, "I32": 4}


class GoldenFile:
    """A safetensors file written in place: the header and every tensor's extent are fixed at the start, the rows are
    stored as they arrive (a memory map), the metadata goes in at close. `specs`: name -> (torch dtype, shape)."""

    def __init__(self, path: str, specs: dict, meta_bytes: int):
        import numpy as np
        self.np = np
        self.path, self.tmp = path, path + ".partial"
        # 4-byte tensors first: every extent stays aligned to its element
        order = sorted(specs, key=lambda k: (-_ST_BYTES[_ST[specs[k][0]]], k))
        self.specs, self.head, off = {}, {}, 0
        for k in order:
            dt, shape = _ST[specs[k][0]], [int(d) for d in shape_of(specs[k][1])]
            size = _ST_BYTES[dt] * int(np.prod(shape, dtype=np.int64))
            self.head[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}
            self.specs[k] = (dt, shape, off)
            off += size
        self.hlen = (len(json.dumps(self.head)) + meta_bytes + 64 + 7) // 8 * 8
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(self.tmp, "wb") as f:
            f.truncate(8 + self.hlen + off)
        self.mm = np.memmap(self.tmp, mode="r+", dtype=np.uint8)

    def array(self, name: str):
        """The tensor as a numpy view of the file (bf16 as uint16)."""
        dt, shape, off = self.specs[name]
        npdt = {"F32": self.np.float32, "BF16": self.np.uint16, "I32": self.np.int32}[dt]
        n = _ST_BYTES[dt] * int(self.np.prod(shape, dtype=self.np.int64))
        return self.mm[8 + self.hlen + off: 8 + self.hlen + off + n].view(npdt).reshape(shape)

    def put(self, name: str, row: int, x: torch.Tensor) -> None:
        dt = self.specs[name][0]
        x = x.detach().cpu()
        if dt == "BF16":
            x = x.to(torch.bfloat16).contiguous().view(torch.int16)
        else:
            x = x.to(torch.int32 if dt == "I32" else torch.float32).contiguous()
        a = self.array(name)
        a[row: row + x.shape[0]] = x.numpy().view(a.dtype)

    def close(self, meta: dict) -> None:
        head = json.dumps({"__metadata__": meta, **self.head}).encode()
        if len(head) > self.hlen:
            raise SystemExit(f"{self.path}: the header grew past its {self.hlen} reserved bytes")
        self.mm[:8] = self.np.frombuffer(self.hlen.to_bytes(8, "little"), dtype=self.np.uint8)
        self.mm[8: 8 + self.hlen] = self.np.frombuffer(head.ljust(self.hlen), dtype=self.np.uint8)
        self.mm.flush()
        del self.mm
        os.replace(self.tmp, self.path)


def shape_of(s) -> tuple:
    return tuple(s) if isinstance(s, (tuple, list)) else (s,)


class MuseRef:
    """The reference, layer at a time. `src` is a Checkpoint or a DictSource."""

    def __init__(self, c: MConfig, src, recipe: str = "qat", mode: str = "bf16", device: str = "cpu",
                 prefetch: bool = True, split_scale: int = 1):
        self.c, self.src, self.ops = c, src, Ops(recipe, mode, device, split_scale)
        self.norm_w = src.tensor(TEXT + "norm.weight")
        self.lm_head = self.ops.w(linear_weight(src, "lm_head"))
        self.pf = None
        if prefetch and self.ops.device.type == "cpu":   # a GPU run dequantises on the card, in the forward's thread
            self.pf = stream_mod()._Prefetch(lambda i: load_layer(src, c, i), c.num_hidden_layers)
        self.load_seconds = 0.0

    def layer(self, i: int) -> dict:
        t = time.time()
        d = self.pf.get(i) if self.pf else load_layer(self.src, self.c, i, self.ops.device)
        self.load_seconds += time.time() - t
        # the linears once in the forward's dtype and on its device, for every context of the pass
        return {k: self.ops.w(v) if k in LINEARS else v for k, v in d.items()}

    def new_cache(self) -> list:
        return [None] * self.c.num_hidden_layers

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """[T] -> [1, T, D]: the int4 embedding rows, then the weightless norm."""
        e = self.ops.w(linear_weight(self.src, TEXT + "embed_tokens", ids))
        return self.ops.norm(e, None, self.c.rms_norm_eps, False)[None]

    def attn(self, i: int, lw: dict, x: torch.Tensor, q_idx: torch.Tensor, cos, sin, cache) -> torch.Tensor:
        """x [1, T, D] (input_layernorm output); q_idx [T] absolute positions; cache None or the per-layer list."""
        c, ops = self.c, self.ops
        B, T, _ = x.shape
        d, H, Hkv = c.head_dim, c.num_attention_heads, c.num_key_value_heads
        q = ops.linear(x, lw["self_attn.q_proj"]).view(B, T, H, d)
        k = ops.linear(x, lw["self_attn.k_proj"]).view(B, T, Hkv, d)
        v = ops.linear(x, lw["self_attn.v_proj"]).view(B, T, Hkv, d)
        g = ops.linear(x, lw["self_attn.gate_proj"])
        q = ops.norm(q, None, c.rms_norm_eps, False)
        q = (q.float() * c.qk_scale_factor).to(q.dtype) if ops.qat else q * c.qk_scale_factor
        k = ops.norm(k, None, c.rms_norm_eps, False)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        sliding = c.is_sliding(i)
        if sliding:
            q, k = apply_rope(ops, q, cos, sin), apply_rope(ops, k, cos, sin)
        elif ops.qat:                                     # the 4-bit K/V of the global layers
            k, v = qdq_k_interleaved(k, c.kv_group_size), qdq_fq4(v, c.kv_group_size)
        window = c.sliding_window if sliding else None
        k_idx = q_idx
        if cache is not None:
            if cache[i] is not None:
                pk, pv, pidx = cache[i]
                k, v, k_idx = torch.cat([pk, k], 2), torch.cat([pv, v], 2), torch.cat([pidx, q_idx])
            keep = k.shape[2] if window is None else window - 1
            cache[i] = (k[:, :, -keep:], v[:, :, -keep:], k_idx[-keep:])
        ok = visible(q_idx.to(ops.device), k_idx.to(ops.device), window)
        o = (attention_f32 if ops.qat else attention_hf)(q, k, v, ok, c.n_rep, d ** -0.5)
        o = o.transpose(1, 2).reshape(B, T, H * d)
        if ops.qat:
            o = (torch.sigmoid(g.view(B, T, H, d)) * o.view(B, T, H, d)).reshape(B, T, H * d)
        else:
            o = o * torch.sigmoid(g)
        return ops.linear(o, lw["self_attn.o_proj"], split=True)

    def mlp(self, lw: dict, x: torch.Tensor) -> torch.Tensor:
        ops = self.ops
        gate, up = ops.linear(x, lw["mlp.gate_proj"]), ops.linear(x, lw["mlp.up_proj"])
        if ops.qat:
            g = gate.float()
            h = (g * torch.sigmoid(g) * up.float()).to(gate.dtype)
        else:
            h = F.silu(gate) * up
        return ops.linear(h, lw["mlp.down_proj"], split=True)

    def decoder_layer(self, i, lw, h, q_idx, cos, sin, cache, rec=None):
        c, ops = self.c, self.ops
        a = self.attn(i, lw, ops.norm(h, lw["input_layernorm"], c.rms_norm_eps, True), q_idx, cos, sin, cache)
        a = ops.norm(a, lw["post_attention_layernorm"], c.post_norm_eps, True)
        h = h + a
        m = self.mlp(lw, ops.norm(h, lw["pre_feedforward_layernorm"], c.rms_norm_eps, True))
        m = ops.norm(m, lw["post_feedforward_layernorm"], c.post_norm_eps, True)
        h = h + m
        if rec:
            rec.add(f"mixer.L{i}", a[0])
            rec.add(f"mlp.L{i}", m[0])
            rec.add(f"resid.L{i}", h[0])
        return h

    @torch.no_grad()
    def forward_many(self, jobs: list) -> list:
        """Several contexts through every layer, each layer's weights loaded once for all of them. A job is
        (ids, pos0, cache, rec); returns each one's fp32 logits [T, vocab]."""
        c = self.c
        st = []
        for ids, pos0, cache, rec in jobs:
            ids = torch.as_tensor(ids, dtype=torch.long).flatten()
            pos = torch.arange(pos0, pos0 + ids.numel())
            cos, sin = rope_cos_sin(self.ops, pos, c.head_dim, c.rope_theta)
            h = self.embed(ids)
            if rec:
                rec.add("embed", h[0])
            st.append([h, pos, cos, sin, cache, rec])
        for i in range(c.num_hidden_layers):
            lw = self.layer(i)
            for s in st:
                s[0] = self.decoder_layer(i, lw, *s)
            del lw
        return [self.head(s[0][0]) for s in st]

    def forward(self, ids, pos0: int, cache: list, rec: Recorder | None = None) -> torch.Tensor:
        """Tokens `ids` at positions pos0.. through every layer; returns fp32 logits [T, vocab]."""
        return self.forward_many([(ids, pos0, cache, rec)])[0]

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """Final norm, lm_head and the soft cap -> fp32 logits."""
        c, ops = self.c, self.ops
        x = ops.norm(h, self.norm_w, c.rms_norm_eps, False)
        logits = ops.linear(x, self.lm_head)
        if ops.qat:
            mult = torch.tensor(c.output_multiplier, dtype=torch.float32, device=ops.device)
            cap = torch.tensor(c.final_logit_softcapping, dtype=torch.float32, device=ops.device)
            return torch.tanh(logits.float() * mult / cap) * cap
        logits = logits * c.output_multiplier
        logits = logits / c.final_logit_softcapping
        return (torch.tanh(logits) * c.final_logit_softcapping).float()

    def generate(self, ids, n: int, rec: Recorder | None = None, log=None, force=None):
        """Prompt forward, then n greedy steps through the cache. Returns (logits [T + n, V], tokens [n]):
        tokens[0] = argmax(logits[T - 1]); logits[T + j] consumed tokens[j]. `force`: ids teacher-forced instead."""
        cache = self.new_cache()
        ids = list(ids)
        t = time.time()
        rows = [self.forward(ids, 0, cache, rec)]
        if log:
            log(f"prompt forward ({len(ids)} ids): {time.time() - t:.1f}s")
        toks: list[int] = []
        for step in range(n):
            nxt = int(torch.argmax(rows[-1][-1])) if force is None else int(force[step])
            toks.append(nxt)
            t = time.time()
            rows.append(self.forward([nxt], len(ids) + step, cache, rec))
            if log:
                log(f"  step {step}: token {nxt}, {time.time() - t:.1f}s")
        return torch.cat(rows, dim=0), toks


def nll(logits: torch.Tensor, ids) -> torch.Tensor:
    """Per-position negative log-likelihood of ids[t + 1] under logits[t] (fp32), [T - 1]."""
    ids = torch.as_tensor(ids, dtype=torch.long).flatten()
    lp = torch.log_softmax(logits[: ids.numel() - 1].float(), dim=-1)
    return -lp.gather(1, ids[1:, None])[:, 0]


# --------------------------------------------------------------------------------------------
# CLI

def _read_ids(path: str) -> list[int]:
    with open(path, encoding="utf-8") as f:
        ids = [int(x) for x in f.read().split()]
    if not ids:
        raise SystemExit(f"{path} is empty")
    return ids


def _check_names(src, c):
    missing = [b for b in expected_bases(c) if not (src.has(b + ".weight") or src.has(b + ".weight_packed"))]
    if missing:
        raise SystemExit(f"checkpoint lacks {len(missing)} text tensors, e.g. {missing[:5]}")


def _force_ids(path: str, gen: int) -> list[int]:
    """--force: a file of ids, or the `tokens` of another golden file."""
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            ids = [int(x) for x in f.get_tensor("tokens")]
    else:
        ids = _read_ids(path)
    if len(ids) < gen:
        raise SystemExit(f"--force {path} has {len(ids)} ids, --gen is {gen}")
    return ids[:gen]


def cmd_run(a) -> None:
    import numpy as np
    t0 = time.time()
    if len(a.prompt) != len(a.out) or (a.force and len(a.force) != len(a.prompt)):
        raise SystemExit("run: one --out (and, when forcing, one --force) for every --prompt")
    device = "cpu"
    if a.device != "cpu":
        # device.py pins and checks fp32; the qat recipe's bf16 mode runs its GEMMs as fp32 sums rounded once there
        if a.mode != "f32" and a.recipe != "qat":
            raise SystemExit("run --device: f32, or the qat recipe's bf16 (the hf recipe's bf16 runs on the CPU)")
        spec = importlib.util.spec_from_file_location("muse_oracle_device", os.path.join(_HERE, "device.py"))
        devices = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(devices)
        device = devices.describe(devices.setup(a.device))
    print(f"torch {torch.__version__}, intra-op threads {torch.get_num_threads()}", flush=True)
    src = Checkpoint(a.snapshot)
    c = src.cfg
    if a.layers:
        c.num_hidden_layers, c.layer_types = a.layers, c.layer_types[: a.layers]
    _check_names(src, c)
    L, D, V = c.num_hidden_layers, c.hidden_size, c.vocab_size
    print(f"{a.snapshot}: {L} layers ({len(c.global_layers())} global), "
          f"{'fractional_q4 g%d' % c.group_size if c.group_size else 'bf16'}; recipe {a.recipe}, mode {a.mode}; "
          f"gen {a.gen}", flush=True)
    ref = MuseRef(c, src, recipe=a.recipe, mode=a.mode, device=a.device, split_scale=a.split_scale)
    taps = [n for n in ["embed"] + [f"{k}L{i}" for i in range(L) for k in ("mixer.", "mlp.", "resid.")]
            if n.startswith(TAP_KINDS[a.taps])]
    runs = []
    for k, (path, out) in enumerate(zip(a.prompt, a.out)):
        ids = _read_ids(path)
        if len(ids) > a.max_prompt:
            raise SystemExit(f"{path} is {len(ids)} ids, --max-prompt is {a.max_prompt}")
        force = _force_ids(a.force[k], a.gen) if a.force else None
        T = len(ids)
        specs = {"logits": (torch.float32, (T + a.gen, V)), "tokens": (torch.int32, a.gen),
                 "nll": (torch.float32, T - 1)}
        specs.update({n: (ref.ops.dt, (T, D)) for n in taps})
        meta = {"snapshot": os.path.abspath(a.snapshot), "prompt_ids": " ".join(map(str, ids)),
                "n_prompt": str(T), "gen": str(a.gen), "recipe": a.recipe, "mode": a.mode,
                "reference": "tools/oracle/muse_ref.py (Muse Glimmer 1.5, layer at a time)",
                "weights": f"fractional_q4 g{c.group_size} packed_quant_config rule" if c.group_size
                else "bf16 as stored",
                "torch": torch.__version__, "threads": str(torch.get_num_threads()), "device": device,
                "taps": a.taps, "layers": str(L), "chunk": str(a.chunk or T + a.gen),
                "split_scale": str(a.split_scale),
                "tokens_from": "greedy" if force is None else f"forced in the prompt pass ({a.force[k]})"}
        f = GoldenFile(out, specs, len(json.dumps(meta)) + 256)
        runs.append({"ids": ids, "feed": ids + (force or []), "force": force, "file": f, "rec": Recorder(T, f),
                     "cache": ref.new_cache(), "done": 0, "toks": [], "meta": meta, "last": None})
        print(f"{path}: {T} ids{'' if force is None else ' + %d forced' % a.gen} -> {out}", flush=True)
    chunk = a.chunk or max(len(r["feed"]) for r in runs)
    n_pass = 0
    while True:
        batch = [r for r in runs if r["done"] < len(r["feed"])]
        if not batch:
            break
        t = time.time()
        jobs = [(r["feed"][r["done"]: r["done"] + chunk], r["done"], r["cache"], r["rec"]) for r in batch]
        for r, job, lg in zip(batch, jobs, ref.forward_many(jobs)):
            r["file"].put("logits", r["done"], lg)
            r["done"] += len(job[0])
            r["last"] = lg[-1].clone()
        print(f"prompt pass {n_pass}: rows {[len(j[0]) for j in jobs]}, {time.time() - t:.1f}s", flush=True)
        n_pass += 1
    greedy = [r for r in runs if r["force"] is None]
    for step in range(a.gen if greedy else 0):
        t = time.time()
        for r in greedy:
            r["toks"].append(int(torch.argmax(r["last"])))
        jobs = [([r["toks"][-1]], len(r["ids"]) + step, r["cache"], r["rec"]) for r in greedy]
        for r, lg in zip(greedy, ref.forward_many(jobs)):
            r["file"].put("logits", len(r["ids"]) + step, lg)
            r["last"] = lg[-1]
        print(f"  step {step}: tokens {[r['toks'][-1] for r in greedy]}, {time.time() - t:.1f}s", flush=True)
    for r in runs:
        f, ids, toks = r["file"], r["ids"], r["force"] or r["toks"]
        T = len(ids)
        f.put("tokens", 0, torch.tensor(toks, dtype=torch.int32))
        lg = f.array("logits")
        total = 0.0
        for s in range(0, T + a.gen, 1024):
            rows = torch.from_numpy(np.array(lg[s: s + 1024]))
            if not torch.isfinite(rows).all():
                raise SystemExit(f"{f.path}: logits rows from {s} are not finite - the weights are wrong")
            e = min(s + 1024, T - 1)
            if e > s:
                part = nll(rows[: e - s], ids[s: e + 1])
                f.put("nll", s, part)
                total += float(part.double().sum())
        ppl = float(np.exp(total / (T - 1))) if T > 1 else float("nan")
        f.close({**r["meta"], "ppl": f"{ppl:.6g}"})
        print(f"wrote {f.path}: {len(f.specs)} tensors; prompt perplexity {ppl:.4g}; tokens {toks}", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"layer-load wait {ref.load_seconds:.1f}s; wall {time.time() - t0:.1f}s; peak RSS {rss:.1f} GiB")
    # the prefetch of the next pass's first layer is still running: an interpreter that ends under it aborts
    for th, _ in list(ref.pf.jobs.values()) if ref.pf else []:
        th.join()


def cmd_facts(a) -> None:
    c = MConfig.from_path(a.path)
    L = c.num_hidden_layers
    print(f"layers {L}: global (NoPE, 4-bit K/V in qat) at {c.global_layers()}, the other "
          f"{L - len(c.global_layers())} sliding (window {c.sliding_window} incl. the query, RoPE theta "
          f"{c.rope_theta:g})")
    print(f"hidden {c.hidden_size}, eps {c.rms_norm_eps} / post {c.post_norm_eps}; heads {c.num_attention_heads}/"
          f"{c.num_key_value_heads} (GQA {c.n_rep}) x {c.head_dim}, qk scale {c.qk_scale_factor}; SwiGLU "
          f"{c.intermediate_size}; head x {c.output_multiplier} capped {c.final_logit_softcapping}")
    print(f"vocab {c.vocab_size}, BOS {c.bos_token_id}, EOS {c.eos_token_ids}; weights "
          f"{'fractional_q4 g%d' % c.group_size if c.group_size else 'bf16'}, K/V groups {c.kv_group_size}")
    snap = a.path if os.path.isdir(a.path) else os.path.dirname(a.path)
    idx = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        text = {n for n in wm if not n.startswith(("model.vision_", "model.vision_tower."))}
        want = set()
        for b in expected_bases(c):
            want |= {b + n for n in (".weight_packed", ".weight_scale", ".weight_offset")} \
                if b + ".weight_packed" in wm else {b + ".weight"}
        print(f"index: {len(wm)} entries, {len(text)} text; missing {sorted(want - text)[:5]}, "
              f"unexpected {sorted(text - want)[:5]}")
        vis = [n for n in wm if n.startswith(("model.vision_", "model.vision_tower."))]
        if vis:
            by_pfx = {}
            for n in vis:
                p = ".".join(n.split(".")[:2])
                by_pfx[p] = by_pfx.get(p, 0) + 1
            print(f"vision tensors skipped: {len(vis)} ({', '.join(f'{k}: {v}' for k, v in sorted(by_pfx.items()))})")
    tok_path = os.path.join(snap, "tokenizer.json")
    if os.path.exists(tok_path):
        with open(tok_path, encoding="utf-8") as f:
            tj = json.load(f)
        print(f"tokenizer.json: truncation={tj.get('truncation')!r}, padding={tj.get('padding')!r}")


def cmd_weights(a) -> None:
    """Compare every dequantised INT4 language-model module against the BF16 release, one tensor at a time."""
    t0 = time.time()
    int4 = Checkpoint(a.int4_snapshot)
    bf16 = Checkpoint(a.bf16_snapshot)
    c = int4.cfg
    _check_names(int4, c)
    _check_names(bf16, c)
    n_exact = 0
    n_checked = 0
    worst_cos = 1.0
    worst_cos_name = ""
    worst_abs = 0.0
    worst_abs_name = ""
    worst_step = 0.0
    worst_step_name = ""
    bad = []
    for base in expected_bases(c):
        is_packed = int4.has(base + ".weight_packed")
        wb = bf16.tensor(base + ".weight")
        wi = linear_weight(int4, base) if is_packed else int4.tensor(base + ".weight")
        if wi.shape != wb.shape or wi.dtype != wb.dtype:
            bad.append(f"{base}: shape/dtype {tuple(wi.shape)}/{wi.dtype} vs {tuple(wb.shape)}/{wb.dtype}")
            continue
        exact = torch.equal(wi, wb)
        n_exact += int(exact)
        n_checked += 1
        diff = (wi.float() - wb.float()).abs()
        mabs = float(diff.max().item())
        cos = float(F.cosine_similarity(wi.float().reshape(-1), wb.float().reshape(-1), dim=0).item())
        if cos < worst_cos:
            worst_cos, worst_cos_name = cos, base
        if mabs > worst_abs:
            worst_abs, worst_abs_name = mabs, base
        step_info = ""
        if is_packed:
            s = int4.tensor(base + ".weight_scale").float().repeat_interleave(c.group_size or 256, dim=-1)
            mstep = float((diff / s.clamp_min(1e-12)).max().item())
            if mstep > worst_step:
                worst_step, worst_step_name = mstep, base
            step_info = f" max_abs/s={mstep:.3f}"
        if cos < 0.95:
            bad.append(f"{base}: low cos={cos:.6f} max_abs={mabs:.6g}{step_info}")
        if a.verbose or not exact and n_checked <= 10:
            pct = float((wi == wb).float().mean().item() * 100.0)
            print(f"  {base}: shape={tuple(wb.shape)} exact={exact} ({pct:.2f}%) cos={cos:.6f} max_abs={mabs:.6g}{step_info}",
                  flush=True)
        del wb, wi, diff
    print(f"weights: checked {n_checked} language-model tensors in {time.time() - t0:.1f}s; "
          f"byte-exact {n_exact}/{n_checked}; worst cos {worst_cos:.6f} ({worst_cos_name}), "
          f"worst max_abs {worst_abs:.6g} ({worst_abs_name}), worst max_abs/s {worst_step:.3f} ({worst_step_name})")
    if bad:
        raise SystemExit(f"weights FAIL ({len(bad)} mismatched): {bad[:5]}")
    if a.strict and n_exact != n_checked:
        raise SystemExit(f"weights --strict FAIL: {n_exact}/{n_checked} byte-exact")


def cmd_hfcheck(a) -> None:
    """Bitwise parity on real weights: MuseRef(hf) vs transformers' unmodified MuseGlimmerForConditionalGeneration."""
    check_transformers_pin()
    from transformers.models.muse_glimmer import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
    t0 = time.time()
    src = Checkpoint(a.snapshot)
    L = a.layers or src.cfg.num_hidden_layers
    with open(os.path.join(a.snapshot, "config.json"), encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg.pop("quantization_config", None)
    raw_cfg["text_config"]["num_hidden_layers"] = L
    raw_cfg["text_config"]["layer_types"] = raw_cfg["text_config"]["layer_types"][:L]
    raw_cfg["text_config"]["layer_rope_theta"] = raw_cfg["text_config"]["layer_rope_theta"][:L]
    # Also shrink the unused vision config so HF instantiation stays tiny and fast.
    if "vision_config" in raw_cfg:
        raw_cfg["vision_config"]["num_hidden_layers"] = 1
        if "layer_types" in raw_cfg["vision_config"]:
            raw_cfg["vision_config"]["layer_types"] = raw_cfg["vision_config"]["layer_types"][:1]
    hf_cfg = MuseGlimmerConfig(**raw_cfg)
    c = MConfig.from_dict(raw_cfg)
    c.group_size = src.cfg.group_size
    dtype = torch.bfloat16 if a.mode == "bf16" else torch.float32
    ids = _read_ids(a.prompt)[: a.n] if a.prompt else [200000, 791, 1495, 1990, 574, 3815, 297, 456]
    # Materialise the L-layer dense language-model state dict once from `src` (either bf16 or dequantised INT4).
    sd = {
        TEXT + "embed_tokens.weight": linear_weight(src, TEXT + "embed_tokens").to(dtype),
        "lm_head.weight": linear_weight(src, "lm_head").to(dtype),
        TEXT + "norm.weight": src.tensor(TEXT + "norm.weight").to(dtype),
    }
    for i in range(L):
        p = f"{TEXT}layers.{i}."
        for n in LINEARS:
            sd[p + n + ".weight"] = linear_weight(src, p + n).to(dtype)
        for n in NORMS:
            sd[p + n + ".weight"] = src.tensor(p + n + ".weight").to(dtype)
    print(f"hfcheck: loaded {L} layers ({len(sd)} tensors, {a.mode}) in {time.time() - t0:.1f}s", flush=True)
    model = MuseGlimmerForConditionalGeneration._from_config(hf_cfg, dtype=dtype, attn_implementation="eager").eval()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected or any(".vision_" not in k and "perception_emb_norm" not in k for k in missing):
        raise SystemExit(f"hfcheck state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    ref = MuseRef(c, DictSource(sd, c), recipe="hf", mode=a.mode, prefetch=False)
    cache = ref.new_cache()
    rec = Recorder(len(ids))
    with torch.no_grad():
        hf_out = model(input_ids=torch.tensor([ids]), use_cache=True, output_hidden_states=True)
    ref_logits = ref.forward(ids, 0, cache, rec)
    hf_logits = hf_out.logits[0].float()
    if not torch.equal(ref_logits, hf_logits):
        raise SystemExit(f"hfcheck FAIL on prompt logits: max_abs={(ref_logits - hf_logits).abs().max().item()}")
    for i in range(L - 1):
        r_h = rec.t[f"resid.L{i}"][0]
        h_h = hf_out.hidden_states[i + 1][0]
        if not torch.equal(r_h, h_h):
            raise SystemExit(f"hfcheck FAIL on resid.L{i}: max_abs={(r_h.float() - h_h.float()).abs().max().item()}")
    past = hf_out.past_key_values
    toks = []
    for step in range(a.gen):
        nxt = int(torch.argmax(ref_logits[-1]))
        toks.append(nxt)
        with torch.no_grad():
            o = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past = o.past_key_values
        ref_logits = ref.forward([nxt], len(ids) + step, cache)
        hf_logits = o.logits[0].float()
        if not torch.equal(ref_logits, hf_logits):
            raise SystemExit(f"hfcheck FAIL at decode step {step}: max_abs={(ref_logits - hf_logits).abs().max().item()}")
    print(f"hfcheck BITWISE OK: {L} layers, {len(ids)} prompt ids + {a.gen} decode steps ({a.mode}), "
          f"tokens={toks}, wall {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("snapshot")
    r.add_argument("--prompt", required=True, action="append", help="file of whitespace-separated token ids")
    r.add_argument("--out", required=True, action="append", help="one for every --prompt")
    r.add_argument("--chunk", type=int, default=0, help="rows of a prompt pass (default: the whole prompt)")
    r.add_argument("--taps", choices=tuple(TAP_KINDS), default="all", help="the per-layer taps the file keeps")
    r.add_argument("--layers", type=int, default=0, help="only the first N layers (a check of the tool)")
    r.add_argument("--split-scale", type=int, default=1,
                   help="qat: the inputs of o_proj and down_proj take an int8 scale for each of N equal column "
                        "ranges, as N cards that each hold a range would (default 1: one scale a row, the recipe)")
    r.add_argument("--gen", type=int, default=32)
    r.add_argument("--max-prompt", type=int, default=4096)
    r.add_argument("--recipe", choices=RECIPES, default="qat")
    r.add_argument("--mode", choices=("bf16", "f32"), default="bf16")
    r.add_argument("--device", default="cpu")
    r.add_argument("--force", action="append",
                   help="ids to teacher-force instead of the greedy argmax, one for every --prompt: a file of ids or "
                        "a golden file (its tokens); they run inside the prompt passes")
    f = sub.add_parser("facts")
    f.add_argument("path", help="snapshot directory or config.json")
    w = sub.add_parser("weights")
    w.add_argument("int4_snapshot", help="packed fractional_q4 INT4 snapshot")
    w.add_argument("bf16_snapshot", help="BF16 release snapshot")
    w.add_argument("--strict", action="store_true", help="require byte-for-byte equality on every tensor")
    w.add_argument("--verbose", action="store_true", help="print every module")
    h = sub.add_parser("hfcheck")
    h.add_argument("snapshot", help="BF16 or INT4 snapshot directory")
    h.add_argument("--layers", type=int, default=4, help="prefix of layers to check (default 4: 3 sliding + 1 global)")
    h.add_argument("--prompt", help="optional ids file")
    h.add_argument("--n", type=int, default=16, help="max prompt ids to use from --prompt")
    h.add_argument("--gen", type=int, default=4, help="cached decode steps")
    h.add_argument("--mode", choices=("bf16", "f32"), default="bf16")
    for _p in sub.choices.values():
        cpu_bf16.add_argument(_p)
    a = ap.parse_args()
    cpu_bf16.install(a.exact_bf16_gemm)
    {"run": cmd_run, "facts": cmd_facts, "weights": cmd_weights, "hfcheck": cmd_hfcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
