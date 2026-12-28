# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Write a deterministic tiny Muse Glimmer 1.5 checkpoint in the INT4 release's own form: `muse_glimmer` config with
the real text_config keys at small widths (8 layers [s, s, s, f] x 2, window 8, hidden 256, 4 query and 2 KV heads of
64, SwiGLU 512, vocabulary 512), every text linear, the embedding and lm_head packed fractional_q4 g256 (uint8
codes, fp16 scale and fractional offset) by qat_quantization_spec.json's formula, bf16 norms, and the two spec files
the reference reads (qat_quantization_spec.json's K/V groups of 32 on the full layers). No vision tensors.
qk_scale_factor is 43.7840518911 / sqrt(head_dim), the 30B's 3.87 at head_dim 128: ET's model computes it so and
its converter refuses any other value.

    python -m tools.oracle.muse_make_tiny OUT [--seed 15] [--bf16] [--layers N] [--real-widths]

--bf16 writes the dequantised weights as plain `.weight` tensors instead (the BF16 release's form).
--real-widths writes a few-layer synthetic checkpoint at the real 30B widths (hidden 6656, 32/2 heads x 128,
SwiGLU 19968, vocab 202048, window 2048) for exercising the loader and planner without the 16 GB checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from .muse_ref import LINEARS, NORMS, TEXT, dequant_fq4, quant_fq4

KINDS = ["sliding_attention"] * 3 + ["full_attention"]
GS = 256


def tiny_config(layers: int = 8, window: int = 8, real_widths: bool = False) -> dict:
    kinds = (KINDS * (layers // 4 + 1))[:layers]
    if real_widths:
        hidden, heads, kv, dim, ff, vocab = 6656, 32, 2, 128, 19968, 202048
        window, max_pos, bos, eos, pad = 2048, 1048576, 200000, 200001, 200018
        qk_scale = 3.87
    else:
        hidden, heads, kv, dim, ff, vocab = 256, 4, 2, 64, 512, 512
        max_pos, bos, eos, pad = 4096, 1, 2, 0
        qk_scale = 43.7840518911 / math.sqrt(dim)
    text = {
        "model_type": "muse_glimmer_text", "hidden_size": hidden, "num_hidden_layers": layers,
        "layer_types": kinds, "layer_rope_theta": [500000.0 if k == "sliding_attention" else 0 for k in kinds],
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": dim, "intermediate_size": ff,
        "vocab_size": vocab, "sliding_window": window, "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
        "qk_scale_factor": qk_scale, "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        "hidden_activation": "silu", "attention_bias": False, "attention_dropout": 0.0, "tie_word_embeddings": False,
        "max_position_embeddings": max_pos, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad, "initializer_range": 0.02, "use_cache": True,
    }
    vision = {"model_type": "muse_glimmer_vision", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
              "num_attention_heads": 4, "layer_types": ["window_attention", "full_attention"], "patch_size": 14,
              "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 4, "pos_emb_width": 4,
              "max_position_embeddings": 64, "hidden_act": "gelu", "layer_norm_eps": 1e-5,
              "use_ij_pos_encoding": True, "video_compression_ratio": 4,
              "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}
    return {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
            "dtype": "bfloat16", "image_token_id": vocab - 2, "video_token_id": vocab - 3, "out_hidden_size": hidden,
            "projector_hidden_act": "gelu", "projector_hidden_size": 128, "text_config": text,
            "vision_config": vision,
            "quantization_config": {"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": GS}}


def qat_spec(config: dict) -> dict:
    full = [i for i, k in enumerate(config["text_config"]["layer_types"]) if k == "full_attention"]
    return {"schema_version": "muse_glimmer_1_5_qat_spec_v1", "global_nope_layer_indices": full,
            "weights": {"format": "fractional_q4", "bits": 4, "group_size": GS},
            "activations": {"format": "int8", "granularity": "dynamic_per_token", "symmetry": "symmetric"},
            "kv_cache": {"format": "fractional_q4", "bits": 4, "group_size": 32, "axis": "head_dim (per token, per KV head)",
                         "layer_scope": "global_nope_only", "layer_indices": full}}


def make_tiny(out, seed: int = 15, bf16: bool = False, layers: int = 8, window: int = 8,
              real_widths: bool = False) -> dict:
    """Writes the checkpoint; returns the dequantised bf16 state dict by checkpoint base name + `.weight`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    config = tiny_config(layers, window, real_widths=real_widths)
    t = config["text_config"]
    D, H, Hkv, d, ff, V = (t[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                                          "intermediate_size", "vocab_size"))
    if bf16:
        config.pop("quantization_config")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "qat_quantization_spec.json").write_text(json.dumps(qat_spec(config), indent=2) + "\n")
    stored, dense = {}, {}

    def linear(base, shape, gain):
        w = torch.randn(shape, generator=rng) * gain
        # a few wide groups and a constant one, so span, the |high| fallback and clamping are all exercised
        w[0, :GS] *= 8
        w[-1, -GS:] = 1e-3
        p, s, o = quant_fq4(w, GS)
        dense[base + ".weight"] = dequant_fq4(p, s, o, GS)
        if bf16:
            stored[base + ".weight"] = dense[base + ".weight"]
        else:
            stored.update({base + ".weight_packed": p, base + ".weight_scale": s, base + ".weight_offset": o})

    def norm(name, gain, bias):
        stored[name] = dense[name] = (torch.randn(D, generator=rng) * gain + bias).to(torch.bfloat16)

    linear(TEXT + "embed_tokens", (V, D), 1.0)
    linear("lm_head", (V, D), 0.08)
    norm(TEXT + "norm.weight", 0.1, 1.0)
    shapes = {"self_attn.q_proj": (H * d, D), "self_attn.k_proj": (Hkv * d, D), "self_attn.v_proj": (Hkv * d, D),
              "self_attn.gate_proj": (H * d, D), "self_attn.o_proj": (D, H * d), "mlp.gate_proj": (ff, D),
              "mlp.up_proj": (ff, D), "mlp.down_proj": (D, ff)}
    for i in range(layers):
        p = f"{TEXT}layers.{i}."
        for n in LINEARS:
            linear(p + n, shapes[n], 0.08)
        for n in NORMS:                       # zero-centred gains: 1 + w
            norm(p + n + ".weight", 0.1, 0.0)
    save_file(stored, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in stored.values())},
        "weight_map": {k: "model.safetensors" for k in stored},
    }, indent=2) + "\n")
    return dense


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--real-widths", action="store_true")
    a = ap.parse_args()
    make_tiny(a.out, a.seed, a.bf16, layers=a.layers, real_widths=a.real_widths)
