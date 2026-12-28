#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The dense Qwen4 shape config the synthetic checkpoints are made from, written by transformers' own config class.

    make_configs.py [<out dir>]   (default: this directory; needs transformers 5.26 - the configuration classes only,
                                   no torch)

  q4d.config.json  Qwen4Config, the dense model; the widths are a guess at Qwen4-27B (no checkpoint is public):
                   Qwen3.8-27B's hidden 5120 / 64 layers, attention 24 / 4 x 256, GDN 16 / 48 x 128, intermediate
                   17408; the class's indexer (16 x 256); no PLE (the class has none); output_gate_type unset
                   (silu: the class's hidden_act); partial rotary 0.25, theta 1e7. The hyper-connections 4 / 640 are
                   Qwen4-27B's own (an Intel OpenVINO change tested with Qwen4-27B int4 gives hidden 5120, 4 streams
                   and low rank 640); the context, 1048576, is Qwen4-35B-A3B's (q4m.config.json)

It keeps the MTP head (mtp_num_hidden_layers 1) and the Qwen3.5 family's vocabulary and EOS. q4m.config.json beside it
is not written here: it is Qwen/Qwen4-35B-A3B's own config.json (snapshot c06f0c19), copied unchanged. make_synth.py
cuts both to their first layers (--layers 4: three GDN layers and the QSA layer 3).
"""
import os
import sys

ROPE = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
        "mrope_interleaved": True}
COMMON = dict(vocab_size=248320, head_dim=256, linear_conv_kernel_dim=4, linear_key_head_dim=128,
              linear_value_head_dim=128, rms_norm_eps=1e-6, hidden_act="silu", tie_word_embeddings=False,
              eos_token_id=248044, bos_token_id=248044, rope_parameters=ROPE, mtp_num_hidden_layers=1,
              indexer_budget=2048, indexer_compress_ratio=4, indexer_kv_heads=1)


def configs():
    from transformers import Qwen4Config
    q4d = Qwen4Config(text_config=dict(COMMON, hidden_size=5120, num_hidden_layers=64, num_attention_heads=24,
                                       num_key_value_heads=4, linear_num_key_heads=16, linear_num_value_heads=48,
                                       intermediate_size=17408, indexer_n_heads=16, indexer_head_dim=256,
                                       hc_count=4, hc_lowrank=640, max_position_embeddings=1048576),
                      architectures=["Qwen4ForConditionalGeneration"])
    return {"q4d": q4d}


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for name, c in configs().items():
        c.text_config.validate_architecture()
        path = os.path.join(out, f"{name}.config.json")
        c.to_json_file(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
