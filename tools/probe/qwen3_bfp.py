#!/usr/bin/env python3
"""CPU precision probe for Qwen3-8B W4G64, using output IDs from qwen3_prefix.py.

Compare the first query head on reconstructed layer-zero inputs. The block format
has one exponent per 64 activations and signed eight-bit mantissas. This measures
projection error, not end-to-end accuracy or device speed.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def bf16(x):
    bits = x.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    ids = [i for case in json.loads(args.results.read_text()).values() for i in case.get("ids", [])]
    index = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]

    def tensor(name):
        path = args.snapshot / index[name]
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            info = json.loads(f.read(size))[name]
        dtype = {"BF16": "<u2", "I32": "<u4", "F16": "<f2"}[info["dtype"]]
        return np.memmap(path, dtype, "r", 8 + size + info["data_offsets"][0], tuple(info["shape"]))

    if not ids:
        parser.error("no generated token IDs in results")
    x = (tensor("model.embed_tokens.weight")[ids].astype(np.uint32) << 16).view(np.float32)
    norm = (tensor("model.layers.0.input_layernorm.weight").astype(np.uint32) << 16).view(np.float32)
    inv = 1 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-6)
    x = bf16(bf16(x * inv) * norm).reshape(len(ids), 64, 64)
    prefix = "model.layers.0.self_attn.q_proj."
    words = tensor(prefix + "qweight")[:, None, :128]
    shifts = np.arange(0, 32, 4, dtype=np.uint32)[None, :, None]
    w = ((words >> shifts) & 15).astype(np.int32).reshape(64, 64, 128) - 8
    scales = tensor(prefix + "scales")[:, None, :128].astype(np.float32)

    # Align to the largest exponent, retaining the leading bit and six fraction bits.
    _, exp = np.frexp(np.max(np.abs(x), axis=2, keepdims=True))
    step = np.ldexp(np.ones_like(exp, dtype=np.float32), exp - 7)
    q = np.trunc(x / step).astype(np.int32)
    # A two's-complement sign plane subtracts. Check every group before applying scales.
    dots = sum(((q >> bit) & 1).transpose(1, 0, 2) @ w * (-128 if bit == 7 else 1 << bit)
               for bit in range(8))
    np.testing.assert_array_equal(dots, q.transpose(1, 0, 2) @ w)
    projected = (dots.transpose(1, 0, 2) * step * scales[:, 0]).sum(axis=1)
    # The current prefill rounds each dequantized weight before the dot. Compare
    # both paths to it so the effect of moving the scale outside the dot is visible.
    weight = bf16(w.astype(np.float32) * scales).reshape(-1, 128)
    reference = x.reshape(len(ids), -1) @ weight
    aligned = (q * step).reshape(len(ids), -1) @ weight
    print(json.dumps(dict(tokens=len(ids), groups=len(ids) * 64,
                          activation_relative_l2=np.linalg.norm(q * step - x) / np.linalg.norm(x),
                          same_weights_relative_l2=np.linalg.norm(aligned - reference) / np.linalg.norm(reference),
                          projection_relative_l2=np.linalg.norm(projected - reference) / np.linalg.norm(reference),
                          packed_bytes_per_row=4096 + 64, bf16_bytes_per_row=8192), indent=2))


if __name__ == "__main__":
    main()
