#!/usr/bin/env python3
"""Fast streaming W4A16-g64 symmetric GPTQ (RTN) quantizer for Qwen3-8B checkpoints.

Produces an auto_round:auto_gptq safetensors export accepted by IAIS's loader and
verified by tools/quantize/check_gptq_export.py (group_size=64, sym=True, qzeros=0x77777777).

Usage:
  python3 tools/quantize/quantize_qwen3_rtn.py <src_dir> <out_dir> [--quant-lm-head]
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def pack_w4g64_sym(weight_bf16: torch.Tensor, group_size: int = 64, device: str = "cpu"):
    """Quantize [N, K] linear weight to GPTQ v1 W4A16-g64 symmetric (w = (q - 8) * scale)."""
    # weight_bf16: [N, K] -> transpose to [K, N]
    w = weight_bf16.to(device=device, dtype=torch.float32).t().contiguous()  # [K, N]
    K, N = w.shape
    assert K % group_size == 0 and K % 8 == 0 and N % 8 == 0, f"bad shape ({K}, {N})"
    G = K // group_size
    wg = w.view(G, group_size, N)
    maxq = wg.abs().amax(dim=1).clamp(min=1e-12)  # [G, N]
    # Symmetric int4 in [0..15] with zero-point 8 -> signed [-8..7]; scale = max / 7
    scales = (maxq / 7.0).to(torch.float16)  # [G, N]
    scales_f = scales.to(torch.float32).clamp(min=1e-12)
    q = torch.round(wg / scales_f.unsqueeze(1)).clamp(-8, 7).to(torch.int32) + 8  # [G, 64, N] in 0..15
    q = q.view(K // 8, 8, N)
    shifts = torch.arange(8, device=device, dtype=torch.int32).view(1, 8, 1) * 4
    qweight = (q << shifts).sum(dim=1, dtype=torch.int32)  # [K/8, N]
    qzeros = torch.full((G, N // 8), 0x77777777, dtype=torch.int32)
    return qweight.cpu(), scales.cpu(), qzeros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--quant-lm-head", action="store_true")
    ap.add_argument("--device", default="xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.src_dir, "config.json")) as f:
        cfg = json.load(f)

    # Copy tokenizer and metadata files
    for fname in os.listdir(args.src_dir):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json" or fname == "config.json":
            continue
        src_p = os.path.join(args.src_dir, fname)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(args.out_dir, fname))

    with open(os.path.join(args.src_dir, "model.safetensors.index.json")) as f:
        idx = json.load(f)
    wmap = idx["weight_map"]
    shards = sorted(set(wmap.values()))

    out_tensors = {}
    out_wmap = {}
    out_shard_idx = 0
    total_size = 0
    SHARD_LIMIT = 4_000_000_000  # ~4 GB per shard
    cur_bytes = 0

    def flush_shard():
        nonlocal out_tensors, out_shard_idx, cur_bytes
        if not out_tensors:
            return
        out_shard_idx += 1
        sname = f"model-{out_shard_idx:05d}.safetensors"
        save_file(out_tensors, os.path.join(args.out_dir, sname))
        for k in out_tensors:
            out_wmap[k] = sname
        out_tensors = {}
        cur_bytes = 0

    def add_tensor(name: str, t: torch.Tensor):
        nonlocal cur_bytes, total_size
        nbytes = t.numel() * t.element_size()
        if cur_bytes + nbytes > SHARD_LIMIT and out_tensors:
            flush_shard()
        out_tensors[name] = t.contiguous()
        cur_bytes += nbytes
        total_size += nbytes

    n_quant = 0
    for sname in shards:
        spath = os.path.join(args.src_dir, sname)
        print(f"Processing {sname} on {args.device}...", flush=True)
        with safe_open(spath, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                t = f.get_tensor(k)
                is_linear = (
                    k.endswith(".weight")
                    and t.ndim == 2
                    and k != "model.embed_tokens.weight"
                    and (args.quant_lm_head or k != "lm_head.weight")
                )
                if is_linear:
                    prefix = k[: -len(".weight")]
                    qw, sc, qz = pack_w4g64_sym(t, 64, args.device)
                    add_tensor(prefix + ".qweight", qw)
                    add_tensor(prefix + ".scales", sc)
                    add_tensor(prefix + ".qzeros", qz)
                    n_quant += 1
                else:
                    add_tensor(k, t)
    flush_shard()

    # Rename shards to standard model-00001-of-0000N.safetensors
    n_shards = out_shard_idx
    rename_map = {}
    for i in range(1, n_shards + 1):
        old = f"model-{i:05d}.safetensors"
        new = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        os.rename(os.path.join(args.out_dir, old), os.path.join(args.out_dir, new))
        rename_map[old] = new
    out_wmap = {k: rename_map[v] for k, v in out_wmap.items()}

    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": out_wmap}, f, indent=2)

    qcfg = {
        "bits": 4,
        "group_size": 64,
        "sym": True,
        "desc_act": False,
        "quant_method": "auto-round",
        "packing_format": "auto_round:auto_gptq",
        "extra_config": {
            "lm_head": {"bits": 4, "group_size": 64, "sym": True} if args.quant_lm_head else {"bits": 16}
        },
    }
    cfg["quantization_config"] = qcfg
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Done: quantized {n_quant} linears -> {args.out_dir} ({total_size / 1e9:.2f} GB, {n_shards} shards) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
