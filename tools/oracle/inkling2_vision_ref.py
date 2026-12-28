#!/usr/bin/env python3
"""Inkling 2 Mini's vision tower on the CPU, as transformers' Inkling2VisionModel runs it: the reference the card's
vision tower (src/runtime/vision/inkling_tower.cc, tests/runtime/inkling_vision_test.cc) is held to.

    inkling2_vision_ref.py --weights <snapshot dir | visual.safetensors> --config <snapshot dir | config.json>
                           [--out DIR] [--cases small,wide,tall,mid,screen] [--image FILE ...] [--threads N]

Needs torch, torchvision, transformers >= 5.26 (inkling2), pillow, safetensors, numpy; no card.
`--weights` is a snapshot directory (its model.safetensors.index.json names the shards holding model.visual.*; only
those tensors are read) or one safetensors file holding them. `--config` is the snapshot directory (or its config.json):
its vision_config builds the model, and the processor_config.json beside it the image processor.

Each case is an image (a synthetic screenshot-like picture of the given size, or --image FILE, read as transformers'
load_image does) run through the checkpoint's own image processor (Inkling2ImageProcessor: no resize, 40 x 40 pixel
tiles, one image token each) and then the vision tower twice: in bf16, as the served model runs it (weights and
activations bf16, sdpa attention; the rotary table stays fp32 as it does when the model is loaded in bf16), and in fp32
(the same weights, bf16 values widened; the processor's fp32 pixels). Per case, under <OUT>/<case>/
($B70_DATA/oracle-out/inkling2-vision by default):

    case.json        name, grid [1, rows, cols] (image tokens), tokens (rows * cols), patches (4 a token), the file list
    patches.bf16     the processor's pixels as the tower takes them, [patches][1200] bf16 (each token's 40 x 40 x 3
                     tile cut into its four 20 x 20 patches, as the model's embeddings do)
    embed.bf16       the bf16 run's block-0 input (class token + patch embed + position embed, then ln_pre),
                     [1 + patches][1024]: row 0 is the class token
    block0.bf16      after block 0, same shape        last.bf16   after block 22, same shape
    out.bf16         the bf16 run's projected features, [tokens][2304]
    embed.f32 block0.f32 last.f32 out.f32   the fp32 run's, the same points
    inv_freq.f32     the model's rotary table (fp32), [16]

Raw little-endian arrays, bf16 as the high half of an fp32 (uint16), no header. The rounding steps of the bf16 run are
the ones docs/12-kernels.md lists for the vision kernels; the bf16-against-fp32 gap printed per case is what the
card's error is judged against.
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]   # tools/oracle/tokenize.py

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_CASES = {            # name: (width px, height px) of the synthetic image
    "small": (130, 70),      # tokens 2 x 4 (the last tile of each row and column is padded)
    "wide": (400, 80),       # 2 x 10
    "tall": (80, 360),       # 9 x 2
    "mid": (400, 320),       # 8 x 10 = 80 tokens, 321 rows: more than one 256-row GEMM chunk
    "screen": (1920, 1080),  # a screenshot: 27 x 48 = 1,296 tokens, 5,184 patches
}

# the checkpoint's tensor names -> Inkling2VisionModel's (transformers' conversion_mapping for inkling2, model.visual.
# stripped): the backbone's embeddings, ln_pre and layers; proj_in / proj_out are the merger's two Linears
RENAMES = [
    (r"^backbone\.embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
    (r"^backbone\.embeddings\.", "embeddings."),
    (r"^backbone\.ln_pre\.", "pre_layernorm."),
    (r"^backbone\.layers\.(\d+)\.ln_1\.", r"layers.\1.layernorm_before."),
    (r"^backbone\.layers\.(\d+)\.ln_2\.", r"layers.\1.layernorm_after."),
    (r"^backbone\.layers\.(\d+)\.mlp\.c_fc\.", r"layers.\1.mlp.fc1."),
    (r"^backbone\.layers\.(\d+)\.mlp\.c_proj\.", r"layers.\1.mlp.fc2."),
    (r"^backbone\.layers\.(\d+)\.ls_1\.gamma$", r"layers.\1.lambda_1"),
    (r"^backbone\.layers\.(\d+)\.ls_2\.gamma$", r"layers.\1.lambda_2"),
    (r"^backbone\.layers\.", "layers."),
    (r"^proj_in\.", "merger.linear_1."),
    (r"^proj_out\.", "merger.linear_2."),
]


def to_model_names(state):
    out = {}
    for k, v in state.items():
        for pat, rep in RENAMES:
            if re.search(pat, k):
                k = re.sub(pat, rep, k)
                break
        out[k] = v
    return out


def load_ref_helpers():
    """synthetic_image, bf16_bytes and load_visual_state, which qwen4_vision_ref.py has (model.visual.* stripped)."""
    spec = importlib.util.spec_from_file_location("qwen4_vision_ref", os.path.join(_HERE, "qwen4_vision_ref.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description="Inkling 2 Mini's vision tower on the CPU (transformers), as the card test reference")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ.get("B70_DATA", "."), "oracle-out", "inkling2-vision"))
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--image", action="append", default=[], help="an image file, run as its own case (named by its file)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers.image_utils import load_image
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
    ref = load_ref_helpers()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg_path = args.config if args.config.endswith(".json") else os.path.join(args.config, "config.json")
    vcfg = Inkling2VisionConfig(**json.load(open(cfg_path))["vision_config"])
    vcfg._attn_implementation = "sdpa"
    proc_path = os.path.join(os.path.dirname(cfg_path), "processor_config.json")
    proc_cfg = json.load(open(proc_path))["image_processor"] if os.path.exists(proc_path) else {}
    proc = Inkling2ImageProcessor(**proc_cfg)
    tile = proc.size["height"]
    assert tile == proc.size["width"] == vcfg.patch_size * vcfg.spatial_merge_size

    state = to_model_names(ref.load_visual_state(args.weights))
    model32 = Inkling2VisionModel(vcfg).float().eval()
    model32.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model16 = Inkling2VisionModel(vcfg).eval()
    model16.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    inv_freq = model16.rotary_emb.inv_freq.detach().clone().float()
    model16 = model16.to(torch.bfloat16)
    # .to() rounded the rotary table to bf16; a model loaded in bf16 keeps it fp32 (it is built with dtype float32)
    model16.rotary_emb.inv_freq = inv_freq

    def run(model, pixels, grid):
        got = {}
        h0 = model.layers[0].register_forward_pre_hook(
            lambda m, a, kw: got.__setitem__("embed", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True)
        h1 = model.layers[0].register_forward_hook(lambda m, a, o: got.__setitem__("block0", o.detach()))
        h2 = model.layers[-1].register_forward_hook(lambda m, a, o: got.__setitem__("last", o.detach()))
        with torch.no_grad():
            r = model(pixels, grid)
        for h in (h0, h1, h2):
            h.remove()
        got["out"] = r.pooler_output.detach()
        return got

    jobs = [(c, DEFAULT_CASES[c], None) for c in args.cases.split(",") if c]
    jobs += [(os.path.splitext(os.path.basename(f))[0], None, f) for f in args.image]
    for name, size, path in jobs:
        img = load_image(path) if path else ref.synthetic_image(size[0], size[1], seed=len(name))
        o = proc(images=img, return_tensors="pt")
        pixels, grid = o["pixel_values"], o["image_grid_thw"]
        t, rows, cols = (int(v) for v in grid[0])
        tokens = t * rows * cols
        n = 4 * tokens
        print(f"{name}: image {img.size[0]}x{img.size[1]} -> {rows} x {cols} = {tokens} tokens, {n} patches", flush=True)
        r16 = run(model16, pixels.to(torch.bfloat16), grid)
        r32 = run(model32, pixels, grid)
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        m = tile // vcfg.patch_size
        # the model's own cut of each token's [40][40][3] tile into its patches (Inkling2VisionEmbeddings.forward)
        patches = pixels.reshape(-1, m, vcfg.patch_size, m, vcfg.patch_size, 3).transpose(2, 3).reshape(n, -1)
        files = {"patches.bf16": ref.bf16_bytes(patches), "inv_freq.f32": inv_freq.numpy().tobytes()}
        for k in ("embed", "block0", "last", "out"):
            files[f"{k}.bf16"] = ref.bf16_bytes(r16[k])
            files[f"{k}.f32"] = r32[k].float().contiguous().numpy().tobytes()
        for fn, data in files.items():
            with open(os.path.join(d, fn), "wb") as f:
                f.write(data)
        json.dump({"name": name, "grid": [t, rows, cols], "tokens": tokens, "patches": n, "files": sorted(files)},
                  open(os.path.join(d, "case.json"), "w"), indent=1)
        a, b = r16["out"].float(), r32["out"].float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
        print(f"  bf16 vs fp32 projected features: max abs {(a - b).abs().max():.4f} (fp32 max |x| {b.abs().max():.2f}), "
              f"row cosine min {cos.min():.6f} mean {cos.mean():.6f}", flush=True)
        for k in ("embed", "block0", "last"):
            a, b = r16[k].float(), r32[k].float()
            cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
            print(f"  {k:7s} max abs diff {(a - b).abs().max():.4f}  (max |x| {b.abs().max():.2f}), row cosine mean {cos.mean():.6f}",
                  flush=True)


if __name__ == "__main__":
    main()
