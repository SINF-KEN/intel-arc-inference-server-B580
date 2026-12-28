#!/usr/bin/env python3
"""the Qwen vision tower on the CPU, as transformers runs it for the checkpoint: the reference the card's vision tower
(src/runtime/vision, tests/runtime/qwen4_vision_test.cc) is held to. Qwen3.8-27B, Qwen3.8-Flash-Next and
Qwen4-35B-A3B ship this tower; only the merger's output width differs (5,120, 2,560 and 2,048).

    qwen4_vision_ref.py --weights <snapshot dir | visual.safetensors> --config <snapshot dir | config.json>
                        [--out DIR] [--cases small,screen,wide,tall] [--image FILE ...] [--threads N]

Needs torch, torchvision, transformers >= 5.26 (qwen3_5, qwen4_exp, qwen4_moe), pillow, safetensors, numpy;
no card. `--weights` is a snapshot directory (its model.safetensors.index.json
names the shards holding model.visual.*; only those tensors are read) or one safetensors file holding them.
`--config` is the snapshot directory (or its config.json). The model is the one the checkpoint's own code builds:
AutoConfig reads config.json into the checkpoint's config class, and AutoModel.from_config(config.vision_config) is
the line each of those models runs for its `visual` (transformers 5.26: modeling_qwen3_5.py:1383 builds
Qwen3_5VisionModel for Qwen3.8-27B, modeling_qwen4_exp.py:2220 Qwen4ExpVisionModel for Qwen3.8-Flash-Next,
modeling_qwen4_moe.py:2047 Qwen4MoeVisionModel for Qwen4-35B-A3B; the three classes are the same code under three
names). The script prints the class it built.

Each case is an image (a synthetic screenshot-like picture of the given size, or --image FILE) run through the
checkpoint's own image processor (Qwen2VLImageProcessor with the checkpoint's patch / merge / mean / std; the size
limits are lowered so the small cases are not scaled up to 65,536 pixels) and then the vision tower twice: in bf16, as
the served model runs it (built in bf16 as from_pretrained builds it, so the rotary table stays fp32 as it does there;
weights and activations bf16, sdpa attention), and in fp32 (the same weights, bf16 values widened; the processor's
fp32 pixels). Per case, under <OUT>/<case>/ ($B70_DATA/oracle-out/qwen4-vision by default):

    case.json        name, grid [t, h, w], patches (t*h*w), merged (patches / 4), out_hidden, reference (the class),
                     the file list
    patches.bf16     the processor's pixels as the tower takes them, [patches][1536] bf16
    embed.bf16       the bf16 run's block-0 input (patch embed + position embed), [patches][1152]
    block0.bf16      after block 0, same shape        last.bf16   after the last block, same shape
    out.bf16         the bf16 run's merged features, [patches / 4][out_hidden_size]
    embed.f32 block0.f32 last.f32 out.f32   the fp32 run's, the same points

Raw little-endian arrays, bf16 as the high half of an fp32 (uint16), no header. The rounding steps of the bf16 run
are the ones docs/12-kernels.md lists for the vision kernels; the bf16-against-fp32 gap printed per case is what the
card's error is judged against.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]   # tools/oracle/tokenize.py

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_CASES = {            # name: (width px, height px) of the synthetic image, multiples of 32
    "small": (192, 128),     # grid 8 x 12
    "screen": (1440, 900),   # a screenshot: the processor scales it to 1440 x 896, grid 56 x 90 = 5,040 patches
    "wide": (960, 192),      # grid 12 x 60
    "tall": (160, 704),      # grid 44 x 10
}


def synthetic_image(w, h, seed):
    """A screenshot-like picture: flat panels, text, a gradient and some noise (real activations, not white noise)."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    px = np.zeros((h, w, 3), np.uint8)
    xs = np.linspace(0, 1, w)[None, :, None]
    ys = np.linspace(0, 1, h)[:, None, None]
    px[:] = (235 - 40 * xs * ys * np.array([1, 0.6, 0.2])).astype(np.uint8)
    img = Image.fromarray(px)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w // 5, h], fill=(32, 36, 60))
    d.rectangle([w // 4, h // 10, w - w // 20, h // 3], fill=(250, 250, 252), outline=(120, 120, 130))
    for i in range(0, max(h // 14, 1)):
        d.text((8, 6 + 14 * i), f"item {i} sidebar entry", fill=(220, 220, 240))
        d.text((w // 4 + 8, h // 10 + 4 + 14 * i), f"row {i}: the quick brown fox {int(rng.integers(1000))}", fill=(20, 20, 20))
    d.ellipse([w // 2, h // 2, w // 2 + h // 3, h // 2 + h // 3], fill=(200, 60, 50))
    d.polygon([(w // 3, h - 4), (w // 3 + 90, h - 4), (w // 3 + 45, h - 60)], fill=(40, 140, 200))
    a = np.asarray(img).astype(np.int16) + rng.integers(-6, 7, (h, w, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def bf16_bytes(t):
    import torch
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def load_visual_state(weights):
    """model.visual.* of a snapshot dir (via its index) or of one safetensors file, prefix stripped."""
    from safetensors import safe_open
    pre = "model.visual."
    files = []
    if os.path.isdir(weights):
        index = os.path.join(weights, "model.safetensors.index.json")
        if os.path.exists(index):
            wm = json.load(open(index))["weight_map"]
            files = sorted({os.path.join(weights, f) for k, f in wm.items() if k.startswith(pre)})
        else:
            files = sorted(glob.glob(os.path.join(weights, "*.safetensors")))
    else:
        files = [weights]
    state = {}
    for fn in files:
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                if k.startswith(pre):
                    state[k[len(pre):]] = f.get_tensor(k)
    if not state:
        sys.exit(f"no model.visual.* tensors in {weights}")
    return state


def main():
    ap = argparse.ArgumentParser(description="the Qwen vision tower on the CPU (transformers), the card's reference")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ.get("B70_DATA", "."), "oracle-out", "qwen4-vision"))
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--image", action="append", default=[], help="an image file, run as its own case (named by its file)")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoConfig, AutoModel, Qwen2VLImageProcessor
    from PIL import Image
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg_path = args.config if args.config.endswith(".json") else os.path.join(args.config, "config.json")
    pre_path = os.path.join(os.path.dirname(cfg_path), "preprocessor_config.json")
    pre = json.load(open(pre_path)) if os.path.exists(pre_path) else {}
    top = AutoConfig.from_pretrained(cfg_path)
    vcfg = top.vision_config
    proc = Qwen2VLImageProcessor(
        patch_size=vcfg.patch_size, temporal_patch_size=vcfg.temporal_patch_size, merge_size=vcfg.spatial_merge_size,
        image_mean=pre.get("image_mean", [0.5] * 3), image_std=pre.get("image_std", [0.5] * 3),
        size={"shortest_edge": 32 * 32, "longest_edge": pre.get("size", {}).get("longest_edge", 16777216)})

    state = load_visual_state(args.weights)
    model32 = AutoModel.from_config(vcfg, dtype=torch.float32, attn_implementation="sdpa").eval()
    model32.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    model16 = AutoModel.from_config(vcfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    model16.load_state_dict({k: v.to(torch.bfloat16) for k, v in state.items()}, strict=True)
    reference = f"{type(model16).__module__}.{type(model16).__name__}"
    print(f"reference: transformers {transformers.__version__} {reference} ({type(top).__name__}.vision_config, "
          f"model_type {vcfg.model_type}), merger out {vcfg.out_hidden_size}, rotary table "
          f"{str(model16.rotary_emb.inv_freq.dtype).replace('torch.', '')} in the bf16 run", flush=True)

    def run(model, pixels, grid):
        got = {}
        h0 = model.blocks[0].register_forward_pre_hook(lambda m, a, kw: got.__setitem__("embed", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True)
        h1 = model.blocks[0].register_forward_hook(lambda m, a, o: got.__setitem__("block0", o.detach()))
        h2 = model.blocks[-1].register_forward_hook(lambda m, a, o: got.__setitem__("last", o.detach()))
        with torch.no_grad():
            r = model(pixels, grid_thw=grid)
        for h in (h0, h1, h2):
            h.remove()
        got["out"] = r.pooler_output.detach()
        return got

    jobs = [(c, DEFAULT_CASES[c], None) for c in args.cases.split(",") if c]
    jobs += [(os.path.splitext(os.path.basename(f))[0], None, f) for f in args.image]
    for name, size, path in jobs:
        img = Image.open(path).convert("RGB") if path else synthetic_image(size[0], size[1], seed=len(name))
        o = proc(img, return_tensors="pt")
        pixels, grid = o["pixel_values"], o["image_grid_thw"]
        t, h, w = (int(v) for v in grid[0])
        n = t * h * w
        print(f"{name}: image {img.size[0]}x{img.size[1]} -> grid {t}x{h}x{w} = {n} patches", flush=True)
        r16 = run(model16, pixels.to(torch.bfloat16), grid)
        r32 = run(model32, pixels, grid)
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        files = {"patches.bf16": bf16_bytes(pixels)}
        for k in ("embed", "block0", "last", "out"):
            files[f"{k}.bf16"] = bf16_bytes(r16[k])
            files[f"{k}.f32"] = r32[k].float().contiguous().numpy().tobytes()
        for fn, data in files.items():
            with open(os.path.join(d, fn), "wb") as f:
                f.write(data)
        json.dump({"name": name, "grid": [t, h, w], "patches": n, "merged": n // 4,
                   "out_hidden": vcfg.out_hidden_size, "reference": reference, "files": sorted(files)},
                  open(os.path.join(d, "case.json"), "w"), indent=1)
        a, b = r16["out"].float(), r32["out"].float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
        print(f"  bf16 vs fp32 merged features: max abs {(a - b).abs().max():.4f} (fp32 max |x| {b.abs().max():.2f}), "
              f"row cosine min {cos.min():.6f} mean {cos.mean():.6f}", flush=True)
        for k in ("embed", "block0", "last"):
            a, b = r16[k].float(), r32[k].float()
            print(f"  {k:7s} max abs diff {(a - b).abs().max():.4f}  (max |x| {b.abs().max():.2f})", flush=True)


if __name__ == "__main__":
    main()
