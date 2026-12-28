#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Muse Glimmer 1.5's image path on the CPU, as transformers runs it for the checkpoint: the reference the engine's
image preprocessing (src/vision/muse_image.cc) and the card's vision tower (src/runtime/vision/muse_tower.cc,
tests/runtime/muse_vision_test.cc) are held to.

    muse_vision_ref.py --weights <snapshot dir> [--out DIR] [--cases square,screen,wide,tall,small,full,tile]
                       [--image FILE ...] [--threads N] [--wrong-towers]
                       [--block-curve]

Needs torch, torchvision, transformers 5.27.1 (models/muse_glimmer), pillow, safetensors, numpy; no card.
`--weights` is the snapshot directory of meta-models/Muse-Glimmer-1.5-30B-INT4 or of the BF16 release: its
model.safetensors.index.json names the shards holding model.vision_tower.*, model.vision_adapter.* and
model.vision_projection.*; only those tensors are read. The INT4 release stores the tower's linears quantised
(packed_quant_config.json: 4-bit affine in groups of 32 for q_proj, k_proj, proj and fc1, int8 symmetric in groups of
32 for v_proj and fc2); they are dequantised by that file's formulas to the bf16 values the release names.

The classes are transformers' own: MuseGlimmerImageProcessor with the checkpoint's processor_config.json,
MuseGlimmerVisionModel, MuseGlimmerVisionAdapter and MuseGlimmerRMSNorm built from config.json, run as
MuseGlimmerModel.get_image_features runs them (tower, adapter, projection, the weightless norm). Two runs: fp32 (the
bf16 weights widened, the processor's fp32 pixels), the reference; and bf16 as the served model runs it (built in
bf16, so the rotary table stays fp32; weights and activations bf16, eager attention, bf16 GEMMs as fp32 sums rounded
once, cpu_bf16.py), whose distance to fp32 is what a correct bf16 tower may differ by.

Each case is an image (a synthetic screenshot-like picture of the given size, or --image FILE, read as transformers'
load_image does: EXIF orientation applied, converted to RGB). Per case, under <OUT>/<case>/
($B70_DATA/oracle-out/muse-vision by default):

    case.json          name, image [width, height], resized [height, width], grid [1, rows, cols] (patches), patches
                       (rows * cols), tokens (patches / 4), the versions, the file list
    rgb.u8             the image as the processor takes it, [height][width][3]
    resized.u8         after the processor's resize (Lanczos, antialias), [rows * 14][cols * 14][3]
    patches.f32        the processor's pixel_values, [patches][1176] (2 frames x 3 channels x 14 x 14), raster order
    patches.bf16       the same rounded to bf16: what the card's tower takes
    pos_idx.i32        the position table rows each patch reads, [patches][4]      pos_wt.f32   their weights
    window_index.i32   the tower's window order: block row i holds raster patch window_index[i], [patches]
    rope_pos.i32       the rotary position pair of each raster patch, [patches][2]
    embed.f32          position-embedded patches after ln_pre, [patches][1536], raster order
    block0.f32         after block 0, same shape, raster order        last.f32   after the last block, the same
    block12.f32 block24.f32 block36.f32 block48.f32   after those blocks, the same (pictures of at most 8,192 patches)
    tower.f32          after ln_post and the 2 x 2 pixel shuffle, [tokens][6144]
    out.f32            the image tokens the language model takes, [tokens][6656]
    embed.bf16 block0.bf16 block12.bf16 ... last.bf16 tower.bf16 out.bf16   the bf16 run's, the same points
    ref.safetensors    all of the above as named tensors (the bf16 run's as <name>_bf16)

Raw little-endian arrays, bf16 as the high half of an fp32 (uint16), no header.

<OUT>/distances.txt opens with the bars a card's tower is held to and their reason (tools/oracle/muse_vision_bars.txt)
and lists, per picture and per stage (embed, block0, the four middle blocks, last, tower, out), the bf16 run's
distance to the fp32 one: 1 - mean row cosine, 1 - the worst row's cosine, the largest difference beside the largest fp32 value.
With --wrong-towers it also lists fp32 towers with one thing wrong, what a test's bars must catch: the position table
read with rows and columns exchanged (no change on a square grid), the rotary axes exchanged in block 25, block 27
(full attention) attending inside its windows only (no change on a picture of one window), the last block left out.

--block-curve writes no case and lists in <OUT>/block_curve.txt, per picture, 1 - mean row cosine against the fp32 run
after every block: of the bf16 run, and of the fp32 tower with the rotary axes exchanged in block 25. It shows from
which block on the bf16 run's own distance hides an error of that size.

<OUT>/smart_resize.csv holds the processor's resize target for a sweep of sizes (height,width,max_tokens,
resized_height,resized_width): every square up to 2,100 pixels, a grid of other sizes and the extreme aspects, at the
checkpoint's 4,096-token cap and at 256. Where two grids keep the aspect ratio equally well (every square between two
tile counts) the processor takes the first of them in the iteration order of a Python set, so the choice follows no
rounding rule: 1000 x 1000 gives 36 x 36 tiles, 1024 x 1024 gives 37 x 37, 500 x 500 gives 17 x 17.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]   # tools/oracle/tokenize.py

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_CASES = {             # name: (width px, height px) of the synthetic image
    "square": (1024, 1024),   # 36.57 tiles a side: the grids 36 x 36 and 37 x 37 keep the aspect ratio equally
    "screen": (1920, 1080),   # a screenshot: more than one 32-patch window each way
    "wide": (1600, 300),
    "tall": (300, 1400),
    "small": (130, 70),
    "full": (1792, 1792),     # 64 x 64 tiles: the processor's 4,096-token cap exactly
    "tile": (28, 28),         # one token
}
MID_BLOCKS = (12, 24, 36, 48)   # written for pictures of at most MID_PATCHES patches
MID_PATCHES = 8192
PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")


def load_ref_helpers():
    """synthetic_image and bf16_bytes, which qwen4_vision_ref.py has."""
    spec = importlib.util.spec_from_file_location("qwen4_vision_ref", os.path.join(_HERE, "qwen4_vision_ref.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_vision_state(snapshot):
    """The vision tensors of the snapshot by model name (`model.` stripped), the quantised linears dequantised to
    bf16 by packed_quant_config.json's formulas."""
    import torch
    from safetensors import safe_open
    wm = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))["weight_map"]
    raw = {}
    for fn in sorted({f for k, f in wm.items() if k.startswith(PREFIXES)}):
        with safe_open(os.path.join(snapshot, fn), "pt") as f:
            for k in f.keys():
                if k.startswith(PREFIXES):
                    raw[k[len("model."):]] = f.get_tensor(k)
    if not raw:
        sys.exit(f"no vision tensors in {snapshot}")
    state, counts = {}, {"int4_affine": 0, "int8_symmetric": 0, "bf16": 0}
    for k, v in raw.items():
        if k.endswith((".weight_scale", ".weight_min")):
            continue
        if k.endswith(".weight_packed"):
            base = k[: -len("_packed")]
            s, lo = raw[base + "_scale"].float(), raw[base + "_min"].float()
            n, gs = v.shape[0], 2 * v.shape[1] // s.shape[1]
            q = torch.stack([v & 0x0F, v >> 4], -1).reshape(n, -1)
            state[base] = (q.float().view(n, -1, gs) * s[..., None] + lo[..., None]).view(n, -1).to(torch.bfloat16)
            counts["int4_affine"] += 1
        elif v.dtype == torch.int8:
            s = raw[k + "_scale"].float()
            n, gs = v.shape[0], v.shape[1] // s.shape[1]
            state[k] = (v.float().view(n, -1, gs) * s[..., None]).view(n, -1).to(torch.bfloat16)
            counts["int8_symmetric"] += 1
        else:
            state[k] = v
            counts["bf16"] += 1
    return state, counts


def main():
    ap = argparse.ArgumentParser(description="Muse Glimmer 1.5's image path on the CPU (transformers), the engine's reference")
    ap.add_argument("--weights", required=True, help="the snapshot directory")
    ap.add_argument("--out", default=os.path.join(os.environ.get("B70_DATA", "."), "oracle-out", "muse-vision"))
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--image", action="append", default=[], help="an image file, run as its own case (named by its file)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--block-curve", action="store_true",
                    help="list the bf16 run's and one wrong tower's distance to fp32 after every block (block_curve.txt)")
    ap.add_argument("--wrong-towers", action="store_true",
                    help="also list the distance to fp32 of towers with one thing wrong (distances.txt)")
    args = ap.parse_args()

    import PIL
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers.image_utils import load_image
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor, smart_resize
    ref = load_ref_helpers()
    if args.threads:
        torch.set_num_threads(args.threads)

    raw_cfg = json.load(open(os.path.join(args.weights, "config.json")))
    raw_cfg.pop("quantization_config", None)
    cfg = MuseGlimmerConfig(**raw_cfg)
    vcfg = cfg.vision_config
    proc_cfg = json.load(open(os.path.join(args.weights, "processor_config.json")))["image_processor"]
    proc_cfg.pop("image_processor_type", None)
    proc = MuseGlimmerImageProcessor(**proc_cfg)

    state, counts = load_vision_state(args.weights)
    print(f"{args.weights}: {len(state)} vision tensors ({counts['int4_affine']} 4-bit affine, "
          f"{counts['int8_symmetric']} int8 symmetric, {counts['bf16']} bf16)", flush=True)

    def part(prefix):
        return {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}
    # the modules MuseGlimmerModel.__init__ builds for the image path
    tower = mm.MuseGlimmerVisionModel._from_config(vcfg).float().eval()
    tower.load_state_dict(part("vision_tower."), strict=True)
    adapter = mm.MuseGlimmerVisionAdapter(cfg).float().eval()
    adapter.load_state_dict(part("vision_adapter."), strict=True)
    projection = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False).float().eval()
    projection.load_state_dict(part("vision_projection."), strict=True)
    norm = mm.MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
    p, m = vcfg.patch_size, vcfg.merge_size

    def run(pixels, grid, tower=tower, adapter=adapter, projection=projection):
        got = {}
        hooks = [
            tower.ln_pre.register_forward_hook(lambda mod, a, o: got.__setitem__("embed", o.detach())),
            tower.layers[0].register_forward_hook(lambda mod, a, o: got.__setitem__("block0", o.detach())),
            tower.layers[-1].register_forward_hook(lambda mod, a, o: got.__setitem__("last", o.detach())),
        ] + [tower.layers[i].register_forward_hook(lambda mod, a, o, i=i: got.__setitem__(f"block{i}", o.detach()))
             for i in MID_BLOCKS]
        with torch.no_grad():
            # MuseGlimmerModel.get_image_features
            r = tower(pixel_values=pixels, grid_thw=grid)
            got["tower"] = r.last_hidden_state.detach()
            got["out"] = norm(projection(adapter(r.last_hidden_state))).detach()
            # the tables MuseGlimmerVisionModel.forward and its patch embedder build from the grid
            window_index, _ = mm.get_vision_window_index(grid, spatial_merge_size=tower.spatial_merge_size,
                                                         window_size=tower.window_size, patch_size=tower.patch_size)
            e = tower.patch_embedder
            idx, wt = mm.get_vision_interpolation_indices_and_weights(
                grid[:, [0, 2, 1]], num_grid_per_side=e.num_grid_per_side, mode=e.interpolation_mode,
                align_corners=e.interpolation_align_corners, spatial_merge_size=1, padding=e.interpolation_padding)
            pos = mm.get_vision_position_ids(grid, spatial_merge_size=tower.spatial_merge_size).flip(-1) + 1
        for h in hooks:
            h.remove()
        back = torch.argsort(window_index)
        # the blocks run in window order: back to raster order
        for k in ("block0", "last", *(f"block{i}" for i in MID_BLOCKS)):
            got[k] = got[k][back]
        got.update(window_index=window_index.to(torch.int32), pos_idx=idx.to(torch.int32), pos_wt=wt.float(),
                   rope_pos=pos.to(torch.int32))
        return got

    def distance(x, want):
        cos = torch.nn.functional.cosine_similarity(x.double(), want.double(), dim=1)
        return f"{1 - cos.mean():.2e} / {1 - cos.min():.2e} / {(x - want).abs().max():.3f} ({want.abs().max():.2f})"

    spec = importlib.util.spec_from_file_location("cpu_bf16", os.path.join(_HERE, "cpu_bf16.py"))
    cpu_bf16 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpu_bf16)
    cpu_bf16.install(True)
    # built in bf16 as from_pretrained builds it: the rotary table stays fp32
    vcfg16 = copy.deepcopy(vcfg)
    vcfg16._attn_implementation = "eager"
    tower16 = mm.MuseGlimmerVisionModel._from_config(vcfg16, dtype=torch.bfloat16).eval()
    tower16.load_state_dict({k: v.to(torch.bfloat16) for k, v in part("vision_tower.").items()}, strict=True)
    adapter16 = mm.MuseGlimmerVisionAdapter(cfg).to(torch.bfloat16).eval()
    adapter16.load_state_dict({k: v.to(torch.bfloat16) for k, v in part("vision_adapter.").items()}, strict=True)
    projection16 = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False).to(torch.bfloat16)
    projection16.load_state_dict({k: v.to(torch.bfloat16) for k, v in part("vision_projection.").items()}, strict=True)
    mids = tuple(f"block{i}" for i in MID_BLOCKS)
    bars = open(os.path.join(_HERE, "muse_vision_bars.txt")).read().rstrip("\n").split("\n")
    full = next(i for i in range(24, vcfg.num_hidden_layers) if vcfg.layer_types[i] == "full_attention")
    lines = bars + ["", "per stage: 1 - mean row cosine / 1 - worst row cosine / largest difference (fp32 max |x|)"]

    def report(what, got, want, stages):
        lines.append(f"  {what}")
        lines.extend(f"    {k:7s} {distance(got[k].float(), want[k].float())}" for k in stages)
        print("\n".join(lines[-1 - len(stages):]), flush=True)

    def wrong_towers(pixels, grid, want, stages):
        taps_of = mm.get_vision_interpolation_indices_and_weights
        mm.get_vision_interpolation_indices_and_weights = lambda g, **kw: taps_of(g[:, [0, 2, 1]], **kw)
        report("fp32, position rows and columns exchanged", run(pixels, grid), want, stages)
        mm.get_vision_interpolation_indices_and_weights = taps_of

        window_index, cu_window = mm.get_vision_window_index(grid, spatial_merge_size=1,
                                                           window_size=tower.window_size, patch_size=tower.patch_size)
        ids = (mm.get_vision_position_ids(grid, spatial_merge_size=1) + 1)[window_index]   # without the flip
        swapped = tower.rotary_emb(want["embed"], ids)
        block = tower.layers[25].forward
        tower.layers[25].forward = lambda hidden_states, position_embeddings=None, **kw: block(
            hidden_states, position_embeddings=swapped, **kw)
        report("fp32, rotary axes exchanged in block 25", run(pixels, grid), want, stages)
        tower.layers[25].forward = block

        block27 = tower.layers[full].forward
        tower.layers[full].forward = lambda hidden_states, cu_seqlens=None, **kw: block27(
            hidden_states, cu_seqlens=cu_window, **kw)
        report(f"fp32, block {full} attends inside its windows only", run(pixels, grid), want, stages)
        tower.layers[full].forward = block27

        last = tower.layers[-1].forward
        tower.layers[-1].forward = lambda hidden_states, **kw: hidden_states
        report("fp32, the last block left out", run(pixels, grid), want, stages)
        tower.layers[-1].forward = last

    os.makedirs(args.out, exist_ok=True)
    if args.block_curve:
        def blocks(pixels, grid, tw):
            outs = []
            hooks = [layer.register_forward_hook(lambda mod, a, o: outs.append(o.detach().float())) for layer in tw.layers]
            with torch.no_grad():
                tw(pixel_values=pixels, grid_thw=grid)
            for h in hooks:
                h.remove()
            return outs

        def curve(got, want):
            return " ".join(f"{1 - torch.nn.functional.cosine_similarity(g.double(), w.double(), dim=1).mean():.1e}"
                            for g, w in zip(got, want))

        text = ["1 - mean row cosine against the fp32 run after each of the blocks 0.."
                f"{vcfg.num_hidden_layers - 1} (rows in the tower's window order)"]
        jobs = [(os.path.splitext(os.path.basename(f))[0], None, f) for f in args.image]
        jobs += [(c, DEFAULT_CASES[c], None) for c in args.cases.split(",") if c]
        for name, size, path in jobs:
            img = load_image(path) if path else ref.synthetic_image(size[0], size[1], seed=len(name))
            o = proc(images=img, return_tensors="pt")
            pixels, grid = o["pixel_values"], o["image_grid_thw"]
            want = blocks(pixels, grid, tower)
            text.append(f"{name}: grid {int(grid[0, 1])} x {int(grid[0, 2])}, fp32 max |x| after block 0 / 24 / 49: "
                        f"{want[0].abs().max():.0f} / {want[24].abs().max():.0f} / {want[49].abs().max():.0f}")
            text.append("  bf16: " + curve(blocks(pixels.to(torch.bfloat16), grid, tower16), want))
            window_index, _ = mm.get_vision_window_index(grid, spatial_merge_size=1, window_size=tower.window_size,
                                                         patch_size=tower.patch_size)
            ids = (mm.get_vision_position_ids(grid, spatial_merge_size=1) + 1)[window_index]   # without the flip
            swapped = tower.rotary_emb(want[0], ids)
            block = tower.layers[25].forward
            tower.layers[25].forward = lambda hidden_states, position_embeddings=None, **kw: block(
                hidden_states, position_embeddings=swapped, **kw)
            text.append("  fp32, rotary axes exchanged in block 25: " + curve(blocks(pixels, grid, tower), want))
            tower.layers[25].forward = block
            print("\n".join(text[-3:]), flush=True)
            with open(os.path.join(args.out, "block_curve.txt"), "w") as f:
                f.write("\n".join(text) + "\n")
        return
    tile = p * m
    sizes = [(a, a) for a in range(1, 2101)]
    sizes += [(h, w) for h in range(20, 2200, 37) for w in range(20, 2200, 41)]
    sizes += [(1, 5000), (5000, 1), (3, 600), (600, 3), (28, 114660), (114660, 28), (4096, 4096), (8000, 6000)]
    with open(os.path.join(args.out, "smart_resize.csv"), "w") as f:
        f.write("height,width,max_tokens,resized_height,resized_width\n")
        for cap in (proc.max_image_tokens, 256):
            for h, w in sizes:
                rh, rw = smart_resize(h, w, tile, cap)
                f.write(f"{h},{w},{cap},{rh},{rw}\n")

    jobs = [(os.path.splitext(os.path.basename(f))[0], None, f) for f in args.image]
    jobs += [(c, DEFAULT_CASES[c], None) for c in args.cases.split(",") if c]
    for name, size, path in jobs:
        img = load_image(path) if path else ref.synthetic_image(size[0], size[1], seed=len(name))
        o = proc(images=img, return_tensors="pt")
        pixels, grid = o["pixel_values"], o["image_grid_thw"]
        t, rows, cols = (int(v) for v in grid[0])
        n, tokens = t * rows * cols, t * rows * cols // (m * m)
        # the resized pixels: the processor without its rescale and normalize steps, one frame, back to an image
        u = proc(images=img, return_tensors="pt", do_rescale=False, do_normalize=False)["pixel_values"]
        resized = u.view(rows, cols, -1, 3, p, p)[:, :, 0].permute(0, 3, 1, 4, 2).reshape(rows * p, cols * p, 3)
        if not torch.equal(resized, resized.round()) or resized.min() < 0 or resized.max() > 255:
            sys.exit(f"{name}: the resized pixels are not 8-bit values")
        print(f"{name}: image {img.size[0]}x{img.size[1]} -> resized {cols * p}x{rows * p}, grid {rows} x {cols} = "
              f"{n} patches, {tokens} tokens", flush=True)
        got = run(pixels, grid)
        got16 = run(pixels.to(torch.bfloat16), grid, tower16, adapter16, projection16)
        stages = ("embed", "block0", *(mids if n <= MID_PATCHES else ()), "last", "tower", "out")
        lines.append(f"{name}: grid {rows} x {cols}")
        report("bf16", got16, got, stages)
        if args.wrong_towers:
            wrong_towers(pixels, grid, got, stages)
        t32 = {"patches": pixels.float(), **{k: got[k].float() for k in ("pos_wt", *stages)}}
        i32 = {k: got[k] for k in ("pos_idx", "window_index", "rope_pos")}
        u8 = {"rgb": torch.from_numpy(np.asarray(img).copy()), "resized": resized.to(torch.uint8)}
        if not all(torch.isfinite(v).all() for v in t32.values()):
            sys.exit(f"{name}: a tensor is not finite")
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        files = {"patches.bf16": ref.bf16_bytes(pixels)}
        files.update({f"{k}.bf16": ref.bf16_bytes(got16[k]) for k in stages})
        files.update({f"{k}.f32": v.contiguous().numpy().tobytes() for k, v in t32.items()})
        files.update({f"{k}.i32": v.contiguous().numpy().tobytes() for k, v in i32.items()})
        files.update({f"{k}.u8": v.contiguous().numpy().tobytes() for k, v in u8.items()})
        for fn, data in files.items():
            with open(os.path.join(d, fn), "wb") as f:
                f.write(data)
        save_file({"patches_bf16": pixels.to(torch.bfloat16), **{f"{k}_bf16": got16[k].to(torch.bfloat16) for k in stages},
                   **{k: v.contiguous() for k, v in {**t32, **i32, **u8}.items()}},
                  os.path.join(d, "ref.safetensors"),
                  metadata={"name": name, "grid": f"{t} {rows} {cols}", "reference": "tools/oracle/muse_vision_ref.py"})
        json.dump({"name": name, "image": list(img.size), "resized": [rows * p, cols * p], "grid": [t, rows, cols],
                   "patches": n, "tokens": tokens, "source": os.path.basename(path) if path else "synthetic",
                   "transformers": transformers.__version__, "torch": torch.__version__, "pillow": PIL.__version__,
                   "files": sorted(files) + ["ref.safetensors"]},
                  open(os.path.join(d, "case.json"), "w"), indent=1)
        rms = got["out"].float().pow(2).mean(-1).sqrt()
        print(f"  image tokens: rms {rms.min():.4f} .. {rms.max():.4f}, max |x| {got['out'].abs().max():.2f}; "
              f"tower max |x| {got['tower'].abs().max():.2f}", flush=True)
        with open(os.path.join(args.out, "distances.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
