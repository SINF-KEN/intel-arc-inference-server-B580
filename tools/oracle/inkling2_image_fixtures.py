#!/usr/bin/env python3
"""the image preprocessing fixtures for tests/vision/inkling_image_test.cc, from transformers' Inkling2ImageProcessor.

    inkling2_image_fixtures.py <Inkling 2 Mini snapshot dir> [tests/vision/inkling_fixtures] [tests/vision/fixtures]

Run once with a venv that has transformers 5.26.x, torch, torchvision and pillow; the output is
committed. <snapshot dir> holds the checkpoint's processor_config.json (Inkling2ImageProcessor: size 40 x 40, mean and
std 0.5, rescale 1/255), which is copied beside the fixtures.

The encoded inputs are tests/vision/fixtures' (tools/oracle/qwen4_image_fixtures.py wrote them: every PNG colour type
and bit depth, tRNS keys, EXIF orientations, JPEG, WebP, GIF, BMP) plus the small pictures written here, which are
Inkling's own cases: exact and inexact multiples of 40, one pixel, a transparency key that crosses the
checkerboard's squares, a picture of a few dozen tokens. Every expected number is the processor's own, on the picture
transformers' `load_image` returns for the encoded bytes (PIL open, exif_transpose, convert("RGB")) - what it reads
when it is given a base64 string or a data URL. That RGB picture keeps the file's transparency key in `info`, and the
processor's process_image turns a picture with one into RGBA, so its pixels of that colour become the 204 / 153
checkerboard. As in the Qwen fixtures, a 16-bit gray PNG is the engine's picture instead: each sample's high byte, where
PIL's I;16 -> RGB conversion clips at 255; and a picture PIL opens as RGBA is composited onto white, as vLLM's loader
does.

  cases.json       one entry per image: the input (a file of this directory, or of the Qwen fixtures: "dir" says which),
                   the picture's size, the sha256 of the picture's RGB bytes and its transparency key (the colour's low
                   bytes, or null), image_grid_thw, the sha256 of the float32 pixel_values and of their bf16 rounding
                   (the tokens' patch split applied: [tokens][4 * 1200], see src/vision/inkling_image.h), and the image
                   digest the engine keys its prefix cache with
  <name>.bf16      the bf16 values of a few small cases (ARRAYS), to look at when a hash differs; the rest are hashes
"""
import base64
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
# this directory's tokenize.py would shadow the standard library's
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import PIL.Image as Image  # noqa: E402
import PIL.ImageDraw as ImageDraw  # noqa: E402
import PIL.ImageOps as ImageOps  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers.image_utils import load_image  # noqa: E402
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor  # noqa: E402

if not transformers.__version__.startswith("5.26."):
    sys.exit(f"transformers {transformers.__version__}: these fixtures are from the 5.26 release line")
warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit(__doc__)
SNAPSHOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "../../tests/vision/inkling_fixtures")
QWEN = sys.argv[3] if len(sys.argv) > 3 else os.path.join(_HERE, "../../tests/vision/fixtures")
os.makedirs(OUT, exist_ok=True)
for name in os.listdir(OUT):
    os.remove(os.path.join(OUT, name))
shutil.copy(os.path.join(SNAPSHOT, "processor_config.json"), os.path.join(OUT, "processor_config.json"))
config = json.load(open(os.path.join(SNAPSHOT, "processor_config.json")))
processor = Inkling2ImageProcessor(**config["image_processor"])
TILE, PATCH = processor.size["height"], 20
assert TILE == processor.size["width"] == 40


# ------------------------------------------------------------------------------------------------------------- inputs
def scene(w, h, seed):
    """A smooth colour field with shapes, text and a little noise: edges and flat areas, like a screenshot."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    field = np.stack([xx * 255 // max(w - 1, 1), yy * 255 // max(h - 1, 1), (xx * 3 + yy * 2) % 256], -1)
    im = Image.fromarray(np.clip(field + rng.integers(-3, 4, field.shape), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(8):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(4, max(5, w // 2))), y0 + int(rng.integers(4, max(5, h // 2)))
        draw.rectangle([x0, y0, x1, y1], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        draw.ellipse([x0, y0, x1, y1], outline=tuple(int(v) for v in rng.integers(0, 256, 3)), width=2)
    draw.text((3, 3), "b70 inkling", fill=(255, 255, 255))
    return im


def png(im, **kw):
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()


own = []   # (name, format, bytes)
for w, h in ((1, 1), (40, 40), (80, 40), (41, 41), (39, 79), (120, 79), (13, 200)):
    own.append((f"rgb_{w}x{h}", "png", png(scene(w, h, w * 7 + h))))
big = scene(321, 203, 99)
own.append(("rgb_321x203", "png", png(big)))
# a transparency key colour (tRNS) filling blocks that straddle the checkerboard's squares and the 40-pixel tiles
keyed = np.asarray(scene(100, 70, 5)).copy()
keyed[3:30, 5:51] = (30, 60, 90)
keyed[40:70, 60:100] = (30, 60, 90)
own.append(("rgb_key_blocks", "png", png(Image.fromarray(keyed), transparency=(30, 60, 90))))
own.append(("rgb_key_unused", "png", png(Image.fromarray(keyed), transparency=(1, 2, 3))))
gray = np.asarray(scene(90, 50, 6).convert("L")).copy()
gray[10:45, 20:80] = 77
own.append(("gray_key_block", "png", png(Image.fromarray(gray), transparency=77)))
pal = scene(90, 50, 7).quantize(16)
own.append(("palette_key_index", "png", png(pal, transparency=3)))
rgba = np.asarray(scene(70, 50, 8).convert("RGBA")).copy()
rgba[..., 3] = (np.arange(70) * 255 // 69)[None]
own.append(("rgba_ramp_on_white", "png", png(Image.fromarray(rgba, "RGBA"))))
for n, fmt, data in own:
    with open(os.path.join(OUT, f"{n}.png"), "wb") as f:
        f.write(data)

qwen = json.load(open(os.path.join(QWEN, "cases.json")))["cases"]
inputs = [(e["name"], e["format"], "qwen", e["file"], e) for e in qwen if "error" not in e]
inputs += [(n, fmt, "own", f"{n}.png", None) for n, fmt, _ in own]


# ------------------------------------------------------------------------------------------------------------- run
def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(data):
    """load_image's picture of the encoded bytes, but a 16-bit gray PNG keeps each sample's high byte, and a picture PIL
    opens as RGBA is composited onto white as vLLM's loader does (its rgba_to_rgb) before the processor reads it."""
    picture = load_image(base64.b64encode(data).decode())
    with Image.open(io.BytesIO(data)) as raw:
        if raw.mode.startswith("I;16"):
            high = np.asarray(ImageOps.exif_transpose(raw)).astype(np.uint16) >> 8
            picture = Image.fromarray(high.astype(np.uint8), "L").convert("RGB")
        if raw.mode == "RGBA":
            rgba = ImageOps.exif_transpose(raw)
            picture = Image.new("RGB", rgba.size, (255, 255, 255))
            picture.paste(rgba, mask=rgba.split()[3])
    return picture


def digest(grid, bf16_bytes):
    """The grid, then the sha256 of each 1 MiB chunk of the bf16 patches."""
    chunks = [hashlib.sha256(bf16_bytes[i:i + (1 << 20)]).digest() for i in range(0, len(bf16_bytes), 1 << 20)]
    return sha(struct.pack("<3I", *grid) + b"".join(chunks))


ARRAYS = {"rgb_1x1", "rgb_41x41", "rgb_key_blocks", "gray_key_block"}   # kept whole, to look at when a hash differs
out_cases = []
for name, fmt, where, fname, qentry in inputs:
    path = os.path.join(QWEN if where == "qwen" else OUT, fname)
    data = open(path, "rb").read()
    picture = load(data)
    rgb = np.asarray(picture)
    key = picture.info.get("transparency")
    key = [int(v) & 255 for v in key] if isinstance(key, tuple) else None
    entry = {"name": name, "dir": where, "file": fname, "format": fmt, "width": picture.width, "height": picture.height,
             "rgb_sha256": sha(rgb.tobytes()), "key": key}
    if qentry is not None and "rgb_file" in qentry:   # JPEG: the pixels PIL decoded, which the Qwen fixtures hold
        entry["rgb_file"] = qentry["rgb_file"]
        assert sha(open(os.path.join(QWEN, qentry["rgb_file"]), "rb").read()) == entry["rgb_sha256"], name
    result = processor(images=picture, return_tensors="pt")
    pv, grid = result["pixel_values"], result["image_grid_thw"][0].tolist()
    rows, cols = -(-picture.height // TILE), -(-picture.width // TILE)
    assert grid == [1, rows, cols] and pv.shape == (rows * cols, TILE, TILE, 3), (grid, pv.shape)
    assert pv.dtype == torch.float32
    # the cut into patches the model's embeddings make of each token (Inkling2VisionEmbeddings.forward)
    m = TILE // PATCH
    pv = pv.reshape(-1, m, PATCH, m, PATCH, 3).transpose(2, 3).reshape(rows * cols, 3 * TILE * TILE).contiguous()
    bf = pv.to(torch.bfloat16).view(torch.int16).numpy().view("<u2")
    bf_bytes = bf.tobytes()
    entry.update(grid_thw=grid, tokens=rows * cols, f32_sha256=sha(pv.numpy().tobytes()), bf16_sha256=sha(bf_bytes),
                 digest=digest(grid, bf_bytes))
    if name in ARRAYS:
        with open(os.path.join(OUT, f"{name}.bf16"), "wb") as f:
            f.write(bf_bytes)
        entry["bf16_file"] = f"{name}.bf16"
    out_cases.append(entry)

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"transformers": transformers.__version__, "torch": torch.__version__, "pillow": PIL.__version__,
               "cases": out_cases}, f, indent=1)
    f.write("\n")
total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
print(f"{len(out_cases)} images, {total / 1024:.0f} KiB in {OUT}")
