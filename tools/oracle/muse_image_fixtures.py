#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""the image preprocessing fixtures for tests/vision/muse_image_test.cc, from transformers' MuseGlimmerImageProcessor.

    muse_image_fixtures.py <Muse Glimmer 1.5 snapshot dir> [tests/vision/muse_fixtures] [tests/vision/fixtures]

Run once with a venv that has transformers 5.27.x, torch, torchvision 0.27 or later (the processor's Lanczos resize of
a tensor; an older torchvision falls back to bicubic) and pillow; the output is committed. <snapshot dir> holds the
checkpoint's processor_config.json (MuseGlimmerImageProcessor: patch 14, merge 2, temporal patch 2, at most 4,096
image tokens, mean and std 0.5, rescale 1/255), which is copied beside the fixtures.

The encoded inputs are tests/vision/fixtures' (tools/oracle/qwen4_image_fixtures.py wrote them: every PNG colour type
and bit depth, tRNS keys, EXIF orientations, JPEG, WebP, GIF, BMP). The sizes that matter to this processor are
pictures computed from a formula (`pattern`, which the test computes too, so no file holds them): one pixel, under one
tile, exact tiles, the squares whose two nearest grids keep the aspect ratio equally well, very wide and very tall,
a screenshot, pictures over the token cap, and two under a cap of 256 tokens. Every expected number is the processor's
own, on the picture transformers' `load_image` returns for the encoded bytes (PIL open, exif_transpose,
convert("RGB")) and the processor's process_image makes of it (a transparency key painted white). As in the Qwen
fixtures, a 16-bit gray PNG is the engine's picture instead: each sample's high byte, where PIL's I;16 -> RGB
conversion clips at 255; and a picture PIL opens as RGBA is composited onto white, as vLLM's loader does.

  cases.json         one entry per image: the input (a file of the Qwen fixtures, or `pattern` and its size), the cap
                     (max_image_tokens), the picture's size and the sha256 of its RGB bytes, the resized size and the
                     sha256 of the resized RGB bytes, image_grid_thw, the tokens, the sha256 of the bf16 rounding of
                     pixel_values ([patches][1176]: 2 frames x 3 channels x 14 x 14, raster patch order) and the image
                     digest the engine keys its prefix cache with
  <name>.bf16        the bf16 values of a few small cases (ARRAYS), to look at when a hash differs
  smart_resize.u16   the processor's resize target, in tiles of 28 pixels, for SIZES at each cap of CAPS, in that
                     order: (rows, cols) as little-endian uint16 pairs. The test walks the same sizes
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
import PIL.ImageOps as ImageOps  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import transformers  # noqa: E402
from transformers.image_utils import load_image  # noqa: E402
from transformers.models.muse_glimmer.image_processing_muse_glimmer import (  # noqa: E402
    MuseGlimmerImageProcessor, smart_resize)

if not transformers.__version__.startswith("5.27."):
    sys.exit(f"transformers {transformers.__version__}: these fixtures are from the 5.27 release line")
if tuple(int(v) for v in torchvision.__version__.split("+")[0].split(".")[:2]) < (0, 27):
    sys.exit(f"torchvision {torchvision.__version__}: the processor's Lanczos resize needs 0.27 or later")
warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit(__doc__)
SNAPSHOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "../../tests/vision/muse_fixtures")
QWEN = sys.argv[3] if len(sys.argv) > 3 else os.path.join(_HERE, "../../tests/vision/fixtures")
os.makedirs(OUT, exist_ok=True)
for name in os.listdir(OUT):
    os.remove(os.path.join(OUT, name))
shutil.copy(os.path.join(SNAPSHOT, "processor_config.json"), os.path.join(OUT, "processor_config.json"))
config = json.load(open(os.path.join(SNAPSHOT, "processor_config.json")))["image_processor"]
config.pop("image_processor_type", None)
processor = MuseGlimmerImageProcessor(**config)
PATCH, MERGE, CAP = processor.patch_size, processor.merge_size, processor.max_image_tokens
TILE = PATCH * MERGE
assert (PATCH, MERGE, processor.temporal_patch_size, CAP) == (14, 2, 2, 4096)

# ------------------------------------------------------------------------------------------------------- the resize
# every square up to 2,100 pixels, a grid of other sizes, the extreme aspects, and two pictures so long and thin that
# no grid of theirs is within the cap (the processor then takes the nearest one, over the cap)
SIZES = [(a, a) for a in range(1, 2101)]
SIZES += [(h, w) for h in range(20, 2200, 37) for w in range(20, 2200, 41)]
SIZES += [(1, 5000), (5000, 1), (3, 600), (600, 3), (28, 114660), (114660, 28), (4096, 4096), (8000, 6000),
          (1, 200000), (200000, 1)]
CAPS = (CAP, 256)
with open(os.path.join(OUT, "smart_resize.u16"), "wb") as f:
    for cap in CAPS:
        for h, w in SIZES:
            rh, rw = smart_resize(h, w, TILE, cap)
            assert rh % TILE == 0 and rw % TILE == 0
            f.write(struct.pack("<2H", rh // TILE, rw // TILE))


# ------------------------------------------------------------------------------------------------------- inputs
def pattern(w, h):
    """The test's picture of a size: every channel a different ramp of the pixel's column and row."""
    y, x = np.mgrid[0:h, 0:w]
    return Image.fromarray(np.stack([(x * 3 + y) & 255, (y * 5 + 17) & 255, (x * 7 + y * 2) & 255], -1).astype(np.uint8))


PATTERNS = [   # (width, height, cap)
    (1, 1, CAP), (10, 10, CAP), (27, 29, CAP), (28, 28, CAP), (56, 28, CAP), (130, 70, CAP),
    (70, 70, CAP), (500, 500, CAP), (1000, 1000, CAP), (1024, 1024, CAP),   # squares between two tile counts
    (2000, 50, CAP), (50, 2000, CAP), (600, 3, CAP), (3, 600, CAP), (5000, 1, CAP),
    (1920, 1080, CAP), (1792, 1792, CAP), (4000, 3000, CAP), (2100, 2100, CAP),
    (640, 480, 256), (300, 1400, 256),
]
qwen = json.load(open(os.path.join(QWEN, "cases.json")))["cases"]
inputs = [(e["name"], e["format"], e["file"], None, CAP, e) for e in qwen]
inputs += [(f"pattern_{w}x{h}" + ("" if cap == CAP else f"_cap{cap}"), "pattern", None, (w, h), cap, None)
           for w, h, cap in PATTERNS]


# ------------------------------------------------------------------------------------------------------- run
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


ARRAYS = {"pattern_1x1", "pattern_27x29", "pattern_56x28"}
out_cases = []
for name, fmt, fname, size, cap, qentry in inputs:
    picture = pattern(*size) if size else load(open(os.path.join(QWEN, fname), "rb").read())
    # what the processor reads: its process_image's picture (a transparency key painted white)
    rgb = processor.process_image(picture, do_convert_rgb=True).permute(1, 2, 0).contiguous().numpy()
    assert rgb.dtype == np.uint8 and rgb.shape == (picture.height, picture.width, 3), (name, rgb.dtype, rgb.shape)
    entry = {"name": name, "format": fmt, "cap": cap, "width": picture.width, "height": picture.height,
             "rgb_sha256": sha(rgb.tobytes())}
    if fname:
        entry["file"] = fname
    if qentry is not None and "rgb_file" in qentry:   # JPEG: the pixels PIL decoded, which the Qwen fixtures hold
        entry["rgb_file"] = qentry["rgb_file"]
        assert sha(open(os.path.join(QWEN, qentry["rgb_file"]), "rb").read()) == entry["rgb_sha256"], name
    result = processor(images=picture, return_tensors="pt", max_image_tokens=cap)
    pv, grid = result["pixel_values"], result["image_grid_thw"][0].tolist()
    t, rows, cols = grid
    assert t == 1 and pv.shape == (rows * cols, 2 * 3 * PATCH * PATCH) and pv.dtype == torch.float32, (grid, pv.shape)
    assert (rows * PATCH, cols * PATCH) == smart_resize(picture.height, picture.width, TILE, cap), name
    # the resized pixels: the processor without its rescale and normalize steps, one frame, back to a picture
    u = processor(images=picture, return_tensors="pt", max_image_tokens=cap, do_rescale=False,
                  do_normalize=False)["pixel_values"]
    resized = u.view(rows, cols, 2, 3, PATCH, PATCH)[:, :, 0].permute(0, 3, 1, 4, 2).reshape(rows * PATCH, cols * PATCH, 3)
    assert torch.equal(resized, resized.round()) and resized.min() >= 0 and resized.max() <= 255, name
    bf_bytes = pv.to(torch.bfloat16).view(torch.int16).numpy().view("<u2").tobytes()
    entry.update(resized=[rows * PATCH, cols * PATCH], resized_sha256=sha(resized.to(torch.uint8).numpy().tobytes()),
                 grid_thw=grid, tokens=rows * cols // (MERGE * MERGE), bf16_sha256=sha(bf_bytes),
                 digest=digest(grid, bf_bytes))
    if name in ARRAYS:
        with open(os.path.join(OUT, f"{name}.bf16"), "wb") as f:
            f.write(bf_bytes)
        entry["bf16_file"] = f"{name}.bf16"
    out_cases.append(entry)

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"transformers": transformers.__version__, "torch": torch.__version__,
               "torchvision": torchvision.__version__, "pillow": PIL.__version__, "cases": out_cases}, f, indent=1)
    f.write("\n")
total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
print(f"{len(out_cases)} images, {len(CAPS) * len(SIZES)} resize targets, {total / 1024:.0f} KiB in {OUT}")
