"""Writes the test images and the image-processor fixture that
`crates/multimodal` is checked against: what `transformers`'
`Qwen2VLImageProcessor` (the slow, PIL path that SGLang's Qwen-VL processor
wraps) returns for each image.

Every image is drawn here from a fixed seed, so the files can be rebuilt.
For each case the fixture holds the grid, the size PIL resized to, and the
SHA-256 of the resized RGB bytes and of `pixel_values` (float32,
little-endian, row-major), plus the first values and the sum for
diagnostics; the Rust tests require the hashes to match exactly. A JPEG case
also stores PIL's decoded pixels, because JPEG decoders differ by a few
levels. `smart_resize` is tabulated separately.

Usage: python qwen2_vl_processor.py OUT_DIR
(OUT_DIR is `crates/multimodal/tests/data`.)
"""

import base64
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    smart_resize,
)

try:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import (
        Qwen2VLImageProcessorFast,
    )
except ImportError:  # torchvision missing
    Qwen2VLImageProcessorFast = None


def sha(b):
    return hashlib.sha256(b).hexdigest()


def draw(w, h, seed):
    """Smooth gradients, a few sharp edges and some noise (uint8 HWC RGB)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 127 + 120 * np.sin(x / max(w, 1) * 6.3 + seed)
    g = 127 + 120 * np.cos(y / max(h, 1) * 4.1 - seed)
    b = (x * 7 + y * 3) % 256
    img = np.stack([r, g, b], -1)
    img[(x // 7 + y // 5) % 3 == 0] *= 0.5
    img += rng.normal(0, 12, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def make_images(out):
    imgs = {}
    imgs["rgb_45x31.png"] = Image.fromarray(draw(45, 31, 1), "RGB")
    rgba = np.concatenate(
        [draw(60, 50, 2), (np.arange(60 * 50).reshape(50, 60) % 256).astype(np.uint8)[..., None]],
        -1,
    )
    imgs["rgba_60x50.png"] = Image.fromarray(rgba, "RGBA")
    imgs["gray_100x64.png"] = Image.fromarray(draw(100, 64, 3)[..., 0], "L")
    imgs["grad_150x100.png"] = Image.fromarray(draw(150, 100, 4), "RGB")
    la = np.stack([draw(33, 29, 5)[..., 1], draw(33, 29, 6)[..., 2]], -1)
    imgs["la_33x29.png"] = Image.fromarray(la, "LA")
    imgs["palette_40x36.png"] = Image.fromarray(draw(40, 36, 7), "RGB").quantize(colors=23)
    for name, im in imgs.items():
        im.save(os.path.join(out, name))
    Image.fromarray(draw(64, 48, 8), "RGB").save(
        os.path.join(out, "photo_64x48.jpg"), quality=85
    )


CASES = [
    # (name, file, processor kwargs)
    ("rgb_upscale", "rgb_45x31.png", {}),
    ("rgba_alpha_dropped", "rgba_60x50.png", {}),
    ("gray", "gray_100x64.png", {}),
    ("downscale_max_pixels", "grad_150x100.png", {"max_pixels": 28 * 28 * 4}),
    ("la_one_token", "la_33x29.png", {"min_pixels": 28 * 28}),
    ("palette", "palette_40x36.png", {"min_pixels": 28 * 28, "max_pixels": 28 * 28 * 6}),
    ("jpeg", "photo_64x48.jpg", {}),
]

SMART_RESIZE = [
    # (height, width, min_pixels, max_pixels)
    (31, 45, 56 * 56, 28 * 28 * 1280),
    (1080, 1920, 56 * 56, 28 * 28 * 1280),
    (4000, 3000, 56 * 56, 28 * 28 * 1280),
    (10, 10, 56 * 56, 28 * 28 * 1280),
    (100, 150, 56 * 56, 28 * 28 * 4),
    (29, 33, 28 * 28, 28 * 28 * 1280),
    (14, 2000, 56 * 56, 28 * 28 * 1280),
    (5, 1500, 56 * 56, 28 * 28 * 1280),
    (700, 700, 256 * 28 * 28, 256 * 28 * 28),
]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    make_images(out)
    cases = []
    for name, file, kwargs in CASES:
        im = Image.open(os.path.join(out, file))
        proc = Qwen2VLImageProcessor(**kwargs)
        res = proc(images=[im], return_tensors="np")
        pv = np.ascontiguousarray(res["pixel_values"], dtype="<f4")
        grid = [int(x) for x in res["image_grid_thw"][0]]
        rgb = im.convert("RGB")
        h, w = smart_resize(
            rgb.height, rgb.width, factor=28,
            min_pixels=proc.min_pixels, max_pixels=proc.max_pixels,
        )
        resized = np.asarray(rgb.resize((w, h), resample=Image.BICUBIC))
        case = {
            "name": name,
            "file": file,
            "kwargs": kwargs,
            "mode": im.mode,
            "grid_thw": grid,
            "resized_hw": [h, w],
            "resized_rgb_sha256": sha(resized.tobytes()),
            "pixel_values_shape": list(pv.shape),
            "pixel_values_sha256": sha(pv.tobytes()),
            "pixel_values_head": [float(x) for x in pv.reshape(-1)[:8]],
            "pixel_values_sum": float(pv.astype(np.float64).sum()),
        }
        if file.endswith(".jpg"):
            case["decoded_rgb_base64"] = base64.b64encode(np.asarray(rgb).tobytes()).decode()
        if Qwen2VLImageProcessorFast is not None:
            fast = Qwen2VLImageProcessorFast(**kwargs)(images=[im], return_tensors="pt")
            case["fast_max_abs_diff"] = float(
                np.abs(fast["pixel_values"].numpy() - pv).max()
            )
        cases.append(case)
        print(name, grid, case.get("fast_max_abs_diff"))
    table = []
    for h, w, lo, hi in SMART_RESIZE:
        try:
            got = list(smart_resize(h, w, factor=28, min_pixels=lo, max_pixels=hi))
        except ValueError as e:
            got = str(e)
        table.append({"height": h, "width": w, "min_pixels": lo, "max_pixels": hi, "out": got})
    import PIL
    import transformers

    json.dump(
        {
            "transformers": transformers.__version__,
            "pillow": PIL.__version__,
            "cases": cases,
            "smart_resize": table,
        },
        open(os.path.join(out, "qwen2_vl_processor.json"), "w"),
        indent=1,
    )


main()
