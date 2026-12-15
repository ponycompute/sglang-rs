"""Writes the test video frames and the video-processor fixture that
`crates/multimodal` is checked against: what `transformers`'
`Qwen2VLVideoProcessor` (the processor SGLang's Qwen-VL processor hands a
video's frames to) returns for each video.

A video here is a list of frames, loaded as `transformers` loads a video
given as a list of image paths (`load_image`: Pillow, then
`convert("RGB")`), or the frames of an animated GIF (Pillow's
`ImageSequence`, each frame converted to RGB). Every frame is drawn from a
fixed seed, so the files can be rebuilt. For each case the fixture holds
the grid, the size the frames were resized to, and the SHA-256 of the
decoded frames, of the resized frames (uint8, `[T, C, H, W]`, as
torchvision resizes them) and of `pixel_values_videos` (float32,
little-endian, row-major), plus the first values and the sum for
diagnostics; the Rust tests require the hashes to match exactly.

Usage: python qwen2_vl_video_processor.py OUT_DIR
(OUT_DIR is `crates/multimodal/tests/data`.)
"""

import hashlib
import json
import os
import sys

import numpy as np
import torch
import torchvision
from torchvision.transforms.v2.functional import InterpolationMode
from PIL import Image, ImageSequence
from transformers.image_utils import SizeDict, load_image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor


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


def make_frames(out):
    for i in range(5):
        Image.fromarray(draw(50, 38, 20 + i), "RGB").save(os.path.join(out, f"video_50x38_{i}.png"))
    for i in range(4):
        rgba = np.concatenate([draw(90, 64, 30 + i), np.full((64, 90, 1), 200, np.uint8)], -1)
        Image.fromarray(rgba, "RGBA").save(os.path.join(out, f"video_90x64_{i}.png"))
    frames = [Image.fromarray(draw(40, 30, 40 + i), "RGB").quantize(colors=64) for i in range(3)]
    frames[0].save(
        os.path.join(out, "anim_40x30.gif"),
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=False,
        disposal=1,
    )


def frame_list(out, prefix, n):
    return [f"{prefix}_{i}.png" for i in range(n)]


CASES = [
    # (name, frames or GIF, processor kwargs). min/max pixels as a released
    # checkpoint's preprocessor_config.json sets them (the video processor
    # reads that file when there is no video_preprocessor_config.json).
    ("odd_frames_upscaled", frame_list(None, "video_50x38", 5), {"min_pixels": 3136, "max_pixels": 12845056}),
    ("video_defaults", frame_list(None, "video_50x38", 4), {}),
    ("downscaled_rgba", frame_list(None, "video_90x64", 4), {"max_pixels": 28 * 28 * 4}),
    ("one_frame", ["video_90x64_0.png"], {"min_pixels": 3136}),
    ("gif", "anim_40x30.gif", {"min_pixels": 3136}),
]


def load_frames(out, src):
    if isinstance(src, str):
        im = Image.open(os.path.join(out, src))
        return [f.convert("RGB") for f in ImageSequence.Iterator(im)]
    return [load_image(os.path.join(out, f)) for f in src]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    make_frames(out)
    torch.manual_seed(0)
    cases = []
    for name, src, kwargs in CASES:
        frames = load_frames(out, src)
        # `Qwen2VLVideoProcessor.__init__` writes min_pixels / max_pixels into
        # the class's `size` dict; put the defaults back, as a fresh process
        # has them.
        Qwen2VLVideoProcessor.size = {"shortest_edge": 128 * 28 * 28, "longest_edge": 28 * 28 * 768}
        proc = Qwen2VLVideoProcessor(**kwargs)
        res = proc(videos=[frames], return_tensors="pt")
        pv = np.ascontiguousarray(res["pixel_values_videos"].numpy(), dtype="<f4")
        grid = [int(x) for x in res["video_grid_thw"][0]]
        decoded = np.stack([np.asarray(f) for f in frames])
        video = torch.from_numpy(decoded).permute(0, 3, 1, 2).contiguous()
        h, w = smart_resize(
            video.shape[2], video.shape[3], factor=28,
            min_pixels=proc.size["shortest_edge"], max_pixels=proc.size["longest_edge"],
        )
        resized = proc.resize(
            video, size=SizeDict(height=h, width=w), interpolation=InterpolationMode.BICUBIC
        )
        assert resized.dtype == torch.uint8
        cases.append(
            {
                "name": name,
                "frames": src,
                "kwargs": kwargs,
                "num_frames": len(frames),
                "decoded_sha256": sha(decoded.tobytes()),
                "grid_thw": grid,
                "resized_hw": [h, w],
                "resized_sha256": sha(resized.contiguous().numpy().tobytes()),
                "pixel_values_shape": list(pv.shape),
                "pixel_values_sha256": sha(pv.tobytes()),
                "pixel_values_head": [float(x) for x in pv.reshape(-1)[:8]],
                "pixel_values_sum": float(pv.astype(np.float64).sum()),
            }
        )
        print(name, grid, [h, w])
    import PIL
    import transformers

    json.dump(
        {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "cases": cases,
        },
        open(os.path.join(out, "qwen2_vl_video_processor.json"), "w"),
        indent=1,
    )


main()
