"""Runs a Qwen2-VL or Qwen2.5-VL model sglang-rs's tests use through Hugging Face
`transformers` on PyTorch (CPU, float32, eager attention) and writes what it
returns for a prompt with images and videos: the expanded prompt ids, the
M-RoPE positions and delta (`get_rope_index`), each image's and video's
embeddings from the vision tower and merger (`get_image_features`,
`get_video_features`), the logits of every prompt position, and a greedy
continuation decoded one token at a time through the KV cache (positions
from `rope_deltas`, as in generation) with the log-probability of each
chosen token.

Usage: python qwen2_vl_forward.py MODEL_DIR OUT_JSON [STEPS]

MODEL_DIR holds config.json, model.safetensors and request.json (prompt ids
with one `image_token_id` per image and one `video_token_id` per video,
image paths, each video's frame paths, image- and video-processor
settings), as `cargo test -p sglang-model dump_vl_reference -- --ignored`
writes them. Images go through `Qwen2VLImageProcessor` (the slow, PIL
path); a video's frames are loaded as `transformers` loads a video given as
image paths (`load_image`) and go through `Qwen2VLVideoProcessor`; for
Qwen2.5-VL `second_per_grid_ts` is `temporal_patch_size / 2.0`, what its
processor sets at the default 2 fps. Each placeholder is expanded to its
item's token count, as `Qwen2VLProcessor` does to the text. The output is
the fixture `crates/model/tests/data/torch/NAME.json`.
"""

import json
import os
import shutil
import sys
import tempfile

import torch
import transformers
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLForConditionalGeneration
from transformers.image_utils import load_image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

# config.json as sglang-rs writes it names only the architecture.
CLASSES = {
    "Qwen2VLForConditionalGeneration": (Qwen2VLForConditionalGeneration, "qwen2_vl"),
    "Qwen2_5_VLForConditionalGeneration": (Qwen2_5_VLForConditionalGeneration, "qwen2_5_vl"),
}


def main():
    src, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cls, model_type = CLASSES[cfg["architectures"][0]]
    cfg.setdefault("model_type", model_type)
    req = json.load(open(os.path.join(src, "request.json")))
    with tempfile.TemporaryDirectory() as d:
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        shutil.copy(os.path.join(src, "model.safetensors"), d)
        model, info = cls.from_pretrained(
            d, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
        model.eval()
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info.get(k), (k, info[k])

    proc = Qwen2VLImageProcessor(**req.get("processor", {}))
    images = [Image.open(p) for p in req["images"]]
    pixel_values = grid = None
    if images:
        feats = proc(images=images, return_tensors="pt")
        pixel_values, grid = feats["pixel_values"], feats["image_grid_thw"]
    videos = [[load_image(p) for p in v] for v in req.get("videos", [])]
    pixel_values_videos = video_grid = second_per_grid_ts = None
    if videos:
        vproc = Qwen2VLVideoProcessor(**req.get("video_processor", {}))
        vf = vproc(videos=videos, return_tensors="pt")
        pixel_values_videos, video_grid = vf["pixel_values_videos"], vf["video_grid_thw"]
        if model_type == "qwen2_5_vl":
            second_per_grid_ts = torch.tensor([vproc.temporal_patch_size / 2.0] * len(videos))
    merge = proc.merge_size**2
    image_id, video_id = cfg["image_token_id"], cfg["video_token_id"]
    ids, i, counts = [], 0, {image_id: 0, video_id: 0}
    grids = {image_id: grid, video_id: video_grid}
    tokens = req["tokens"]
    while i < len(tokens):
        t = tokens[i]
        if t not in counts:
            ids.append(t)
            i += 1
            continue
        while i < len(tokens) and tokens[i] == t:
            i += 1
        ids += [t] * (int(grids[t][counts[t]].prod()) // merge)
        counts[t] += 1
    assert counts[image_id] == len(images) and counts[video_id] == len(videos)
    input_ids = torch.tensor([ids])
    extra = {} if second_per_grid_ts is None else {"second_per_grid_ts": second_per_grid_ts}

    with torch.no_grad():
        positions, deltas = model.model.get_rope_index(
            input_ids=input_ids, image_grid_thw=grid, video_grid_thw=video_grid, **extra
        )
        embeds = model.model.get_image_features(pixel_values, grid) if images else []
        video_embeds = (
            model.model.get_video_features(pixel_values_videos, video_grid) if videos else []
        )
        o = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid,
            use_cache=True,
            **extra,
        )
        logits = o.logits[0]
        cache = o.past_key_values
        last = logits[-1]
        greedy, logprobs = [], []
        n = len(ids)
        for _ in range(steps):
            lp = torch.log_softmax(last.double(), -1)
            t = int(torch.argmax(last))
            greedy.append(t)
            logprobs.append(float(lp[t]))
            o = model(
                input_ids=torch.tensor([[t]]),
                past_key_values=cache,
                cache_position=torch.tensor([n]),
                use_cache=True,
            )
            cache = o.past_key_values
            last = o.logits[0, -1]
            n += 1
    rows = lambda e: [[float(x) for x in row] for row in e]
    out_json = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokens": tokens,
        "input_ids": ids,
        "image_grid_thw": [] if grid is None else grid.tolist(),
        "positions": positions[:, 0, :].tolist(),
        "rope_delta": int(deltas[0, 0]),
        "image_embeds": [rows(e) for e in embeds],
        "logits": rows(logits),
        "greedy": greedy,
        "greedy_logprobs": logprobs,
    }
    if videos:
        out_json["video_grid_thw"] = video_grid.tolist()
        out_json["video_embeds"] = [rows(e) for e in video_embeds]
        if second_per_grid_ts is not None:
            out_json["second_per_grid_ts"] = second_per_grid_ts.tolist()
    json.dump(out_json, open(out, "w"))


main()
