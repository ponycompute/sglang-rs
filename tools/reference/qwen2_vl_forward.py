"""Runs a Qwen2-VL or Qwen2.5-VL model sglang-rs's tests use through Hugging Face
`transformers` on PyTorch (CPU, float32, eager attention) and writes what it
returns for a prompt with images: the expanded prompt ids, the M-RoPE
positions and delta (`get_rope_index`), each image's embeddings from the
vision tower and merger (`get_image_features`), the logits of every prompt
position, and a greedy continuation decoded one token at a time through the
KV cache (positions from `rope_deltas`, as in generation) with the
log-probability of each chosen token.

Usage: python qwen2_vl_forward.py MODEL_DIR OUT_JSON [STEPS]

MODEL_DIR holds config.json, model.safetensors and request.json (prompt ids
with one `image_token_id` per image, image paths, image-processor settings),
as `cargo test -p sglang-model dump_reference_vl -- --ignored` writes
them. Images go through `Qwen2VLImageProcessor` (the slow, PIL path), and
each placeholder is expanded to its image's token count, as
`Qwen2VLProcessor` does to the text. The output is the fixture
`crates/model/tests/data/torch/NAME.json`.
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
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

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
    feats = proc(images=images, return_tensors="pt")
    pixel_values, grid = feats["pixel_values"], feats["image_grid_thw"]
    merge = proc.merge_size**2
    image_id = cfg["image_token_id"]
    ids, i, k = [], 0, 0
    tokens = req["tokens"]
    while i < len(tokens):
        if tokens[i] != image_id:
            ids.append(tokens[i])
            i += 1
            continue
        while i < len(tokens) and tokens[i] == image_id:
            i += 1
        ids += [image_id] * (int(grid[k].prod()) // merge)
        k += 1
    assert k == len(images)
    input_ids = torch.tensor([ids])

    with torch.no_grad():
        positions, deltas = model.model.get_rope_index(input_ids=input_ids, image_grid_thw=grid)
        embeds = model.model.get_image_features(pixel_values, grid)
        o = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=grid,
            use_cache=True,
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
    json.dump(
        {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokens": tokens,
            "input_ids": ids,
            "image_grid_thw": grid.tolist(),
            "positions": positions[:, 0, :].tolist(),
            "rope_delta": int(deltas[0, 0]),
            "image_embeds": [[[float(x) for x in row] for row in e] for e in embeds],
            "logits": [[float(x) for x in row] for row in logits],
            "greedy": greedy,
            "greedy_logprobs": logprobs,
        },
        open(out, "w"),
    )


main()
