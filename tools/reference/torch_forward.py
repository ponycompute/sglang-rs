"""Runs the models sglang-rs's family tests use through Hugging Face
`transformers` on PyTorch (CPU, float32, eager attention) and writes what
they return: the logits of every prompt position, then a greedy
continuation with the log-probability of each chosen token.

The prompt runs in one call and each greedy step recomputes the whole
sequence, except for the length-dependent rotary scalings (`dynamic`,
`longrope`): `transformers` picks their frequencies from the length of each
call, and sglang-rs gives position p the frequencies of a sequence of
length p + 1. For those the script feeds every token, prompt included, one
at a time through `transformers`' KV cache, which is that same rule.

Usage: python torch_forward.py MODEL_DIR OUT_JSON [STEPS]

MODEL_DIR holds config.json, model.safetensors and tokens.json as
`cargo test -p sglang-model dump_reference -- --ignored` writes them. The
output is the fixture `crates/model/tests/data/torch/NAME.json`.
"""

import json
import os
import shutil
import sys
import tempfile

import torch
import transformers
from transformers import AutoModelForCausalLM

# config.json as sglang-rs writes it names only the architecture.
MODEL_TYPE = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "GemmaForCausalLM": "gemma",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3_text",
    "Phi3ForCausalLM": "phi3",
    "MixtralForCausalLM": "mixtral",
    "Qwen2MoeForCausalLM": "qwen2_moe",
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "Olmo2ForCausalLM": "olmo2",
    "GraniteForCausalLM": "granite",
    "CohereForCausalLM": "cohere",
    "Starcoder2ForCausalLM": "starcoder2",
    "PhiForCausalLM": "phi",
    "DeepseekV2ForCausalLM": "deepseek_v2",
    "DeepseekV3ForCausalLM": "deepseek_v3",
    "GptOssForCausalLM": "gpt_oss",
}

LENGTH_DEPENDENT = ("dynamic", "longrope")


def main():
    src, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg.setdefault("model_type", MODEL_TYPE[cfg["architectures"][0]])
    # Phi-3's default pad id (32000) is outside the tiny vocabularies.
    cfg.setdefault("pad_token_id", None)
    tokens = json.load(open(os.path.join(src, "tokens.json")))
    with tempfile.TemporaryDirectory() as d:
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        shutil.copy(os.path.join(src, "model.safetensors"), d)
        model, info = AutoModelForCausalLM.from_pretrained(
            d, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
        model.eval()
    # Every weight must come from the checkpoint (a missing one would be
    # randomly initialized and the fixture meaningless).
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info.get(k), (k, info[k])
    scaling = cfg.get("rope_scaling") or {}
    incremental = scaling.get("rope_type", scaling.get("type")) in LENGTH_DEPENDENT
    with torch.no_grad():
        greedy, logprobs = [], []
        if incremental:
            cache = None
            rows = []

            def step(t):
                nonlocal cache
                out = model(torch.tensor([[t]]), cache=cache, use_cache=True)
                cache = out.cache
                return out.logits[0, -1]

            for t in tokens:
                rows.append(step(t))
            logits = torch.stack(rows)
            last = rows[-1]
            for _ in range(steps):
                lp = torch.log_softmax(last.double(), -1)
                t = int(torch.argmax(last))
                greedy.append(t)
                logprobs.append(float(lp[t]))
                last = step(t)
        else:
            ids = torch.tensor([tokens])
            logits = model(ids).logits[0]
            seq = list(tokens)
            for _ in range(steps):
                last = model(torch.tensor([seq])).logits[0, -1]
                lp = torch.log_softmax(last.double(), -1)
                t = int(torch.argmax(last))
                greedy.append(t)
                logprobs.append(float(lp[t]))
                seq.append(t)
    json.dump(
        {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokens": tokens,
            "logits": [[float(x) for x in row] for row in logits],
            "greedy": greedy,
            "greedy_logprobs": logprobs,
        },
        open(out, "w"),
    )


main()
