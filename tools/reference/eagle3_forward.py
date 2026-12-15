"""Reference outputs for an EAGLE3 head and its target.

    SGLANG_RS_REF_DIR=/tmp/ref3 cargo test -p sglang-model dump_reference_eagle3 -- --ignored
    python3 tools/reference/eagle3_forward.py /tmp/ref3

For each case directory (`target/`, `head/`, `tokens.json`) this writes
crates/model/tests/data/<case>.json with:

- `aux`: the target's hidden states entering the captured layers, side by
  side (transformers' `output_hidden_states`, which holds each layer's
  input), at the layers SGLang's `set_eagle3_layers_to_capture` picks:
  `eagle_aux_hidden_state_layer_ids` plus one, or [2, L // 2, L - 3];
- `logits`, `hidden`: the head over the prompt with `aux` as its input,
  written from SGLang's `llama_eagle3.py` (`LlamaModel.forward` and the
  first `LlamaDecoderLayer`) in plain torch: optional `input_norm` and
  per-state `fc_norm`, `fc`, then attention over
  `cat(input_layernorm(embed), hidden_norm(hidden))` with `hidden` as the
  residual, the MLP, and `norm` for the logits while the residual goes
  back as the next step's hidden state;
- `step_logits`: one more token (7) whose hidden input is the head's last
  output state;
- `to_target`: the target token of each draft logit (`d + d2t[d]`).

float32 on the CPU, eager attention.
"""
import json, os, sys

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

torch.set_grad_enabled(False)
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "model", "tests", "data")


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def target_aux(d, tokens, layers):
    cfg = json.load(open(os.path.join(d, "config.json")))
    m = LlamaForCausalLM(LlamaConfig(**cfg, attn_implementation="eager")).float().eval()
    sd = load_file(os.path.join(d, "model.safetensors"))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    out = m(torch.tensor([tokens]), output_hidden_states=True)
    hs = out.hidden_states
    return torch.cat([hs[i][0] for i in layers], dim=-1), m


def head_forward(cfg, w, embed, lm_head, ids, hidden_in, fc_rows):
    """The head over `ids` at positions 0..n-1; `hidden_in` rows whose
    index is in `fc_rows` are target states (through `fc`), the rest are
    the head's own earlier outputs."""
    eps, h = cfg["rms_norm_eps"], cfg["hidden_size"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = h // nh
    n_aux = 3
    ec = cfg.get("eagle_config") or {}
    if ec.get("eagle_aux_hidden_state_layer_ids"):
        n_aux = len(ec["eagle_aux_hidden_state_layer_ids"])
    rows = []
    for i, x in enumerate(hidden_in):
        if i in fc_rows:
            if ec.get("norm_before_fc", cfg.get("norm_before_fc", False)):
                x = rms(x, w["input_norm.weight"], eps)
            if cfg.get("fc_norm") or cfg.get("use_aux_norm"):
                x = torch.cat([rms(c, w[f"fc_norm.{j}.weight"], eps)
                               for j, c in enumerate(x.chunk(n_aux))])
            x = x @ w["fc.weight"].T + (w["fc.bias"] if "fc.bias" in w else 0)
        rows.append(x)
    hid = torch.stack(rows)
    p = "layers.0."
    emb = embed[torch.tensor(ids)]
    residual = hid
    x = torch.cat([rms(emb, w[p + "input_layernorm.weight"], eps),
                   rms(hid, w[p + "hidden_norm.weight"], eps)], dim=-1)
    n = len(ids)
    q = (x @ w[p + "self_attn.q_proj.weight"].T).view(n, nh, d).transpose(0, 1)[None]
    k = (x @ w[p + "self_attn.k_proj.weight"].T).view(n, nkv, d).transpose(0, 1)[None]
    v = (x @ w[p + "self_attn.v_proj.weight"].T).view(n, nkv, d).transpose(0, 1)[None]
    rope = LlamaRotaryEmbedding(LlamaConfig(**{k_: v_ for k_, v_ in cfg.items()
                                               if k_ in ("hidden_size", "num_attention_heads",
                                                         "rope_theta", "max_position_embeddings")}))
    cos, sin = rope(v, torch.arange(n)[None])
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(nh // nkv, dim=1)
    v = v.repeat_interleave(nh // nkv, dim=1)
    s = (q @ k.transpose(-1, -2)) / d ** 0.5
    s = s + torch.triu(torch.full((n, n), float("-inf")), 1)
    a = (s.softmax(-1) @ v)[0].transpose(0, 1).reshape(n, nh * d)
    residual = a @ w[p + "self_attn.o_proj.weight"].T + residual
    y = rms(residual, w[p + "post_attention_layernorm.weight"], eps)
    y = (torch.nn.functional.silu(y @ w[p + "mlp.gate_proj.weight"].T)
         * (y @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    residual = y + residual
    normed = rms(residual, w["norm.weight"], eps)
    out_h = normed if cfg.get("norm_output") else residual
    return normed @ lm_head.T, out_h


def main(ref):
    for name in sorted(os.listdir(ref)):
        d = os.path.join(ref, name)
        tokens = json.load(open(os.path.join(d, "tokens.json")))
        hcfg = json.load(open(os.path.join(d, "head", "config.json")))
        tcfg = json.load(open(os.path.join(d, "target", "config.json")))
        L = tcfg["num_hidden_layers"]
        ids = (hcfg.get("eagle_config") or {}).get("eagle_aux_hidden_state_layer_ids")
        layers = [i + 1 for i in ids] if ids else [2, L // 2, L - 3]
        aux, target = target_aux(os.path.join(d, "target"), tokens, layers)
        w = load_file(os.path.join(d, "head", "model.safetensors"))
        embed = target.model.embed_tokens.weight
        lm_head = w.get("lm_head.weight", target.lm_head.weight)
        n = len(tokens)
        logits, hidden = head_forward(hcfg, w, embed, lm_head, tokens, list(aux), set(range(n)))
        step, _ = head_forward(hcfg, w, embed, lm_head, tokens + [7],
                               list(aux) + [hidden[-1]], set(range(n)))
        if "d2t" in w:
            to_target = (w["d2t"] + torch.arange(w["d2t"].shape[0])).tolist()
        else:
            to_target = list(range(lm_head.shape[0]))
        out = {"aux": aux.tolist(), "logits": logits.tolist(), "hidden": hidden.tolist(),
               "step_logits": [step[-1].tolist()], "to_target": to_target}
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump(out, f)
        print(name)


if __name__ == "__main__":
    main(sys.argv[1])
