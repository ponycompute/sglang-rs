"""An independent eager PyTorch forward pass of Ergo (`ErgoForCausalLM`),
written from SGLang's `models/ergo.py` with plain torch ops in place of its
kernels (float32, CPU): `ergo_norm_residual_norm` (k_ergo_norm_residual.py),
`expert_rmsnorm_weighted_sum` (ep_moe_kernels.py), sigmoid top-k routing
with a correction bias (layers/moe/topk.py), non-neox rotary (`get_rope`)
and the sliding window of `RadixAttention` (`local_attention_window - 1`
keys before the query). There is no `transformers` implementation of Ergo.

Weights are read the way SGLang's `ErgoForCausalLM.load_weights` reads a
checkpoint: names without `model.` (except `output.`), expert stacks
`up_proj` `[E, hidden, inter]` / `down_proj` `[E, inter, hidden]` possibly
in `name[a:b]` slices, `gate_kernel` and the shared expert's projections
transposed, the router weights stored in bf16, `wqkv` split q/k/v by rows
and `up_gate` chunked into `[up, gate]`.

Usage: python ergo_forward.py MODEL_DIR OUT_JSON [STEPS]

MODEL_DIR holds config.json, model.safetensors and tokens.json as
`cargo test -p sglang-model dump_ergo_reference -- --ignored` writes them;
the output is the fixture `crates/model/tests/data/torch/NAME.json`: the
logits of every prompt position, then a greedy continuation (each step
recomputes the whole sequence) with each chosen token's log-probability.
"""

import json
import os
import re
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

DEFAULTS = dict(
    global_attention_every_n_layers=4, local_attention_window=512,
    global_attention_scale=None, num_experts=0, num_experts_per_tok=8,
    num_dense_blocks=1, rms_norm_eps=1e-12, rope_theta=1e6,
    moe_routed_scaling_factor=None,
)


def load_weights(path):
    params, experts = {}, {}
    for name, w in load_file(path).items():
        w = w.float()
        m = re.fullmatch(r"(.+)\[(\d+):\d+\]", name)
        base, first = (m.group(1), int(m.group(2))) if m else (name, 0)
        leaf = base.rsplit(".", 1)[-1]
        if leaf in ("up_proj", "down_proj"):
            stack = experts.setdefault(base, {})
            for j in range(w.shape[0]):
                assert first + j not in stack, f"duplicate expert {base}[{first + j}]"
                stack[first + j] = w[j].t()  # [out, in]
        elif leaf == "gate_kernel":
            params[base] = w.t().to(torch.bfloat16).float()
        elif leaf in ("shared_up_proj", "shared_down_proj"):
            params[base] = w.t()
        else:
            params[base] = w
    for base, stack in experts.items():
        params[base] = [stack[e] for e in range(len(stack))]
    return params


def rms(x, w, eps):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def coefficients(s):
    sig = torch.sigmoid(s)
    hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
    return sig, torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)


def rope(x, base, hd):
    """Non-neox rotary: adjacent pairs (x[2i], x[2i+1]) turn."""
    t = x.shape[0]
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    f = torch.arange(t, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).flatten(-2)


def forward(c, p, ids):
    g = lambda k: c.get(k) if c.get(k) is not None else DEFAULTS.get(k)
    h, nl = c["hidden_size"], c["num_hidden_layers"]
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    eps, every, win = g("rms_norm_eps"), g("global_attention_every_n_layers"), g("local_attention_window")
    gs, ne = g("global_attention_scale"), g("num_experts") or 0
    t = len(ids)
    res = p["tok_embeddings.weight"][torch.tensor(ids)]
    hidden = rms(res, p["layers.0.attention_norm.weight"], eps)
    pos = torch.arange(t)
    causal = pos[None, :] <= pos[:, None]
    for i in range(nl):
        L = lambda n: p[f"layers.{i}.{n}"]
        is_local = (i + 1) % every != 0
        # Attention.
        qkv = hidden @ L("attention.wqkv.weight").t()
        q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], dim=-1)
        q = rms(q.view(t, nh, hd), L("attention.q_norm.weight"), eps)
        k = rms(k.view(t, nkv, hd), L("attention.k_norm.weight"), eps)
        v = v.view(t, nkv, hd)
        if is_local:
            q, k = rope(q, g("rope_theta"), hd), rope(k, g("rope_theta"), hd)
        scale = hd ** -0.5 * (gs if not is_local and gs is not None else 1.0)
        rep = nh // nkv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k) * scale
        mask = causal & ((pos[:, None] - pos[None, :]) <= win - 1) if is_local else causal
        scores = scores.masked_fill(~mask[None], float("-inf"))
        a = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).reshape(t, nh * hd)
        a = a @ L("attention.wo.weight").t()
        bc, rc = coefficients(L("post_attention_residual.scale"))
        res = bc * rms(a, L("post_attention_norm.weight"), eps) + rc * res
        x = rms(res, L("ffn_norm.weight"), eps)
        # Feed-forward.
        if ne and i >= g("num_dense_blocks"):
            shared = F.relu(x @ L("feed_forward.shared_up_proj").t()).square()
            shared = shared @ L("feed_forward.shared_down_proj").t()
            scores = (x @ L("feed_forward.gate_kernel").t()).sigmoid()
            choice = scores + L("feed_forward.router_bias")[None]
            top = torch.topk(choice, c["num_experts_per_tok"], dim=-1).indices
            w = scores.gather(1, top)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) * (g("moe_routed_scaling_factor") or 1.0)
            norms = L("feed_forward.expert_output_norm.scale")
            routed = torch.zeros_like(x)
            for tok in range(t):
                for j in range(top.shape[1]):
                    e = int(top[tok, j])
                    up, down = L("feed_forward.up_proj")[e], L("feed_forward.down_proj")[e]
                    y = F.relu(x[tok] @ up.t()).square() @ down.t()
                    routed[tok] += w[tok, j] * rms(y, norms[e], eps)
            y = routed + rms(shared, L("feed_forward.shared_expert_output_norm.scale"), eps)
        elif ne:
            y = F.relu(x @ L("feed_forward.up.weight").t()).square() @ L("feed_forward.down.weight").t()
        else:
            up, gate = (x @ L("feed_forward.up_gate.weight").t()).chunk(2, dim=-1)
            y = (up * F.silu(gate)) @ L("feed_forward.down.weight").t()
        bc, rc = coefficients(L("post_ffn_residual.scale"))
        res = bc * rms(y, L("post_ffn_norm.weight"), eps) + rc * res
        nxt = p[f"layers.{i + 1}.attention_norm.weight"] if i + 1 < nl else p["norm.weight"]
        hidden = rms(res, nxt, eps)
    return hidden @ p["output.weight"].t()


def main():
    src, out = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    torch.use_deterministic_algorithms(True)
    c = json.load(open(os.path.join(src, "config.json")))
    p = load_weights(os.path.join(src, "model.safetensors"))
    ids = json.load(open(os.path.join(src, "tokens.json")))
    with torch.no_grad():
        logits = forward(c, p, ids)
        seq, greedy, lps = list(ids), [], []
        last = logits[-1]
        for _ in range(steps):
            tok = int(last.argmax())
            greedy.append(tok)
            lps.append(float(torch.log_softmax(last.double(), -1)[tok]))
            seq.append(tok)
            last = forward(c, p, seq)[-1]
    json.dump({"logits": logits.tolist(), "greedy": greedy, "greedy_logprobs": lps},
              open(out, "w"))
    print(out, "greedy", greedy)


if __name__ == "__main__":
    main()
