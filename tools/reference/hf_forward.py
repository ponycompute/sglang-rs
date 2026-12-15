"""Independent NumPy forward passes of the decoder families sglang-rs runs,
written from Hugging Face `transformers` modeling code (Llama, Mistral,
Qwen2/3, Gemma 1/2/3, Phi-3, Mixtral, Qwen2-MoE, Qwen3-MoE, OLMo 2,
Granite, Cohere, StarCoder2, Phi, DeepSeek-V2/V3, gpt-oss), with the rotary
scalings of `modeling_rope_utils.py` (linear, llama3, yarn, dynamic,
longrope).

DeepSeek's multi-head latent attention is computed here the way DeepSeek's
papers write it, from the compressed latent at every step; sglang-rs caches
the expanded per-head K and V instead.

`dynamic` and `longrope` depend on the sequence length; here position p
uses the frequencies `transformers` computes for a sequence of length
p + 1 (what it does when fed one token at a time through its KV cache),
which is the rule sglang-rs follows.

An EAGLE (1/2) head (`*ForCausalLMEagle`, as SGLang's llama_eagle.py)
reads `aux.json` beside the tokens: one hidden state per token, fed
through `fc(cat(embedding, aux))`; its first layer has no input norm and
it has no final norm. Its output also holds those hidden states.

Usage: python3 hf_forward.py MODEL_DIR TOKENS_JSON OUT_JSON

MODEL_DIR holds config.json and model.safetensors (read without the
safetensors package). The output is the logits of every position, used
as the test fixtures in crates/model/tests/data/.
"""

import json
import math
import os
import struct
import sys

import numpy as np


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", info
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype=np.float32).reshape(info["shape"]).astype(np.float64)
    return out


FAMILIES = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "llama",
    "Qwen2ForCausalLM": "llama",
    "Qwen3ForCausalLM": "qwen3",
    "GemmaForCausalLM": "gemma",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3",
    "MixtralForCausalLM": "mixtral",
    "Qwen2MoeForCausalLM": "qwen2_moe",
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "Phi3ForCausalLM": "phi3",
    "Olmo2ForCausalLM": "olmo2",
    "GraniteForCausalLM": "granite",
    "CohereForCausalLM": "cohere",
    "Starcoder2ForCausalLM": "starcoder2",
    "PhiForCausalLM": "phi",
    "DeepseekV2ForCausalLM": "deepseek_v2",
    "DeepseekV3ForCausalLM": "deepseek_v3",
    "GptOssForCausalLM": "gpt_oss",
}


def rms_norm(x, w, eps, gemma):
    # Gemma: x * rsqrt(mean(x^2) + eps) * (1 + w)
    var = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(var + eps)
    return y * ((1.0 + w) if gemma else w)


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    y = y * w
    return y if b is None else y + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def yarn_mscale(scale, mscale=1.0):
    return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0


def rope_table(cfg, fam, dim, base, scaling, T):
    """cos and sin [T, dim/2] (times the attention factor) for positions
    0..T-1."""
    half = np.arange(0, dim, 2, dtype=np.float64) / dim
    inv = 1.0 / (base ** half)
    max_pos = cfg.get("max_position_embeddings", 4096)
    orig = cfg.get("original_max_position_embeddings") or (scaling or {}).get(
        "original_max_position_embeddings"
    ) or max_pos
    kind = (scaling or {}).get("rope_type", (scaling or {}).get("type", "default"))
    if fam == "phi3" and kind in ("su", "yarn"):
        kind = "longrope"
    factor = (scaling or {}).get("factor")
    attn = 1.0
    per_pos = None
    if kind == "default":
        pass
    elif kind == "linear":
        inv = inv / factor
    elif kind == "llama3":
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        low_wl, high_wl = orig / low, orig / high
        wl = 2 * math.pi / inv
        out = np.where(wl > low_wl, inv / factor, inv)
        smooth = (orig / wl - low) / (high - low)
        smoothed = (1 - smooth) * out / factor + smooth * out
        medium = ~(wl < high_wl) & ~(wl > low_wl)
        inv = np.where(medium, smoothed, out)
    elif kind == "yarn":
        if factor is None:
            factor = max_pos / orig
        ms, msa = scaling.get("mscale"), scaling.get("mscale_all_dim")
        if scaling.get("attention_factor") is not None:
            attn = scaling["attention_factor"]
        elif ms and msa:
            attn = yarn_mscale(factor, ms) / yarn_mscale(factor, msa)
        else:
            attn = yarn_mscale(factor)
        beta_fast = scaling.get("beta_fast") or 32
        beta_slow = scaling.get("beta_slow") or 1

        def corr_dim(rot):
            return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))

        low, high = corr_dim(beta_fast), corr_dim(beta_slow)
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(dim // 2) - low) / (high - low), 0, 1)
        keep = 1 - ramp
        inv = (inv / factor) * (1 - keep) + inv * keep
    elif kind == "dynamic":

        def per_pos(p):
            n = max(p + 1, max_pos)
            b = base * ((factor * n / max_pos) - (factor - 1)) ** (dim / (dim - 2))
            return 1.0 / (b ** half)

    elif kind == "longrope":
        if factor is None:
            factor = max_pos / orig
        if scaling.get("attention_factor") is not None:
            attn = scaling["attention_factor"]
        elif factor <= 1:
            attn = 1.0
        else:
            attn = math.sqrt(1 + math.log(factor) / math.log(orig))
        short = inv / np.asarray(scaling["short_factor"])
        long = inv / np.asarray(scaling["long_factor"])

        def per_pos(p):
            return long if p + 1 > orig else short

    else:
        raise ValueError(kind)
    rows = [per_pos(p) if per_pos else inv for p in range(T)]
    freqs = np.stack([p * r for p, r in enumerate(rows)])
    return np.cos(freqs) * attn, np.sin(freqs) * attn


def apply_rope(x, cos, sin, interleaved=False):
    # x: [heads, T, rd]; cos/sin: [T, rd/2]
    if interleaved:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x2 * cos + x1 * sin
        return out
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def window_of(cfg, fam, i):
    w = cfg.get("sliding_window")
    if w is None:
        return None
    if cfg.get("layer_types"):
        return w if cfg["layer_types"][i] == "sliding_attention" else None
    if fam == "gemma2":
        return w if i % 2 == 0 else None
    if fam == "gemma3":
        p = cfg.get("sliding_window_pattern", 6)
        return w if (i + 1) % p != 0 else None
    if fam == "gemma":
        return None
    if fam == "gpt_oss":
        return w if i % 2 == 0 else None
    if "use_sliding_window" in cfg:
        if cfg["use_sliding_window"] and i >= cfg.get("max_window_layers", 0):
            return w
        return None
    return w


def is_moe(cfg, fam, i):
    n = cfg.get("num_experts", cfg.get("num_local_experts"))
    if not n:
        return False
    if fam == "mixtral":
        return True
    if fam in ("qwen2_moe", "qwen3_moe"):
        return i not in cfg.get("mlp_only_layers", []) and (i + 1) % cfg.get("decoder_sparse_step", 1) == 0
    return False


def topk(v, k):
    """Indices of the k largest values (lowest index first among equals)."""
    return list(np.argsort(-v, kind="stable")[:k])


def deepseek_route(cfg, fam, logits, bias):
    """(experts, weights) per token for DeepSeek-V2 (softmax, greedy or
    group_limited_greedy) and DeepSeek-V3 (sigmoid plus correction bias,
    group top-k on the sum of each group's two best, renormalized)."""
    n = logits.shape[-1]
    k = cfg["num_experts_per_tok"]
    g = cfg.get("n_group") or 1
    kg = cfg.get("topk_group") or 1
    size = n // g
    scale = cfg.get("routed_scaling_factor", 1.0)
    out = []
    for row in logits:
        if fam == "deepseek_v3":
            s = 1 / (1 + np.exp(-row))
            choice = s + bias
            gs = np.array([np.sort(choice[j * size:(j + 1) * size])[-2:].sum() for j in range(g)])
            keep = topk(gs, kg)
            masked = np.array([choice[e] if e // size in keep else -np.inf for e in range(n)])
            top = topk(masked, k)
            w = s[top]
            if cfg.get("norm_topk_prob", True):
                w = w / (w.sum() + 1e-20)
        else:
            s = np.exp(row - row.max())
            s /= s.sum()
            if cfg.get("topk_method", "greedy") == "group_limited_greedy":
                gs = np.array([s[j * size:(j + 1) * size].max() for j in range(g)])
                keep = topk(gs, kg)
                s = np.array([s[e] if e // size in keep else 0.0 for e in range(n)])
            top = topk(s, k)
            w = s[top]
        out.append((top, w * scale))
    return out


def mla(cfg, W, p, x, cos, sin, scale):
    """DeepSeek multi-head latent attention over the whole sequence."""
    T = x.shape[0]
    nh = cfg["num_attention_heads"]
    nope, rd, vd = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    rank = cfg["kv_lora_rank"]
    a = p + ".self_attn"

    def lin(x, name):
        y = x @ W[name + ".weight"].T
        if name + ".bias" in W:
            y = y + W[name + ".bias"]
        return y

    if cfg.get("q_lora_rank"):
        q = lin(rms_norm(lin(x, a + ".q_a_proj"), W[a + ".q_a_layernorm.weight"], 1e-6, False), a + ".q_b_proj")
    else:
        q = lin(x, a + ".q_proj")
    q = q.reshape(T, nh, nope + rd).transpose(1, 0, 2)
    ckv = lin(x, a + ".kv_a_proj_with_mqa")
    latent = rms_norm(ckv[:, :rank], W[a + ".kv_a_layernorm.weight"], 1e-6, False)
    k_pe = ckv[:, rank:][None]
    # DeepSeek-V2 always, DeepSeek-V3 unless `rope_interleave` is false,
    # rotates adjacent pairs.
    inter = cfg["architectures"][0].startswith("DeepseekV2") or cfg.get("rope_interleave", True)
    q_pe = apply_rope(q[..., nope:], cos, sin, inter)
    k_pe = apply_rope(k_pe, cos, sin, inter)
    kv = (latent @ W[a + ".kv_b_proj.weight"].T).reshape(T, nh, nope + vd).transpose(1, 0, 2)
    k = np.concatenate([kv[..., :nope], np.repeat(k_pe, nh, axis=0)], axis=-1)
    v = kv[..., nope:]
    q = np.concatenate([q[..., :nope], q_pe], axis=-1)
    s = q @ k.transpose(0, 2, 1) * scale
    allowed = np.arange(T)[None, :] <= np.arange(T)[:, None]
    s = np.where(allowed[None], s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    pr = np.exp(s)
    pr /= pr.sum(-1, keepdims=True)
    o = (pr @ v).transpose(1, 0, 2).reshape(T, nh * vd)
    return lin(o, a + ".o_proj")


def forward(cfg, W, tokens, aux=None):
    arch = cfg["architectures"][0]
    eagle = arch.endswith("ForCausalLMEagle")
    if eagle:
        arch = arch[: -len("Eagle")]
    fam = FAMILIES[arch]
    gemma = fam in ("gemma", "gemma2", "gemma3")
    H = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg.get("num_key_value_heads") or nh
    d = cfg.get("head_dim") or H // nh
    eps = cfg.get("rms_norm_eps", 1e-6)
    ln_eps = cfg.get("layer_norm_eps", cfg.get("norm_epsilon", 1e-5))
    T = len(tokens)
    act = cfg.get("hidden_act") or cfg.get("hidden_activation")
    if act is None:
        act = {"gemma": "gelu_pytorch_tanh", "gemma2": "gelu_pytorch_tanh", "gemma3": "gelu_pytorch_tanh",
               "starcoder2": "gelu_pytorch_tanh", "phi": "gelu_new"}.get(fam, "silu")
    if act == "gelu" and not gemma:
        act = gelu_erf
    else:
        act = gelu_tanh if act.startswith("gelu") else silu
    use_bias = cfg.get("use_bias", True)
    attn_bias = cfg.get("attention_bias", False)
    deepseek = fam in ("deepseek_v2", "deepseek_v3")
    if fam == "starcoder2":
        bias = o_bias = mlp_bias = use_bias
    elif fam == "phi":
        bias = o_bias = mlp_bias = True
    elif fam == "gpt_oss":
        bias = o_bias = True
        mlp_bias = False
    else:
        bias = attn_bias or arch == "Qwen2ForCausalLM" or fam == "qwen2_moe"
        o_bias = attn_bias and arch != "Qwen2ForCausalLM" and fam not in ("mixtral", "phi3", "qwen2_moe")
        mlp_bias = cfg.get("mlp_bias", False) and fam in ("llama", "granite")
    gated = fam not in ("starcoder2", "phi")
    mlp_names = {"phi": (None, "fc1", "fc2"), "starcoder2": (None, "c_fc", "c_proj")}.get(
        fam, ("gate_proj", "up_proj", "down_proj")
    )
    o_name = "dense" if fam == "phi" else "o_proj"
    layer_norms = fam in ("cohere", "starcoder2", "phi")
    norm_bias = fam in ("starcoder2", "phi")
    parallel = fam in ("cohere", "phi")
    rope_params = cfg.get("rope_scaling") or cfg.get("rope_parameters")
    partial = cfg.get("partial_rotary_factor") or (rope_params or {}).get("partial_rotary_factor")
    if partial is None:
        partial = 0.5 if fam == "phi" else 1.0
    rd = int(d * partial)
    if deepseek:
        # The query/key head is [nope | rope]; only the rope part turns.
        d = cfg["qk_nope_head_dim"] + cfg["qk_rope_head_dim"]
        rd = cfg["qk_rope_head_dim"]
    interleaved = fam == "cohere"
    theta = (rope_params or {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
    cos_g, sin_g = rope_table(cfg, fam, rd, theta, rope_params, T)
    cos_l, sin_l = rope_table(cfg, fam, rd, cfg.get("rope_local_base_freq", 10000.0), None, T)
    if fam in ("gemma2", "gemma3") and cfg.get("query_pre_attn_scalar"):
        scale = cfg["query_pre_attn_scalar"] ** -0.5
    elif fam == "granite" and cfg.get("attention_multiplier") is not None:
        scale = cfg["attention_multiplier"]
    else:
        scale = d ** -0.5
    rp = rope_params or {}
    if deepseek and rp.get("rope_type", rp.get("type", "default")) != "default" and rp.get("mscale_all_dim"):
        # DeepSeek's softmax scale correction: times YaRN's mscale squared.
        m = yarn_mscale(rp["factor"], rp["mscale_all_dim"])
        scale = scale * m * m
    cap = cfg.get("attn_logit_softcapping")
    resid = cfg.get("residual_multiplier", 1.0) if fam == "granite" else 1.0

    def lin(x, name, b=False):
        y = x @ W[name + ".weight"].T
        if b:
            y = y + W[name + ".bias"]
        return y

    def norm(x, name):
        if layer_norms:
            return layer_norm(x, W[name + ".weight"], W[name + ".bias"] if norm_bias else None, ln_eps)
        return rms_norm(x, W[name + ".weight"], eps, gemma)

    h = W["model.embed_tokens.weight"][tokens]
    if gemma:
        h = h * math.sqrt(H)
    if fam == "granite" and cfg.get("embedding_multiplier") is not None:
        h = h * cfg["embedding_multiplier"]
    if eagle:
        h = np.concatenate([h, np.asarray(aux, dtype=np.float64)], axis=1)
        h = lin(h, "model.fc", "model.fc.bias" in W)

    def attention(x, p, i):
        if fam == "phi3":
            qkv = lin(x, p + ".self_attn.qkv_proj")
            q, k, v = qkv[:, : nh * d], qkv[:, nh * d : (nh + nkv) * d], qkv[:, (nh + nkv) * d :]
        else:
            q = lin(x, p + ".self_attn.q_proj", bias)
            k = lin(x, p + ".self_attn.k_proj", bias)
            v = lin(x, p + ".self_attn.v_proj", bias)
        if fam == "olmo2":
            # RMSNorm over the full projection, before splitting heads.
            q = rms_norm(q, W[p + ".self_attn.q_norm.weight"], eps, False)
            k = rms_norm(k, W[p + ".self_attn.k_norm.weight"], eps, False)
        q = q.reshape(T, nh, d).transpose(1, 0, 2)
        k = k.reshape(T, nkv, d).transpose(1, 0, 2)
        v = v.reshape(T, nkv, d).transpose(1, 0, 2)
        if fam in ("qwen3", "qwen3_moe", "gemma3"):
            q = rms_norm(q, W[p + ".self_attn.q_norm.weight"], eps, gemma)
            k = rms_norm(k, W[p + ".self_attn.k_norm.weight"], eps, gemma)
        if fam == "cohere" and cfg.get("use_qk_norm"):
            # weight [heads, d] against q [heads, T, d]
            q = layer_norm(q, W[p + ".self_attn.q_norm.weight"][:, None, :], None, ln_eps)
            k = layer_norm(k, W[p + ".self_attn.k_norm.weight"][:, None, :], None, ln_eps)
        win = window_of(cfg, fam, i)
        cos, sin = (cos_l, sin_l) if (fam == "gemma3" and win is not None) else (cos_g, sin_g)
        q = np.concatenate([apply_rope(q[..., :rd], cos, sin, interleaved), q[..., rd:]], axis=-1)
        k = np.concatenate([apply_rope(k[..., :rd], cos, sin, interleaved), k[..., rd:]], axis=-1)
        rep = nh // nkv
        k = np.repeat(k, rep, axis=0)
        v = np.repeat(v, rep, axis=0)
        s = q @ k.transpose(0, 2, 1) * scale
        if cap is not None:
            s = np.tanh(s / cap) * cap
        qi = np.arange(T)[:, None]
        kj = np.arange(T)[None, :]
        allowed = kj <= qi
        if win is not None:
            allowed &= (qi - kj) < win
        s = np.where(allowed[None], s, -np.inf)
        if fam == "gpt_oss":
            # Attention sinks: one learned logit per head joins the softmax.
            sink = np.broadcast_to(W[p + ".self_attn.sinks"][:, None, None], (nh, T, 1))
            s = np.concatenate([s, sink], axis=-1)
        s = s - s.max(-1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(-1, keepdims=True)
        if fam == "gpt_oss":
            pr = pr[..., :-1]
        o = (pr @ v).transpose(1, 0, 2).reshape(T, nh * d)
        o = lin(o, f"{p}.self_attn.{o_name}", o_bias)
        return o

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        if (eagle and i == 0) or fam == "olmo2":
            x = h
        else:
            x = norm(h, p + ".input_layernorm")
        if deepseek:
            o = mla(cfg, W, p, x, cos_g, sin_g, scale)
        else:
            o = attention(x, p, i)

        def ffn(x, pre, names, b=False):
            if names[0] is None:
                return lin(act(lin(x, f"{pre}.{names[1]}", b)), f"{pre}.{names[2]}", b)
            g = lin(x, f"{pre}.{names[0]}", b)
            u = lin(x, f"{pre}.{names[1]}", b)
            return lin(act(g) * u, f"{pre}.{names[2]}", b)

        def mlp(x):
            if deepseek:
                pre, names = p + ".mlp", ("gate_proj", "up_proj", "down_proj")
                if i < cfg.get("first_k_dense_replace", 0):
                    return ffn(x, pre, names)
                bias_ = W.get(pre + ".gate.e_score_correction_bias")
                out = np.zeros_like(x)
                for t, (top, w) in enumerate(deepseek_route(cfg, fam, lin(x, pre + ".gate"), bias_)):
                    for e, we in zip(top, w):
                        out[t] += we * ffn(x[t : t + 1], f"{pre}.experts.{e}", names)[0]
                if cfg.get("n_shared_experts"):
                    out = out + ffn(x, pre + ".shared_experts", names)
                return out
            if fam == "gpt_oss":
                pre = p + ".mlp"
                logits = lin(x, pre + ".router", True)
                alpha, limit = cfg.get("swiglu_alpha", 1.702), cfg.get("swiglu_limit", 7.0)
                gu_w, gu_b = W[pre + ".experts.gate_up_proj"], W[pre + ".experts.gate_up_proj_bias"]
                dn_w, dn_b = W[pre + ".experts.down_proj"], W[pre + ".experts.down_proj_bias"]
                out = np.zeros_like(x)
                for t in range(x.shape[0]):
                    top = topk(logits[t], cfg["num_experts_per_tok"])
                    w = np.exp(logits[t, top] - logits[t, top].max())
                    w /= w.sum()
                    for e, we in zip(top, w):
                        gu = x[t] @ gu_w[e] + gu_b[e]
                        g = np.minimum(gu[0::2], limit)
                        u = np.clip(gu[1::2], -limit, limit)
                        y = ((u + 1) * g / (1 + np.exp(-alpha * g))) @ dn_w[e] + dn_b[e]
                        out[t] += we * y
                return out
            if is_moe(cfg, fam, i):
                if fam == "mixtral":
                    pre, names, norm = p + ".block_sparse_moe", ("w1", "w3", "w2"), True
                else:
                    pre, names = p + ".mlp", ("gate_proj", "up_proj", "down_proj")
                    norm = cfg.get("norm_topk_prob", fam == "qwen3_moe")
                logits = lin(x, pre + ".gate")
                probs = np.exp(logits - logits.max(-1, keepdims=True))
                probs /= probs.sum(-1, keepdims=True)
                k_ = cfg["num_experts_per_tok"]
                out = np.zeros_like(x)
                for t in range(x.shape[0]):
                    top = np.argsort(-probs[t], kind="stable")[:k_]
                    w = probs[t, top]
                    if norm:
                        w = w / w.sum()
                    for e, we in zip(top, w):
                        out[t] += we * ffn(x[t : t + 1], f"{pre}.experts.{e}", names)[0]
                if fam == "qwen2_moe" and cfg.get("shared_expert_intermediate_size"):
                    sh = ffn(x, pre + ".shared_expert", ("gate_proj", "up_proj", "down_proj"))
                    g = 1 / (1 + np.exp(-lin(x, pre + ".shared_expert_gate")))
                    out = out + g * sh
                return out
            if fam == "phi3":
                gu = lin(x, p + ".mlp.gate_up_proj")
                inter = cfg["intermediate_size"]
                return lin(act(gu[:, :inter]) * gu[:, inter:], p + ".mlp.down_proj")
            return ffn(x, p + ".mlp", mlp_names, mlp_bias)

        if fam in ("gemma2", "gemma3"):
            h = h + norm(o, p + ".post_attention_layernorm")
            x = norm(h, p + ".pre_feedforward_layernorm")
            h = h + norm(mlp(x), p + ".post_feedforward_layernorm")
        elif fam == "olmo2":
            h = h + norm(o, p + ".post_attention_layernorm")
            h = h + norm(mlp(h), p + ".post_feedforward_layernorm")
        elif parallel:
            h = h + o + mlp(x)
        else:
            h = h + resid * o
            x = norm(h, p + ".post_attention_layernorm")
            h = h + resid * mlp(x)
    if not eagle:
        h = norm(h, "model.final_layernorm" if fam == "phi" else "model.norm")
    head = W.get("lm_head.weight", W["model.embed_tokens.weight"])
    if cfg.get("tie_word_embeddings"):
        head = W["model.embed_tokens.weight"]
    logits = h @ head.T
    if fam == "phi" and "lm_head.bias" in W:
        logits = logits + W["lm_head.bias"]
    if fam == "granite" and cfg.get("logits_scaling") is not None:
        logits = logits / cfg["logits_scaling"]
    if fam == "cohere":
        logits = logits * cfg.get("logit_scale", 0.0625)
    if cfg.get("final_logit_softcapping") is not None:
        c = cfg["final_logit_softcapping"]
        logits = np.tanh(logits / c) * c
    return logits, h




def main():
    model_dir, tokens_path, out_path = sys.argv[1:4]
    cfg = json.load(open(f"{model_dir}/config.json"))
    W = load_safetensors(f"{model_dir}/model.safetensors")
    tokens = json.load(open(tokens_path))
    aux_path = f"{model_dir}/aux.json"
    aux = json.load(open(aux_path)) if os.path.exists(aux_path) else None
    logits, h = forward(cfg, W, tokens, aux)
    out = {"tokens": tokens, "logits": [[round(float(x), 6) for x in r] for r in logits]}
    if aux is not None:
        out["hidden"] = [[round(float(x), 6) for x in r] for r in h]
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__":
    main()
