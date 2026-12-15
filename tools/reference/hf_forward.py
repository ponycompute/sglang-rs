"""Independent NumPy forward passes of the decoder families sglang-rs runs,
written from Hugging Face `transformers` modeling code (Llama, Mistral,
Qwen2/3, Gemma 1/2/3, Phi-3, Mixtral, Qwen2-MoE, Qwen3-MoE).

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
}


def rms_norm(x, w, eps, gemma):
    # Gemma: x * rsqrt(mean(x^2) + eps) * (1 + w)
    var = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(var + eps)
    return y * ((1.0 + w) if gemma else w)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def inv_freq(dim, base, scaling):
    inv = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if not scaling:
        return inv
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    factor = scaling.get("factor", 1.0)
    if kind == "linear":
        return inv / factor
    if kind == "llama3":
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        old = scaling["original_max_position_embeddings"]
        low_wl, high_wl = old / low, old / high
        wl = 2 * math.pi / inv
        out = np.where(wl > low_wl, inv / factor, inv)
        smooth = (old / wl - low) / (high - low)
        smoothed = (1 - smooth) * out / factor + smooth * out
        medium = ~(wl < high_wl) & ~(wl > low_wl)
        return np.where(medium, smoothed, out)
    if kind == "default":
        return inv
    raise ValueError(kind)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def apply_rope(x, pos, inv):
    # x: [heads, T, d]
    freqs = np.outer(pos, inv)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return x * np.cos(emb) + rotate_half(x) * np.sin(emb)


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
    T = len(tokens)
    pos = np.arange(T, dtype=np.float64)
    act = cfg.get("hidden_act") or cfg.get("hidden_activation") or ("gelu_pytorch_tanh" if gemma else "silu")
    act = gelu_tanh if act.startswith("gelu") else silu
    bias = cfg.get("attention_bias", False) or fam == "llama" and arch == "Qwen2ForCausalLM" or fam == "qwen2_moe"
    inv_global = inv_freq(d, cfg.get("rope_theta", 10000.0), cfg.get("rope_scaling"))
    inv_local = inv_freq(d, cfg.get("rope_local_base_freq", 10000.0), None)
    if fam in ("gemma2", "gemma3") and cfg.get("query_pre_attn_scalar"):
        scale = cfg["query_pre_attn_scalar"] ** -0.5
    else:
        scale = d ** -0.5
    cap = cfg.get("attn_logit_softcapping")

    def lin(x, name, b=False):
        y = x @ W[name + ".weight"].T
        if b:
            y = y + W[name + ".bias"]
        return y

    h = W["model.embed_tokens.weight"][tokens]
    if gemma:
        h = h * math.sqrt(H)
    if eagle:
        h = np.concatenate([h, np.asarray(aux, dtype=np.float64)], axis=1)
        h = lin(h, "model.fc", "model.fc.bias" in W)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        if eagle and i == 0:
            x = h
        else:
            x = rms_norm(h, W[p + ".input_layernorm.weight"], eps, gemma)
        if fam == "phi3":
            qkv = lin(x, p + ".self_attn.qkv_proj")
            q, k, v = qkv[:, : nh * d], qkv[:, nh * d : (nh + nkv) * d], qkv[:, (nh + nkv) * d :]
        else:
            q = lin(x, p + ".self_attn.q_proj", bias)
            k = lin(x, p + ".self_attn.k_proj", bias)
            v = lin(x, p + ".self_attn.v_proj", bias)
        q = q.reshape(T, nh, d).transpose(1, 0, 2)
        k = k.reshape(T, nkv, d).transpose(1, 0, 2)
        v = v.reshape(T, nkv, d).transpose(1, 0, 2)
        if fam in ("qwen3", "qwen3_moe", "gemma3"):
            q = rms_norm(q, W[p + ".self_attn.q_norm.weight"], eps, gemma)
            k = rms_norm(k, W[p + ".self_attn.k_norm.weight"], eps, gemma)
        win = window_of(cfg, fam, i)
        inv = inv_local if (fam == "gemma3" and win is not None) else inv_global
        q = apply_rope(q, pos, inv)
        k = apply_rope(k, pos, inv)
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
        s = s - s.max(-1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(-1, keepdims=True)
        o = (pr @ v).transpose(1, 0, 2).reshape(T, nh * d)
        o = lin(o, p + ".self_attn.o_proj")

        def ffn(x, pre, names, inter_act=act):
            g = lin(x, f"{pre}.{names[0]}")
            u = lin(x, f"{pre}.{names[1]}")
            return lin(inter_act(g) * u, f"{pre}.{names[2]}")

        def mlp(x):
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
            return ffn(x, p + ".mlp", ("gate_proj", "up_proj", "down_proj"))

        if fam in ("gemma2", "gemma3"):
            h = h + rms_norm(o, W[p + ".post_attention_layernorm.weight"], eps, gemma)
            x = rms_norm(h, W[p + ".pre_feedforward_layernorm.weight"], eps, gemma)
            h = h + rms_norm(mlp(x), W[p + ".post_feedforward_layernorm.weight"], eps, gemma)
        else:
            h = h + o
            x = rms_norm(h, W[p + ".post_attention_layernorm.weight"], eps, gemma)
            h = h + mlp(x)
    if not eagle:
        h = rms_norm(h, W["model.norm.weight"], eps, gemma)
    head = W.get("lm_head.weight", W["model.embed_tokens.weight"])
    if cfg.get("tie_word_embeddings"):
        head = W["model.embed_tokens.weight"]
    logits = h @ head.T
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
