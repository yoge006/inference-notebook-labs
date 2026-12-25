"""A decoder-only transformer in NumPy, shaped like the Llama family:
RMSNorm, rotary positions, grouped-query attention, a gated MLP, an output head.

Weight names and layouts follow the Hugging Face Llama checkpoints, so a real
small model loads without renaming (see safetensors_io.py). NumPy only.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    vocab: int = 256  # one token per byte, so the toy needs no tokeniser
    dim: int = 64  # width of the residual stream
    layers: int = 4
    heads: int = 4  # query heads
    kv_heads: int = 2  # key and value heads; each serves heads / kv_heads query heads
    mlp_dim: int = 128
    rope_theta: float = 10000.0
    eps: float = 1e-6
    tied: bool = False  # True when the output head reuses the embedding table

    @property
    def head_dim(self):
        return self.dim // self.heads


def init_weights(cfg, seed=0):
    """Random weights from a seed. Matrices are stored [out, in], as the checkpoints store them."""
    rng = np.random.default_rng(seed)

    def matrix(rows, cols):
        return (rng.standard_normal((rows, cols)) / np.sqrt(cols)).astype(np.float32)

    def gain():
        return (1 + 0.1 * rng.standard_normal(cfg.dim)).astype(np.float32)

    kv = cfg.kv_heads * cfg.head_dim
    w = {"model.embed_tokens.weight": rng.standard_normal((cfg.vocab, cfg.dim)).astype(np.float32)}
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        w[p + "input_layernorm.weight"] = gain()
        w[p + "self_attn.q_proj.weight"] = matrix(cfg.dim, cfg.dim)
        w[p + "self_attn.k_proj.weight"] = matrix(kv, cfg.dim)
        w[p + "self_attn.v_proj.weight"] = matrix(kv, cfg.dim)
        w[p + "self_attn.o_proj.weight"] = matrix(cfg.dim, cfg.dim)
        w[p + "post_attention_layernorm.weight"] = gain()
        w[p + "mlp.gate_proj.weight"] = matrix(cfg.mlp_dim, cfg.dim)
        w[p + "mlp.up_proj.weight"] = matrix(cfg.mlp_dim, cfg.dim)
        w[p + "mlp.down_proj.weight"] = matrix(cfg.dim, cfg.mlp_dim)
    w["model.norm.weight"] = gain()
    if not cfg.tied:
        w["lm_head.weight"] = matrix(cfg.vocab, cfg.dim)
    return w


def param_count(w):
    return sum(a.size for a in w.values())


def rms_norm(x, weight, eps):
    """Scale each vector to a root-mean-square of 1, then apply a learned gain per dimension."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def rope(cfg, positions):
    """cos and sin of every rotation angle: shape [len(positions), head_dim]."""
    inv_freq = 1.0 / cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float32) / cfg.head_dim)
    angles = np.outer(np.asarray(positions, dtype=np.float32), inv_freq)
    angles = np.concatenate([angles, angles], axis=-1)
    return np.cos(angles), np.sin(angles)


def rotate(x, cos, sin):
    """Turn each pair (x[i], x[i + half]) by its position's angle. x: [tokens, heads, head_dim]."""
    half = x.shape[-1] // 2
    turned = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + turned * sin[:, None, :]


def silu(x):
    return x / (1 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attend(cfg, q, k, v, first):
    """q: [T, heads, head_dim] for the new tokens. k, v: [S, kv_heads, head_dim] for every token
    so far, the new ones included. `first` is the position of q[0]. Returns [T, dim]."""
    share = cfg.heads // cfg.kv_heads
    k = np.repeat(k, share, axis=1)  # KV head j serves query heads j*share to j*share + share - 1
    v = np.repeat(v, share, axis=1)
    scores = np.einsum("thd,shd->hts", q, k) * cfg.head_dim**-0.5  # [heads, T, S]
    later = np.arange(k.shape[0])[None, :] > (first + np.arange(q.shape[0]))[:, None]
    scores = np.where(later[None], -np.inf, scores)  # a token may not look at later tokens
    mixed = np.einsum("hts,shd->thd", softmax(scores), v)
    return mixed.reshape(q.shape[0], cfg.dim)


def forward(cfg, w, tokens, cache=None):
    """Logits [len(tokens), vocab]: row t scores the token that follows tokens[t].

    With a cache (new_cache in generate.py), `tokens` continue the sequence the cache
    already holds, and their keys and values are appended to it.
    """
    tokens = np.asarray(tokens)
    first = 0 if cache is None else cache[0][0].shape[0]
    cos, sin = rope(cfg, first + np.arange(len(tokens)))
    x = w["model.embed_tokens.weight"][tokens]  # a lookup, not a multiply
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
        q = (h @ w[p + "self_attn.q_proj.weight"].T).reshape(-1, cfg.heads, cfg.head_dim)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).reshape(-1, cfg.kv_heads, cfg.head_dim)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).reshape(-1, cfg.kv_heads, cfg.head_dim)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache is not None:
            cache[i][0] = k = np.concatenate([cache[i][0], k])
            cache[i][1] = v = np.concatenate([cache[i][1], v])
        x = x + attend(cfg, q, k, v, first) @ w[p + "self_attn.o_proj.weight"].T
        h = rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.eps)
        gate = silu(h @ w[p + "mlp.gate_proj.weight"].T)
        x = x + (gate * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    x = rms_norm(x, w["model.norm.weight"], cfg.eps)
    head = w["model.embed_tokens.weight"] if cfg.tied else w["lm_head.weight"]
    return x @ head.T
