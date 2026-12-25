"""The same model written the slow way: one token, one head, one pair of numbers at a time.

It shares no code with model.py and works in float64. If the two agree, a bug
would have to be made twice in two different styles.
"""
import math

import numpy as np


def forward_slow(cfg, w, tokens):
    d, hd = cfg.dim, cfg.head_dim
    f = {name: a.astype(np.float64) for name, a in w.items()}

    def norm(vec, gain):
        mean_square = sum(float(a) * float(a) for a in vec) / len(vec)
        return np.array([a / math.sqrt(mean_square + cfg.eps) * g for a, g in zip(vec, gain)])

    def linear(vec, matrix):  # one output at a time
        return np.array([float(np.dot(row, vec)) for row in matrix])

    def turn(vec, position):  # rotate pair (i, i + half) by position * theta^(-2i / head_dim)
        half = hd // 2
        out = np.zeros(hd)
        for i in range(half):
            angle = position * cfg.rope_theta ** (-2 * i / hd)
            a, b = vec[i], vec[i + half]
            out[i] = a * math.cos(angle) - b * math.sin(angle)
            out[i + half] = b * math.cos(angle) + a * math.sin(angle)
        return out

    xs = [f["model.embed_tokens.weight"][t].copy() for t in tokens]
    for layer in range(cfg.layers):
        p = f"model.layers.{layer}."
        hs = [norm(x, f[p + "input_layernorm.weight"]) for x in xs]
        qs = [linear(h, f[p + "self_attn.q_proj.weight"]) for h in hs]
        ks = [linear(h, f[p + "self_attn.k_proj.weight"]) for h in hs]
        vs = [linear(h, f[p + "self_attn.v_proj.weight"]) for h in hs]
        for t in range(len(tokens)):
            mixed = np.zeros(d)
            for head in range(cfg.heads):
                kv_head = head // (cfg.heads // cfg.kv_heads)
                q = turn(qs[t][head * hd : (head + 1) * hd], t)
                scores = []
                for s in range(t + 1):  # only itself and earlier tokens
                    k = turn(ks[s][kv_head * hd : (kv_head + 1) * hd], s)
                    scores.append(float(np.dot(q, k)) / math.sqrt(hd))
                top = max(scores)
                weights = [math.exp(v - top) for v in scores]
                total = sum(weights)
                for s in range(t + 1):
                    mixed[head * hd : (head + 1) * hd] += weights[s] / total * vs[s][kv_head * hd : (kv_head + 1) * hd]
            xs[t] = xs[t] + linear(mixed, f[p + "self_attn.o_proj.weight"])
        for t in range(len(tokens)):
            h = norm(xs[t], f[p + "post_attention_layernorm.weight"])
            gate = linear(h, f[p + "mlp.gate_proj.weight"])
            gate = np.array([g / (1 + math.exp(-g)) for g in gate])
            xs[t] = xs[t] + linear(gate * linear(h, f[p + "mlp.up_proj.weight"]), f[p + "mlp.down_proj.weight"])
    head = f["model.embed_tokens.weight"] if cfg.tied else f["lm_head.weight"]
    return np.array([linear(norm(x, f["model.norm.weight"]), head) for x in xs])
