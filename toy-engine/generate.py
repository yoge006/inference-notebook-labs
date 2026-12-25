"""Generation for the toy engine: a KV cache and the usual sampling controls."""
import numpy as np

from model import forward, softmax


def new_cache(cfg):
    """One [keys, values] pair per layer, each [tokens so far, kv_heads, head_dim]. Starts empty."""
    empty = np.zeros((0, cfg.kv_heads, cfg.head_dim), np.float32)
    return [[empty, empty] for _ in range(cfg.layers)]


def cache_bytes(cache):
    return sum(k.nbytes + v.nbytes for k, v in cache)


def sample(logits, rng, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seen=()):
    """Pick the next token from one row of logits. temperature 0 means the top token, always."""
    logits = logits.astype(np.float64)
    if repetition_penalty != 1.0 and len(seen) > 0:
        ids = np.unique(np.asarray(seen))
        logits[ids] = np.where(logits[ids] > 0, logits[ids] / repetition_penalty, logits[ids] * repetition_penalty)
    if temperature == 0:
        return int(np.argmax(logits))
    logits = logits / temperature
    if top_k > 0:
        kth = np.sort(logits)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)  # keep the top_k highest
    probs = softmax(logits)
    if top_p < 1.0:
        order = np.argsort(-probs)
        before = np.cumsum(probs[order]) - probs[order]  # probability mass ahead of each token
        probs[order[before >= top_p]] = 0.0  # keep the smallest set that reaches top_p
        probs = probs / probs.sum()
    return int(rng.choice(len(probs), p=probs))


def generate(cfg, w, prompt, max_new, use_cache=True, seed=0, **sampling):
    """Returns (new tokens, token-passes). A token-pass is one token going through every layer."""
    rng = np.random.default_rng(seed)
    tokens, passes = list(prompt), 0
    cache = new_cache(cfg) if use_cache else None
    feed = tokens  # with a cache, only what the cache has not seen yet
    for _ in range(max_new):
        logits = forward(cfg, w, feed if use_cache else tokens, cache)
        passes += len(feed if use_cache else tokens)
        tokens.append(sample(logits[-1], rng, seen=tokens, **sampling))
        feed = tokens[-1:]
    return tokens[len(prompt) :], passes
