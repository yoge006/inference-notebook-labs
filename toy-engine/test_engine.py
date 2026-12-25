#!/usr/bin/env python3
"""Every claim the lessons make about the toy engine, checked. Run it with: python3 test_engine.py

It prints one line per check and stops at the first failure. Nothing it prints
depends on the clock, so two runs give the same text.
"""
import json
import os
import tempfile
import threading
import urllib.request

import numpy as np

import quant
import safetensors_io
from generate import cache_bytes, generate, new_cache, sample
from model import Config, forward, init_weights, param_count
from reference import forward_slow
from server import Engine, serve
from trace_demo import scripted_run

cfg = Config()
w = init_weights(cfg, seed=0)
TEXT = b"A token goes in, every weight is read once, and a token comes out. " * 3  # 201 bytes


def check(what, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {what}{': ' + detail if detail else ''}")
    if not ok:
        raise SystemExit(1)


# --- Lesson 1: the forward pass ---
check("parameters", param_count(w) == 180_800, f"{param_count(w):,}")
tokens = list(b"Inference engineering, one token at a time.")
fast, slow = forward(cfg, w, tokens), forward_slow(cfg, w, tokens)
gap = float(np.abs(fast - slow).max())
check("forward pass equals the slow reference", gap < 1e-4, f"{len(tokens)} tokens, largest logit gap {gap:.1e}")
check("and picks the same top token everywhere", bool((fast.argmax(-1) == slow.argmax(-1)).all()))
matrices = sum(a.size for name, a in w.items() if a.ndim == 2 and name != "model.embed_tokens.weight")
check("multiply-adds for one token", 2 * matrices == 327_680, f"2 x {matrices:,} = {2 * matrices:,} against 2 x parameters = {2 * param_count(w):,}")

# --- Lesson 2: the cache and sampling ---
prompt = list(b"A request arrives and ")
with_cache, passes_with = generate(cfg, w, prompt, 30, use_cache=True, temperature=0)
without, passes_without = generate(cfg, w, prompt, 30, use_cache=False, temperature=0)
check("cached decoding gives the same tokens", with_cache == without, f"{len(prompt)} prompt tokens, 30 new")
check("token-passes", (passes_with, passes_without) == (51, 1_095), f"{passes_with} with the cache, {passes_without:,} without")
cache = new_cache(cfg)
stepwise = [forward(cfg, w, prompt, cache)] + [forward(cfg, w, [token], cache) for token in with_cache]
gap = float(np.abs(np.concatenate(stepwise)[:-1] - forward(cfg, w, prompt + with_cache[:-1])).max())
check("logits from the cache match a full recompute", gap < 1e-4, f"largest gap {gap:.1e}")
per_token = cache_bytes(cache) / len(prompt + with_cache)
check("cache bytes per token", per_token == 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * 4, f"{per_token:,.0f} at 4 bytes a value")
settings = dict(temperature=0.8, top_k=40, top_p=0.95, repetition_penalty=1.1)
a, _ = generate(cfg, w, prompt, 20, seed=7, **settings)
b, _ = generate(cfg, w, prompt, 20, seed=7, **settings)
c, _ = generate(cfg, w, prompt, 20, seed=8, **settings)
check("the same seed gives the same sample", a == b and a != c, "seed 7 twice, then seed 8")
logits = np.log(np.array([0.5, 0.25, 0.15, 0.07, 0.03]))
rng = np.random.default_rng(0)
draws = np.bincount([sample(logits, rng, top_k=3) for _ in range(20_000)], minlength=5) / 20_000
check("top-k 3 never picks the fourth or fifth token", draws[3] == 0 and draws[4] == 0, np.array2string(draws, precision=2))
draws = np.bincount([sample(logits, rng, top_p=0.8) for _ in range(20_000)], minlength=5) / 20_000
check("top-p 0.8 keeps three tokens", draws[2] > 0 and draws[3] == 0, np.array2string(draws, precision=2))
check("temperature 0 is the top token", sample(logits, rng, temperature=0) == 0)
check("a repetition penalty can change the top token", sample(np.array([2.0, 1.9, 0.1]), rng, temperature=0, repetition_penalty=1.2, seen=[0]) == 1)

# --- Lesson 3: quantisation ---
x = w["model.embed_tokens.weight"][list(TEXT)]  # a realistic input: what the first block's q_proj really sees
x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg.eps) * w["model.layers.0.input_layernorm.weight"]
matrix = w["model.layers.0.self_attn.q_proj.weight"]
exact = x @ matrix.T


def error(y):
    return float(np.linalg.norm(y - exact) / np.linalg.norm(exact))


q8, s8 = quant.quantise_rows(matrix, 8)
q4, s4 = quant.quantise_rows(matrix, 4)
e8, e88, e4 = error(quant.matmul_w8(x, q8, s8)), error(quant.matmul_w8a8(x, q8, s8)), error(quant.matmul_w8(x, q4, s4))
check("8-bit weights, one layer", e8 < 0.01, f"relative error {e8:.2%}")
check("8-bit weights and 8-bit inputs", e88 < 0.02, f"relative error {e88:.2%}")
check("4-bit weights, one layer", e4 < 0.15, f"relative error {e4:.1%}")
check("4-bit packing round-trips", np.array_equal(quant.unpack4(quant.pack4(q4), q4.shape), q4), f"{q4.size:,} weights in {len(quant.pack4(q4)):,} bytes")
top = forward(cfg, w, list(TEXT)).argmax(-1)
agree8 = int((forward(cfg, quant.quantise_model(w, 8), list(TEXT)).argmax(-1) == top).sum())
agree4 = int((forward(cfg, quant.quantise_model(w, 4), list(TEXT)).argmax(-1) == top).sum())
check("whole model at 8 bits keeps the top token", agree8 >= 195, f"{agree8} of {len(TEXT)} positions")
check("whole model at 4 bits keeps it less often", agree4 < agree8, f"{agree4} of {len(TEXT)} positions")
weights = sum(a.size for name, a in w.items() if name.endswith("_proj.weight"))
rows = sum(a.shape[0] for name, a in w.items() if name.endswith("_proj.weight"))
check("weights quantised", (weights, rows) == (147_456, 2_048), f"{weights:,} in {rows:,} rows")
sizes = (weights * 4, weights + rows * 4, weights // 2 + rows * 4)
check("bytes for those matrices", sizes == (589_824, 155_648, 81_920), "{:,} as float32, {:,} at 8 bits, {:,} at 4 bits".format(*sizes))
peak_to_rms = float((np.abs(matrix).max(axis=1) / np.sqrt((matrix * matrix).mean(axis=1))).mean())
check("the rounding rule predicts the 8-bit error", abs(peak_to_rms / (127 * 12**0.5) - e8) < 0.001, f"peak over RMS {peak_to_rms:.2f} gives {peak_to_rms / (127 * 12**0.5):.2%}")

# --- The file format ---
folder = tempfile.mkdtemp()
path = os.path.join(folder, "toy.safetensors")
safetensors_io.save(path, w)
back = safetensors_io.load(path)
check("safetensors round-trip", sorted(back) == sorted(w) and all(np.array_equal(back[k], w[k]) for k in w), f"{os.path.getsize(path):,} bytes")
half = np.array([1.0, -2.5, 0.15625], np.float32)  # NumPy has no bfloat16, so build that file by hand
header = json.dumps({"t": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}}).encode()
with open(path, "wb") as f:
    f.write(len(header).to_bytes(8, "little") + header + (half.view("<u4") >> 16).astype("<u2").tobytes())
check("bfloat16 is widened to float32", np.array_equal(safetensors_io.load(path)["t"], half))

# --- Lesson 4: continuous batching ---
engine, requests, alone = scripted_run()
trace = list(engine.trace)
expected = ["AAAAAA..", "ABBBBBBB", "ABBB....", "ABCCCC..", "ABC.....", "BC......", "CDDDDDDD", "CDDDDD..", "CD......", "D......."]
check("the scripted run fills its steps as the lesson shows", trace[:10] == expected and trace[10:] == ["D......."] * 5, f"{len(trace)} steps")
filled = sum(len(row.replace(".", "")) for row in trace)
check("token slots used", (filled, 8 * len(trace)) == (51, 120), f"{filled} of {8 * len(trace)}")
one_at_a_time = sum(-(-len(r.prompt) // 8) + r.max_tokens - 1 for r in requests.values())
check("steps if the four ran one at a time", one_at_a_time == 25, f"{one_at_a_time} against {len(trace)} batched")
check("each batched request gets the tokens it would get alone", all(r.output == alone[name] for name, r in requests.items()), "4 requests")
check("the cache is empty at the end", engine.reserved == 0)
roomy = list(scripted_run(cache_tokens=55)[0].trace)
check("with 55 tokens of cache D starts on arrival", roomy[4] == "ABCDDDDD", f"{len(roomy)} steps")
tight = list(scripted_run(cache_tokens=30)[0].trace)
starts = {name: 1 + next(i for i, row in enumerate(tight) if name in row) for name in "CD"}
check("with 30 tokens of cache C and D start later", starts == {"C": 6, "D": 7}, f"steps {starts['C']} and {starts['D']}, {len(tight)} steps in all")

engine = Engine(cfg, w, cache_tokens=4096, token_budget=64)
server = serve(0, engine, step_delay=0.005)
url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
streamed = {}


def client(i):
    body = {"messages": [{"role": "user", "content": f"request {i} " * (i + 2)}], "max_tokens": 24, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text, usage = "", None
    with urllib.request.urlopen(request, timeout=30) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            if event["choices"]:
                text += event["choices"][0]["delta"].get("content") or ""
    streamed[i] = (body["messages"][0]["content"], text, usage)


threads = [threading.Thread(target=client, args=(i,)) for i in range(3)]
for t in threads:
    t.start()
for t in threads:
    t.join()
server.shutdown()
right = all([ord(ch) for ch in text] == generate(cfg, w, list(content.encode()), 24, temperature=0)[0] for content, text, _ in streamed.values())
check("three HTTP clients each receive their own 24 tokens", len(streamed) == 3 and right and all(u["completion_tokens"] == 24 for _, _, u in streamed.values()))
shared = max(len(set(row.replace(".", ""))) for row in engine.trace)
check("and their requests share engine steps", shared >= 2, "more than one request in a step")
print("All checks passed.")
