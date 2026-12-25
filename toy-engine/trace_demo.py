#!/usr/bin/env python3
"""Four requests through the batching engine, with no HTTP and no clock: python3 trace_demo.py

Each printed row is one engine step and each character one token slot: the
letter of the request whose token filled it, or a dot for a slot left empty.
"""
from generate import generate
from model import Config, init_weights
from server import Engine

# step at which each request arrives: (name, prompt, tokens to generate)
ARRIVALS = {0: [("A", b"abcdef", 5)], 1: [("B", b"0123456789", 4)], 3: [("C", b"wxyz", 6)], 4: [("D", b"hello world.", 8)]}


def scripted_run(cache_tokens=40, token_budget=8):
    cfg = Config()
    w = init_weights(cfg, seed=0)
    engine = Engine(cfg, w, cache_tokens=cache_tokens, token_budget=token_budget)
    requests = {}
    for step in range(200):
        for name, prompt, limit in ARRIVALS.get(step, []):
            requests[name] = engine.submit(prompt, limit, name)
        if not engine.step() and step > max(ARRIVALS):
            break
    alone = {name: generate(cfg, w, r.prompt, r.max_tokens, temperature=0)[0] for name, r in requests.items()}
    return engine, requests, alone


if __name__ == "__main__":
    engine, requests, alone = scripted_run()
    for number, row in enumerate(engine.trace, start=1):
        print(f"step {number:2d}  {row}")
    for name, request in requests.items():
        same = "the same tokens as alone" if request.output == alone[name] else "DIFFERENT tokens"
        print(f"{name}: {len(request.prompt):2d} prompt tokens, {len(request.output)} generated, {same}")
