#!/usr/bin/env python3
"""Continuous batching and a streaming HTTP endpoint for the toy engine.

    python3 server.py --port 8021 --step-delay 0.02

It speaks enough of the OpenAI chat API for measure.py and loadgen.py from the
other labs. Tokens are bytes and the weights are random, so the text it streams
is noise; the scheduling is what you are here to watch.
"""
import argparse
import collections
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from generate import new_cache
from model import Config, attend, forward, init_weights, rms_norm, rope, rotate, silu


def decode_batch(cfg, w, tokens, caches):
    """One new token for each of several sequences, in one pass.

    Every weight matrix is used once for the whole batch. Only attention runs per
    sequence, because each sequence looks at its own cache.
    """
    positions = [cache[0][0].shape[0] for cache in caches]
    cos, sin = rope(cfg, positions)
    x = w["model.embed_tokens.weight"][np.asarray(tokens)]  # [batch, dim]
    for i in range(cfg.layers):
        p = f"model.layers.{i}."
        h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
        q = (h @ w[p + "self_attn.q_proj.weight"].T).reshape(-1, cfg.heads, cfg.head_dim)
        k = (h @ w[p + "self_attn.k_proj.weight"].T).reshape(-1, cfg.kv_heads, cfg.head_dim)
        v = (h @ w[p + "self_attn.v_proj.weight"].T).reshape(-1, cfg.kv_heads, cfg.head_dim)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        mixed = np.empty_like(x)
        for b, cache in enumerate(caches):
            cache[i][0] = np.concatenate([cache[i][0], k[b : b + 1]])
            cache[i][1] = np.concatenate([cache[i][1], v[b : b + 1]])
            mixed[b] = attend(cfg, q[b : b + 1], cache[i][0], cache[i][1], positions[b])[0]
        x = x + mixed @ w[p + "self_attn.o_proj.weight"].T
        h = rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.eps)
        gate = silu(h @ w[p + "mlp.gate_proj.weight"].T)
        x = x + (gate * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
    x = rms_norm(x, w["model.norm.weight"], cfg.eps)
    head = w["model.embed_tokens.weight"] if cfg.tied else w["lm_head.weight"]
    return x @ head.T


class Request:
    def __init__(self, name, prompt, max_tokens):
        self.name, self.prompt, self.max_tokens = name, list(prompt), max_tokens
        self.cache, self.prompt_done, self.output = None, 0, []
        self.events = queue.Queue()  # tokens for whoever is streaming them; None marks the end
        self.cancelled = False

    @property
    def need(self):  # cache tokens this request can grow to
        return len(self.prompt) + self.max_tokens


class Engine:
    """Admit while the cache has room, then give every running request work in every step."""

    def __init__(self, cfg, w, cache_tokens=4096, token_budget=64):
        self.cfg, self.w = cfg, w
        self.cache_tokens, self.token_budget = cache_tokens, token_budget
        self.waiting, self.running, self.reserved = collections.deque(), [], 0
        self.lock = threading.Lock()
        self.trace = collections.deque(maxlen=200)  # one string per step: whose token filled each slot
        self.steps = self.tokens_out = 0

    def submit(self, prompt, max_tokens, name="?"):
        request = Request(name, prompt, max_tokens)
        with self.lock:
            self.waiting.append(request)
        return request

    def _emit(self, request, token):
        request.output.append(token)
        request.events.put(token)
        self.tokens_out += 1

    def _release(self, request):
        self.running.remove(request)
        self.reserved -= request.need
        request.cache = None
        request.events.put(None)

    def step(self):
        """One engine step. Returns False if there was nothing to do."""
        with self.lock:
            for request in [r for r in self.running if r.cancelled]:
                self._release(request)  # the client has gone: stop paying for it
            while self.waiting and self.reserved + self.waiting[0].need <= self.cache_tokens:
                request = self.waiting.popleft()  # first come, first served
                request.cache = new_cache(self.cfg)
                self.reserved += request.need
                self.running.append(request)
            running = list(self.running)
        if not running:
            return False
        budget, row = self.token_budget, ""
        # Requests that are generating come first: one token each, in one batch.
        decoding = [r for r in running if r.prompt_done == len(r.prompt)][:budget]
        if decoding:
            logits = decode_batch(self.cfg, self.w, [r.output[-1] for r in decoding], [r.cache for r in decoding])
            for request, scores in zip(decoding, logits):
                self._emit(request, int(np.argmax(scores)))
            budget -= len(decoding)
            row += "".join(r.name for r in decoding)
        # Prompt work takes what is left of the budget, oldest request first, a chunk at a time.
        for request in running:
            todo = len(request.prompt) - request.prompt_done
            if todo == 0 or budget == 0:
                continue
            n = min(todo, budget)
            logits = forward(self.cfg, self.w, request.prompt[request.prompt_done : request.prompt_done + n], request.cache)
            request.prompt_done += n
            budget -= n
            row += request.name * n
            if request.prompt_done == len(request.prompt):
                self._emit(request, int(np.argmax(logits[-1])))  # the prompt's last row gives the first output token
        with self.lock:
            for request in running:
                if len(request.output) >= request.max_tokens:
                    self._release(request)
            self.trace.append(row.ljust(self.token_budget, "."))
            self.steps += 1
        return True

    def run(self, step_delay=0.0):
        while True:
            if self.step():
                time.sleep(step_delay)  # stands in for the time a GPU step takes
            else:
                time.sleep(0.001)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine = None
    names = iter(())

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _text(self, status, text, kind="text/plain"):
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        e = self.engine
        if self.path == "/health":
            self._text(200, "")
        elif self.path == "/metrics":
            lines = [
                f"toy:num_requests_running {len(e.running)}",
                f"toy:num_requests_waiting {len(e.waiting)}",
                f"toy:kv_cache_reserved_share {e.reserved / e.cache_tokens:.4f}",
                f"toy:generation_tokens_total {e.tokens_out}",
                f"toy:engine_steps_total {e.steps}",
            ]
            self._text(200, "\n".join(lines) + "\n")
        else:
            self._text(404, "not found\n")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self._text(404, "not found\n")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            prompt = "\n".join(str(m.get("content", "")) for m in body["messages"]).encode("utf-8")
            max_tokens = max(1, int(body.get("max_tokens", 32)))
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._text(400, "the body must be JSON with a list of messages\n")
        if not prompt or len(prompt) + max_tokens > self.engine.cache_tokens:
            return self._text(400, "the prompt is empty, or prompt plus max_tokens is larger than the cache\n")
        request = self.engine.submit(prompt, max_tokens, next(Handler.names))
        usage = {"prompt_tokens": len(prompt), "completion_tokens": max_tokens, "total_tokens": len(prompt) + max_tokens}
        if not body.get("stream"):
            text = "".join(chr(t) for t in iter(request.events.get, None))
            answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}], "usage": usage}
            return self._text(200, json.dumps(answer), "application/json")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(event):
            self.wfile.write(f"data: {event}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            send(json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}))
            for token in iter(request.events.get, None):  # blocks until the engine emits the next token
                send(json.dumps({"choices": [{"index": 0, "delta": {"content": chr(token)}}]}))
            send(json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}))
            if (body.get("stream_options") or {}).get("include_usage"):
                send(json.dumps({"choices": [], "usage": usage}))
            send("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            request.cancelled = True  # the engine drops it at the start of its next step
        self.close_connection = True


def letters():
    while True:
        yield from "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def serve(port, engine, step_delay=0.0):
    """Start the engine loop and the HTTP server. Returns the server; call shutdown() to stop it."""
    Handler.engine, Handler.names = engine, letters()
    threading.Thread(target=engine.run, args=(step_delay,), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8021)
    parser.add_argument("--seed", type=int, default=0, help="seed for the random weights")
    parser.add_argument("--cache-tokens", type=int, default=4096, help="tokens the KV cache may hold, over all requests")
    parser.add_argument("--token-budget", type=int, default=64, help="most tokens one step may process")
    parser.add_argument("--step-delay", type=float, default=0.0, help="seconds added to every step, to stand in for a GPU")
    args = parser.parse_args()
    cfg = Config()
    engine = Engine(cfg, init_weights(cfg, args.seed), args.cache_tokens, args.token_budget)
    serve(args.port, engine, args.step_delay)
    print(f"Toy engine on http://127.0.0.1:{args.port}: cache {args.cache_tokens} tokens, {args.token_budget} tokens a step. Ctrl+C stops it.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
