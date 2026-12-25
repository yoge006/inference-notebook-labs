#!/usr/bin/env python3
"""A stand-in for an LLM engine, for the laptop cluster lab.

It runs no model. It behaves like a replica with a fixed number of decode slots:
a request that finds every slot taken waits in a first-come queue, and a request
that has a slot receives made-up tokens at a fixed pace. It speaks enough of the
OpenAI chat API to stream, and it serves /metrics in the Prometheus text format
with the metric names vLLM 0.35.0 uses (vllm/v1/metrics/loggers.py), so that the
queries and the autoscaler you write against it are the ones you would write
against a real engine. Standard library only.

    python3 fake_engine.py --port 8000 --slots 4 --tokens-per-second 10

A request for N tokens holds its slot for first-token-delay + (N - 1) / tokens-per-second
seconds, so one replica finishes slots / that many requests a second.

--startup-delay makes /health answer 503 for a while after the process starts,
which stands in for loading weights. On SIGTERM the server stops taking new
requests, lets the running ones finish for up to --drain-seconds, then exits.
"""
import argparse
import collections
import json
import signal
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Default bucket edges of vLLM 0.35.0 (vllm/v1/metrics/buckets.py).
TTFT_EDGES = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0,
              2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0)
LATENCY_EDGES = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0,
                 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0)

WORDS = ("the", "queue", "grows", "while", "a", "replica", "starts", "and", "drains",
         "when", "it", "is", "ready", "so", "count", "tokens", "not", "requests")


class Histogram:
    """A classic Prometheus histogram: cumulative buckets, a sum and a count."""

    def __init__(self, edges):
        self.edges = edges
        self.counts = [0] * (len(edges) + 1)
        self.total = 0.0
        self.observations = 0

    def observe(self, value):
        self.total += value
        self.observations += 1
        for i, edge in enumerate(self.edges):
            if value <= edge:
                self.counts[i] += 1
                return
        self.counts[-1] += 1

    def render(self, name, text, labels):
        lines = [f"# HELP {name} {text}", f"# TYPE {name} histogram"]
        running = 0
        for edge, count in zip(self.edges, self.counts):
            running += count
            lines.append(f'{name}_bucket{{{labels},le="{float(edge)}"}} {float(running)}')
        lines.append(f'{name}_bucket{{{labels},le="+Inf"}} {float(self.observations)}')
        lines.append(f"{name}_count{{{labels}}} {float(self.observations)}")
        lines.append(f"{name}_sum{{{labels}}} {self.total}")
        return lines


class Engine:
    """Slots, a first-come queue and the counters behind /metrics."""

    def __init__(self, args):
        self.slots = args.slots
        self.tokens_per_second = args.tokens_per_second
        self.first_token_delay = args.first_token_delay
        self.kv_tokens = args.kv_tokens
        self.model = args.model_name
        self.ready_at = time.monotonic() + args.startup_delay
        self.draining = False
        self.lock = threading.Lock()
        self.queue = collections.deque()
        self.running = 0
        self.held_tokens = 0
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.finished = {"stop": 0, "length": 0, "abort": 0}
        self.ttft = Histogram(TTFT_EDGES)
        self.queue_time = Histogram(LATENCY_EDGES)
        self.e2e = Histogram(LATENCY_EDGES)

    def ready(self):
        return not self.draining and time.monotonic() >= self.ready_at

    def enter(self):
        """Take a slot, waiting in arrival order if none is free. Returns seconds waited."""
        start = time.monotonic()
        gate = threading.Event()
        with self.lock:
            if self.running < self.slots and not self.queue:
                self.running += 1
                gate.set()
            else:
                self.queue.append(gate)
        gate.wait()
        return time.monotonic() - start

    def leave(self):
        with self.lock:
            if self.queue:
                self.queue.popleft().set()  # the slot passes straight to the next in line
            else:
                self.running -= 1

    def counts(self):
        with self.lock:
            return self.running, len(self.queue)

    def metrics(self):
        labels = f'engine="0",model_name="{self.model}"'
        with self.lock:
            running, waiting = self.running, len(self.queue)
            lines = []

            def gauge(name, text, value):
                lines.extend([f"# HELP {name} {text}", f"# TYPE {name} gauge", f"{name}{{{labels}}} {float(value)}"])

            def counter(name, text, value):
                lines.extend([f"# HELP {name}_total {text}", f"# TYPE {name}_total counter", f"{name}_total{{{labels}}} {float(value)}"])

            gauge("vllm:num_requests_running", "Number of requests in model execution batches.", running)
            gauge("vllm:num_requests_waiting", "Number of requests waiting to be processed.", waiting)
            gauge("vllm:kv_cache_usage_perc", "KV-cache usage. 1 means 100 percent usage.", min(1.0, self.held_tokens / self.kv_tokens))
            counter("vllm:prompt_tokens", "Number of prefill tokens processed.", self.prompt_tokens)
            counter("vllm:generation_tokens", "Number of generation tokens processed.", self.generation_tokens)
            lines.extend(["# HELP vllm:request_success_total Count of successfully processed requests.",
                          "# TYPE vllm:request_success_total counter"])
            for reason, count in self.finished.items():
                lines.append(f'vllm:request_success_total{{{labels},finished_reason="{reason}"}} {float(count)}')
            lines.extend(self.ttft.render("vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.", labels))
            lines.extend(self.queue_time.render("vllm:request_queue_time_seconds", "Histogram of time spent in WAITING phase for request.", labels))
            lines.extend(self.e2e.render("vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.", labels))
        return "\n".join(lines) + "\n"


def prompt_length(body):
    """A rough token count: one token per word of the prompt."""
    if "messages" in body:
        text = " ".join(str(m.get("content", "")) for m in body["messages"])
    else:
        text = str(body.get("prompt", ""))
    return max(1, len(text.split()))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine = None  # set in main()

    def log_message(self, *args):
        pass

    def send_json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        engine = self.engine
        if self.path == "/health":
            self.send_response(200 if engine.ready() else 503)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        elif self.path == "/metrics":
            data = engine.metrics().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": engine.model, "object": "model"}]})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        engine = self.engine
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self.send_json(404, {"error": "not found"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except ValueError:
            self.send_json(400, {"error": "body is not JSON"})
            return
        if not engine.ready():
            self.send_json(503, {"error": "engine is starting or shutting down"})
            return
        arrived = time.monotonic()
        max_tokens = max(1, min(int(body.get("max_tokens", 50)), 4096))
        prompt_tokens = prompt_length(body)
        stream = bool(body.get("stream", False))
        chat = self.path.endswith("chat/completions")

        waited = engine.enter()
        slot_taken = time.monotonic()
        with engine.lock:
            engine.queue_time.observe(waited)
            engine.prompt_tokens += prompt_tokens
            engine.held_tokens += prompt_tokens
        produced = 0
        reason = "length"
        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            words = []
            for i in range(max_tokens):
                # Pace against the clock, not with fixed sleeps: a sleep runs a little long, and 50 of them add up.
                due = slot_taken + engine.first_token_delay + i / engine.tokens_per_second
                pause = due - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
                word = WORDS[i % len(WORDS)] + " "
                words.append(word)
                produced += 1
                with engine.lock:
                    engine.generation_tokens += 1
                    engine.held_tokens += 1
                    if i == 0:
                        engine.ttft.observe(time.monotonic() - arrived)
                if stream:
                    delta = {"delta": {"content": word}} if chat else {"text": word}
                    chunk = {"object": "chat.completion.chunk" if chat else "text_completion", "model": engine.model,
                             "choices": [{"index": 0, **delta, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": produced, "total_tokens": prompt_tokens + produced}
            if stream:
                last = {"object": "chat.completion.chunk" if chat else "text_completion", "model": engine.model,
                        "choices": [{"index": 0, **({"delta": {}} if chat else {"text": ""}), "finish_reason": reason}], "usage": usage}
                self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            else:
                text = "".join(words)
                choice = {"index": 0, "finish_reason": reason, **({"message": {"role": "assistant", "content": text}} if chat else {"text": text})}
                self.send_json(200, {"object": "chat.completion" if chat else "text_completion", "model": engine.model, "choices": [choice], "usage": usage})
        except (BrokenPipeError, ConnectionResetError):
            reason = "abort"  # the client went away; the slot is freed below
        finally:
            with engine.lock:
                engine.held_tokens -= prompt_tokens + produced
                engine.finished[reason] += 1
                engine.e2e.observe(time.monotonic() - arrived)
            engine.leave()
            self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256  # connections the system holds while handler threads start

    def server_bind(self):
        # HTTPServer looks up the machine's full name here. On some machines that takes
        # seconds, during which the port is bound but answers nothing. The name is not needed.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--slots", type=int, default=4, help="requests that decode at the same time")
    parser.add_argument("--tokens-per-second", type=float, default=10.0, help="pace of each running request")
    parser.add_argument("--first-token-delay", type=float, default=0.2, help="seconds from taking a slot to the first token")
    parser.add_argument("--startup-delay", type=float, default=0.0, help="seconds /health answers 503 after the process starts")
    parser.add_argument("--drain-seconds", type=float, default=25.0, help="longest wait for running requests after SIGTERM")
    parser.add_argument("--kv-tokens", type=int, default=8000, help="pretend size of the KV cache, in tokens")
    parser.add_argument("--model-name", default="fake-qwen")
    args = parser.parse_args()

    engine = Engine(args)
    Handler.engine = engine
    server = Server((args.host, args.port), Handler)

    def drain(*_):
        engine.draining = True

        def wait_and_stop():
            deadline = time.monotonic() + args.drain_seconds
            while time.monotonic() < deadline and sum(engine.counts()) > 0:
                time.sleep(0.2)
            server.shutdown()

        threading.Thread(target=wait_and_stop, daemon=True).start()

    signal.signal(signal.SIGTERM, drain)
    signal.signal(signal.SIGINT, drain)
    per_request = args.first_token_delay + 49 / args.tokens_per_second
    print(f"fake engine on port {server.server_address[1]}: {args.slots} slots, "
          f"{args.slots / per_request:.2f} requests a second at 50 tokens each", flush=True)
    server.serve_forever()
    print("drained, exiting", flush=True)


if __name__ == "__main__":
    main()
