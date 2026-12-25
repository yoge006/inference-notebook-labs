#!/usr/bin/env python3
"""A stand-in for a model server with a fixed number of slots and a queue.

It runs no model. It speaks just enough of the OpenAI chat API to stream made-up
tokens, and it behaves like a server that can decode only so many requests at
once: a request that finds every slot taken waits in a first-come queue. That is
enough to watch goodput collapse when requests arrive faster than they finish.
Standard library only.

    python3 fake_server.py --port 8012 --slots 8 --tokens-per-second 50

Capacity, in requests a second, is slots / (first-token delay + (tokens - 1) / tokens-per-second).
"""
import argparse
import collections
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Slots:
    """A counting gate that serves waiters strictly in arrival order."""

    def __init__(self, count, queue_limit):
        self.free = count
        self.queue_limit = queue_limit
        self.lock = threading.Lock()
        self.waiting = collections.deque()
        self.running = 0

    def enter(self):
        """Take a slot, waiting if none is free. Returns False if the queue is full."""
        with self.lock:
            if self.free > 0 and not self.waiting:
                self.free -= 1
                self.running += 1
                return True
            if self.queue_limit is not None and len(self.waiting) >= self.queue_limit:
                return False
            turn = threading.Event()
            self.waiting.append(turn)
        turn.wait()
        return True

    def leave(self):
        with self.lock:
            if self.waiting:
                self.waiting.popleft().set()  # hand the slot straight to the next in line
            else:
                self.free += 1
                self.running -= 1

    def counts(self):
        with self.lock:
            return self.running, len(self.waiting)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    tokens_per_second = 50.0
    first_token_delay = 0.2
    slots = None

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/metrics":
            running, waiting = self.slots.counts()
            # The same two gauge names vLLM uses, so the commands in the labs work here too.
            text = (
                "# TYPE vllm:num_requests_running gauge\n"
                f"vllm:num_requests_running {running}\n"
                "# TYPE vllm:num_requests_waiting gauge\n"
                f"vllm:num_requests_waiting {waiting}\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.send_error(400, "body is not JSON")
            return
        count = max(1, int(body.get("max_tokens", 100)))
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))

        if not self.slots.enter():
            self.send_error(503, "queue full")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(event):
                self.wfile.write(f"data: {event}\n\n".encode("utf-8"))
                self.wfile.flush()

            send(json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}))
            time.sleep(self.first_token_delay)
            started = time.perf_counter()
            for i in range(count):
                # Pace against the clock, not with fixed sleeps, so the rate stays on target.
                wait = started + i / self.tokens_per_second - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                send(json.dumps({"choices": [{"index": 0, "delta": {"content": "tok "}}]}))
            send(json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}))
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": count, "total_tokens": prompt_tokens + count}
            send(json.dumps({"choices": [], "usage": usage}))
            send("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.slots.leave()
        self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 512  # connections the system holds while every handler thread is busy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--slots", type=int, default=8, help="requests decoded at the same time")
    parser.add_argument("--tokens-per-second", type=float, default=50.0, help="speed of each running request")
    parser.add_argument("--first-token-delay", type=float, default=0.2, help="seconds from taking a slot to the first token")
    parser.add_argument("--queue-limit", type=int, default=None, help="refuse with 503 when this many requests are already waiting")
    args = parser.parse_args()
    if args.slots < 1:
        parser.error("--slots must be at least 1")
    Handler.tokens_per_second = args.tokens_per_second
    Handler.first_token_delay = args.first_token_delay
    Handler.slots = Slots(args.slots, args.queue_limit)
    server = Server(("127.0.0.1", args.port), Handler)
    print(
        f"Fake server on http://127.0.0.1:{args.port}: {args.slots} slots, "
        f"{args.tokens_per_second:g} tokens/s per request, first token after {args.first_token_delay:g} s. Ctrl+C stops it."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
