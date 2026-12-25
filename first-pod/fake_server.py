#!/usr/bin/env python3
"""A stand-in for a model server, for trying measure.py without a GPU.

It speaks just enough of the OpenAI chat API to stream made-up tokens at a fixed
speed. It runs no model. Standard library only.

    python3 fake_server.py --port 8011 --tokens-per-second 50
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    tokens_per_second = 50.0
    first_token_delay = 0.2

    def log_message(self, *args):  # keep the terminal quiet
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()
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
            time.sleep(self.first_token_delay)
            started = time.perf_counter()
            for i in range(count):
                # Pace against the clock, not with fixed sleeps, so the rate stays on target.
                wait = started + i / self.tokens_per_second - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                send(json.dumps({"choices": [{"index": 0, "delta": {"content": "tok "}}]}))
            send(json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}))
            send(json.dumps({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": count, "total_tokens": 20 + count}}))
            send("[DONE]")
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


class Server(ThreadingHTTPServer):
    # The default backlog of 5 makes a burst of connections wait for TCP retries,
    # which shows up as seconds of false time to first token at 32 streams.
    request_queue_size = 256
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--tokens-per-second", type=float, default=50.0)
    parser.add_argument("--first-token-delay", type=float, default=0.2, help="seconds before the first token")
    args = parser.parse_args()
    Handler.tokens_per_second = args.tokens_per_second
    Handler.first_token_delay = args.first_token_delay
    server = Server(("127.0.0.1", args.port), Handler)
    print(f"Fake server on http://127.0.0.1:{args.port} at {args.tokens_per_second:g} tokens/s per stream. Ctrl+C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
