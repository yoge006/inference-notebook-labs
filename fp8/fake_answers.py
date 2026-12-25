#!/usr/bin/env python3
"""A stand-in for a model server, for trying quality.py without a GPU.

It runs no model. It looks the question up in prompts.json and replies with the
accepted answer, except for the question numbers you list as wrong. Standard
library only.

    python3 fake_answers.py --port 8013 --wrong 7,30
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    answers = {}
    wrong = set()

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
            question = body["messages"][-1]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            self.send_error(400, "body is not a chat request")
            return
        number, answer = self.answers.get(question, (None, "I do not know."))
        if number in self.wrong:
            answer = "I am not sure."
        reply = json.dumps(
            {
                "model": body.get("model", "fake"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(question.split()), "completion_tokens": len(answer.split()), "total_tokens": 0},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--wrong", default="", help="question numbers to answer wrongly, comma-separated")
    parser.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
    args = parser.parse_args()
    with open(args.prompts, encoding="utf-8") as handle:
        Handler.answers = {q["prompt"]: (q["id"], q["accept"][0]) for q in json.load(handle)}
    Handler.wrong = {int(x) for x in args.wrong.split(",") if x.strip()}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Fake answering server on http://127.0.0.1:{args.port}, wrong on {sorted(Handler.wrong) or 'nothing'}. Ctrl+C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
