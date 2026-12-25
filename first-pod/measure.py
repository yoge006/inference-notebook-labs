#!/usr/bin/env python3
"""Measure the streaming speed of an OpenAI-compatible chat endpoint.

Standard library only. Starts N streams at the same moment and reports, for each,
the time to first token and the decode speed, then the total for all streams.

    export LAB_KEY=...            # the API key the server expects, if any
    python3 measure.py --url https://<pod-id>-8000.proxy.runpod.net --model qwen --streams 1
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

PROMPT = "Explain what a KV cache is and why a language model server needs one. Write about 300 words."


def one_stream(index, args, opener, barrier, results):
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("LAB_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)

    first = last = None
    pieces = 0
    reported = None
    try:
        barrier.wait(timeout=30)
        start = time.perf_counter()
        with opener.open(request, timeout=args.timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                usage = event.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    reported = usage["completion_tokens"]
                choices = event.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    pieces += 1
    except (urllib.error.URLError, OSError, ValueError, threading.BrokenBarrierError) as error:
        results[index] = {"error": str(error)}
        return

    if first is None:
        results[index] = {"error": "the server sent no text"}
        return
    # The server's own count is exact. Without it, count streamed pieces, which can differ slightly.
    tokens = reported if reported is not None else pieces
    results[index] = {
        "start": start,
        "first": first,
        "last": last,
        "tokens": tokens,
        "exact": reported is not None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="server address, without /v1")
    parser.add_argument("--model", required=True, help="the served model name")
    parser.add_argument("--streams", type=int, default=1, help="requests to run at the same time")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--timeout", type=float, default=90, help="seconds before a request gives up")
    args = parser.parse_args()
    if args.streams < 1:
        parser.error("--streams must be at least 1")

    results = [None] * args.streams
    barrier = threading.Barrier(args.streams)
    # One opener, built before the clock starts. Building one per stream costs tens of
    # milliseconds of CPU each, which the streams would report as time to first token.
    opener = urllib.request.build_opener()
    threads = [threading.Thread(target=one_stream, args=(i, args, opener, barrier, results)) for i in range(args.streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    good = [r for r in results if r and "error" not in r]
    for i, result in enumerate(results):
        if not result or "error" in result:
            print(f"stream {i + 1}: failed: {(result or {}).get('error', 'no result')}", file=sys.stderr)
    if not good:
        sys.exit("No stream finished. Check the address, the model name and LAB_KEY.")

    print(f"{'stream':>6}  {'TTFT (s)':>9}  {'tokens':>7}  {'decode tokens/s':>15}")
    for i, r in enumerate(good):
        span = r["last"] - r["first"]
        rate = (r["tokens"] - 1) / span if span > 0 and r["tokens"] > 1 else float("nan")
        print(f"{i + 1:>6}  {r['first'] - r['start']:>9.3f}  {r['tokens']:>7}  {rate:>15.1f}")

    window = max(r["last"] for r in good) - min(r["first"] for r in good)
    produced = sum(r["tokens"] - 1 for r in good)
    if window > 0 and produced > 0:
        total = produced / window
        if len(good) > 1:
            print(f"\nAll {len(good)} streams together: {total:.1f} tokens/s ({total / len(good):.1f} per stream)")
    if not all(r["exact"] for r in good):
        print("Note: the server sent no token count, so tokens were counted as streamed pieces.")


if __name__ == "__main__":
    main()
