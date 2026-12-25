#!/usr/bin/env python3
"""Measure decode speed at several numbers of streams and for two kinds of prompt.

Made for comparing a server with speculative decoding against the same server
without it. Run it once against each and compare the two files. Standard
library only.

    export LAB_KEY=...     # the API key the server expects, if any
    python3 sweep.py --url https://... --model qwen --streams 1,4,16,64 --out plain.json
    python3 sweep.py --url https://... --model qwen --streams 1,4,16,64 --out spec.json
    python3 sweep.py --compare plain.json spec.json

The two kinds of prompt:
  copy  the answer repeats most of the prompt (a list to return with one field changed)
  open  the answer is new text (a short story)

This is a closed-loop test on purpose. It holds the number of streams fixed,
because the question is how fast each stream decodes at a known batch size.
"""
import argparse
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

NAMES = "amber birch cedar delta ember fjord garnet harbour indigo juniper kestrel lumen maple nimbus onyx pewter quartz russet sable tundra".split()
TOPICS = "a lighthouse keeper, a lost umbrella, a night train, a quiet robot, a village baker, a mountain radio, a paper boat, a stubborn clock".split(", ")


def make_prompt(kind, index):
    """A different prompt for every stream, the same from run to run."""
    rng = random.Random(1000 * (1 if kind == "copy" else 2) + index)
    if kind == "copy":
        records = [
            {"id": 100 + i, "name": rng.choice(NAMES), "region": rng.choice(["north", "south", "east", "west"]), "units": rng.randint(1, 90), "status": "open"}
            for i in range(14)
        ]
        return (
            "Return this JSON list exactly as it is, but with the status of every record set to \"done\". "
            "Output only the JSON.\n" + json.dumps(records, indent=1)
        )
    return f"Write a story of about 300 words about {TOPICS[index % len(TOPICS)]} and {rng.choice(NAMES)}. Do not use a title."


def one_stream(index, args, kind, barrier, results):
    body = json.dumps(
        {
            "model": args.model,
            "messages": [{"role": "user", "content": make_prompt(kind, index)}],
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
    reported = None
    try:
        barrier.wait(timeout=30)
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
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
                    last = time.perf_counter()
                    if first is None:
                        first = last
    except (urllib.error.URLError, OSError, ValueError, threading.BrokenBarrierError) as error:
        results[index] = {"error": str(error)}
        return
    # With speculative decoding one streamed piece can hold several tokens,
    # so only the server's own count is trusted here.
    if first is None or reported is None or reported < 2 or last <= first:
        results[index] = {"error": "no usable answer (the server must report token counts)"}
        return
    results[index] = {"first": first, "last": last, "tokens": reported}


def speculation_counters(url):
    """The server's speculative-decoding counters, as {line name: value}. Empty if it has none."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=20) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError):
        return {}
    found = {}
    for line in text.splitlines():
        if line.startswith("vllm:spec_decode"):
            name, _, value = line.rpartition(" ")
            try:
                found[name] = float(value)
            except ValueError:
                pass
    return found


def run_cell(args, kind, streams):
    results = [None] * streams
    barrier = threading.Barrier(streams)
    threads = [threading.Thread(target=one_stream, args=(i, args, kind, barrier, results), daemon=True) for i in range(streams)]
    before = speculation_counters(args.url)
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    after = speculation_counters(args.url)
    good = [r for r in results if r and "error" not in r]
    failed = streams - len(good)
    if not good:
        return {"kind": kind, "streams": streams, "failed": failed, "error": (results[0] or {}).get("error", "no result")}
    rates = [(r["tokens"] - 1) / (r["last"] - r["first"]) for r in good]
    window = max(r["last"] for r in good) - min(r["first"] for r in good)
    return {
        "kind": kind,
        "streams": streams,
        "failed": failed,
        "per_stream": statistics.median(rates),
        "total": sum(r["tokens"] - 1 for r in good) / window,
        "tokens_mean": statistics.mean(r["tokens"] for r in good),
        "counters": {name: after[name] - before.get(name, 0.0) for name in after if after[name] != before.get(name, 0.0)},
    }


def sweep(args):
    try:
        counts = [int(x) for x in args.streams.split(",") if x.strip()]
    except ValueError:
        sys.exit("--streams must be whole numbers separated by commas")
    cells = []
    for kind in args.kinds.split(","):
        if kind not in ("copy", "open"):
            sys.exit("--kinds takes copy, open or both separated by a comma")
        for streams in counts:
            best = None
            for _ in range(args.repeats):
                cell = run_cell(args, kind, streams)
                if "error" in cell:
                    sys.exit(f"{kind}, {streams} streams: {cell['error']}. Check the address, the model name and LAB_KEY.")
                if best is None or cell["per_stream"] > best["per_stream"]:
                    best = cell
                time.sleep(args.pause)
            cells.append(best)
            print(f"{kind:<5} {streams:>4} streams: {best['per_stream']:7.1f} tokens/s each, {best['total']:8.1f} in total", file=sys.stderr)
    print(f"\n{'prompt':<6} {'streams':>7} {'each (tokens/s)':>16} {'total (tokens/s)':>17} {'tokens':>7} {'failed':>6}")
    for c in cells:
        print(f"{c['kind']:<6} {c['streams']:>7} {c['per_stream']:>16.1f} {c['total']:>17.1f} {c['tokens_mean']:>7.0f} {c['failed']:>6}")
    counters = [c for c in cells if c["counters"]]
    if counters:
        print("\nSpeculative-decoding counters, change during each run:")
        for c in counters:
            print(f"  {c['kind']}, {c['streams']} streams")
            for name, value in sorted(c["counters"].items()):
                print(f"    {name} +{value:g}")
    else:
        print("\nThe server reported no speculative-decoding counters. That is expected when speculation is off.")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"model": args.model, "cells": cells}, handle, indent=1)
        print(f"\nWrote {args.out}")


def compare(first_path, second_path):
    with open(first_path, encoding="utf-8") as handle:
        first = {(c["kind"], c["streams"]): c for c in json.load(handle)["cells"]}
    with open(second_path, encoding="utf-8") as handle:
        second = {(c["kind"], c["streams"]): c for c in json.load(handle)["cells"]}
    shared = sorted(set(first) & set(second))
    if not shared:
        sys.exit("The two files share no measurements.")
    print(f"{'prompt':<6} {'streams':>7} {'before':>9} {'after':>9} {'speed-up':>9}   (tokens/s for each stream)")
    for key in shared:
        a, b = first[key]["per_stream"], second[key]["per_stream"]
        note = "  slower" if b < a else ""
        print(f"{key[0]:<6} {key[1]:>7} {a:>9.1f} {b:>9.1f} {b / a:>8.2f}x{note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="server address, without /v1")
    parser.add_argument("--model", help="the served model name")
    parser.add_argument("--streams", default="1,4,16,64", help="numbers of streams to try, comma-separated")
    parser.add_argument("--kinds", default="copy,open", help="prompt kinds to try: copy, open or both")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=2, help="runs of each measurement; the faster one is kept")
    parser.add_argument("--pause", type=float, default=2, help="seconds of rest between runs")
    parser.add_argument("--timeout", type=float, default=90, help="seconds before a request gives up")
    parser.add_argument("--out", help="write the results to this JSON file")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two result files instead of measuring")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if not args.url or not args.model:
        parser.error("--url and --model are needed to measure")
    sweep(args)


if __name__ == "__main__":
    main()
