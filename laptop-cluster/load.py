#!/usr/bin/env python3
"""An open-loop load script for the laptop cluster lab.

It sends streaming chat requests at a fixed rate whether or not earlier ones have
finished, which is how real users behave, and reports the time to first token and
the total time of each request. Standard library only.

    python3 load.py --url http://127.0.0.1:8000 --rate 2 --duration 120

--rates takes several rates, one phase each, to make a step up and a step down.
--phase-seconds is one length for every phase, or one length for each:

    python3 load.py --url http://fake-engine:8000 --rates 0.5,2,0.5 --phase-seconds 60,360,120

Each request opens its own connection, so a Kubernetes Service spreads the
requests over the replicas that are ready.
"""
import argparse
import http.client
import json
import random
import threading
import time
from urllib.parse import urlparse


def quantile(values, q):
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []  # (phase, status, ttft, total, tokens)
        self.in_flight = 0

    def add(self, row):
        with self.lock:
            self.rows.append(row)

    def change(self, by):
        with self.lock:
            self.in_flight += by

    def snapshot(self):
        with self.lock:
            return list(self.rows), self.in_flight


def one_request(target, args, phase, recorder):
    recorder.change(+1)
    sent = time.monotonic()
    status, ttft, tokens = 0, None, 0
    try:
        connection = http.client.HTTPConnection(target.hostname, target.port or 80, timeout=args.timeout)
        body = json.dumps({"model": args.model, "stream": True, "max_tokens": args.max_tokens,
                           "messages": [{"role": "user", "content": "word " * args.prompt_words}]})
        connection.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        status = response.status
        if status == 200:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choice = json.loads(line[6:])["choices"][0]
                if choice.get("delta", {}).get("content") or choice.get("text"):
                    tokens += 1
                    if ttft is None:
                        ttft = time.monotonic() - sent
        else:
            response.read()
        connection.close()
    except (OSError, http.client.HTTPException, ValueError):
        status = status or -1  # -1: no answer at all (refused, reset or timed out)
    recorder.add((phase, status, ttft, time.monotonic() - sent, tokens))
    recorder.change(-1)


def report(rows, label):
    good = [r for r in rows if r[1] == 200 and r[2] is not None and r[4] > 0]
    ttft = [r[2] for r in good]
    total = [r[3] for r in good]
    failed = len(rows) - len(good)
    print(f"{label}: {len(rows)} finished, {failed} failed, "
          f"first token p50 {quantile(ttft, 0.5):.2f} s p95 {quantile(ttft, 0.95):.2f} s, "
          f"total p50 {quantile(total, 0.5):.2f} s p95 {quantile(total, 0.95):.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base address of the server, without /v1")
    parser.add_argument("--model", default="fake-qwen")
    parser.add_argument("--rate", type=float, default=2.0, help="requests a second")
    parser.add_argument("--duration", type=float, default=120.0, help="seconds to send for, with --rate")
    parser.add_argument("--rates", default=None, help="comma-separated rates, one phase each; replaces --rate")
    parser.add_argument("--phase-seconds", default="120",
                        help="with --rates: one length in seconds for every phase, or a comma-separated length for each")
    parser.add_argument("--arrivals", choices=("poisson", "uniform"), default="poisson")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--prompt-words", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds before a request gives up")
    parser.add_argument("--report-every", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    target = urlparse(args.url)
    rng = random.Random(args.seed)
    if args.rates:
        rates = [float(r) for r in args.rates.split(",")]
        lengths = [float(x) for x in args.phase_seconds.split(",")]
        if len(lengths) == 1:
            lengths = lengths * len(rates)
        if len(lengths) != len(rates):
            parser.error("--phase-seconds needs one value, or as many values as --rates")
        phases = list(zip(rates, lengths))
    else:
        phases = [(args.rate, args.duration)]
    recorder = Recorder()
    threads = []
    start = time.monotonic()
    next_report = start + args.report_every
    due = start
    sent = 0

    for number, (rate, seconds) in enumerate(phases, start=1):
        phase_end = due + seconds
        print(f"phase {number}: {rate} requests a second for {seconds:.0f} s", flush=True)
        while rate > 0:
            due += rng.expovariate(rate) if args.arrivals == "poisson" else 1.0 / rate
            if due >= phase_end:
                break
            while True:
                now = time.monotonic()
                if now >= next_report:
                    rows, in_flight = recorder.snapshot()
                    print(f"  t={now - start:5.0f} s  sent {sent}  finished {len(rows)}  in flight {in_flight}", flush=True)
                    next_report += args.report_every
                if now >= due:
                    break
                time.sleep(min(due - now, next_report - now, 0.5))
            thread = threading.Thread(target=one_request, args=(target, args, number, recorder), daemon=True)
            thread.start()
            threads.append(thread)
            sent += 1
        due = phase_end
        pause = phase_end - time.monotonic()
        if pause > 0:
            time.sleep(pause)

    for thread in threads:
        thread.join(args.timeout + 5)
    rows, _ = recorder.snapshot()
    elapsed = time.monotonic() - start
    print(f"sent {sent} requests in {elapsed:.0f} s", flush=True)
    for number, (rate, _) in enumerate(phases, start=1):
        report([r for r in rows if r[0] == number], f"phase {number} ({rate} req/s)")
    if len(phases) > 1:
        report(rows, "all phases")


if __name__ == "__main__":
    main()
