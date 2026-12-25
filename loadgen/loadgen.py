#!/usr/bin/env python3
"""An open-loop load generator for an OpenAI-compatible chat endpoint.

Open loop means the arrival times are fixed before the run starts and every
request is sent at its time, whether or not earlier requests have come back.
That is how real users behave, and it is the only kind of test that shows what
happens when a server falls behind. Standard library only.

    export LAB_KEY=...        # the API key the server expects, if any
    python3 loadgen.py --url http://127.0.0.1:8012 --model fake --rates 2,3,4,5 --duration 30

For each rate it prints one line: requests sent and answered, completions a
second, goodput (requests a second that met the objective), time to first
token, time per output token, output tokens a second, and how late this
program sent its own requests.

Command line. Other lessons and labs call this file, so these names stay as they are.

  --url URL              server address without /v1; give it twice to alternate between two servers
  --model NAME           the served model name
  --rates A,B,C          arrival rates in requests a second; one run for each, in order
  --duration SECONDS     length of the arrival schedule in each run (default 60)
  --warmup SECONDS       requests due in the first seconds are sent but not counted (default 5)
  --drain SECONDS        how long to wait for answers after the last arrival (default 30)
  --pause SECONDS        rest between runs (default 5)
  --arrivals KIND        poisson (default) or uniform
  --seed N               fixes the schedule and the prompts (default 1); run k uses seed N + k
  --max-tokens N         output length asked for (default 200)
  --max-tokens-min N     if set, each request draws its length evenly between this and --max-tokens
  --prompt-words N       words in the part of the prompt that differs between requests (default 200)
  --prompt-words-min N   if set, each request draws its prompt length between this and --prompt-words
  --shared-words N       words that are the same in every prompt (default 0)
  --shared-position P    first (default) or last: where the shared words sit in the prompt
  --prompt-file FILE     a JSON list of prompts to cycle through instead of random words
  --ignore-eos           ask a vLLM server to generate exactly max_tokens
  --slo-ttft SECONDS     objective: time to first token (default 2.0)
  --slo-tpot SECONDS     objective: time per output token after the first (default 0.05)
  --timeout SECONDS      a request gives up after this long (default 90)
  --out FILE             write every request and every summary line to a JSON file

Times in the output file are seconds from the start of that run. Each request has
due (when it was scheduled), sent, first (first token) and last (last token).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

# Plain words to build prompts from. Each request gets its own random sequence,
# so no two prompts share a beginning unless --shared-words asks for one.
WORDS = (
    "cache token batch queue weight layer tensor memory prompt stream kernel graph vector matrix "
    "window buffer thread socket header signal budget margin sample metric bucket ledger garden river "
    "copper marble anchor harbour ticket lantern pepper ribbon saddle timber velvet walnut yellow zebra"
).split()


def percentile(values, p):
    """Linear-interpolated percentile, p in [0, 100]. The same rule as the site's calculators."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = (p / 100) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def arrival_times(rate, duration, seed, kind):
    """Offsets in seconds, from the start of the run, at which requests are due."""
    rng = random.Random(seed)
    times = []
    t = 0.0
    while True:
        t += rng.expovariate(rate) if kind == "poisson" else 1.0 / rate
        if t >= duration:
            return times
        times.append(t)


def build_requests(args, count, seed):
    """The body of every request, decided before the run so that two runs with one seed are identical."""
    rng = random.Random(seed + 1)
    shared_rng = random.Random(7)  # the shared words are the same in every run, whatever the seed
    prefix = " ".join(shared_rng.choice(WORDS) for _ in range(args.shared_words))
    prompts = None
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as handle:
            prompts = json.load(handle)
        if not isinstance(prompts, list) or not prompts:
            sys.exit("--prompt-file must hold a JSON list of prompt strings.")
    bodies = []
    for i in range(count):
        if prompts:
            text = str(prompts[i % len(prompts)])
        else:
            words = rng.randint(args.prompt_words_min or args.prompt_words, args.prompt_words)
            text = " ".join(rng.choice(WORDS) for _ in range(words))
            text = f"Request {i}. Continue this list of words in the same style: {text}"
        if prefix:
            # Where the shared text sits decides whether a prefix cache can reuse it.
            text = f"{prefix}\n\n{text}" if args.shared_position == "first" else f"{text}\n\n{prefix}"
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": rng.randint(args.max_tokens_min or args.max_tokens, args.max_tokens),
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if args.ignore_eos:
            body["ignore_eos"] = True  # a vLLM extension: keep going to max_tokens
        bodies.append(json.dumps(body).encode("utf-8"))
    return bodies


def one_request(index, url, body, due, args, rows):
    """Send one request and record its timestamps. `due` is the clock time it was scheduled for."""
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("LAB_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    row = {"index": index, "due": due, "url": url}
    rows[index] = row
    first = last = None
    pieces = 0
    reported = prompt = None
    row["sent"] = time.perf_counter()
    try:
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
                    prompt = usage.get("prompt_tokens")
                choices = event.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    pieces += 1
    except (urllib.error.URLError, OSError, ValueError) as error:
        row["error"] = str(error)
        return
    if first is None:
        row["error"] = "the server sent no text"
        return
    row.update(first=first, last=last, tokens=reported if reported is not None else pieces, prompt_tokens=prompt)


def run_once(args, rate, seed):
    """One run at one arrival rate. Returns the per-request rows and the clock time the run started."""
    offsets = arrival_times(rate, args.duration, seed, args.arrivals)
    bodies = build_requests(args, len(offsets), seed)
    rows = [None] * len(offsets)
    threads = []
    start = time.perf_counter() + 0.2  # a moment to get ready, so the first request is not late
    for i, offset in enumerate(offsets):
        due = start + offset
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        # Never wait for an answer here. If the server is slow, requests pile up on the server, not in this loop.
        url = args.url[i % len(args.url)]
        thread = threading.Thread(target=one_request, args=(i, url, bodies[i], due, args, rows), daemon=True)
        thread.start()
        threads.append(thread)
    deadline = start + args.duration + args.drain
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.perf_counter()))
    for i, row in enumerate(rows):
        if row is None:
            rows[i] = {"index": i, "due": start + offsets[i], "error": "never started"}
        elif "first" not in row and "error" not in row:
            row["error"] = "no answer before the run ended"
    return rows, start


def summarise(rows, start, rate, args):
    """Turn rows into the numbers of one line of the report."""
    window = args.duration - args.warmup
    counted = [r for r in rows if r["due"] - start >= args.warmup]
    done = [r for r in counted if "first" in r]
    # Latency is counted from the time the request was DUE, not the time it was sent.
    # If this program falls behind its own schedule, the delay shows up in the result instead of hiding.
    ttft = [r["first"] - r["due"] for r in done]
    e2e = [r["last"] - r["due"] for r in done]
    tpot = [(r["last"] - r["first"]) / (r["tokens"] - 1) for r in done if r["tokens"] > 1]
    lag = [r["sent"] - r["due"] for r in counted if "sent" in r]

    def meets(r):
        if "first" not in r:
            return False
        if r["first"] - r["due"] > args.slo_ttft:
            return False
        return r["tokens"] <= 1 or (r["last"] - r["first"]) / (r["tokens"] - 1) <= args.slo_tpot

    good = sum(1 for r in counted if meets(r))
    # Throughput counts the answers that finished inside the window, whenever they were due.
    # Counting the window's arrivals instead would credit the server with work it did after the test.
    finished = [r for r in rows if "last" in r and args.warmup <= r["last"] - start <= args.duration]
    prompts = [r["prompt_tokens"] for r in done if r.get("prompt_tokens") is not None]
    return {
        "rate": rate,
        "window_seconds": window,
        "sent": len(counted),
        "answered": len(done),
        "failed": len(counted) - len(done),
        "offered_rps": len(counted) / window if window > 0 else float("nan"),
        "goodput_rps": good / window if window > 0 else float("nan"),
        "good_share": good / len(counted) if counted else float("nan"),
        "completed_rps": len(finished) / window if window > 0 else float("nan"),
        "output_tokens_per_second": sum(r["tokens"] for r in finished) / window if window > 0 else float("nan"),
        "prompt_tokens_mean": sum(prompts) / len(prompts) if prompts else float("nan"),
        "output_tokens_mean": sum(r["tokens"] for r in done) / len(done) if done else float("nan"),
        "ttft_mean": sum(ttft) / len(ttft) if ttft else float("nan"),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p90": percentile(ttft, 90),
        "ttft_p99": percentile(ttft, 99),
        "tpot_p50": percentile(tpot, 50),
        "tpot_p99": percentile(tpot, 99),
        "e2e_p50": percentile(e2e, 50),
        "e2e_p99": percentile(e2e, 99),
        "client_lag_p99": percentile(lag, 99),
        "client_lag_max": max(lag) if lag else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, action="append", help="server address, without /v1; give it twice to alternate between two servers")
    parser.add_argument("--model", required=True, help="the served model name")
    parser.add_argument("--rates", required=True, help="arrival rates in requests a second, comma-separated: one run for each")
    parser.add_argument("--duration", type=float, default=60, help="seconds of arrivals in each run")
    parser.add_argument("--warmup", type=float, default=5, help="requests due in the first seconds are sent but not counted")
    parser.add_argument("--drain", type=float, default=30, help="seconds to wait for answers after the last arrival")
    parser.add_argument("--pause", type=float, default=5, help="seconds of rest between runs")
    parser.add_argument("--arrivals", choices=["poisson", "uniform"], default="poisson")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--max-tokens-min", type=int, default=None, help="if set, each request asks for a length drawn evenly between this and --max-tokens")
    parser.add_argument("--prompt-words", type=int, default=200)
    parser.add_argument("--prompt-words-min", type=int, default=None)
    parser.add_argument("--shared-words", type=int, default=0, help="words that are the same in every prompt, as shared instructions would be")
    parser.add_argument("--shared-position", choices=["first", "last"], default="first", help="put the shared words before or after the part that differs")
    parser.add_argument("--prompt-file", help="a JSON list of prompts to cycle through, instead of random words")
    parser.add_argument("--ignore-eos", action="store_true", help="ask a vLLM server to generate exactly max_tokens")
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="objective: seconds to first token")
    parser.add_argument("--slo-tpot", type=float, default=0.05, help="objective: seconds per output token after the first")
    parser.add_argument("--timeout", type=float, default=90, help="seconds before a request gives up")
    parser.add_argument("--out", help="write every request and every summary to this JSON file")
    args = parser.parse_args()
    try:
        rates = [float(r) for r in args.rates.split(",") if r.strip()]
    except ValueError:
        parser.error("--rates must be numbers separated by commas")
    if not rates or min(rates) <= 0:
        parser.error("--rates must be positive")
    if args.warmup >= args.duration:
        parser.error("--warmup must be shorter than --duration")

    summaries = []
    everything = []
    for n, rate in enumerate(rates):
        if n > 0:
            time.sleep(args.pause)
        rows, start = run_once(args, rate, args.seed + n)
        summary = summarise(rows, start, rate, args)
        summaries.append(summary)
        clock = ("due", "sent", "first", "last")
        everything.append({"summary": summary, "requests": [{k: (v - start if k in clock else v) for k, v in r.items()} for r in rows]})
        print(f"rate {rate:g}/s: sent {summary['sent']}, answered {summary['answered']}, goodput {summary['goodput_rps']:.2f}/s", file=sys.stderr)

    print(f"\nObjective: first token within {args.slo_ttft:g} s and at most {args.slo_tpot * 1000:g} ms per output token.")
    print(f"{'rate/s':>7} {'sent':>5} {'answered':>8} {'done/s':>7} {'goodput/s':>9} {'good %':>6} {'TTFT mean':>9} {'TTFT p50':>9} {'TTFT p99':>9} {'TPOT p50':>9} {'tokens/s':>9} {'lag p99':>8}")
    for s in summaries:
        print(
            f"{s['rate']:>7g} {s['sent']:>5} {s['answered']:>8} {s['completed_rps']:>7.2f} {s['goodput_rps']:>9.2f} {s['good_share'] * 100:>6.0f} "
            f"{s['ttft_mean']:>8.3f}s {s['ttft_p50']:>8.3f}s {s['ttft_p99']:>8.3f}s {s['tpot_p50'] * 1000:>7.1f}ms "
            f"{s['output_tokens_per_second']:>9.0f} {s['client_lag_p99'] * 1000:>6.1f}ms"
        )
    known = [s for s in summaries if s["prompt_tokens_mean"] == s["prompt_tokens_mean"]]
    if known:
        s = known[-1]
        print(f"\nMean request in the last run: {s['prompt_tokens_mean']:.0f} prompt tokens, {s['output_tokens_mean']:.0f} output tokens, as the server counted them.")
    late = [s for s in summaries if s["client_lag_p99"] > 0.05]
    if late:
        print("\nWarning: at rate " + ", ".join(f"{s['rate']:g}" for s in late) + " this program sent requests more than 50 ms late.")
        print("The client is the bottleneck there. Use a faster machine or a lower rate before trusting those rows.")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"arguments": vars(args), "runs": everything}, handle, indent=1)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
