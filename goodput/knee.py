#!/usr/bin/env python3
"""Find the knee in one or two result files written by loadgen.py --out.

The knee is the highest arrival rate at which the server still met the
objective for nearly every request. Give two files to see a change side by
side. Standard library only.

    python3 knee.py baseline.json
    python3 knee.py baseline.json changed.json --share 0.99
"""
import argparse
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    try:
        return sorted((run["summary"] for run in data["runs"]), key=lambda s: s["rate"])
    except (KeyError, TypeError):
        sys.exit(f"{path} does not look like a file written by loadgen.py --out.")


def knee(summaries, share):
    """The highest rate that met the share, with every lower rate meeting it too. None if the lowest rate failed."""
    best = None
    for s in summaries:
        if s["good_share"] >= share and s["client_lag_p99"] <= 0.05:
            best = s
        else:
            break
    return best


def show(path, summaries, share):
    print(f"\n{path}")
    print(f"{'rate/s':>7} {'sent':>5} {'goodput/s':>9} {'good %':>6} {'TTFT p50':>9} {'TTFT p99':>9} {'TPOT p50':>9} {'tokens/s':>9}")
    for s in summaries:
        late = "  client late" if s["client_lag_p99"] > 0.05 else ""
        print(
            f"{s['rate']:>7g} {s['sent']:>5} {s['goodput_rps']:>9.2f} {s['good_share'] * 100:>6.0f} "
            f"{s['ttft_p50']:>8.3f}s {s['ttft_p99']:>8.3f}s {s['tpot_p50'] * 1000:>7.1f}ms {s['output_tokens_per_second']:>9.0f}{late}"
        )
    k = knee(summaries, share)
    if k is None:
        print(f"Knee: below the lowest rate tried. Fewer than {share:.0%} of requests met the objective even there.")
    elif k is summaries[-1]:
        print(f"Knee: at or above {k['rate']:g}/s, the highest rate tried. Try higher rates to find it.")
    else:
        print(f"Knee: {k['rate']:g}/s, the highest rate at which at least {share:.0%} of requests met the objective.")
    return k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="one or two files written by loadgen.py --out")
    parser.add_argument("--share", type=float, default=0.99, help="share of requests that must meet the objective")
    args = parser.parse_args()
    if len(args.files) > 2:
        parser.error("give one or two files")
    knees = [show(path, load(path), args.share) for path in args.files]
    if len(knees) == 2 and knees[0] and knees[1]:
        print(f"\nChange in the knee: {knees[0]['rate']:g}/s to {knees[1]['rate']:g}/s, {knees[1]['rate'] / knees[0]['rate']:.2f} times.")
        print("The knee can only land on a rate you tried. Add rates around it before quoting the ratio.")


if __name__ == "__main__":
    main()
