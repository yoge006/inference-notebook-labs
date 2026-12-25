#!/usr/bin/env python3
"""Turn the three measurements of one engine into time per step.

Standard library only. Give it the decode speeds you measured with measure.py
for 1, 8 and 32 streams: the speed of the single stream, then the total for
all streams together. It prints each as a share of the bandwidth ceiling and
as milliseconds per step spent outside the read the ceiling counts.

    python3 overhead.py --engine vllm --one 58 --eight 440 --thirty-two 1500

The numbers in that example are placeholders, not results.
"""
import argparse

# The lab's setup. Change these if you change the model, the precision or the card.
PARAMS = 7_615_616_512  # Qwen2.5-7B-Instruct
BITS = 16  # bits per weight
KV_BYTES_PER_TOKEN = 57_344  # 2 x 28 layers x 4 KV heads x 128 x 2 bytes
BANDWIDTH = 1_008e9  # RTX 4090, bytes per second
CONTEXT_TOKENS = 300  # average conversation length during a run


def predicted_step_seconds(streams, context_tokens=CONTEXT_TOKENS):
    """Roofline step: the weights once, plus every stream's cache, at the card's bandwidth."""
    weight_bytes = PARAMS * BITS / 8
    return (weight_bytes + streams * context_tokens * KV_BYTES_PER_TOKEN) / BANDWIDTH


def row(streams, total_tokens_per_second, context_tokens=CONTEXT_TOKENS):
    step = predicted_step_seconds(streams, context_tokens)
    measured_step = streams / total_tokens_per_second
    return {
        "streams": streams,
        "predicted": streams / step,
        "measured": total_tokens_per_second,
        "share": total_tokens_per_second * step / streams,
        "step_ms": measured_step * 1e3,
        "overhead_ms": (measured_step - step) * 1e3,
    }


def verdict(rows):
    first, last = rows[0], rows[-1]
    if any(r["overhead_ms"] < 0 for r in rows):
        return "A result above the ceiling: check that the weights are at 16 bits and that tokens were counted by the server."
    growth = last["overhead_ms"] - first["overhead_ms"]
    if growth > max(0.5, 0.25 * first["overhead_ms"]):
        per_stream = growth / (last["streams"] - first["streams"])
        return (
            f"The overhead grows with the batch, by about {per_stream * 1e3:.0f} microseconds for each extra stream: "
            "look for work done once per token on the host, or for requests that were waiting."
        )
    return "The overhead is about the same at every batch size: a fixed cost per step."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", default="engine", help="a label for the output")
    parser.add_argument("--one", type=float, required=True, help="decode tokens/s of the single stream")
    parser.add_argument("--eight", type=float, required=True, help="total tokens/s for 8 streams")
    parser.add_argument("--thirty-two", type=float, required=True, help="total tokens/s for 32 streams")
    parser.add_argument("--context", type=int, default=CONTEXT_TOKENS, help="average tokens per conversation during a run")
    args = parser.parse_args()
    measured = [(1, args.one), (8, args.eight), (32, args.thirty_two)]
    if any(rate <= 0 for _, rate in measured):
        parser.error("speeds must be above zero")

    rows = [row(streams, rate, args.context) for streams, rate in measured]
    print(f"{args.engine}: share of the ceiling and time per step")
    print(f"{'streams':>7}  {'ceiling':>8}  {'measured':>8}  {'share':>6}  {'step ms':>8}  {'overhead ms':>11}")
    for r in rows:
        print(
            f"{r['streams']:>7}  {r['predicted']:>8.1f}  {r['measured']:>8.1f}  {r['share']:>6.0%}  "
            f"{r['step_ms']:>8.2f}  {r['overhead_ms']:>11.2f}"
        )
    print()
    print(verdict(rows))


if __name__ == "__main__":
    main()
