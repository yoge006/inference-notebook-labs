#!/usr/bin/env python3
"""Ask a model a fixed set of short questions, then compare two models' answers.

A small check that a quantised model still answers like the original. It does
not measure quality in general: 40 questions can show that a model is broken,
not that it lost one point of accuracy. Standard library only.

    export LAB_KEY=...     # the API key the server expects, if any
    python3 quality.py ask --url https://... --model qwen --out baseline.json
    python3 quality.py ask --url https://... --model qwen-fp8 --out fp8.json
    python3 quality.py compare baseline.json fp8.json

The metric is exact match: an answer counts as right when it contains one of the
accepted answers as a whole word or number.
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request

SYSTEM = "Answer with the answer only. No explanation, no full sentence."


def normalise(text):
    """Lower case, and 1,024 becomes 1024, so that formatting does not decide the grade."""
    text = text.lower().strip()
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def is_right(answer, accepted):
    text = normalise(answer)
    for item in accepted:
        # Whole word or whole number: "6" must not match inside "16" or "0.6".
        if re.search(r"(?<![\w.])" + re.escape(item.lower()) + r"(?!\w|\.\d)", text):
            return True
    return False


def ask_one(url, model, prompt, timeout):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "max_tokens": 24,
            "temperature": 0,
            "seed": 0,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("LAB_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.loads(response.read().decode("utf-8"))
    return reply["choices"][0]["message"]["content"] or ""


def ask(args):
    with open(args.prompts, encoding="utf-8") as handle:
        questions = json.load(handle)
    rows = []
    for q in questions:
        try:
            answer = ask_one(args.url, args.model, q["prompt"], args.timeout)
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as error:
            sys.exit(f"Question {q['id']} failed: {error}. Check the address, the model name and LAB_KEY.")
        rows.append({"id": q["id"], "prompt": q["prompt"], "answer": answer, "right": is_right(answer, q["accept"])})
        print(f"{q['id']:>3} {'right' if rows[-1]['right'] else 'WRONG':<5} {answer.strip()[:60]!r}")
    right = sum(r["right"] for r in rows)
    print(f"\n{right} of {len(rows)} right ({right / len(rows):.1%}).")
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"model": args.model, "rows": rows}, handle, indent=1)
    print(f"Wrote {args.out}")


def compare(args):
    with open(args.first, encoding="utf-8") as handle:
        first = json.load(handle)
    with open(args.second, encoding="utf-8") as handle:
        second = json.load(handle)
    a = {r["id"]: r for r in first["rows"]}
    b = {r["id"]: r for r in second["rows"]}
    ids = sorted(set(a) & set(b))
    if not ids:
        sys.exit("The two files share no questions.")
    n = len(ids)
    right_a = sum(a[i]["right"] for i in ids)
    right_b = sum(b[i]["right"] for i in ids)
    lost = [i for i in ids if a[i]["right"] and not b[i]["right"]]
    gained = [i for i in ids if b[i]["right"] and not a[i]["right"]]
    same_text = sum(1 for i in ids if normalise(a[i]["answer"]) == normalise(b[i]["answer"]))

    def spread(right):
        p = right / n
        return math.sqrt(p * (1 - p) / n)

    print(f"Questions compared: {n}")
    print(f"{first['model']:<24} {right_a:>3} right  {right_a / n:6.1%}  (standard error {spread(right_a):.1%})")
    print(f"{second['model']:<24} {right_b:>3} right  {right_b / n:6.1%}  (standard error {spread(right_b):.1%})")
    print(f"Same answer text:        {same_text:>3} of {n}  {same_text / n:6.1%}")
    print(f"Right before, wrong now: {len(lost):>3}  {lost if lost else ''}")
    print(f"Wrong before, right now: {len(gained):>3}  {gained if gained else ''}")
    # Each question was asked of both models, so only the questions where they disagree carry information.
    difference = (len(gained) - len(lost)) / n
    error = math.sqrt(len(gained) + len(lost)) / n
    print(f"Change in accuracy: {difference:+.1%}, with a standard error of {error:.1%}.")
    if abs(difference) <= 2 * error:
        print("That is within two standard errors: this set cannot tell the two models apart.")
    else:
        print("That is outside two standard errors: the difference is unlikely to be chance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("ask", help="ask every question and save the answers")
    one.add_argument("--url", required=True, help="server address, without /v1")
    one.add_argument("--model", required=True, help="the served model name")
    one.add_argument("--out", required=True, help="file to write the answers to")
    one.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json"))
    one.add_argument("--timeout", type=float, default=60)
    one.set_defaults(run=ask)
    two = commands.add_parser("compare", help="compare two saved answer files")
    two.add_argument("first", help="answers from the original model")
    two.add_argument("second", help="answers from the changed model")
    two.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
