#!/usr/bin/env python3
"""Run on the Linux GPU host. One already-started OpenAI-compatible server per invocation."""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path


def cases(long=False):
    yield "warm", "Explain the difference between a queue and a stack in three paragraphs.", 32, None
    if long:
        rows = [hashlib.sha256(f"long/{n}".encode()).hexdigest()[:8] for n in range(3800)]
        target = (259, 1929, 3502)
        ledger = "".join(f"Record {n:04d} has key {key}.\n" for n, key in enumerate(rows))
        question = ("Print the keys for records 0259, 1929 and 3502, separated by spaces on the first line, "
                    "without any other characters on that line. Then write 400 words on data integrity.")
        yield "long", ledger + question, 128, " ".join(rows[i] for i in target)
        return
    for i, topic in enumerate(("copper", "silicon", "oxygen")):
        yield "prose", f"Write a 400 word encyclopedia entry about {topic}. Cover its history, physical properties and industrial uses.", 128, None
        yield "code", f"Implement a trie in Python for storing {topic} product names. Include insert, delete, prefix search, type annotations and unit tests. Return only code.", 128, None
        # Generate a reproducible lookup task spanning multiple prefill chunks.
        rows = [hashlib.sha256(f"{i}/{n}".encode()).hexdigest()[:8] for n in range(270)]
        target = (23, 136, 244)[i]
        ledger = "".join(f"Record {n:03d} has key {key}.\n" for n, key in enumerate(rows))
        yield "lookup", ledger + f"Return only the key of record {target:03d}.", 16, rows[target]


def measure(url, label, prompt, limit, expected):
    body = dict(model="qwen4", messages=[dict(role="user", content=prompt)], stream=True,
                stream_options=dict(include_usage=True), max_tokens=limit, temperature=0,
                top_k=1, top_p=1, seed=42, chat_template_kwargs=dict(enable_thinking=False))
    payload = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", payload, {"Content-Type": "application/json"})
    events, content, stamps = [], [], []
    usage, reason = {}, None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            elapsed = time.perf_counter() - start
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if "error" in event:
                raise ValueError(event)
            events.append([elapsed, event])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                reason = choice.get("finish_reason") or reason
                delta = choice.get("delta", {})
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    raise ValueError("Unexpected thinking tokens")
                if delta.get("content"):
                    content.append(delta["content"])
                    stamps.append(elapsed)
    wall = time.perf_counter() - start
    text = "".join(content)
    n = usage["completion_tokens"]
    if not stamps or not reason or not n:
        raise ValueError(f"Incomplete stream: {usage} {reason}")
    answer = text.strip()
    if label == "long":
        answer = answer.partition("\n")[0]
    return dict(case=label, request=body, request_sha256=hashlib.sha256(payload).hexdigest(),
                usage=usage, finish=reason, text=text, expected=expected,
                correct=answer == expected if expected is not None else None,
                ttft_ms=1000 * stamps[0], wall_s=wall, end_to_end_tps=n / wall,
                decode_tps=(n - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None,
                events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:19645")
    parser.add_argument("--long", action="store_true", help="one long-context probe, requires a 73728 token window")
    args = parser.parse_args()
    results = []
    with args.output.open("x") as out:
        for case in cases(args.long):
            row = measure(args.url, *case)
            print(json.dumps(row), file=out, flush=True)
            print(row["case"], row["usage"], round(row["ttft_ms"], 1), row["decode_tps"],
                  row["correct"], repr(row["text"][:48]), flush=True)
            results.append(row)
    for r in results:
        if len(set(r["text"].strip())) < 2 and r["case"] != "lookup":
            raise ValueError(f"{r['case']}: empty or single-character repetition")
        if r["usage"].get("prompt_tokens_details", {}).get("cached_tokens") != 0:
            raise ValueError(f"{r['case']}: cannot confirm zero prefix reuse")
        if r["correct"] is False:
            raise ValueError(f"{r['case']}: retrieval failed, expected {r['expected']}")
    for case in (("long",) if args.long else ("prose", "code")):
        group = [r for r in results if r["case"] == case]
        if any(r["finish"] != "length" or r["usage"]["completion_tokens"] != r["request"]["max_tokens"]
               for r in group):
            raise ValueError(f"{case}: output length mismatch")
        if any(not r["decode_tps"] for r in group):
            raise ValueError(f"{case}: need multiple timed content events")
        print(case, {key: statistics.median(r[key] for r in group)
                     for key in ("ttft_ms", "decode_tps", "end_to_end_tps", "wall_s")})


if __name__ == "__main__":
    main()
