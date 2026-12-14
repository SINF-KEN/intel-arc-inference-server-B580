#!/usr/bin/env python3
"""Multi-workload generation benchmark for full-BF16 Qwen3.8-27B.

Measures realistic multi-token decode throughput (tok/s) and TTFT across:
  1. math   (48 tokens) - general step-by-step reasoning (tests neural MTP)
  2. code   (48 tokens) - C++20 code generation (tests MTP + prompt lookup)
  3. edit   (48 tokens) - verbatim code edit on src/server/openai.h (tests prompt lookup + MTP)
  4. retry  (48 tokens) - cached repeat of `edit` (tests prefix cache restore + spec decode)

Pass --reference <off.json> to verify 100% bit-exact greedy token ID parity against --spec off.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.url + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)

    model = call("/v1/models")["data"][0]["id"]
    header_snippet = "\n".join(Path("src/server/openai.h").read_text().splitlines()[:45])
    edit_prompt = (
        "Reproduce the following C++ header excerpt verbatim, keeping every comment and field name:\n```cpp\n"
        + header_snippet
        + "\n```"
    )
    workloads = [
        ("math", "Solve step by step: what is 17 * 23 + 45? Give a concise derivation and final answer.", 48),
        ("code", "Write a concise C++20 function `lower_bound_idx(std::span<const int> a, int target)` implementing binary search.", 48),
        ("edit", edit_prompt, 48),
        ("retry", edit_prompt, 48),
    ]

    results = {}
    for name, prompt, count in workloads:
        body = dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            chat_template_kwargs=dict(enable_thinking=False),
            max_tokens=count,
            return_token_ids=True,
            ignore_eos=True,
        )
        t0 = time.monotonic()
        res = call("/v1/chat/completions", body)
        wall_ms = 1000.0 * (time.monotonic() - t0)
        choice, timing = res["choices"][0], res["timings"]
        ids = choice["token_ids"]
        n = res["usage"]["prompt_tokens"]
        cached = timing["cache_n"]
        if len(ids) != count:
            raise RuntimeError(f"{name}: expected {count} tokens, got {len(ids)}")
        if name == "retry" and (cached != n or ids != results["edit"]["ids"]):
            raise RuntimeError(f"retry: cache miss ({cached}/{n}) or token mismatch")
        if reference and (ids != reference[name]["ids"] or n != reference[name]["prompt"]):
            # Show exact first mismatch position for diagnostics
            ref_ids = reference[name]["ids"]
            diff_at = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), -1)
            raise RuntimeError(f"{name}: mismatch at token {diff_at}: got {ids[diff_at:diff_at+5]} vs ref {ref_ids[diff_at:diff_at+5]}")
        decode_ms = timing["predicted_ms"]
        # Server emits token 0 during prefill and tokens 1..count-1 during decode.
        decode_tps = (count - 1) / (decode_ms / 1000.0) if decode_ms > 0 else 0.0
        results[name] = dict(
            prompt=n,
            cached=cached,
            tokens=count,
            ids=ids,
            first_ms=round(timing["prompt_ms"], 1),
            decode_ms=round(decode_ms, 1),
            decode_tps=round(decode_tps, 2),
            wall_ms=round(wall_ms, 1),
            preview=choice["message"]["content"][:80],
        )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
