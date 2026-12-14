#!/usr/bin/env python3
"""Compare serial and prefetched Qwen3.8-27B BF16 servers, one fresh process per run.

Run from the repo root with a 1 GiB prefix cache. Use --reference with the
serial JSON. The first request exercises the short matrix kernel, the next
reads a real source file, and the retry restores the complete prompt.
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
        request = urllib.request.Request(args.url + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    model = call("/v1/models")["data"][0]["id"]
    source = Path("src/server/openai.h").read_text()
    review = "Which language is this header written in? Give only the language name.\n" + source
    results = {}
    for name, prompt, count in [
        ("short", "What is 6 times 7? Reply with just the number.", 2),
        ("review", review, 3),
        ("retry", review, 3),
    ]:
        body = dict(model=model, messages=[dict(role="user", content=prompt)], temperature=0,
                    chat_template_kwargs=dict(enable_thinking=False), max_tokens=count, return_token_ids=True,
                    ignore_eos=True)
        start = time.monotonic()
        result = call("/v1/chat/completions", body)
        wall_ms = 1000 * (time.monotonic() - start)
        choice, timing = result["choices"][0], result["timings"]
        ids = choice["token_ids"]
        n = result["usage"]["prompt_tokens"]
        cached = timing["cache_n"]
        if len(ids) != count or timing["prompt_n"] + cached != n:
            raise RuntimeError(f"{name}: inconsistent token counts")
        if name == "retry":
            if cached != n or ids != results["review"]["ids"]:
                raise RuntimeError("prompt restore missed or changed generation")
        elif cached:
            raise RuntimeError(f"{name}: expected a fresh prompt")
        if reference and (ids != reference[name]["ids"] or n != reference[name]["prompt"]):
            raise RuntimeError(f"{name}: output IDs or prompt length differ from the reference")
        results[name] = dict(prompt=n, cached=cached, ids=ids, text=choice["message"]["content"],
                             wall_ms=wall_ms, first_ms=timing["prompt_ms"], decode_ms=timing["predicted_ms"])
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
