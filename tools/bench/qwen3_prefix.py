#!/usr/bin/env python3
"""Compare Qwen3 prompt reuse with a cold reference on a local Linux server.

Run from the repo root. Pass the server PID to measure its CPU time and RSS.
Use --reference with the JSON from an unmodified server or --prefix-cache-gb 0.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request


def stream_pair(args, call, model, code, review):
    path = "/v1/chat/completions"
    body = dict(model=model, messages=[dict(role="user", content=code)], temperature=0,
                chat_template_kwargs=dict(enable_thinking=False), ignore_eos=True, max_tokens=4)
    call(path, body)
    long = dict(body, messages=[dict(role="user", content=review)], temperature=0.6,
                seed=42, return_token_ids=True, max_tokens=16)
    body.update(stream=True, stream_options=dict(include_usage=True), max_tokens=128)
    req = urllib.request.Request(args.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    stamps, pieces = [], []
    count = 0
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool, urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            frame = json.loads(line[5:])
            if frame.get("usage"):
                count = frame["usage"]["completion_tokens"]
            for choice in frame.get("choices", []):
                content = choice["delta"].get("content")
                if content:
                    stamps.append(time.monotonic())
                    pieces.append(content)
                    if len(stamps) == 4:
                        job = pool.submit(call, path, long)
        if count != 128 or len(stamps) < 5:
            raise RuntimeError("incomplete code stream")
        other = job.result()
    gaps = sorted(1000 * (b - a) for a, b in zip(stamps, stamps[1:]))
    result = dict(wall_ms=1000 * (time.monotonic() - start), gaps_ms=gaps,
                  p95_ms=gaps[math.ceil(0.95 * len(gaps)) - 1], long_first_ms=other["timings"]["prompt_ms"],
                  ids=other["choices"][0]["token_ids"], code_sha256=hashlib.sha256("".join(pieces).encode()).hexdigest())
    if len(result["ids"]) != 16 or other["timings"]["cache_n"] > 4:
        raise RuntimeError("expected a fresh review with 16 output tokens")
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if any(result[k] != ref[k] for k in ("ids", "code_sha256")):
            raise RuntimeError("the mixed workload changed generation")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--concurrent", action="store_true", help="also check a sampled and a greedy request together")
    parser.add_argument("--interrupted", action="store_true", help="interrupt a source review with a title and a coding task")
    parser.add_argument("--stream-pair", action="store_true", help="measure streaming gaps beside a fresh long prompt")
    args = parser.parse_args()
    if args.interrupted and (args.stream_pair or args.concurrent):
        parser.error("--interrupted requires sequential requests")
    proc = Path("/proc") / str(args.pid)

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(args.url + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    def cpu_ms():
        stat = (proc / "stat").read_text().split()
        return 1000 * (int(stat[13]) + int(stat[14])) / os.sysconf("SC_CLK_TCK")

    model = call("/v1/models")["data"][0]["id"]
    source = Path("src/server/openai.cc").read_text()
    review = "Review this C++ code.\n" + source + "\nExplain how the server handles "
    code = json.loads(Path("tests/golden/bench/code-lru.json").read_text())["messages"][0]["content"]
    if args.stream_pair:
        stream_pair(args, call, model, code, review + "tool calls.")
        return
    results = {}
    requests = {}
    reference = json.loads(args.reference.read_text()) if args.reference else None
    cases = [
        ("warmup", "Write a C++ function.", 4, 0),
        ("review", review + "stop strings.", 16, 0),
        ("retry", review + "stop strings.", 16, 0),
        ("edit", review + "tool calls.", 16, 0),
        ("sample", review + "tool calls.", 16, 0.6),
        ("code", code, 128, 0),
        ("penalty", code, 16, 0.6),
    ]
    if args.interrupted:
        source += Path("src/server/openai.h").read_text()
        review = "Review this C++ implementation and its interface.\n" + source
        question = review + "\nDoes it validate the request before generation? Answer yes or no."
        cases = [
            cases[0],
            ("review", question, 16, 0),
            ("title", "Give this task a short title: review OpenAI request validation.", 8, 0),
            ("return", question, 16, 0),
            ("code", code, 64, 0),
            ("followup", review + "\nExplain how stop strings are validated.", 16, 0.6),
            ("classify", question, 1, 0),
            ("retry", question, 1, 0),
        ]
    for name, prompt, count, temp in cases:
        body = dict(model=model, messages=[dict(role="user", content=prompt)],
                    chat_template_kwargs=dict(enable_thinking=False), temperature=temp, seed=42,
                    ignore_eos=True, max_tokens=count, return_token_ids=True)
        if name == "penalty":
            body["presence_penalty"] = 0.5
        requests[name] = body
        cpu = cpu_ms()
        start = time.monotonic()
        response = call("/v1/chat/completions", body)
        elapsed = (time.monotonic() - start) * 1000
        cpu = cpu_ms() - cpu
        if name == "warmup":
            continue
        t = response["timings"]
        ids = response["choices"][0]["token_ids"]
        n = response["usage"]["prompt_tokens"]
        if len(ids) != count or t["cache_n"] + t["prompt_n"] != n:
            raise RuntimeError(f"{name}: inconsistent token counts")
        if reference:
            if ids != reference[name]["ids"] or n != reference[name]["prompt"]:
                raise RuntimeError(f"{name}: different generation or prompt length")
            if name in ("retry", "sample", "return") and t["cache_n"] != n - 1:
                raise RuntimeError(f"{name}: expected all but the final prompt id to be reused")
            if name in ("edit", "followup") and t["cache_n"] < n - 32:
                raise RuntimeError("missed the common source prefix")
        results[name] = dict(prompt=n, cached=t["cache_n"], first_ms=t["prompt_ms"],
                             wall_ms=elapsed, cpu_ms=cpu, ids=ids)
    results["memory_kib"] = {line.split(":")[0]: int(line.split()[1])
                             for line in (proc / "status").read_text().splitlines()
                             if line.startswith(("VmHWM:", "VmRSS:"))}
    if args.concurrent:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {k: pool.submit(call, "/v1/chat/completions", requests[k]) for k in ("code", "sample")}
            for k, job in jobs.items():
                if job.result()["choices"][0]["token_ids"] != results[k]["ids"]:
                    raise RuntimeError(f"{k}: different generation beside another request")
        results["concurrent"] = {"matched_ids": sum(len(results[k]["ids"]) for k in jobs)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
