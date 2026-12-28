#!/usr/bin/env python3
"""A new chat with an earlier chat's system prompt and tools, against the same chat cold (stdlib only).

    python3 tools/serve/new_chat.py --url http://127.0.0.1:8000 [--out FILE] [--tokens 4000,12000] [--max-tokens 128]

Against a running b70-serve with the prefix cache on. The system prompt is text of this tree's docs/, cut to about each
of --tokens ids, beside two tools. For each length, greedy and with thinking off:
  cold     chats A, C and B, each after a reset of the server (POST /v1/control/reset)
  in turn  the server reset, then A, C and B (the same system prompt and tools, another user text of about 500 ids each): the first
           reads all of it, the second stores the snapshot at the system prompt's end, the third starts there
Prints each chat's ids restored and its time to the first id both ways, and whether its answers are the same ids. A
warm-up request comes first. --out: one JSON line a request. Exit 0 when every answer repeats, 1 when one parts.
"""
import argparse
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = [{"type": "function", "function": {
    "name": name, "description": what,
    "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}
    for name, what, arg in (("read", "Read a file of the workspace.", "path"), ("bash", "Run a command.", "command"))]
CHAT_A = "Which cards does the engine run on? Answer in one sentence."
CHAT_C = "What does the engine need to be installed first? Answer in one sentence."
CHAT_B = "List three things this text says about the prefix cache, one line each."
USER_CHARS = 2000   # text of the docs before each question


def post(url, body=None):
    data = b"" if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read().decode("utf-8"))


def reset(url):
    for _ in range(600):   # 409 while the last request's turn is still closing
        try:
            return post(url + "/v1/control/reset")
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise
            time.sleep(0.1)
    raise RuntimeError("the server never went idle for a reset")


def ask(url, system, user, max_tokens):
    r = post(url + "/v1/chat/completions", {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "tools": TOOLS,
        "temperature": 0, "max_tokens": max_tokens, "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": False}})
    return {"prompt": len(r["prompt_token_ids"]), "restored": r["timings"]["cache_n"],
            "first_ms": r["timings"]["prompt_ms"], "ids": r["choices"][0]["token_ids"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out")
    ap.add_argument("--tokens", default="4000,12000")
    ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    text = ""
    for path in sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))):
        with open(path, encoding="utf-8") as f:
            text += f.read()
    chars = 20000 / post(a.url + "/tokenize", {"prompt": text[:20000]})["count"]   # a token's
    records, parted = [], 0
    ask(a.url, text[:4000], CHAT_A, 16)   # the warm-up
    for tokens in map(int, a.tokens.split(",")):
        system = text[:int(tokens * chars)]
        # each chat's own passage, from the end of the docs: a prompt's end has a snapshot of its own, and it must not lie
        # inside the shared system prompt
        chats = {name: text[len(text) - (i + 1) * USER_CHARS:len(text) - i * USER_CHARS] + "\n\n" + question
                 for i, (name, question) in enumerate((("first", CHAT_A), ("second", CHAT_C), ("third", CHAT_B)))}
        cold = {}
        for name, user in chats.items():
            reset(a.url)
            cold[name] = ask(a.url, system, user, a.max_tokens)
        reset(a.url)
        for name, user in chats.items():
            r = ask(a.url, system, user, a.max_tokens)
            time.sleep(1.0)   # its request-end store follows its answer
            same = r["ids"] == cold[name]["ids"]
            parted += not same
            records += [dict(cold[name], arm="cold " + name, tokens=tokens), dict(r, arm=name, tokens=tokens)]
            print(f"{name} chat, {r['prompt']} ids: {r['restored']} restored, {r['first_ms']:.0f} ms to the first id "
                  f"(cold {cold[name]['first_ms']:.0f} ms); answers {'the same' if same else 'PART'}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
    return 1 if parted else 0


if __name__ == "__main__":
    sys.exit(main())
