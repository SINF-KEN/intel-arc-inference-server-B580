#!/usr/bin/env python3
"""Served determinism: every request's ids against the same request alone on the same server (stdlib only).

    python3 tools/serve/determinism.py <b70-serve> <snapshot or repo id> --out DIR [--parallel 1|tp|replica]
        [--max-num-seqs N] [--max-tokens 256] [--port 8031] [--wait 900] [-- b70-serve flags...]

Starts b70-serve twice on the given model and mode - with its default proposer, then with `--spec off` - and sends
eight prompts (the golden prose / code / cjk texts as /v1/completions, five tool-call conversations of
tests/golden/toolcall as /v1/chat/completions, thinking off) greedy and sampled at a fixed seed a prompt
(temperature 1, the model's top_p / top_k). Each server is put back to its loaded state (POST /v1/control/reset,
the prefix cache empty) before every request a cell compares:
  alone        each prompt alone, cold: the reference of the cells below
  again        the same, a second time: a repeat on the same server
  prompt hit   the prompt and one more instruction ("Continue." after a completions text, one more user turn in a chat)
               after the prompt alone - a prefix cache hit on the state the prompt pass wrote (its snapshot at the
               last multiple of 64 at least 8 ids before the prompt's end, or a block end) - against the same request cold; a request
               that restored nothing parts too
  answer hit   (completions) the prompt twice over (past 64 ids, so the prompt pass's snapshot sits inside it), its
               answer and "Continue." after that prompt alone - a hit inside the answer - against the same request
               cold: on the state decode wrote the stated exception, printed and
               never failing the run; with `-- --deterministic` (the prompt pass computes the answer again from the
               prompt's snapshot) a cell like the prompt hit
  N at once    the eight prompts in groups of N sent together (N = 2, 4, 8, at most what the server takes at once
               plus its queue), each group cold; the groups are dealt from a rotated order, so a prompt sits in
               another slot than alone
Every request's output ids are compared with its own reference on the same server; the spec-off server's alone
runs, greedy and sampled, are also compared with the default proposer's (a sampled id is the target's keyed draw at
its position, whoever drafted it). Code and prose ask for exactly --max-tokens ids (ignore_eos); a tool call ends
with its turn.

Prints one line a cell - `holds n/n` or the requests that part and the id where each first differs - and writes
DIR/<server>/<greedy|sampled>.<arm>.jsonl (set, name, prompt_ids, out_ids per request: the records served A/B
tools compare), each server's log beside them (its prefix lines say what a hit restored) and
DIR/summary.json. Exit 0 when every cell holds, 1 when one parts, 77 without the model (an unset or missing
snapshot that is not a repo id in the Hugging Face cache), 2 when a server did not come up.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GOLDEN = ("prose", "code", "cjk")
TOOLCALL = ("t1_define-box", "t3_rename-loader", "t5_test-step", "t2_explain-openai", "t6_usage-rotation")
SEED = 4242
PREFIX_LINE = re.compile(r"^prefix: (?:slot \d+ )?kind (\w+) restart (\d+) of (\d+)")


def prompts():
    """[(set, name, endpoint, body without the sampling fields)]"""
    out = []
    d = os.path.join(ROOT, "tests", "golden", "prompts")
    for n in GOLDEN:
        with open(os.path.join(d, n + ".txt"), encoding="utf-8") as f:
            out.append(("golden", n, "/v1/completions", {"prompt": f.read().rstrip("\n"), "ignore_eos": True}))
    d = os.path.join(ROOT, "tests", "golden", "toolcall")
    for n in TOOLCALL:
        with open(os.path.join(d, n + ".json"), encoding="utf-8") as f:
            sc = json.load(f)
        body = {"messages": sc["messages"], "chat_template_kwargs": {"enable_thinking": False}}
        if sc.get("tools"):
            body["tools"] = sc["tools"]
        out.append(("toolcall", n, "/v1/chat/completions", body))
    return out


def have_model(model):
    if not model:
        return False
    if os.path.isdir(model):
        return True
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
    return "/" in model and os.path.isdir(os.path.join(hub, "models--" + model.replace("/", "--")))


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Server:
    def __init__(self, a, name, flags):
        self.base = f"http://127.0.0.1:{a.port}"
        self.dir = os.path.join(a.out, name)
        os.makedirs(self.dir, exist_ok=True)
        cmd = [a.serve, a.model, "--port", str(a.port), "--parallel", a.parallel,
               "--max-num-seqs", str(a.max_num_seqs)] + a.flags + flags
        print("determinism: " + " ".join(cmd), flush=True)
        self.log_path = os.path.join(self.dir, "server.log")
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.up = False
        for _ in range(a.wait):
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self.base + "/v1/models", timeout=5):
                    self.up = True
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(1)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def reset(self):
        # 409 while the last request's turn is still closing (its answer is sent before the turn ends): wait it out
        req = urllib.request.Request(self.base + "/v1/control/reset", data=b"", method="POST")
        for _ in range(600):
            try:
                urllib.request.urlopen(req, timeout=300).read()
                return
            except urllib.error.HTTPError as e:
                if e.code != 409:
                    raise
                time.sleep(0.1)
        raise RuntimeError("the server never went idle for a reset")

    def prefix_kind(self, since):
        """The server's prefix line for the one request since byte `since` of its log: "cold", "restore 2048 of
        2769" (the server prints it once the request has finished), "" without a prefix cache."""
        self.log.flush()
        for _ in range(50):
            with open(self.log_path, "rb") as f:
                f.seek(since)
                for line in f.read().decode("utf-8", "replace").splitlines():
                    m = PREFIX_LINE.match(line)
                    if m:
                        return m.group(1).lower() if m.group(1).lower() == "cold" else \
                            f"{m.group(1).lower()} {m.group(2)} of {m.group(3)}"
            time.sleep(0.1)
        return ""

    def log_size(self):
        return os.path.getsize(self.log_path)

    def ask(self, p, sampled, max_tokens):
        st, name, ep, body = p
        b = dict(body, max_tokens=max_tokens, return_token_ids=True)
        if sampled:
            b.update(temperature=1.0, seed=SEED + sum(map(ord, name)))
        else:
            b["temperature"] = 0
        r = post(self.base + ep, b)
        c = r["choices"][0]
        text = c["text"] if "text" in c else (c.get("message") or {}).get("content") or ""
        return {"set": st, "name": name, "prompt_ids": r.get("prompt_token_ids") or [], "out_ids": c.get("token_ids") or [],
                "text": text, "finish_reason": c.get("finish_reason"), "system_fingerprint": r.get("system_fingerprint")}

    def together(self, group, sampled, max_tokens):
        """The group's requests sent at the same moment, their records in the group's order."""
        out = [None] * len(group)
        go = threading.Barrier(len(group))

        def one(i):
            go.wait()
            try:
                out[i] = self.ask(group[i], sampled, max_tokens)
            except (urllib.error.URLError, OSError, ValueError) as e:
                out[i] = {"set": group[i][0], "name": group[i][1], "error": str(e), "out_ids": None}

        ts = [threading.Thread(target=one, args=(i,)) for i in range(len(group))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return out


def write(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def part(a, b):
    """The first id where two outputs differ (the shorter's length when one is the other's start), None when equal."""
    if a is None or b is None:
        return 0
    n = min(len(a), len(b))
    i = next((i for i in range(n) if a[i] != b[i]), n)
    return None if i == n and len(a) == len(b) else i


def cell(label, recs, ref, hit=None, exception=False):
    """One line: holds n/n, or each request that parts from its reference and where. `hit`: the earlier prompt's id
    count by name - a request whose earlier prompt holds a multiple of 64 (the prompt pass's snapshot there) must also
    have restored something (its prefix line a restore or a continue), else it parts as "<name>@cold": a cache that
    restored nothing would hold trivially. `exception`: the one stated exception (a hit on the state decode wrote),
    printed but never failing the run."""
    bad = []
    for r in recs:
        p = part(ref[r["name"]], r["out_ids"])
        if p is not None:
            bad.append(f"{r['name']}@{p}")
        elif hit and hit[r["name"]] >= 64 and not r.get("prefix", "").startswith(("restore", "continue")):
            bad.append(f"{r['name']}@{r.get('prefix') or 'no prefix line'}")
    line = f"{label:<54} " + (f"holds {len(recs)}/{len(recs)}" if not bad else
                               f"{'parts (stated exception)' if exception else 'PARTS'} {len(bad)}/{len(recs)}: " +
                               " ".join(bad))
    print(line, flush=True)
    return {"cell": label, "n": len(recs), "parts": [] if exception else bad, "exception_parts": bad if exception else []}


def extend(p, answer=None):
    """The prompt a later request sends on top of `p`: p's own prompt and a new instruction - a completions text
    followed by "Continue." (with `answer`, p's answer text between them: the state decode wrote), a chat with one more
    user turn. The prefix cache restores p's prompt-end snapshot (or a 2,048-id block of it) for it."""
    st, name, ep, body = p
    if ep == "/v1/completions":
        return (st, name, ep, dict(body, prompt=body["prompt"] + (answer or "") + "\n\nContinue."))
    return (st, name, ep, dict(body, messages=body["messages"] + [{"role": "user", "content": "Continue."}]))


def matrix(srv, name, ps, a, sizes, cells, alone_of):
    for sampled in (False, True):
        kind = "sampled" if sampled else "greedy"
        alone, again = [], []
        ext_cold, ext_hit, ans_cold, ans_hit, ans_len = [], [], [], [], {}
        for p in ps:
            srv.reset()
            alone.append(srv.ask(p, sampled, a.max_tokens))
            srv.reset()
            again.append(srv.ask(p, sampled, a.max_tokens))
            srv.reset()
            ext_cold.append(srv.ask(extend(p), sampled, a.max_tokens))
            srv.reset()
            srv.ask(p, sampled, a.max_tokens)
            # the request-end store follows the answer: give it a moment, then the server log's prefix line says
            # what the later request restored
            time.sleep(1.0)
            at = srv.log_size()
            ext_hit.append(srv.ask(extend(p), sampled, a.max_tokens))
            ext_hit[-1]["prefix"] = srv.prefix_kind(at)
            if p[2] == "/v1/completions":   # a follow-up over the answer: restores the state decode wrote
                st, nm, ep, body = p
                p2 = (st, nm, ep, dict(body, prompt=body["prompt"] + "\n\n" + body["prompt"]))
                srv.reset()
                first = srv.ask(p2, sampled, a.max_tokens)
                ans_len[nm] = len(first["prompt_ids"])
                srv.reset()
                ans_cold.append(srv.ask(extend(p2, first["text"]), sampled, a.max_tokens))
                srv.reset()
                srv.ask(p2, sampled, a.max_tokens)
                time.sleep(1.0)
                at = srv.log_size()
                ans_hit.append(srv.ask(extend(p2, first["text"]), sampled, a.max_tokens))
                ans_hit[-1]["prefix"] = srv.prefix_kind(at)
        for arm, recs in (("alone", alone), ("again", again), ("ext.cold", ext_cold), ("ext.hit", ext_hit),
                          ("answer.cold", ans_cold), ("answer.hit", ans_hit)):
            write(os.path.join(srv.dir, f"{kind}.{arm}.jsonl"), recs)
        ref = {r["name"]: r["out_ids"] for r in alone}
        alone_of[(name, kind)] = ref
        cells.append(cell(f"{name} {kind}: alone again (cold, repeat)", again, ref))
        cells.append(cell(f"{name} {kind}: prefix cache hit on the prompt", ext_hit,
                          {r["name"]: r["out_ids"] for r in ext_cold},
                          hit={r["name"]: len(r["prompt_ids"]) for r in alone}))
        print("  restored: " + ", ".join(f"{r['name']} {r['prefix'] or '-'}" for r in ext_hit), flush=True)
        det = "--deterministic" in a.flags
        cells.append(cell(f"{name} {kind}: prefix cache hit inside an answer", ans_hit,
                          {r["name"]: r["out_ids"] for r in ans_cold},
                          hit=ans_len if det else None, exception=not det))
        print("  restored: " + ", ".join(f"{r['name']} {r['prefix'] or '-'}" for r in ans_hit), flush=True)
        for n in sizes:
            order = ps[n // 2:] + ps[:n // 2]   # another slot than alone for every prompt
            recs = []
            for g in range(0, len(order), n):
                srv.reset()
                recs += srv.together(order[g:g + n], sampled, a.max_tokens)
            write(os.path.join(srv.dir, f"{kind}.x{n}.jsonl"), recs)
            cells.append(cell(f"{name} {kind}: {n} at once vs alone", recs, ref))
        fps = {r.get("system_fingerprint") for r in alone + again}
        print(f"  system_fingerprint: {' '.join(sorted(map(str, fps)))}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve")
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", default="1")
    ap.add_argument("--max-num-seqs", type=int, default=0, help="default: 4 on one card, 8 on two")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--port", type=int, default=8031)
    ap.add_argument("--wait", type=int, default=900)
    ap.add_argument("flags", nargs="*", help="after --: further b70-serve flags for both servers")
    a = ap.parse_args()
    if not have_model(a.model):
        print(f"determinism: SKIP - no model at '{a.model}'")
        return 77
    if not a.max_num_seqs:
        a.max_num_seqs = 4 if a.parallel == "1" else 8
    os.makedirs(a.out, exist_ok=True)
    ps = prompts()
    # 8 at once beyond the slots waits in the queue (4 beyond the free slots): still eight sent together
    sizes = [n for n in (2, 4, 8) if n <= 2 * a.max_num_seqs]
    cells, alone_of, rc = [], {}, 0
    for name, flags in (("default", []), ("spec-off", ["--spec", "off"])):
        srv = Server(a, name, flags)
        try:
            if not srv.up:
                print(f"determinism: the {name} server did not come up; {srv.dir}/server.log")
                return 2
            matrix(srv, name, ps, a, sizes, cells, alone_of)
        finally:
            srv.stop()
    for mode in ("greedy", "sampled"):
        if ("spec-off", mode) in alone_of:
            ref = alone_of[("spec-off", mode)]
            recs = [{"name": n, "out_ids": ids} for n, ids in alone_of[("default", mode)].items()]
            cells.append(cell(f"{mode} alone: default proposer vs spec off", recs, ref))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"parallel": a.parallel, "max_num_seqs": a.max_num_seqs, "cells": cells}, f, indent=1)
    rc = 1 if any(c["parts"] for c in cells) else 0
    print("determinism: " + ("every cell holds" if rc == 0 else "some cells part (above)"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
