#!/usr/bin/env python3
"""Reference renders and ids of Muse Glimmer 1.5's tokenizer and chat template.

    dump_muse15.py <muse-snapshot-dir>

Writes tests/tokenizer/muse15_tokenizer.json, which muse15_tokenizer_test compares against the engine's
Rust tokenizers + minja renderer (id count, special tag ids, text set, corpus FNV-1a digests, golden
prompts, and every template case in muse15_template_cases.json).
"""
import hashlib
import json
import os
import sys

import tokenizers
import transformers
from transformers import AutoTokenizer

snapshot = sys.argv[1]
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "tokenizer")
prompts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "golden", "prompts")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


spec = json.load(open(os.path.join(here, "muse15_template_cases.json"), encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(snapshot)
raw = tokenizers.Tokenizer.from_file(os.path.join(snapshot, "tokenizer.json"))


def case_inputs(case):
    tools = None if case["tools"] is None else [spec["tools"][n] for n in case["tools"]]
    msgs, tools = json.loads(json.dumps([case["messages"], tools], sort_keys=True))
    return msgs, tools


renders = []
for case in spec["cases"]:
    if "error" in case:
        continue
    msgs, tools = case_inputs(case)
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **case["kwargs"])
    ids = raw.encode(text, add_special_tokens=False).ids
    renders.append({"case": case["name"], "ids": list(ids)})

texts = [
    "Hello, world!",
    "int main(int argc, char** argv) {\n    return argc > 1 ? 0 : 1;\n}\n",
    "def f(x):\n\treturn [i ** 2 for i in range(x)]  # squares\n",
    "  leading spaces, trailing spaces   ",
    "tabs\tand\nnewlines\r\nand CRLF\r\n",
    "Numbers: 1234567 3.14159 -42 0xB70 1,000,000 2026-04-01 12:30",
    "emoji 😀 👩🏽‍💻 🇩🇪 🏳️‍🌈",
    "Привет, мир! 今天 東京 안녕하세요 مرحبا",
    "<|begin_of_text|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>ok<|eom|>"
    "<|start|>assistant to=user<|message|>Hi!<|eot|>",
    "<|image_start|><|patch|><|image_end|>",
    "a" * 300,
    "\n\n\n   \n\t\t  ",
    "",
]
for p in ("prose.txt", "code.txt", "cjk.txt"):
    texts.append(open(os.path.join(prompts_dir, p), encoding="utf-8").read())

cases = []
for t in texts:
    ids = raw.encode(t, add_special_tokens=False).ids
    cases.append({
        "text": t,
        "ids": ids,
        "ids_special": raw.encode(t, add_special_tokens=True).ids,
        "decoded": raw.decode(ids, skip_special_tokens=False),
        "decoded_skip": raw.decode(ids, skip_special_tokens=True),
    })


def fnv1a64(data, h=0xcbf29ce484222325):
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


corpus = open(os.path.join(here, "corpus.txt"), encoding="utf-8", newline="").read().split("\n")
if corpus and corpus[-1] == "":
    corpus.pop()
chunks = []
cstep = (len(corpus) + 9) // 10
for b in range(0, len(corpus), cstep):
    he, hd, n = 0xcbf29ce484222325, 0xcbf29ce484222325, 0
    for line in corpus[b:b + cstep]:
        ids = raw.encode(line, add_special_tokens=False).ids
        n += len(ids)
        he = fnv1a64(b"".join(i.to_bytes(4, "little") for i in ids) + b"\xff\xff\xff\xff", he)
        hd = fnv1a64(raw.decode(ids, skip_special_tokens=False).encode("utf-8") + b"\x00", hd)
    chunks.append({"first": b, "lines": len(corpus[b:b + cstep]), "ids": n,
                   "encode_fnv1a64": f"{he:016x}", "decode_fnv1a64": f"{hd:016x}"})

tags = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|finetune_right_pad|>",
        "<|start|>", "<|message|>", "<|image_start|>", "<|image_end|>", "<|patch|>"]
facts = {
    "comment": "tools/tokenizer/dump_muse15.py; muse15_tokenizer_test checks the engine's tokenizer against it",
    "tokenizer_json_sha256": sha256(os.path.join(snapshot, "tokenizer.json")),
    "chat_template_sha256": sha256(os.path.join(snapshot, "chat_template.jinja")),
    "transformers": transformers.__version__,
    "tokenizers": tokenizers.__version__,
    "vocab_size_with_added": raw.get_vocab_size(with_added_tokens=True),
    "bos_id": tok.bos_token_id,
    "eos_id": tok.eos_token_id,
    "tag_ids": {t: raw.token_to_id(t) for t in tags},
    "cases": cases,
    "corpus_chunks": chunks,
    "renders": renders,
}
open(os.path.join(here, "muse15_tokenizer.json"), "w", encoding="utf-8", newline="\n").write(
    json.dumps(facts, ensure_ascii=False, indent=1) + "\n")
print(f"muse15_tokenizer.json: {len(cases)} cases, corpus {len(corpus)} lines in {len(chunks)} chunks, "
      f"{len(renders)} renders, {facts['vocab_size_with_added']} ids, bos {facts['bos_id']}, eos {facts['eos_id']}")
