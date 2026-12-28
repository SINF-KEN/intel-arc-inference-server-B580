#!/usr/bin/env python3
"""Build the tool-call acceptance set (gate A4).

    make_set.py [--lang en|de] <snapshot> <out dir>
    make_set.py --from <existing set dir> <snapshot> <out dir> [--kwargs JSON]
                                          (same conversations, re-tokenised)

36 multi-turn agentic-coding conversations, six templates times six real files
of this repository, each ending where the assistant's next turn is a tool call.
The checkpoint's own chat template renders them (tools from tools.json,
enable_thinking=False). Writes <name>.json (messages, tools, what the next call
is expected to be), <name>.ids (space-separated) and manifest.json (name, id
count, SHA-256 of the .ids file). A scenario outside 800 to 3000 ids is refused;
tool results are shortened until it fits.

The repository is read from this script's tree (/ws in the reference
container); the prompts call it /work. Run inside the reference container
(tools/oracle/run_in_container.sh) so the tokenizer is the pinned one.

--from with another model's checkpoint (Flash-Next) renders the SAME
conversations with that checkpoint's template and tokenizer. `--kwargs JSON` passes
template variables (chat_template_kwargs) to every render and records them in each
<name>.json as "chat_template_kwargs" (serve_client.py sends them with the request).
Models whose server render is of KEY-SORTED messages and tools (b70-serve holds a request in
nlohmann::json, whose objects are sorted) render from key-sorted objects, so the server's
render of the same request is these ids.

Muse Glimmer 1.5 (--from): its template writes the day's date into the system turn, so pass
`--kwargs '{"current_date": "YYYY-MM-DD"}'` - the set then holds the same ids on any day and the
server renders the same prompt from the recorded kwargs. The template has no thinking switch:
every prompt ends in "<|start|>assistant" and the model names its recipient; `reasoning_effort`
(low | medium | high | xhigh) in the kwargs sets how much it reasons first.

--lang de (Kolibri-1's German A4-style set): the same six templates over the same
six files with the system prompt and the user turns in German (the DE table below); the tool
results stay what the tools print. Kolibri-1 (model_type kolibri1) renders from KEY-SORTED
messages and tools (b70-serve's nlohmann::json), with enable_thinking=False (its
template's prompt then ends in "<think>\n\n</think>\n\n": the reply is the call). Each
<name>.json records "lang".
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
WORK = "/work"
MIN_IDS, MAX_IDS = 800, 3000
# --from re-renders the SAME conversations: another tokenizer may need more or fewer ids for them; the conversations
# are unchanged.
MAX_IDS_FROM: dict = {"inkling2_loop": 3200, "muse_glimmer": 4096}   # Inkling 2 Mini and Muse Glimmer 1.5 templates add a few more ids
MIN_IDS_FROM: dict = {}

FILES = [
    "src/runtime/prefill/linear_l0.cc",
    "src/runtime/prefill/step.cc",
    "src/loader/loader.cc",
    "src/server/openai.cc",
    "tools/rotate/rotation.py",
    "tools/box.sh",
]

SYSTEM_EN = """You are a coding agent working in a local checkout of b70-inference-server, an LLM inference engine for the Intel Arc Pro B70 written in C++ with Level Zero kernels, plus Python and shell tooling. The repository is at /work.

You help the user with software engineering tasks: finding code, explaining it, editing it and running builds and tests. Use the tools you are given to inspect the repository; never guess the contents of a file you have not read. Prefer grep and glob to locate code, read to look at it, edit to change it (the oldString must match the file exactly, including indentation) and bash to run commands.

Guidelines:
- Be concise. Do not explain what you are about to do at length; act.
- Make one tool call at a time and wait for its result.
- Keep edits minimal and in the style of the surrounding code.
- Paths passed to tools are absolute and start with /work.
- The C++ tree builds with CMake into /work/build; tests are ctest targets named after their source file (for example tests/prefill/dequant_test.cc is dequant_test). The Python tools run with python3 and their tests with python3 -m pytest.
- Do not commit, push or change git state unless the user asks."""
SYSTEM = SYSTEM_EN   # the name the set and its tests always used

# the German set's text (KL4). The English strings are the original set's, unchanged.
SYSTEM_DE = """Du bist ein Coding-Agent und arbeitest in einem lokalen Checkout von b70-inference-server, einer LLM-Inferenz-Engine für die Intel Arc Pro B70, geschrieben in C++ mit Level-Zero-Kernels, dazu Werkzeuge in Python und Shell. Das Repository liegt unter /work.

Du hilfst bei Aufgaben der Softwareentwicklung: Code finden, ihn erklären, ihn ändern sowie Builds und Tests ausführen. Nutze die Werkzeuge, die dir zur Verfügung stehen, um das Repository zu untersuchen; rate niemals den Inhalt einer Datei, die du nicht gelesen hast. Suche Code bevorzugt mit grep und glob, lies ihn mit read, ändere ihn mit edit (der oldString muss exakt mit der Datei übereinstimmen, einschließlich der Einrückung) und führe Befehle mit bash aus.

Richtlinien:
- Fasse dich kurz. Erkläre nicht lang und breit, was du vorhast; handle.
- Rufe jeweils nur ein Werkzeug auf und warte auf sein Ergebnis.
- Halte Änderungen minimal und im Stil des umgebenden Codes.
- Pfade, die du an Werkzeuge übergibst, sind absolut und beginnen mit /work.
- Der C++-Baum wird mit CMake nach /work/build gebaut; Tests sind ctest-Ziele, benannt nach ihrer Quelldatei (zum Beispiel ist tests/prefill/dequant_test.cc der Test dequant_test). Die Python-Werkzeuge laufen mit python3, ihre Tests mit python3 -m pytest.
- Committe, pushe oder ändere den Git-Zustand nur, wenn du ausdrücklich darum gebeten wirst."""

TEXT = {
    "en": {
        "system": SYSTEM_EN,
        "t1": "Find where `{fn}` is defined.",
        "t2": "Explain `{fn}` in {base}.",
        "t3": "Rename `{local}` to `{new}` in {path}, only the one defined on line {ll}.",
        "t4_comment": ("The comment above `{target}` in {path} (lines {c0} to {c1}) is too long for what it "
                       "says. Replace it with a single-line comment that keeps the essential point."),
        "t4_none": ("`{target}` in {path} (line {c0}) has no comment. Add a short comment above it saying "
                    "what it validates and what it throws."),
        "t4_docstring": ("Fix the docstring of `{target}` in {path} (line {c0}): it does not say what the "
                         "function returns. Rewrite it as a summary line followed by a sentence about the "
                         "return value."),
        "t5": "I just changed {path}. Run the tests for this file.",
        "t6": "Where is `{sym}` used?",
    },
    "de": {
        "system": SYSTEM_DE,
        "t1": "Finde heraus, wo `{fn}` definiert ist.",
        "t2": "Erkläre `{fn}` in {base}.",
        "t3": "Benenne `{local}` in {path} in `{new}` um, nur die Variable, die in Zeile {ll} definiert wird.",
        "t4_comment": ("Der Kommentar über `{target}` in {path} (Zeilen {c0} bis {c1}) ist zu lang für das, "
                       "was er sagt. Ersetze ihn durch einen einzeiligen Kommentar, der den wesentlichen "
                       "Punkt behält."),
        "t4_none": ("`{target}` in {path} (Zeile {c0}) hat keinen Kommentar. Füge darüber einen kurzen "
                    "Kommentar hinzu, der sagt, was die Funktion prüft und was sie wirft."),
        "t4_docstring": ("Korrigiere den Docstring von `{target}` in {path} (Zeile {c0}): Er sagt nicht, was "
                         "die Funktion zurückgibt. Schreibe ihn als Zusammenfassungszeile, gefolgt von einem "
                         "Satz über den Rückgabewert."),
        "t5": "Ich habe gerade {path} geändert. Führe die Tests für diese Datei aus.",
        "t6": "Wo wird `{sym}` verwendet?",
    },
}

FUNC_RE = {
    "cc": re.compile(r"^(?!\s)(?!return\b|if\b|namespace\b|using\b|static_assert\b)"
                     r"(?:[\w:<>,*&]+\s+)+[*&]?(\w+)\([^;]*$", re.M),
    "py": re.compile(r"^def (\w+)\(", re.M),
    "sh": re.compile(r"^(\w+)\(\) \{", re.M),
}
LOCAL_RE = {
    "cc": re.compile(r"^[ \t]+const [^=;()\n]*?\b(\w{3,}) = ", re.M),
    "py": re.compile(r"^[ \t]+(\w{3,}) = ", re.M),
    "sh": re.compile(r"^(\w{3,})=", re.M),
}
SKIP_FUNCS = {"require"}   # the per-file error helper; defined identically in several files
SCAN_DIRS = ("src", "tools", "tests")
SCAN_EXT = (".cc", ".h", ".py", ".sh", ".cl")
SCAN_SKIP = ("tests/golden", "tools/toolcall")   # generated data must not feed back into the set


def lang(path: str) -> str:
    return {".cc": "cc", ".py": "py", ".sh": "sh"}[os.path.splitext(path)[1]]


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def functions(path: str, text: str) -> list[tuple[str, int]]:
    out, seen = [], set()
    for m in FUNC_RE[lang(path)].finditer(text):
        n = m.group(1)
        if n in SKIP_FUNCS or n in seen:
            continue
        seen.add(n)
        out.append((n, line_of(text, m.start())))
    return out


def first_local(path: str, text: str) -> tuple[str, int]:
    m = LOCAL_RE[lang(path)].search(text)
    if not m:
        sys.exit(f"FATAL: no local in {path}")
    return m.group(1), line_of(text, m.start(1))


def comment_target(path: str, text: str):
    """-> (kind, target name, first line, last line) of a multi-line comment
    block directly above a definition; for Python, a function's docstring."""
    lines = text.split("\n")
    if lang(path) == "py":
        for i, ln in enumerate(lines):
            m = re.match(r"^def (\w+)\(", ln)
            if m and i + 1 < len(lines) and lines[i + 1].strip().startswith('"""'):
                j = i + 1
                if not (lines[j].strip().endswith('"""') and len(lines[j].strip()) > 3):
                    while not lines[j].rstrip().endswith('"""') or j == i + 1:
                        j += 1
                return ("docstring", m.group(1), i + 2, j + 1)
        sys.exit(f"FATAL: no docstring in {path}")
    mark = "//" if lang(path) == "cc" else "#"
    for i, ln in enumerate(lines):
        if i < 2 or not ln.strip() or ln.lstrip().startswith(mark):
            continue
        j = i
        while j > 0 and lines[j - 1].lstrip().startswith(mark) and not lines[j - 1].startswith("#!"):
            j -= 1
        if 2 <= i - j <= 6:   # long blocks would not fit an edit in 192 new tokens
            m = re.search(r"\b(\w+)\s*(?:\(|=)", ln)
            if m:
                return ("comment", m.group(1), j + 1, i)
    # No multi-line comment in the file (src/server/openai.cc has none): ask for
    # one to be added above the first function after the anonymous namespace.
    for i, ln in enumerate(lines):
        if ln.startswith("}  // namespace"):
            for n, k in functions(path, text):
                if k > i + 1:
                    return ("none", n, k, k)
    sys.exit(f"FATAL: no comment block in {path}")


def scan_repo() -> list[tuple[str, int, str]]:
    out = []
    for d in SCAN_DIRS:
        for dp, dns, fns in os.walk(os.path.join(ROOT, d)):
            dns.sort()
            rel_dir = os.path.relpath(dp, ROOT)
            if rel_dir.startswith(SCAN_SKIP):
                dns[:] = []
                continue
            for fn in sorted(fns):
                if not fn.endswith(SCAN_EXT):
                    continue
                rel = os.path.join(rel_dir, fn)
                with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as f:
                    for k, ln in enumerate(f.read().split("\n"), 1):
                        out.append((rel, k, ln))
    return out


def hits(corpus, sym: str):
    r = re.compile(rf"\b{re.escape(sym)}\b")
    return [(p, k, ln) for p, k, ln in corpus if r.search(ln)]


def read_result(text: str, offset: int, limit: int) -> str:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    sel = lines[offset - 1: offset - 1 + limit]
    body = "\n".join(f"{offset + i:05d}| {ln}" for i, ln in enumerate(sel))
    end = offset - 1 + len(sel)
    tail = (f"\n\n(File has more lines. Use 'offset' parameter to read beyond line {end})"
            if end < len(lines) else f"\n\n(End of file - total {len(lines)} lines)")
    return f"<file>\n{body}{tail}\n</file>"


def call(i: int, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": f"call_{i}", "type": "function",
                            "function": {"name": name, "arguments": args}}]}


def tool(i: int, content: str) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": content}


def scenarios(corpus, lang: str = "en"):
    """Yield (name, expect, builder(limit) -> messages, sizable). `lang` picks TEXT's table."""
    T = TEXT[lang]
    for rel in FILES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            text = f.read()
        slug = os.path.splitext(os.path.basename(rel))[0]
        path = f"{WORK}/{rel}"
        funcs = functions(rel, text)
        if not funcs:
            sys.exit(f"FATAL: no function in {rel}")
        fn, fn_line = funcs[0]
        # a usage question wants a distinctive name: short ones (`at`) hit prose
        used = [(n, k) for n, k in funcs if len(n) >= 5 and len(hits(corpus, n)) >= 3]
        sym = next((n for n, _ in used if n != fn), used[0][0] if used else fn)
        local, local_line = first_local(rel, text)
        ckind, ctarget, c0, c1 = comment_target(rel, text)
        sys_msg = {"role": "system", "content": T["system"]}

        # 1: find a definition; no history.
        yield (f"t1_define-{slug}", "grep", lambda lim, fn=fn: [
            sys_msg, {"role": "user", "content": T["t1"].format(fn=fn)}], False)

        # 2: explain a function; glob gave the path.
        def b2(lim, fn=fn, rel=rel, path=path):
            base = os.path.basename(rel)
            return [sys_msg,
                    {"role": "user", "content": T["t2"].format(fn=fn, base=base)},
                    call(1, "glob", {"pattern": f"**/{base}", "path": WORK}), tool(1, path)]
        yield (f"t2_explain-{slug}", "read", b2, False)

        # 3: rename a local; a read of the file around it.
        new = f"{local}_val"

        def b3(lim, local=local, new=new, path=path, text=text, ll=local_line):
            off = max(1, ll - 20)
            return [sys_msg,
                    {"role": "user", "content": T["t3"].format(local=local, new=new, path=path, ll=ll)},
                    call(1, "read", {"filePath": path, "offset": off, "limit": lim}),
                    tool(1, read_result(text, off, lim))]
        yield (f"t3_rename-{slug}", "edit", b3, True)

        # 4: fix a multi-line comment (Python: a docstring); a read of the file.
        task = T["t4_" + ("docstring" if ckind not in ("comment", "none") else ckind)].format(
            target=ctarget, path=path, c0=c0, c1=c1)

        def b4(lim, task=task, path=path, text=text, c0=c0):
            off = max(1, c0 - 10)
            return [sys_msg, {"role": "user", "content": task},
                    call(1, "read", {"filePath": path, "offset": off, "limit": lim}),
                    tool(1, read_result(text, off, lim))]
        yield (f"t4_comment-{slug}", "edit", b4, True)

        # 5: run the tests; a read of the file from the top.
        def b5(lim, path=path, text=text):
            return [sys_msg,
                    {"role": "user", "content": T["t5"].format(path=path)},
                    call(1, "read", {"filePath": path, "limit": lim}),
                    tool(1, read_result(text, 1, lim))]
        yield (f"t5_test-{slug}", "bash", b5, True)

        # 6: where is a symbol used; grep gave three hits.
        hs = hits(corpus, sym)
        shown = "\n".join(f"{WORK}/{p}:{k}: {ln.strip()}" for p, k, ln in hs[:3])
        more = f"\n\n(Showing 3 of {len(hs)} matches)" if len(hs) > 3 else ""

        def b6(lim, sym=sym, shown=shown, more=more, n=min(3, len(hs))):
            return [sys_msg,
                    {"role": "user", "content": T["t6"].format(sym=sym)},
                    call(1, "grep", {"pattern": rf"\b{sym}\b", "path": WORK}),
                    tool(1, f"Found {n} matches\n{shown}{more}")]
        yield (f"t6_usage-{slug}", "read", b6, False)


def load_tokenizer(snap: str):
    """AutoTokenizer on the snapshot. A checkpoint whose config.json names remote code
    (`auto_map`) needs trust_remote_code just to read its config;
    the tokenizer itself is tokenizer.json either way. Qwen3.8 loads exactly as before."""
    from transformers import AutoTokenizer
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    remote = "auto_map" in cfg
    return AutoTokenizer.from_pretrained(snap, trust_remote_code=True) if remote \
        else AutoTokenizer.from_pretrained(snap)


# Models whose server render is of key-sorted objects (their template tests are recorded that way).
SORTED_MODELS = ("kolibri1",)
def model_type(snap: str) -> str:
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        return json.load(f).get("model_type", "")


def retokenise(snap: str, src: str, out: str, kwargs: dict | None = None, tok=None,
               mtype: str | None = None) -> None:
    """--from: the SAME conversations as an existing set (its <name>.json: messages and
    tools as rendered then), re-rendered with another checkpoint's template and tokenizer.
    Rescanning the repository would change the conversations with the tree. `kwargs`: the
    template variables; `tok` / `mtype` for the tests."""
    mtype = model_type(snap) if mtype is None else mtype
    sort = mtype in SORTED_MODELS
    if kwargs is None:
        kwargs = {}
    tok = load_tokenizer(snap) if tok is None else tok
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(src, "manifest.json"), encoding="utf-8") as f:
        names = [m["name"] for m in json.load(f)]
    manifest, same = [], 0
    for name in names:
        with open(os.path.join(src, f"{name}.json"), encoding="utf-8") as f:
            sc = json.load(f)
        msgs, tools = sc["messages"], sc["tools"]
        if sort:   # the server's (nlohmann::json) key order
            msgs, tools = json.loads(json.dumps([msgs, tools], sort_keys=True))
        r = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True,
                                    enable_thinking=sc.get("enable_thinking", False), tokenize=True,
                                    **kwargs)
        ids = [int(x) for x in (r["input_ids"] if hasattr(r, "keys") else r)]
        lo, hi = MIN_IDS_FROM.get(mtype, MIN_IDS), MAX_IDS_FROM.get(mtype, MAX_IDS)
        if not lo <= len(ids) <= hi:
            sys.exit(f"FATAL: {name} renders to {len(ids)} ids, outside {lo} to {hi}")
        text = " ".join(map(str, ids)) + "\n"
        with open(os.path.join(src, f"{name}.ids"), encoding="utf-8") as f:
            same += f.read() == text
        if kwargs:
            sc = dict(sc, chat_template_kwargs=kwargs)
        with open(os.path.join(out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(sc, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with open(os.path.join(out, f"{name}.ids"), "w", encoding="utf-8") as f:
            f.write(text)
        manifest.append({"name": name, "ids": len(ids),
                         "sha256": hashlib.sha256(text.encode()).hexdigest()})
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    print(f"{len(manifest)} scenarios from {src} -> {out}; ids identical to the source set's: "
          f"{same}/{len(manifest)}" + (f"; template kwargs {json.dumps(kwargs, sort_keys=True)}" if kwargs else ""))


def build_set(snap: str, out: str, lang: str = "en", tok=None, mtype: str | None = None,
              corpus=None) -> list[dict]:
    """The set from this tree: TEXT[lang]'s conversations rendered with the snapshot's template
    (enable_thinking False; key-sorted for SORTED_MODELS). `tok` / `mtype` / `corpus` for the
    tests. Returns the manifest."""
    tok = load_tokenizer(snap) if tok is None else tok
    mtype = model_type(snap) if mtype is None else mtype
    with open(os.path.join(HERE, "tools.json"), encoding="utf-8") as f:
        tools = json.load(f)

    def render(msgs) -> list[int]:
        m, t = msgs, tools
        if mtype in SORTED_MODELS:
            m, t = json.loads(json.dumps([msgs, tools], sort_keys=True))
        r = tok.apply_chat_template(m, tools=t, add_generation_prompt=True,
                                    enable_thinking=False, tokenize=True)
        if hasattr(r, "keys"):          # transformers 5 returns a BatchEncoding
            r = r["input_ids"]
        return [int(x) for x in r]

    os.makedirs(out, exist_ok=True)
    corpus = scan_repo() if corpus is None else corpus
    manifest = []
    print("| scenario | expect | ids |\n|---|---|---:|")
    for name, expect, build, sizable in scenarios(corpus, lang):
        lim = 160
        msgs = build(lim)
        ids = render(msgs)
        while sizable and len(ids) > MAX_IDS and lim > 10:
            lim -= 10
            msgs = build(lim)
            ids = render(msgs)
        if not MIN_IDS <= len(ids) <= MAX_IDS:
            sys.exit(f"FATAL: {name} renders to {len(ids)} ids, outside {MIN_IDS} to {MAX_IDS}")
        text = " ".join(map(str, ids)) + "\n"
        rec = {"name": name, "expect": expect, "enable_thinking": False, "messages": msgs, "tools": tools}
        if lang != "en":
            rec["lang"] = lang
        with open(os.path.join(out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
            f.write("\n")
        with open(os.path.join(out, f"{name}.ids"), "w", encoding="utf-8") as f:
            f.write(text)
        manifest.append({"name": name, "ids": len(ids),
                         "sha256": hashlib.sha256(text.encode()).hexdigest()})
        print(f"| {name} | {expect} | {len(ids)} |", flush=True)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    n = [m["ids"] for m in manifest]
    print(f"\n{len(manifest)} scenarios ({lang}), ids min {min(n)} max {max(n)} total {sum(n)}")
    return manifest


def main() -> None:
    if len(sys.argv) in (5, 7) and sys.argv[1] == "--from":
        kwargs = None
        if len(sys.argv) == 7:
            if sys.argv[5] != "--kwargs":
                sys.exit(__doc__)
            kwargs = json.loads(sys.argv[6])
            if not isinstance(kwargs, dict):
                sys.exit("--kwargs expects a JSON object")
        retokenise(sys.argv[3], sys.argv[2], sys.argv[4], kwargs)
        return
    args = sys.argv[1:]
    lang = "en"
    if args[:1] == ["--lang"]:
        if len(args) < 2 or args[1] not in TEXT:
            sys.exit(f"--lang expects one of {', '.join(sorted(TEXT))}")
        lang, args = args[1], args[2:]
    if len(args) != 2:
        sys.exit(__doc__)
    build_set(args[0], args[1], lang)


if __name__ == "__main__":
    main()
