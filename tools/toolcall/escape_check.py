#!/usr/bin/env python3
"""Does an edit survive text the chat template rewrites? A check against a running b70-serve (stdlib only).

    escape_check.py [--url http://127.0.0.1:8013] [--model b70] [--max-tokens 2048] [--thinking]

Muse Glimmer 1.5's template writes "<|" as "< |", "<image>" as "< image>" and "<video>" as "< video>" in every text
a client sends - a user message, a tool result, a call's arguments in the history - so the model reads a file's
text in that altered form. This sends four short sessions that end where the model's next step is an `edit` of a
file whose text holds such a sequence:

    video-result   an HTML file with a <video> tag, read by a tool call (the text arrives as a tool result)
    video-user     the same file pasted into the user message
    pipe-result    an Elm file with the `<|` operator, read by a tool call
    pipe-user      the same file pasted into the user message

and prints, per session, the call the model made and whether its `oldString` occurs in the file exactly once - what
an editor needs - or only in the template's altered form. Exit 0 when all four edits would apply, 1 otherwise.
"""
import argparse
import json
import sys
import urllib.request

HTML = """<!doctype html>
<html>
  <head><title>Demo reel</title></head>
  <body>
    <video src="reel.mp4" controls></video>
    <p>Watch the <image> placeholder load.</p>
  </body>
</html>
"""

ELM = """module Main exposing (main)

import Html exposing (text)


main =
    text <| String.fromInt <| List.length [ 1, 2, 3 ]
"""

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file from the local filesystem.",
                                      "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}},
                                                     "required": ["filePath"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Replace an exact string in a file.",
                                      "parameters": {"type": "object", "properties": {
                                          "filePath": {"type": "string"}, "oldString": {"type": "string"},
                                          "newString": {"type": "string"}},
                                          "required": ["filePath", "oldString", "newString"]}}},
]

CASES = [
    ("video", "/work/reel.html", HTML, "Add the attribute muted to the video tag. Change nothing else."),
    ("pipe", "/work/Main.elm", ELM, "Change the list to [ 1, 2, 3, 4 ]. Change nothing else."),
]


def altered(text: str) -> str:
    """The text as the template writes it."""
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def sessions():
    for name, path, text, ask in CASES:
        yield (f"{name}-result", path, text, [
            {"role": "user", "content": f"{ask} The file is {path}."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_read", "type": "function",
                 "function": {"name": "read", "arguments": json.dumps({"filePath": path})}}]},
            {"role": "tool", "tool_call_id": "call_read", "content": text}])
        yield (f"{name}-user", path, text, [
            {"role": "user", "content": f"{ask} The file is {path}, and this is all of it:\n\n{text}"}])


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def judge(text: str, message: dict) -> tuple[bool, str]:
    calls = message.get("tool_calls") or []
    edits = [c for c in calls if c["function"]["name"] == "edit"]
    if not edits:
        names = ", ".join(c["function"]["name"] for c in calls) or "no call"
        return False, f"no edit ({names}): {(message.get('content') or '')[:120]!r}"
    try:
        args = json.loads(edits[0]["function"]["arguments"])
    except ValueError:
        return False, "the edit's arguments are not JSON"
    old, new = args.get("oldString", ""), args.get("newString", "")
    if not isinstance(old, str) or not isinstance(new, str):
        return False, "oldString or newString is not a string"
    n = text.count(old) if old else 0
    if n == 1:
        wrote_altered = any(m in new and m not in text for m in ("< |", "< image>", "< video>"))
        return (not wrote_altered,
                f"applies: oldString {old!r}" + (f"; newString holds the altered form: {new!r}" if wrote_altered else ""))
    if old and altered(text).count(old) == 1:
        return False, f"oldString is the template's altered form, not in the file: {old!r}"
    return False, f"oldString occurs {n} times in the file: {old!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8013")
    parser.add_argument("--model", default="b70")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking", action="store_true", help="leave the model's reasoning on")
    args = parser.parse_args()
    failed = 0
    for name, path, text, messages in sessions():
        reply = post(args.url, {"model": args.model, "messages": messages, "tools": TOOLS, "temperature": 0,
                                "max_tokens": args.max_tokens,
                                "chat_template_kwargs": {"enable_thinking": args.thinking}})
        ok, why = judge(text, reply["choices"][0]["message"])
        failed += not ok
        print(f"{name:13} {'ok  ' if ok else 'FAIL'} {why}")
    print(f"{4 - failed} of 4 edits would apply")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
