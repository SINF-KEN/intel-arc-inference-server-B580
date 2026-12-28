"""escape_check.py's verdicts, without a server.

    python3 tools/toolcall/test_escape_check.py     (pytest also collects it, where installed)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from escape_check import ELM, HTML, altered, judge, sessions  # noqa: E402


def edit(old: str, new: str) -> dict:
    return {"content": "", "tool_calls": [{"function": {"name": "edit", "arguments": json.dumps(
        {"filePath": "/work/x", "oldString": old, "newString": new})}}]}


def test_verdicts():
    tag = '<video src="reel.mp4" controls></video>'
    assert judge(HTML, edit(tag, tag.replace("controls", "controls muted")))[0]
    # the model copied what the template showed it: not in the file
    ok, why = judge(ELM, edit(altered("text <| String.fromInt"), "x"))
    assert not ok and "altered form" in why
    # the old text is right, the new one carries the altered form into the file
    ok, why = judge(ELM, edit("[ 1, 2, 3 ]", "text < | [ 1, 2, 3, 4 ]"))
    assert not ok and "newString" in why
    assert not judge(HTML, {"content": "Done.", "tool_calls": []})[0]
    assert not judge(HTML, edit("<p>", "x"))[0] or HTML.count("<p>") == 1
    assert not judge(HTML, edit("nowhere", "x"))[0]


def test_sessions_end_before_the_edit():
    got = list(sessions())
    assert [g[0] for g in got] == ["video-result", "video-user", "pipe-result", "pipe-user"]
    for name, path, text, messages in got:
        assert altered(text) != text
        last = messages[-1]
        assert last["role"] == ("tool" if name.endswith("result") else "user") and text in last["content"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"ok  {n}")
    print(f"{len(tests)} tests passed")
