"""Tests for served_bench.py's timing, loop check and table on canned responses (no server).

    python3 tools/bench/test_served_bench.py
"""
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import served_bench  # noqa: E402
from served_bench import (MIN_TIMED_IDS, REPEAT_LIMIT, answer_tps, decode_tps, load_prompts,  # noqa: E402
                          repeated_share, request_body, server_record_tps, stream_times, summary, table)

# One run's records as the client writes them: two code and one prose request, a looped prose answer, a record of
# another set it ignores (other clients' files carry one), a failed request, a looped tool call, three tool calls and
# two tool-call answers too short to time.
RECORDS = [
    {"set": "code", "name": "code-lru", "gen_tps": 120.0, "repeated": 0.12},
    {"set": "code", "name": "code-cli", "gen_tps": 150.0},
    {"set": "prose", "name": "prose-story", "gen_tps": 98.502},
    {"set": "prose", "name": "prose-essay", "gen_tps": 520.0, "repeated": 0.87},
    {"set": "golden", "name": "cjk", "gen_tps": 94.547},
    {"set": "toolcall", "name": "t1_define-box", "gen_tps": 114.601},
    {"set": "toolcall", "name": "t2_explain-box", "gen_tps": None},
    {"set": "toolcall", "name": "t3_rename-box", "gen_tps": 199.017},
    {"set": "toolcall", "name": "t4_comment-box", "gen_tps": 135.0},
    {"set": "toolcall", "name": "t5_test-box", "gen_tps": 479.0, "repeated": 0.31},
    {"set": "toolcall", "name": "t6_done-box", "completion_tokens": MIN_TIMED_IDS - 1, "gen_tps": 900.0},
    {"set": "toolcall", "name": "t7_stop-box", "completion_tokens": 1, "gen_tps": None},
    {"set": "toolcall", "name": "t8_read-box", "completion_tokens": MIN_TIMED_IDS, "gen_tps": 135.0},
]

# A greedy continuation of a raw prose prompt that loops: one sentence for all 256 ids.
LOOP = "\n" + "The morning sun crept over the rooftops, and the harbour came alive with the sound of seagulls and " \
    "the creaking of ropes.\n" * 8 + "The morning sun crept over the"
PARAGRAPH = ("The harbour at dawn was quiet enough to hear the ropes creak against the bollards. Gulls traded places "
             "on the breakwater while the ferry warmed its engines, and a fisherman in a yellow coat counted crates "
             "on the quay, losing his place twice and starting again with a patient sigh. By seven the market would "
             "be loud again: the fishmongers calling their prices, the café on the corner rattling its shutters, the "
             "first tourists asking the way to the old fort. For now there was only the slap of water against the "
             "hulls and the smell of diesel and salt, and the keeper of the harbour office unlocking his door.")


def frame(obj):
    return ("data: " + json.dumps(obj) + "\n").encode()


class Table(unittest.TestCase):
    def test_canned_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "requests.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in RECORDS)
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        s = summary(recs)
        code = (120.0 * 150.0) ** 0.5
        self.assertTrue(math.isclose(s["code"][0], code))
        self.assertTrue(math.isclose(s["prose"][0], 98.502))
        self.assertEqual(s["prose"][1:], (98.502, 98.502, 1))
        gm = (114.601 * 199.017 * 135.0 * 135.0) ** (1 / 4)
        self.assertTrue(math.isclose(s["toolcall"][0], gm))
        self.assertEqual(s["toolcall"][1:], (114.601, 199.017, 4))
        self.assertEqual(s["looped"], {"code": 0, "prose": 1, "toolcall": 1})
        self.assertEqual(s["short"], {"code": 0, "prose": 0, "toolcall": 2})
        self.assertEqual(table(recs).splitlines()[-3:], [
            f"| {code:.1f} (120.0-150.0, 2 requests) | 98.5 (98.5-98.5, 1 requests) "
            f"| {gm:.1f} (114.6-199.0, 4 requests) |",
            "left out as loops: code 0, prose 1, toolcall 1",
            f"left out as too short to time (under {MIN_TIMED_IDS} ids): code 0, prose 0, toolcall 2"])

    def test_missing_parts(self):
        self.assertEqual(table([RECORDS[0]]).splitlines()[-1], "| 120.0 (120.0-120.0, 1 requests) | - | - |")


class Loops(unittest.TestCase):
    def test_prose_loop(self):
        self.assertGreater(repeated_share(LOOP), 0.8)
        self.assertGreater(repeated_share(LOOP), REPEAT_LIMIT)

    def test_paragraph(self):
        self.assertEqual(repeated_share(PARAGRAPH), 0.0)

    def test_loop_after_a_real_start(self):
        # a real paragraph that then falls into a loop for the rest of its ids is still a loop
        self.assertGreater(repeated_share(PARAGRAPH + " " + LOOP * 3), REPEAT_LIMIT)

    def test_short_text(self):
        self.assertEqual(repeated_share("ok ok ok"), 0.0)


class Timing(unittest.TestCase):
    def test_stream(self):
        # the role frame goes out with the first id, text frames after it, the finish frame after the last id, then
        # the usage frame; a keep-alive line and a blank line carry no data
        lines = [b": keep-alive\n",
                 frame({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
                 b"\n",
                 frame({"choices": [{"index": 0, "delta": {"content": "def"}}]}),
                 frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}),
                 frame({"choices": [], "usage": {"prompt_tokens": 61, "completion_tokens": 256}}),
                 b"data: [DONE]\n"]
        ticks = iter([0.5, 1.0, 1.1, 1.2, 3.55, 3.6, 3.7])
        s = stream_times(lines, lambda: next(ticks))
        self.assertEqual((s["first"], s["last"], s["ids"], s["text"], s["reasoning_ids"], s["finish"]),
                         (1.0, 3.55, 256, "def", 0, "length"))
        self.assertTrue(math.isclose(answer_tps(s["ids"], 0, s["first"], s["last"], None), 100.0))

    def test_stream_after_reasoning(self):
        # Inkling 2 Mini at effort none: a reasoning block, then the answer; the answer is timed from the last
        # reasoning frame, over the ids after the reasoning ids
        lines = [frame({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
                 frame({"choices": [{"index": 0, "delta": {"reasoning_content": "The user wants code."}}]}),
                 frame({"choices": [{"index": 0, "delta": {"content": "def f():"}}]}),
                 frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}),
                 frame({"choices": [], "usage": {"completion_tokens": 296,
                                                 "completion_tokens_details": {"reasoning_tokens": 40}}})]
        ticks = iter([1.0, 1.4, 1.5, 3.96, 4.0])
        s = stream_times(lines, lambda: next(ticks))
        self.assertEqual((s["text"], s["reasoning"], s["reasoning_ids"], s["reasoning_end"]),
                         ("def f():", "The user wants code.", 40, 1.4))
        self.assertTrue(math.isclose(answer_tps(s["ids"], s["reasoning_ids"], s["first"], s["last"],
                                                s["reasoning_end"]), 100.0))
        self.assertIsNone(answer_tps(40, 40, 1.0, 2.0, 1.5))   # all reasoning: no answer to time

    def test_stream_text(self):
        # content and a tool call's name and arguments are the answer's text; reasoning is kept apart
        lines = [frame({"choices": [{"index": 0, "delta": {"reasoning_content": "look "}}]}),
                 frame({"choices": [{"index": 0, "delta": {"content": "first. "}}]}),
                 frame({"choices": [{"index": 0, "delta": {"tool_calls": [
                     {"index": 0, "id": "c0", "type": "function",
                      "function": {"name": "grep", "arguments": "{\"pattern\": \"x\"}"}}]}}]}),
                 frame({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})]
        s = stream_times(lines, lambda: 0.0)
        self.assertEqual((s["text"], s["reasoning"]), ('first. grep{"pattern": "x"}', "look "))

    def test_stream_error(self):
        with self.assertRaises(ValueError):
            stream_times([frame({"error": {"message": "no"}})], lambda: 0.0)

    def test_server_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "000001.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"t_start": 10.0, "t_first_token": 10.5, "t_end": 12.5, "out_ids": list(range(201))}, f)
            self.assertTrue(math.isclose(server_record_tps(path), 100.0))
            # after reasoning: the 200 answer ids from the last reasoning id's time
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"t_start": 10.0, "t_first_token": 10.5, "t_end": 12.5, "out_ids": list(range(250)),
                           "reasoning_ids": 50, "t_reasoning_end": 11.0}, f)
            self.assertTrue(math.isclose(server_record_tps(path), 200 / 1.5))

    def test_one_id_has_no_rate(self):
        self.assertIsNone(decode_tps(1, 1.0, 2.0))
        self.assertIsNone(decode_tps(5, 1.0, None))


class Requests(unittest.TestCase):
    def test_bodies(self):
        # code and prose run to max_tokens past the end of answer; a tool call ends at it, under the same cap
        extra = {"messages": [{"role": "user", "content": "hi"}]}
        for sname in ("code", "prose"):
            b = request_body("m", sname, extra, 256)
            self.assertIs(b["ignore_eos"], True)
            self.assertEqual((b["max_tokens"], b["messages"]), (256, extra["messages"]))
        b = request_body("m", "toolcall", dict(extra, tools=[]), 256)
        self.assertNotIn("ignore_eos", b)
        self.assertEqual((b["max_tokens"], b["temperature"], b["tools"]), (256, 0, []))


class Run(unittest.TestCase):
    def test_reasoning_resent_with_its_ids(self):
        # a code answer after 40 reasoning ids is asked again for 256 + 40 ids and that request is timed; a tool call
        # that ended by itself is not sent again
        sent = []

        def fake_stream(url, body, timeout):
            sent.append(body["max_tokens"])
            r = 40 if body["max_tokens"] >= 16 else 0
            n = body["max_tokens"] if body.get("ignore_eos") else 60
            return {"first": 1.0, "last": 1.0 + n / 100, "ids": n, "reasoning_ids": r, "reasoning_end": 1.0 + r / 100,
                    "finish": "length" if body.get("ignore_eos") else "tool_calls", "text": "def f(): pass",
                    "reasoning": "plan"}

        models = mock.MagicMock()
        models.__enter__.return_value.read.return_value = b'{"data": [{"id": "m"}]}'
        with tempfile.TemporaryDirectory() as d, mock.patch.object(served_bench, "post_stream", fake_stream), \
                mock.patch.object(served_bench.urllib.request, "urlopen", return_value=models), \
                mock.patch("sys.stdout"):
            out = os.path.join(d, "r.jsonl")
            served_bench.main(["--only", "code-lru,t1_define-box", "--out", out])
            with open(out, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        self.assertEqual(sent, [16, 256, 296, 256])
        self.assertEqual([(r["completion_tokens"], r["reasoning_ids"]) for r in recs], [(256, 40), (20, 40)])
        self.assertTrue(math.isclose(recs[0]["gen_tps"], 256 / 2.56))
        self.assertEqual(recs[0]["text"], "def f(): pass")


    def test_reasoning_longer_than_the_request(self):
        # 600 reasoning ids fill the first request (256) and a resend would too: one request that stops at the end of
        # the answer finds the reasoning's length, then 600 + 256 ids are asked for and timed
        sent = []

        def fake_stream(url, body, timeout):
            sent.append((body["max_tokens"], body.get("ignore_eos", False)))
            n = body["max_tokens"] if body.get("ignore_eos") else 700
            r = min(600, n)
            return {"first": 1.0, "last": 1.0 + n / 100, "ids": n, "reasoning_ids": r, "reasoning_end": 1.0 + r / 100,
                    "finish": "length" if body.get("ignore_eos") else "stop", "text": "", "reasoning": "plan"}

        models = mock.MagicMock()
        models.__enter__.return_value.read.return_value = b'{"data": [{"id": "m"}]}'
        with tempfile.TemporaryDirectory() as d, mock.patch.object(served_bench, "post_stream", fake_stream), \
                mock.patch.object(served_bench.urllib.request, "urlopen", return_value=models), \
                mock.patch("sys.stdout"):
            out = os.path.join(d, "r.jsonl")
            served_bench.main(["--only", "code-lru", "--out", out])
            with open(out, encoding="utf-8") as f:
                rec = json.loads(f.readline())
        self.assertEqual(sent, [(16, True), (256, True), (served_bench.REASONING_LIMIT, False), (856, True)])
        self.assertEqual((rec["completion_tokens"], rec["reasoning_ids"]), (256, 600))
        self.assertTrue(math.isclose(rec["gen_tps"], 100.0))


    def test_concurrency(self):
        # --concurrency 3: three copies of the set in flight together, every request recorded with its copy, each
        # sampled request carrying its own seed; the table adds the total over the run's wall time
        sent = []

        def fake_stream(url, body, timeout):
            sent.append((body["max_tokens"], body.get("seed"), body["temperature"]))
            n = body["max_tokens"] if body.get("ignore_eos") else 30
            return {"first": 1.0, "last": 1.0 + n / 100, "ids": n, "reasoning_ids": 0, "reasoning_end": None,
                    "finish": "length" if body.get("ignore_eos") else "tool_calls", "text": "def f(): pass",
                    "reasoning": ""}

        models = mock.MagicMock()
        models.__enter__.return_value.read.return_value = b'{"data": [{"id": "m"}]}'
        with tempfile.TemporaryDirectory() as d, mock.patch.object(served_bench, "post_stream", fake_stream), \
                mock.patch.object(served_bench.urllib.request, "urlopen", return_value=models), \
                mock.patch("sys.stdout") as out:
            path = os.path.join(d, "r.jsonl")
            rc = served_bench.main(["--only", "code-lru,t1_define-box", "--out", path, "--concurrency", "3",
                                    "--temperature", "0.7"])
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
            printed = "".join(c.args[0] for c in out.write.call_args_list if c.args)
        self.assertEqual(rc, 0)
        self.assertEqual(sorted((r["copy"], r["name"]) for r in recs),
                         sorted((c, n) for c in range(3) for n in ("code-lru", "t1_define-box")))
        seeds = sorted(x[1] for x in sent[1:])   # the warm-up is greedy, unseeded
        self.assertEqual(seeds, [0, 1, 1000, 1001, 2000, 2001])
        self.assertTrue(all(x[2] == 0.7 for x in sent[1:]))
        self.assertIn("total: 3 requests at once, " + str(3 * (256 + 30)) + " answer ids", printed)
        self.assertTrue(math.isclose(served_bench.total_tps(recs, 2.0), 3 * (256 + 30) / 2.0))

    def test_server_log_with_concurrency_matches_by_body(self):
        a_body = {"messages": [{"role": "user", "content": "a"}], "max_tokens": 64}
        b_body = {"messages": [{"role": "user", "content": "b"}], "max_tokens": 64}
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, (body, end) in enumerate([(b_body, 12.5), (a_body, 11.5)]):
                paths.append(os.path.join(d, f"{i}.json"))
                with open(paths[-1], "w") as f:
                    json.dump({"request": dict(body, stream=True), "t_first_token": 10.5, "t_end": end,
                               "out_ids": list(range(101))}, f)
            recs = [{"_body": dict(a_body, stream=True)}, {"_body": dict(b_body, stream=True)}]
            served_bench.record_by_body(recs, paths)
        self.assertEqual([r["gen_tps"] for r in recs], [100.0, 50.0])
        self.assertNotIn("_body", recs[0])


class Prompts(unittest.TestCase):
    def test_committed_sets(self):
        p = load_prompts(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.assertEqual([x[0] for x in p[:10]], ["code"] * 5 + ["prose"] * 5)
        self.assertTrue(all(x[1].startswith(x[0] + "-") for x in p[:10]))
        self.assertTrue(all(x[2]["messages"][-1]["role"] == "user" and "tools" not in x[2] for x in p[:10]))
        self.assertEqual(len([x for x in p if x[0] == "toolcall"]), 36)
        self.assertTrue(all("tools" in x[2] for x in p if x[0] == "toolcall"))
        self.assertTrue(all(x[2]["chat_template_kwargs"] == {"enable_thinking": False} for x in p))


if __name__ == "__main__":
    unittest.main()
