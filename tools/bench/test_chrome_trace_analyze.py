import json
import tempfile
import unittest

from chrome_trace_analyze import analyze


class TraceTest(unittest.TestCase):
    def test_concurrent_workers_and_cards(self):
        events = [
            (1, 1, "step", 2, 10),
            (2, 1, "linear", 0, 6),
            (2, 11, "linear", 5, 3),
            (2, 1, "linear", 9, 5),
            (1, 2, "cpu_moe", 2, 10),
            (1, 100, "io_wait", 2, 2),
            (1, 100, "cpu_moe", 4, 3),
            (1, 100, "cpu_moe", 5, 1),  # nested task on the same worker
            (1, 101, "cpu_q4", 6, 4),
            (1, 101, "sync", 10, 2),
            (3, 1, "nvme", 1, 4),
            (3, 1, "nvme", 7, 5),
        ]
        with tempfile.NamedTemporaryFile(mode="w") as f:
            json.dump([dict(pid=p, tid=t, cat=c, name=c, ts=s, dur=d, ph="X") for p, t, c, s, d in events], f)
            f.flush()
            r = analyze(f.name, "step", 0)
        self.assertEqual(r["wrk_threads"], 2)
        self.assertEqual(r["wrk_busy_ms"], 0.006)
        self.assertEqual(r["wrk_thread_ms"], {100: 0.003, 101: 0.004})
        self.assertEqual(r["wrk_sum_ms"], 0.007)
        self.assertEqual(r["gpu_busy_ms"], 0.009)
        self.assertEqual(r["nvme_busy_ms"], 0.008)
        self.assertEqual(r["gpu_wrk_overlap_ms"], 0.005)
        self.assertEqual(r["gpu_wrk_io_ms"], 0.003)  # [4,5), [7,8), [9,10)

    def test_gaps_and_variable_bursts(self):
        events = [
            dict(pid=1, tid=1, name="m5_step_many", ts=0, dur=10, ph="X"),
            dict(pid=1, tid=1, name="m5_step_many", ts=10, dur=20, ph="X"),
            dict(pid=1, tid=1, name="m5_step_many", ts=30, dur=20, ph="X"),
            dict(pid=1, name="MTP Accepted", ts=9, ph="C", args={"accepted": 2}),
            dict(pid=1, name="MTP Accepted", ts=29, ph="C", args={"accepted": 0}),
            dict(pid=1, name="MTP Accepted", ts=49, ph="C", args={"accepted": 3}),
            dict(pid=2, tid=1, ts=11, dur=4, ph="X"),
            dict(pid=2, tid=10, ts=14, dur=6, ph="X"),
            dict(pid=2, tid=1, ts=40, dur=2, ph="X"),
            dict(pid=2, tid=1, ts=47, dur=2, ph="X"),
            dict(pid=1, tid=100, cat="cpu_moe", ts=18, dur=10, ph="X"),
            dict(pid=1, tid=101, cat="cpu_moe", ts=24, dur=6, ph="X"),
            dict(pid=1, tid=101, cat="io_wait", ts=30, dur=7, ph="X"),
            dict(pid=3, tid=1, ts=26, dur=11, ph="X"),
        ]
        with tempfile.NamedTemporaryFile(mode="w") as f:
            json.dump(events, f)
            f.flush()
            r = analyze(f.name, "auto")
        self.assertEqual(r["tokens"], 5)
        self.assertEqual(r["ms_per_token"], 0.008)
        self.assertEqual(r["gpu_gap_count"], 1)  # [20,40), excluding the 5 us gap
        self.assertEqual(r["gap_cpu_only_ms"], 0.006)
        self.assertEqual(r["gap_cpu_io_ms"], 0.004)
        self.assertEqual(r["gap_io_only_ms"], 0.007)
        self.assertEqual(r["gap_other_ms"], 0.003)


if __name__ == "__main__":
    unittest.main()
