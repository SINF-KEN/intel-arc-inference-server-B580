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
        self.assertEqual(r["gpu_busy_ms"], 0.009)
        self.assertEqual(r["nvme_busy_ms"], 0.008)
        self.assertEqual(r["gpu_wrk_overlap_ms"], 0.005)
        self.assertEqual(r["gpu_wrk_io_ms"], 0.003)  # [4,5), [7,8), [9,10)


if __name__ == "__main__":
    unittest.main()
