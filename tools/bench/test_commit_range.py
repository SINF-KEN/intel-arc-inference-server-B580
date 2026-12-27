import io
from pathlib import Path
import unittest
from unittest.mock import patch

from commit_range import measure, result_row


class CommitRangeTests(unittest.TestCase):
    def test_cold_batch(self):
        output = """M threads N us/expert GB/s
1 1 1 42.0 9.92
1 1 64 51.7 8.06
1 8 64 27.3 15.26"""
        self.assertEqual(result_row(output), (51.7, 8.06))

    def test_missing_batch(self):
        for output in ("SKIP: no AVX-512 on this CPU", "1 1 16 42.0 9.92", "1 1 64"):
            with self.assertRaises(ValueError):
                result_row(output)

    @patch("commit_range.subprocess.check_output")
    def test_preserves_commit_order(self, run):
        run.side_effect = ["1 1 64 51.7 8.06", "1 1 64 49.0 8.40"]
        stream = io.StringIO()
        measure(Path("bin"), ["def", "abc"], "avx2", stream)
        self.assertEqual(stream.getvalue().splitlines(),
                         ["commit,us_per_expert,gb_per_s", "def,51.7,8.06", "abc,49.0,8.40"])
        self.assertEqual(run.call_args_list[0].args[0][0], Path("bin/def"))


if __name__ == "__main__":
    unittest.main()
