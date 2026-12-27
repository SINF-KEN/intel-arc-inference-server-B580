#!/usr/bin/env python3
"""README.md's measured tables (its Performance section) are for people: every number cell is one plain figure, optionally bold and with a size label in
brackets ("**5,592** (32k, int8)"). Ranges, (min-max), +- and counts belong in docs/benchmarks.md. A projected row
(its setup says "projected") may give a range."""
import pathlib
import re
import unittest

README = pathlib.Path(__file__).resolve().parents[2] / "README.md"
FIGURE = re.compile(r"^(\*\*)?~?[0-9][0-9,]*(\.[0-9]+)?(\*\*)?( \([^()]*[a-z][^()]*\))?$")


def number_cells(text):
    """(line number, cell) for every cell of a Performance table's body row that holds a digit, after the setup
    column (a header row, the one above its |---| line, names the columns)."""
    lines = text.splitlines()
    section = ""
    for n, line in enumerate(lines, 1):
        if line.startswith("## "):
            section = line
        if section != "## Arc B580 performance" or not line.startswith("|") or set(line) <= set("|-: "):
            continue
        if n < len(lines) and set(lines[n]) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or "projected" in line:
            continue
        for c in cells[1:]:
            yield n, c


class ReadmeCells(unittest.TestCase):
    def test_one_figure_a_cell(self):
        cells = list(number_cells(README.read_text()))
        self.assertTrue(cells, "no numeric cells found in the Arc B580 performance tables")
        bad = [f"README.md:{n}: {c!r}" for n, c in cells if not FIGURE.match(c)]
        self.assertEqual(bad, [], "a README number cell holds more than one plain figure:\n" + "\n".join(bad))

    def test_the_rule(self):
        ok = ["227", "**10,070** (4k)", "**5,592** (32k, int8)", "~6,400"]
        no = ["274 (218-346)", "115-199", "**115-199**", "208 +- 11", "292 (218-479)"]
        self.assertTrue(all(FIGURE.match(c) for c in ok))
        self.assertFalse(any(FIGURE.match(c) for c in no))


if __name__ == "__main__":
    unittest.main()
