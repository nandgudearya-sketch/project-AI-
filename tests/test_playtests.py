"""Tests for the human playtest summary."""
import os
import tempfile
import unittest

from balancer.evaluation.playtests import format_summary, load, summarize

HEADER = "date,player,game,difficulty,human_seat,winner,human_score,ai_score,notes\n"


class TestPlaytests(unittest.TestCase):
    def _write(self, body):
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as f:
            f.write(HEADER + body)
        self.addCleanup(os.remove, path)
        return path

    def test_scores_draws_as_half(self):
        path = self._write("2026-12-10,A,ember,hard,1,ai,30,40,\n"
                           "2026-12-10,A,ember,hard,2,human,40,35,\n"
                           "2026-12-10,B,pig,hard,1,draw,50,50,\n\n")
        rows = load(path)
        self.assertEqual(len(rows), 3)               # blank line skipped
        overall = summarize(rows)[0]
        self.assertEqual(overall["games"], 3)
        self.assertAlmostEqual(overall["ai_score"], 0.5)
        self.assertIn("all games", format_summary(summarize(rows)))

    def test_rejects_bad_winner(self):
        path = self._write("2026-12-10,A,ember,hard,1,computer,30,40,\n")
        with self.assertRaises(ValueError):
            load(path)

    def test_empty_log(self):
        self.assertEqual(format_summary(summarize(load(self._write("")))), "No games logged yet.")


if __name__ == "__main__":
    unittest.main()
