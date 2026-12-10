"""Tests for the tuner's pruning step, which undoes changes that do not help."""
import unittest

from balancer.games import GAMES
from balancer.tune import TuneConfig, prune_changes, tune


class TestPruneChanges(unittest.TestCase):
    def test_removes_a_change_that_does_nothing(self):
        # Only "a" matters; "b" was changed but has no effect on the score.
        base = {"a": 0, "b": 0}
        best = {"a": 3, "b": 5}
        score = lambda p: abs(p["a"] - 3) + 0.01 * sum(p[k] != base[k] for k in p)
        params, pruned = prune_changes(base, best, ["a", "b"], score)
        self.assertEqual(params, {"a": 3, "b": 0})
        self.assertEqual(pruned, ["b"])

    def test_keeps_changes_that_help(self):
        base = {"a": 0, "b": 0}
        best = {"a": 3, "b": 2}
        score = lambda p: abs(p["a"] - 3) + abs(p["b"] - 2)
        params, pruned = prune_changes(base, best, ["a", "b"], score)
        self.assertEqual(params, best)
        self.assertEqual(pruned, [])

    def test_untouched_parameters_are_skipped(self):
        calls = []

        def score(p):
            calls.append(dict(p))
            return 0.0

        prune_changes({"a": 0, "b": 0}, {"a": 0, "b": 0}, ["a", "b"], score)
        self.assertEqual(len(calls), 1)   # only the starting point is scored

    def test_tune_with_pruning_runs_and_reports(self):
        params = GAMES["ember"].preset_params("planted_seat")
        cfg = TuneConfig(tunables=["p2_start_points", "max_energy"], games=60,
                         iterations=3, neighbors=2, verify_games=60, prune=True,
                         prune_games=60)
        res = tune("ember", params, cfg, workers=1, log=None)
        for k in res.pruned:
            self.assertEqual(res.best_params[k], params[k])
            self.assertNotIn(k, res.changes)


if __name__ == "__main__":
    unittest.main()
