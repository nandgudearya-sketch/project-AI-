"""Tests for the statistics helpers and the tuner's search methods."""
import math
import unittest

from balancer.analysis import (analyze, benjamini_hochberg, games_for_card_lift,
                               games_for_seat_effect, holm, minimum_detectable_seat_effect,
                               p_two_sided, seeds_for_paired_effect)
from balancer.evaluation.tuner_bench import BenchRun, format_bench, summarize
from balancer.games import GAMES, make_game
from balancer.sim import Simulator
from balancer.tune import METHODS, TuneConfig, tune


class TestStats(unittest.TestCase):
    def test_p_value(self):
        self.assertAlmostEqual(p_two_sided(1.96), 0.05, places=3)
        self.assertAlmostEqual(p_two_sided(-1.96), 0.05, places=3)
        self.assertEqual(p_two_sided(0.0), 1.0)
        self.assertEqual(p_two_sided(float("nan")), 1.0)

    def test_holm_matches_hand_calculation(self):
        # sorted: .005*4=.02, .01*3=.03, .03*2=.06, max(.06, .04*1)=.06
        self.assertEqual([round(x, 6) for x in holm([0.01, 0.04, 0.03, 0.005])],
                         [0.03, 0.06, 0.06, 0.02])

    def test_holm_is_between_raw_and_bonferroni(self):
        ps = [0.001, 0.2, 0.03, 0.04, 0.5, 0.012]
        for p, a in zip(ps, holm(ps)):
            self.assertGreaterEqual(a, p)
            self.assertLessEqual(a, min(1.0, p * len(ps)))

    def test_benjamini_hochberg(self):
        self.assertEqual([round(x, 6) for x in benjamini_hochberg([0.01, 0.04, 0.03, 0.005])],
                         [0.02, 0.04, 0.04, 0.02])

    def test_sample_sizes(self):
        # (1.96 * 0.5 + 0.8416 * sqrt(.55 * .45)) / .05, squared
        self.assertEqual(games_for_seat_effect(0.05), 783)
        self.assertGreater(games_for_seat_effect(0.02), games_for_seat_effect(0.05))
        # Testing more cards together needs more games for the same effect.
        self.assertGreater(games_for_card_lift(0.05, 0.45, tests=10),
                           games_for_card_lift(0.05, 0.45, tests=1))
        self.assertGreater(seeds_for_paired_effect(0.05, 0.6),
                           seeds_for_paired_effect(0.10, 0.6))
        with self.assertRaises(ValueError):
            games_for_seat_effect(0)

    def test_minimum_detectable_effect_inverts_sample_size(self):
        mde = minimum_detectable_seat_effect(2000)
        self.assertLessEqual(games_for_seat_effect(mde), 2000)
        self.assertGreater(games_for_seat_effect(mde * 0.95), 2000)

    def test_report_has_adjusted_p_values(self):
        g = make_game("ember")
        with Simulator(1) as sim:
            recs = sim.match("ember", g.params, ["greedy", "greedy"], 200, 0)
        rep = analyze(recs, g.all_action_labels())
        for c in rep.cards:
            self.assertGreaterEqual(c.p_adj + 1e-12, c.p)
            self.assertLessEqual(c.p_adj, 1.0)


class TestTunerMethods(unittest.TestCase):
    def test_every_method_respects_budget(self):
        params = GAMES["ember"].preset_params("planted_seat")
        for method in METHODS:
            cfg = TuneConfig(tunables=["p2_start_points", "p2_extra_cards"], games=60,
                             iterations=4, neighbors=3, budget=5, method=method,
                             verify_games=60)
            res = tune("ember", params, cfg, workers=1, log=None)
            self.assertEqual(res.method, method)
            self.assertLessEqual(res.evaluations, 5 + 1)   # +1 for the starting rules
            space = GAMES["ember"].PARAM_SPACE
            for k in cfg.tunables:
                lo, hi = space[k]
                self.assertTrue(lo <= res.best_params[k] <= hi)
            make_game("ember", res.best_params)   # proposal is a valid game

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            tune("ember", GAMES["ember"].preset_params("default"),
                 TuneConfig(tunables=["p2_start_points"], method="magic"), log=None)

    def test_summary_counts_fixes(self):
        def run(method, fixed, distract):
            return BenchRun("case", method, 0, fixed, fixed, 1.0, 0.5, 0.5, 1, distract,
                            10, {}, 0.1)
        rows = summarize([run("hill", True, False), run("hill", False, True),
                          run("cem", True, False)])
        hill = next(r for r in rows if r["case"] == "case" and r["method"] == "hill")
        self.assertEqual((hill["fixed"], hill["runs"]), (1, 2))
        self.assertTrue(math.isclose(hill["distractor_rate"], 0.5))
        self.assertIn("ALL", {r["case"] for r in rows})
        self.assertIn("hill", format_bench(rows, 10))


if __name__ == "__main__":
    unittest.main()
