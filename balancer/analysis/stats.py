"""Shared statistics: p-values, multiple-comparison correction, and power.

Two problems come up whenever a balance report checks many things at once.

1. **Multiple comparisons.** A report tests every card. With 9 cards and a
   per-card false-alarm rate of 5%, the chance that *some* fair card gets
   flagged is about 1 - 0.95**9 = 37%. We therefore adjust the per-card
   p-values with Holm's step-down method, which keeps the chance of *any*
   false flag (the family-wise error rate) below ``alpha`` while being
   uniformly more powerful than plain Bonferroni. Benjamini-Hochberg, which
   controls the expected share of false flags instead, is provided for
   comparison.

2. **Sample size.** "How many games do I need?" has a precise answer once you
   say how small an effect you care about. The functions below give the
   number of games (or paired seeds) needed to detect an effect of a given
   size with a given power, using the normal approximation that the
   analyzer's own tests use.

Standard library only: the normal CDF comes from ``math.erfc`` and its
inverse from ``statistics.NormalDist``.
"""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()


def p_two_sided(z: float) -> float:
    """Two-sided p-value of a z statistic."""
    if math.isnan(z):
        return 1.0
    return math.erfc(abs(z) / math.sqrt(2))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order.

    Reject hypothesis i at family-wise level alpha iff ``holm(p)[i] <= alpha``.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (false discovery rate), input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    adj = [1.0] * m
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k                      # 1-based rank in ascending order
        running = min(running, pvalues[i] * m / rank)
        adj[i] = min(1.0, running)
    return adj


def _z_quantiles(alpha: float, power: float, tests: int) -> tuple[float, float]:
    """Critical z for a two-sided test at level alpha/tests, and z for the power."""
    if not (0 < alpha < 1 and 0 < power < 1 and tests >= 1):
        raise ValueError("need 0 < alpha < 1, 0 < power < 1 and tests >= 1")
    return _N.inv_cdf(1 - alpha / (2 * tests)), _N.inv_cdf(power)


def games_for_seat_effect(effect: float, alpha: float = 0.05, power: float = 0.8,
                          p0: float = 0.5) -> int:
    """Games needed to tell a first-player score of ``p0 + effect`` apart from p0.

    One-sample test of a proportion; draws count as half a win, which only
    lowers the variance, so this is a safe upper bound.
    """
    if effect <= 0:
        raise ValueError("effect must be positive")
    za, zb = _z_quantiles(alpha, power, 1)
    p1 = min(0.999, p0 + effect)
    num = za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))
    return math.ceil((num / effect) ** 2)


def games_for_card_lift(effect: float, hand_rate: float, players: int = 2,
                        alpha: float = 0.05, power: float = 0.8, tests: int = 1,
                        base: float = 0.5) -> int:
    """Games needed to detect an opening-hand lift of ``effect``.

    ``hand_rate`` is the fraction of player-games that start with the card
    (``CardStat.oh_rate``); each game gives ``players`` player-games. With
    ``tests`` cards checked together, alpha is split Bonferroni-style, which
    is what Holm's method reduces to for the most significant card.
    """
    if effect <= 0 or not 0 < hand_rate < 1:
        raise ValueError("need effect > 0 and 0 < hand_rate < 1")
    za, zb = _z_quantiles(alpha, power, tests)
    var = base * (1 - base) * (1 / hand_rate + 1 / (1 - hand_rate))
    player_games = var * ((za + zb) / effect) ** 2
    return math.ceil(player_games / players)


def seeds_for_paired_effect(effect: float, sd: float, alpha: float = 0.05,
                            power: float = 0.8, tests: int = 1) -> int:
    """Paired seeds needed for an ablation to detect a mean difference ``effect``.

    ``sd`` is the standard deviation of one paired difference, which a short
    pilot ablation estimates (``AblationStat.se * sqrt(2 * n_seeds)``).
    """
    if effect <= 0 or sd <= 0:
        raise ValueError("effect and sd must be positive")
    za, zb = _z_quantiles(alpha, power, tests)
    return math.ceil((sd * (za + zb) / effect) ** 2)


def minimum_detectable_seat_effect(games: int, alpha: float = 0.05,
                                   power: float = 0.8) -> float:
    """Smallest seat advantage detectable with ``games`` games (inverse of above)."""
    lo, hi = 1e-4, 0.49
    for _ in range(60):
        mid = (lo + hi) / 2
        if games_for_seat_effect(mid, alpha, power) > games:
            lo = mid
        else:
            hi = mid
    return hi
