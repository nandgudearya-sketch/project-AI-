"""Card ablation: how much is each card worth, and does it depend on the seat?

Opening-hand lift (``balance.py``) only sees a card's early-game effect, so
expensive late-game cards can look weaker than they are. Ablation measures the
whole-game effect directly:

1. Baseline: play N seeds of the same agent against itself.
2. For each card X and each seat s: replay the *same* N seeds, but in seat s's
   deck every copy of X is replaced by a reference card (same positions, so the
   deal is otherwise identical).
3. For each seed, the paired difference ``baseline result - ablated result``
   for seat s is how much having X instead of the reference was worth in that
   game. Its mean is X's value; its spread gives a standard error.

Because both runs share the deal and the agents' random choices (common random
numbers), most of the luck cancels and far fewer games are needed than for two
independent samples.

Doing this separately for each seat also answers a question the pooled lift
cannot: is a card only strong when you go first (or second)?

Values are relative to the reference card: +5% means "swapping this card for
the reference costs you 5 percentage points of win rate".
"""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field

from ..sim.harness import Simulator
from .stats import holm, p_two_sided

DEFAULT_ABLATION_THRESHOLDS = dict(
    value_margin=0.05,   # flag a card whose value vs the reference exceeds this ...
    value_z=3.0,         # ... and is this many standard errors from zero
    seat_margin=0.05,    # flag if value going first and going second differ by this ...
    seat_z=3.0,          # ... with this many standard errors
    family_alpha=0.05,   # value and seat flags must also survive Holm correction
)


@dataclass
class AblationStat:
    label: str
    value: float          # mean over both seats of (baseline - ablated)
    se: float
    z: float
    ci: tuple
    value_first: float    # value when the owner is seat 1
    se_first: float
    value_second: float   # value when the owner is seat 2
    se_second: float
    seat_gap: float       # value_first - value_second
    seat_gap_z: float
    p: float = 1.0        # two-sided p-value of value
    p_adj: float = 1.0    # Holm-adjusted across all cards
    seat_p_adj: float = 1.0   # Holm-adjusted p-value of seat_gap


@dataclass
class AblationReport:
    game: str
    agent: str
    reference: str
    n_seeds: int
    baseline_seat0: float
    cards: list = field(default_factory=list)
    issues: list = field(default_factory=list)   # (kind, subject, message)

    def to_dict(self):
        return asdict(self)

    def has(self, kind, subject=None):
        return any(k == kind and (subject is None or s == subject)
                   for k, s, _ in self.issues)


def _mean_se(xs):
    m = statistics.fmean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("inf")
    return m, se


def _z(value, se):
    return value / se if se > 0 else (0.0 if value == 0 else math.copysign(math.inf, value))


def ablation_jobs(game_name, params, agent, labels, reference, n_seeds, base_seed=0):
    """Baseline jobs first (one per seed), then for each card two jobs per seed:
    the card ablated in seat 0, then in seat 1."""
    seats = [agent, agent]
    jobs = [(game_name, dict(params), seats, base_seed + k) for k in range(n_seeds)]
    for label in labels:
        for k in range(n_seeds):
            for seat in (0, 1):
                jobs.append((game_name, dict(params), seats, base_seed + k,
                             (seat, label, reference)))
    return jobs


def run_ablation(game_name, params, labels, agent="greedy", reference="ember",
                 n_seeds=500, base_seed=70_000, workers=None, sim=None,
                 thresholds=None) -> AblationReport:
    t = dict(DEFAULT_ABLATION_THRESHOLDS)
    t.update(thresholds or {})
    if reference not in labels:
        raise ValueError(f"Reference card '{reference}' is not one of {labels}")
    cards = [c for c in labels if c != reference]
    jobs = ablation_jobs(game_name, params, agent, cards, reference, n_seeds, base_seed)
    if sim is None:
        with Simulator(workers) as s:
            recs = s.play(jobs)
    else:
        recs = sim.play(jobs)

    base, rest = recs[:n_seeds], recs[n_seeds:]
    base_res = [(r.result(0), r.result(1)) for r in base]
    rep = AblationReport(game_name, agent, reference, n_seeds,
                         statistics.fmean(b[0] for b in base_res))

    for i, label in enumerate(cards):
        chunk = rest[i * 2 * n_seeds:(i + 1) * 2 * n_seeds]
        d_first, d_second = [], []
        for k in range(n_seeds):
            abl0, abl1 = chunk[2 * k], chunk[2 * k + 1]
            d_first.append(base_res[k][0] - abl0.result(0))
            d_second.append(base_res[k][1] - abl1.result(1))
        v, se = _mean_se(d_first + d_second)
        v1, se1 = _mean_se(d_first)
        v2, se2 = _mean_se(d_second)
        gap = v1 - v2
        gap_z = _z(gap, math.sqrt(se1 ** 2 + se2 ** 2))
        st = AblationStat(label, v, se, _z(v, se), (v - 1.96 * se, v + 1.96 * se),
                          v1, se1, v2, se2, gap, gap_z)
        st.p = p_two_sided(st.z)
        rep.cards.append(st)

    # One test per card (and per seat gap): correct for testing them together.
    for st, pa in zip(rep.cards, holm([c.p for c in rep.cards])):
        st.p_adj = pa
    for st, pa in zip(rep.cards, holm([p_two_sided(c.seat_gap_z) for c in rep.cards])):
        st.seat_p_adj = pa
    alpha = t["family_alpha"]
    for st in rep.cards:
        label, v, gap = st.label, st.value, st.seat_gap
        if st.p_adj <= alpha and v > t["value_margin"] and st.z > t["value_z"]:
            rep.issues.append(("strong", label,
                               f"'{label}' is worth {v:+.1%} win rate over '{reference}' "
                               f"(95% CI {st.ci[0]:+.1%} to {st.ci[1]:+.1%})."))
        elif st.p_adj <= alpha and v < -t["value_margin"] and st.z < -t["value_z"]:
            rep.issues.append(("weak", label,
                               f"'{label}' is worth {v:+.1%} vs '{reference}': you would "
                               f"do better with '{reference}' in its place."))
        if (st.seat_p_adj <= alpha and abs(gap) > t["seat_margin"]
                and abs(st.seat_gap_z) > t["seat_z"]):
            who = "first" if gap > 0 else "second"
            rep.issues.append(("seat_card", label,
                               f"'{label}' is much stronger going {who}: worth "
                               f"{st.value_first:+.1%} as seat 1 vs "
                               f"{st.value_second:+.1%} as seat 2."))
    rep.cards.sort(key=lambda c: -c.value)
    return rep


def format_ablation(rep: AblationReport) -> str:
    out = [f"=== Card ablation: {rep.game} / {rep.agent} self-play ===",
           f"Each card is replaced by '{rep.reference}' in one player's deck; "
           f"{rep.n_seeds} paired seeds per seat.",
           f"Baseline seat 1 score: {rep.baseline_seat0:.1%}",
           "",
           f"  {'card':<10}{'value':>8}{'95% CI':>18}{'z':>7}"
           f"{'as seat 1':>11}{'as seat 2':>11}{'gap z':>7}{'Holm p':>9}"]
    for c in rep.cards:
        out.append(f"  {c.label:<10}{c.value:>+8.1%}"
                   f"{f'{c.ci[0]:+.1%} to {c.ci[1]:+.1%}':>18}{c.z:>7.1f}"
                   f"{c.value_first:>+11.1%}{c.value_second:>+11.1%}{c.seat_gap_z:>7.1f}"
                   f"{c.p_adj:>9.2g}")
    out += ["  Holm p: adjusted for testing every card at once; flags need it below 0.05.",
            "", "Issues"]
    if rep.issues:
        out += [f"  [{k}] {m}" for k, _, m in rep.issues]
    else:
        out.append("  None detected at current thresholds.")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Skill dependence: does a card's value change with the skill of the player?
# --------------------------------------------------------------------------
#
# A card can be strong in expert hands and weak for beginners (or the reverse).
# Designers care because playtesters are usually not experts. We run the same
# ablation once per agent on the same seeds, with that agent in both seats, and
# compare each card's value across agents. Runs with different agents are
# different games, so the difference between two agents is tested as two
# independent estimates: z = (v_a - v_b) / sqrt(se_a^2 + se_b^2).

DEFAULT_SKILL_THRESHOLDS = dict(
    skill_margin=0.10,   # flag if a card's value differs by this much between agents ...
    skill_z=3.0,         # ... with this many standard errors
)


@dataclass
class SkillReport:
    game: str
    agents: list              # ordered weakest -> strongest
    reference: str
    n_seeds: int
    values: dict              # card -> {agent: (value, se)}
    order: list               # cards, sorted by value for the strongest agent
    issues: list = field(default_factory=list)   # (kind, card, message)

    def to_dict(self):
        return asdict(self)

    def has(self, kind, subject=None):
        return any(k == kind and (subject is None or s == subject)
                   for k, s, _ in self.issues)

    def spread(self, card):
        """(weakest-agent value, strongest-agent value, z of the difference)."""
        (v0, s0), (v1, s1) = self.values[card][self.agents[0]], self.values[card][self.agents[-1]]
        return v0, v1, _z(v1 - v0, math.sqrt(s0 ** 2 + s1 ** 2))


def ablation_by_skill(game_name, params, labels, agents=("random", "greedy", "mcts:50"),
                      reference="ember", n_seeds=500, base_seed=70_000, workers=None,
                      sim=None, thresholds=None, log=None) -> SkillReport:
    """Run ``run_ablation`` for each agent (list them weakest first) and flag cards
    whose value changes significantly with skill."""
    t = dict(DEFAULT_SKILL_THRESHOLDS)
    t.update(thresholds or {})
    agents = list(agents)
    if len(agents) < 2:
        raise ValueError("Skill comparison needs at least two agents")

    def run(s):
        out = {}
        for a in agents:
            if log:
                log(f"  ablation with {a} ...")
            out[a] = run_ablation(game_name, params, labels, a, reference, n_seeds,
                                  base_seed, sim=s)
        return out

    if sim is None:
        with Simulator(workers) as s:
            reps = run(s)
    else:
        reps = run(sim)

    values = {}
    for a, rep in reps.items():
        for c in rep.cards:
            values.setdefault(c.label, {})[a] = (c.value, c.se)
    strongest = agents[-1]
    order = sorted(values, key=lambda c: -values[c][strongest][0])
    rep = SkillReport(game_name, agents, reference, n_seeds, values, order)

    for card in order:
        v = values[card]
        # The largest significant gap between any two agents.
        best = None
        for i, a in enumerate(agents):
            for b in agents[i + 1:]:
                diff = v[b][0] - v[a][0]
                z = _z(diff, math.sqrt(v[a][1] ** 2 + v[b][1] ** 2))
                if abs(diff) > t["skill_margin"] and abs(z) > t["skill_z"]:
                    if best is None or abs(diff) > abs(best[2]):
                        best = (a, b, diff, z)
        if best:
            a, b, diff, z = best
            better = b if diff > 0 else a
            rep.issues.append((
                "skill", card,
                f"'{card}' depends on skill: worth {v[a][0]:+.1%} for {a} but "
                f"{v[b][0]:+.1%} for {b} (z={z:+.1f}); it rewards the {better} player more."))
    return rep


def format_skill(rep: SkillReport) -> str:
    w = max(10, *(len(a) + 2 for a in rep.agents))
    out = [f"=== Card value by skill level: {rep.game} ===",
           f"Ablation vs '{rep.reference}', {rep.n_seeds} paired seeds per card and seat, "
           f"same agent in both seats.",
           "",
           f"  {'card':<10}" + "".join(f"{a:>{w}}" for a in rep.agents)
           + f"{'change z':>10}"]
    for card in rep.order:
        cells = "".join(f"{rep.values[card][a][0]:>+{w}.1%}" for a in rep.agents)
        out.append(f"  {card:<10}{cells}{rep.spread(card)[2]:>+10.1f}")
    out += ["", f"  'change z' compares the weakest ({rep.agents[0]}) and strongest "
                f"({rep.agents[-1]}) agent.", "", "Issues"]
    if rep.issues:
        out += [f"  [{k}] {m}" for k, _, m in rep.issues]
    else:
        out.append("  No card's value changes significantly with skill.")
    return "\n".join(out)
