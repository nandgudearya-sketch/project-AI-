"""Proposing parameter changes that reduce imbalance, then verifying them.

The objective combines the balance report's findings into one number (lower is
fairer). Noise handling, which is the crux of tuning from simulations:

* Common random numbers: every candidate is evaluated on the same seeds, so
  differences come from the parameters rather than from luckier deals.
* Noise-aware card term: a card's opening-hand lift only counts beyond one
  standard error, so the tuner does not chase noise.
* Held-out verification: the final proposal is re-tested on fresh seeds with
  more games. The tuner only reports success if the improvement holds there.

Three search methods share that machinery, so they can be compared on equal
terms (``balancer bench-tuners``):

* ``hill``: (1+lambda) hill climbing from the current rules, nudging one or
  two parameters at a time. Makes minimal edits, but can stall in a local
  optimum.
* ``random``: random search, the standard baseline any optimizer must beat.
  Each candidate sets one to three parameters to uniformly random values.
* ``cem``: the cross-entropy method. It keeps, per parameter, a probability of
  changing it and a Gaussian over its value, samples a batch, and refits both
  to the best few candidates. It learns *which* parameters matter as well as
  their values.

Every method adds a small penalty per changed parameter, so it prefers
minimal edits a designer can actually make, and every method gets the same
budget of distinct candidates.

Pruning (``prune=True``, ``--prune``): the per-change penalty is smaller than
the noise in the objective, so searches often keep edits that do nothing (see
``bench-tuners``). After the search, each changed parameter is put back to its
original value in turn, and the reversal is kept when balance is no worse
without it. Pruning is scored on a third set of seeds, separate from both the
training seeds and the held-out verification seeds, so the final check stays
independent.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

from ..analysis.balance import BalanceReport, analyze
from ..games import GAMES, make_game
from ..sim.harness import Simulator

METHODS = ("hill", "random", "cem")


@dataclass
class TuneConfig:
    tunables: list
    agents: tuple = ("greedy", "greedy")
    games: int = 800
    iterations: int = 25
    neighbors: int = 6
    patience: int = 6
    seed: int = 0
    w_seat: float = 4.0
    w_card: float = 1.0
    w_dead: float = 0.5
    w_timeout: float = 1.0
    w_change: float = 0.01
    verify_games: int = 3000
    method: str = "hill"           # hill | random | cem
    budget: int | None = None      # max distinct candidates on the training seeds
                                   # (default iterations * neighbors), same for all methods
    prune: bool = False            # undo changes that do not help, on separate seeds
    prune_games: int | None = None # games per pruning check (default: games)


def imbalance(rep: BalanceReport, n_changed: int, cfg: TuneConfig,
              dead_rate: float = 0.10) -> dict:
    seat = abs(rep.seat0_score - 0.5)
    # Sum (not mean) so a single mispriced card is not diluted by fair ones;
    # subtract one standard error so pure noise contributes little.
    card = sum(max(0.0, abs(c.lift) - c.se) for c in rep.cards if c.se != float("inf"))
    dead = (sum(c.play_rate < dead_rate for c in rep.cards) / len(rep.cards)
            if rep.cards else 0.0)
    parts = {
        "seat": cfg.w_seat * seat,
        "cards": cfg.w_card * card,
        "dead": cfg.w_dead * dead,
        "timeout": cfg.w_timeout * rep.timeout_rate,
        "changes": cfg.w_change * n_changed,
    }
    parts["total"] = sum(parts.values())
    return parts


@dataclass
class TuneResult:
    base_params: dict
    best_params: dict
    changes: dict
    history: list
    base_report: BalanceReport
    best_report: BalanceReport
    base_score: dict
    best_score: dict
    verified: bool
    notes: list = field(default_factory=list)
    method: str = "hill"
    evaluations: int = 0           # distinct candidates evaluated on training seeds
    pruned: list = field(default_factory=list)   # changes undone by pruning


def _changed(base, params, tunables):
    return {k: (base[k], params[k]) for k in tunables if params[k] != base[k]}


def prune_changes(base, params, tunables, score):
    """Backward elimination of unnecessary edits.

    ``score(params)`` returns an objective where lower is fairer. Each changed
    parameter is reverted to its value in ``base`` in turn; the reversal is kept
    when the objective is no worse without the change. Returns the pruned
    parameters and the list of reverted keys.
    """
    current = dict(params)
    best = score(current)
    pruned = []
    for k in tunables:
        if current[k] == base[k]:
            continue
        trial = dict(current)
        trial[k] = base[k]
        s = score(trial)
        if s <= best:
            current, best = trial, s
            pruned.append(k)
    return current, pruned


def tune(game_name, base_params, cfg: TuneConfig, workers=None, log=print) -> TuneResult:
    cls = GAMES[game_name]
    if cfg.method not in METHODS:
        raise ValueError(f"Unknown method '{cfg.method}'. Choose from {', '.join(METHODS)}")
    for k in cfg.tunables:
        if k not in cls.PARAM_SPACE:
            raise ValueError(f"'{k}' is not tunable. Tunable: {sorted(cls.PARAM_SPACE)}")
    rng = random.Random(cfg.seed)
    labels = make_game(game_name, base_params).all_action_labels()
    train_seed = 3_000_000 + cfg.seed * 10_000
    budget = cfg.budget or cfg.iterations * cfg.neighbors
    cache = {}
    trained = set()   # distinct parameter sets evaluated on the training seeds

    def valid(params):
        try:
            make_game(game_name, params)
            return True
        except ValueError:
            return False

    def evaluate(sim, params, seed, n_games):
        key = (tuple(sorted(params.items())), seed, n_games)
        if key not in cache:
            recs = sim.match(game_name, params, list(cfg.agents), n_games, seed)
            rep = analyze(recs, labels)
            n_ch = len(_changed(base_params, params, cfg.tunables))
            cache[key] = (imbalance(rep, n_ch, cfg), rep)
            if seed == train_seed:
                trained.add(key[0])
        return cache[key]

    def neighbour(params):
        for _ in range(50):
            cand = dict(params)
            for k in rng.sample(cfg.tunables, min(len(cfg.tunables), rng.choice([1, 1, 2]))):
                lo, hi = cls.PARAM_SPACE[k]
                step = rng.choice([-1, 1]) * (2 if hi - lo > 10 and rng.random() < 0.3 else 1)
                cand[k] = max(lo, min(hi, cand[k] + step))
            if cand != params and valid(cand):
                return cand
        return None

    def random_candidate():
        for _ in range(50):
            cand = dict(base_params)
            for k in rng.sample(cfg.tunables, rng.randint(1, min(3, len(cfg.tunables)))):
                lo, hi = cls.PARAM_SPACE[k]
                cand[k] = rng.randint(lo, hi)
            if cand != base_params and valid(cand):
                return cand
        return None

    history = []

    def record(step, score, params):
        ch = _changed(base_params, params, cfg.tunables)
        history.append({"iteration": step, "objective": score["total"], "changes": ch,
                        "evaluations": len(trained)})
        if log:
            pretty = ", ".join(f"{k} {a}->{b}" for k, (a, b) in ch.items())
            log(f"  step {step}: objective {score['total']:.4f}  [{pretty}]"
                f"  ({len(trained)} evaluated)")

    def hill(sim, best, best_score):
        stale = 0
        for it in range(1, cfg.iterations + 1):
            room = budget - len(trained)
            if room <= 0:
                break
            cands = [c for c in (neighbour(best) for _ in range(min(cfg.neighbors, room)))
                     if c]
            if not cands:
                break
            scored = [(evaluate(sim, c, train_seed, cfg.games)[0]["total"], i, c)
                      for i, c in enumerate(cands)]
            total, _, cand = min(scored)
            if total < best_score["total"] - 1e-9:
                best = cand
                best_score = evaluate(sim, best, train_seed, cfg.games)[0]
                stale = 0
                record(it, best_score, best)
            else:
                stale += 1
                if stale >= cfg.patience:
                    if log:
                        log(f"  no improvement for {cfg.patience} iterations; stopping")
                    break
        return best

    def random_search(sim, best, best_score):
        step = 0
        misses = 0
        while len(trained) < budget and misses < 20 * budget:
            cand = random_candidate()
            if cand is None:
                break
            before = len(trained)
            score = evaluate(sim, cand, train_seed, cfg.games)[0]
            if len(trained) == before:      # already seen: does not use budget
                misses += 1
                continue
            step += 1
            if score["total"] < best_score["total"] - 1e-9:
                best, best_score = cand, score
                record(step, best_score, best)
        return best

    def cem(sim, best, best_score):
        p_change = {k: 0.3 for k in cfg.tunables}
        mean = {k: float(base_params[k]) for k in cfg.tunables}
        sd = {k: max(1.0, (cls.PARAM_SPACE[k][1] - cls.PARAM_SPACE[k][0]) / 4)
              for k in cfg.tunables}
        n_elite = max(2, cfg.neighbors // 3)
        smooth = 0.7
        for it in range(1, cfg.iterations + 1):
            room = budget - len(trained)
            if room <= 0:
                break
            batch = []
            for _ in range(50 * cfg.neighbors):
                if len(batch) >= min(cfg.neighbors, room):
                    break
                cand = dict(base_params)
                for k in cfg.tunables:
                    if rng.random() < p_change[k]:
                        lo, hi = cls.PARAM_SPACE[k]
                        cand[k] = max(lo, min(hi, round(rng.gauss(mean[k], sd[k]))))
                if cand != base_params and cand not in batch and valid(cand):
                    batch.append(cand)
            if not batch:
                break
            scored = sorted(((evaluate(sim, c, train_seed, cfg.games)[0]["total"], i, c)
                             for i, c in enumerate(batch)), key=lambda x: x[:2])
            if scored[0][0] < best_score["total"] - 1e-9:
                best = scored[0][2]
                best_score = evaluate(sim, best, train_seed, cfg.games)[0]
                record(it, best_score, best)
            # Refit the sampling distribution to the elite candidates.
            elite = [c for _, _, c in scored[:n_elite]]
            for k in cfg.tunables:
                moved = [c[k] for c in elite if c[k] != base_params[k]]
                p = smooth * len(moved) / len(elite) + (1 - smooth) * p_change[k]
                p_change[k] = min(0.9, max(0.05, p))
                if moved:
                    spread = statistics.pstdev(moved) if len(moved) > 1 else sd[k] / 2
                    mean[k] = smooth * statistics.fmean(moved) + (1 - smooth) * mean[k]
                    sd[k] = max(0.5, smooth * spread + (1 - smooth) * sd[k])
        return best

    search = {"hill": hill, "random": random_search, "cem": cem}[cfg.method]
    with Simulator(workers) as sim:
        start_score, _ = evaluate(sim, dict(base_params), train_seed, cfg.games)
        history.append({"iteration": 0, "objective": start_score["total"], "changes": {},
                        "evaluations": 1})
        if log:
            log(f"  {cfg.method}: start objective {start_score['total']:.4f}, "
                f"budget {budget} candidates")
        current = search(sim, dict(base_params), start_score)

        pruned = []
        if cfg.prune and _changed(base_params, current, cfg.tunables):
            prune_seed = 5_000_000 + cfg.seed * 10_000
            n_prune = cfg.prune_games or cfg.games

            def prune_score(params):
                if not valid(params):
                    return float("inf")
                return evaluate(sim, params, prune_seed, n_prune)[0]["total"]

            current, pruned = prune_changes(base_params, current, cfg.tunables, prune_score)
            if log:
                log(f"  pruning undid {len(pruned)} change(s)"
                    + (f": {', '.join(pruned)}" if pruned else ""))

        verify_seed = 7_000_000 + cfg.seed * 10_000
        base_score, base_rep = evaluate(sim, dict(base_params), verify_seed, cfg.verify_games)
        best_score, best_rep = evaluate(sim, current, verify_seed, cfg.verify_games)

    changes = _changed(base_params, current, cfg.tunables)
    verified = bool(changes) and best_score["total"] < base_score["total"]
    notes = []
    if pruned:
        notes.append(f"Pruning undid {len(pruned)} change(s) that made no difference on "
                     f"separate seeds: {', '.join(pruned)}.")
    if not changes:
        notes.append("The tuner found no change that improved balance on the training seeds.")
    elif not verified:
        notes.append("The proposed change improved the training seeds but NOT the fresh "
                     "verification seeds; treat it as noise, not a fix.")
    notes.append(f"Results hold for agents {', '.join(cfg.agents)}. Balance can differ at "
                 f"other skill levels, so re-verify with stronger agents before printing.")
    return TuneResult(dict(base_params), current, changes, history, base_rep, best_rep,
                      base_score, best_score, verified, notes, cfg.method, len(trained),
                      pruned)


def format_tune(res: TuneResult) -> str:
    out = [f"=== Tuning result ({res.method}, {res.evaluations} candidates evaluated) ==="]
    if res.changes:
        out.append("Proposed changes:")
        for k, (a, b) in res.changes.items():
            out.append(f"  {k}: {a} -> {b}")
    else:
        out.append("No changes proposed.")

    def row(name, a, b, pct=True):
        f = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.4f}")
        return f"  {name:<26}{f(a):>12}{f(b):>12}"

    br, ar = res.base_report, res.best_report
    out += ["", f"Verification on fresh seeds ({br.n_games} games each):",
            f"  {'':<26}{'before':>12}{'after':>12}",
            row("seat 1 score", br.seat0_score, ar.seat0_score),
            f"  {'  95% CI':<26}{br.seat0_ci[0]:.1%}-{br.seat0_ci[1]:.1%}".ljust(40)
            + f"{ar.seat0_ci[0]:.1%}-{ar.seat0_ci[1]:.1%}".rjust(12),
            row("max |card lift|", max((abs(c.lift) for c in br.cards), default=0),
                max((abs(c.lift) for c in ar.cards), default=0)),
            row("hit turn limit", br.timeout_rate, ar.timeout_rate),
            f"  {'issues flagged':<26}{len(br.issues):>12}{len(ar.issues):>12}",
            row("objective (lower=fairer)", res.base_score["total"],
                res.best_score["total"], pct=False),
            "",
            "VERIFIED: the improvement holds on held-out seeds." if res.verified
            else "NOT VERIFIED."]
    out += [f"Note: {n}" for n in res.notes]
    if ar.issues:
        out += ["", "Remaining issues after the change:"]
        out += [f"  [{i.kind}] {i.message}" for i in ar.issues]
    return "\n".join(out)
