"""Benchmark the tuner's search methods against each other (``balancer bench-tuners``).

For each planted problem, each method gets the same budget of candidate
evaluations, the same agents and the same training seeds, and is repeated
with several random seeds. A run *fixes* the problem when its proposal both
verifies on held-out seeds and makes the planted issue disappear from the
held-out report.

Each case also offers the tuner distractor parameters that have nothing to do
with the planted problem, as a designer would not know in advance which knob
is wrong. A good method should fix the problem *and* leave those alone.

Reported per method and case: fix rate (with a Wilson interval, since it is a
proportion over a handful of runs), mean held-out objective, mean number of
parameters changed, and how often a distractor was touched.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass

from ..analysis.balance import wilson
from ..games import GAMES
from ..tune import METHODS, TuneConfig, tune

# (name, game, preset, planted issue (kind, subject), relevant params, distractors)
CASES = [
    ("seat compensation", "ember", "planted_seat", ("seat", "first"),
     ["p2_start_points", "p2_extra_cards"], ["target_points", "max_energy"]),
    ("overpowered card", "ember", "planted_card", ("dominant", "flare"),
     ["flare.cost", "flare.points"], ["blaze.cost", "spark.points"]),
    ("cheap engine", "ember", "planted_engine", ("dominant", "hearth"),
     ["hearth.cost", "hearth.growth"], ["ember.points", "kindle.cost"]),
]


@dataclass
class BenchRun:
    case: str
    method: str
    repeat: int
    fixed: bool
    verified: bool
    objective_before: float
    objective_after: float
    seat_after: float
    n_changed: int
    touched_distractor: bool
    evaluations: int
    changes: dict
    seconds: float


def _available(cases):
    out = []
    for case in cases:
        name, game, preset, issue, relevant, distract = case
        space = GAMES[game].PARAM_SPACE
        relevant = [k for k in relevant if k in space]
        distract = [k for k in distract if k in space]
        if relevant:
            out.append((name, game, preset, issue, relevant, distract))
    return out


def benchmark_tuners(methods=METHODS, repeats=3, budget=40, games=300, verify_games=1500,
                     cases=None, workers=None, log=print, prune=False) -> list[BenchRun]:
    runs = []
    for name, game, preset, (kind, subject), relevant, distract in _available(cases or CASES):
        params = GAMES[game].preset_params(preset)
        for method in methods:
            for rep in range(repeats):
                cfg = TuneConfig(tunables=relevant + distract, games=games,
                                 iterations=budget, budget=budget, method=method,
                                 seed=rep, verify_games=verify_games, prune=prune,
                                 prune_games=verify_games if prune else None)
                t = time.time()
                res = tune(game, params, cfg, workers=workers, log=None)
                fixed = res.verified and not res.best_report.has(kind, subject)
                run = BenchRun(name, method, rep, fixed, res.verified,
                               res.base_score["total"], res.best_score["total"],
                               res.best_report.seat0_score, len(res.changes),
                               any(k in res.changes for k in distract), res.evaluations,
                               {k: list(v) for k, v in res.changes.items()},
                               time.time() - t)
                runs.append(run)
                if log:
                    ch = ", ".join(f"{k} {a}->{b}" for k, (a, b) in res.changes.items())
                    log(f"  {name:<18} {method:<7} run {rep + 1}: "
                        f"{'FIXED' if fixed else 'not fixed':<9} "
                        f"objective {run.objective_before:.3f} -> {run.objective_after:.3f}"
                        f"  [{ch or 'no change'}]")
    return runs


def summarize(runs: list[BenchRun]) -> list[dict]:
    rows = []
    keys = sorted({(r.case, r.method) for r in runs},
                  key=lambda k: (k[0], METHODS.index(k[1]) if k[1] in METHODS else 99))
    for case, method in keys:
        rs = [r for r in runs if r.case == case and r.method == method]
        k = sum(r.fixed for r in rs)
        rows.append(dict(
            case=case, method=method, runs=len(rs), fixed=k,
            fix_ci=wilson(k, len(rs)),
            objective_after=statistics.fmean(r.objective_after for r in rs),
            changed=statistics.fmean(r.n_changed for r in rs),
            distractor_rate=sum(r.touched_distractor for r in rs) / len(rs),
            evaluations=statistics.fmean(r.evaluations for r in rs)))
    for method in sorted({r.method for r in runs}, key=METHODS.index):
        rs = [r for r in runs if r.method == method]
        k = sum(r.fixed for r in rs)
        rows.append(dict(
            case="ALL", method=method, runs=len(rs), fixed=k, fix_ci=wilson(k, len(rs)),
            objective_after=statistics.fmean(r.objective_after for r in rs),
            changed=statistics.fmean(r.n_changed for r in rs),
            distractor_rate=sum(r.touched_distractor for r in rs) / len(rs),
            evaluations=statistics.fmean(r.evaluations for r in rs)))
    return rows


def format_bench(rows: list[dict], budget: int) -> str:
    out = [f"=== Tuner benchmark (same budget: {budget} candidates per run) ===",
           f"  {'case':<19}{'method':<8}{'fixed':>8}{'95% CI':>14}{'objective':>11}"
           f"{'changes':>9}{'distractor':>12}"]
    last = None
    for r in rows:
        if last is not None and r["case"] != last:
            out.append("")
        last = r["case"]
        lo, hi = max(0.0, r["fix_ci"][0]), min(1.0, r["fix_ci"][1])
        out.append(f"  {r['case']:<19}{r['method']:<8}{r['fixed']:>4}/{r['runs']:<3}"
                   f"{f'{lo:.0%}-{hi:.0%}':>14}{r['objective_after']:>11.3f}"
                   f"{r['changed']:>9.1f}{r['distractor_rate']:>12.0%}")
    out += ["",
            "fixed: proposal verified on held-out seeds and the planted issue is gone.",
            "objective: held-out imbalance after the change (lower is fairer).",
            "distractor: share of runs that changed a parameter unrelated to the problem."]
    return "\n".join(out)


def runs_to_dicts(runs):
    return [asdict(r) for r in runs]


def bench_figure(rows: list[dict], out_dir: str):
    """Grouped bars of fix rate per case and method, with Wilson intervals.

    Returns the PNG path, or None if matplotlib is not installed.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return None
    import os

    from .figures import _pct, _plt, _save
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    cases = list(dict.fromkeys(r["case"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    colours = ["#2a78d6", "#eb6834", "#3b9a6b", "#8a5cc2"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.8 / len(methods)
    for j, m in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for i, c in enumerate(cases):
            r = next((r for r in rows if r["case"] == c and r["method"] == m), None)
            if r is None:
                continue
            rate = r["fixed"] / r["runs"]
            xs.append(i + (j - (len(methods) - 1) / 2) * width)
            ys.append(rate)
            lo.append(max(0.0, rate - max(0.0, r["fix_ci"][0])))
            hi.append(max(0.0, min(1.0, r["fix_ci"][1]) - rate))
        ax.bar(xs, ys, width * 0.92, yerr=[lo, hi], capsize=3, label=m,
               color=colours[j % len(colours)], error_kw=dict(ecolor="#52514e", lw=1))
    ax.set_xticks(range(len(cases)), cases)
    ax.set_ylim(0, 1.05)
    _pct(ax, "y")
    ax.set_ylabel("runs that fixed the problem")
    ax.set_title("Tuner search methods on planted problems (equal budget)")
    ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, out_dir, "tuner_benchmark",
          ["case", "method", "runs", "fixed", "ci_low", "ci_high", "objective_after",
           "changed", "distractor_rate"],
          [[r["case"], r["method"], r["runs"], r["fixed"], f"{max(0.0, r['fix_ci'][0]):.3f}",
            f"{r['fix_ci'][1]:.3f}", f"{r['objective_after']:.4f}", f"{r['changed']:.2f}",
            f"{r['distractor_rate']:.2f}"] for r in rows])
    plt.close(fig)
    return os.path.join(out_dir, "tuner_benchmark.png")
