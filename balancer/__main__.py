"""Command-line interface.  Run ``python -m balancer --help``."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

from .agents import make_agent
from .analysis import (ablation_by_skill, analyze, format_ablation, format_report,
                       format_skill, run_ablation, skill_gap)
from .games import GAMES, make_game
from .search import card_focus_probe, format_ga, format_probe, ga_search
from .sim import Simulator, play_game
from .tune import METHODS, TuneConfig, format_tune, tune


def _params(args) -> dict:
    cls = GAMES[args.game]
    params = cls.preset_params(args.preset)
    for kv in args.set or []:
        k, _, v = kv.partition("=")
        if k not in params:
            sys.exit(f"Unknown parameter '{k}'. Use 'list' to see parameters.")
        params[k] = type(params[k])(float(v)) if isinstance(params[k], (int, float)) else v
    make_game(args.game, params)  # validate
    return params


def _common(p):
    p.add_argument("--game", default="ember", choices=sorted(GAMES))
    p.add_argument("--preset", default="default", help="parameter preset (see 'list')")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE",
                   help="override parameters, e.g. --set flare.cost=2 target_points=35")
    p.add_argument("--workers", type=int, default=None, help="processes (default: all CPUs)")
    p.add_argument("--seed", type=int, default=0)


def cmd_list(args):
    for name, cls in GAMES.items():
        print(f"{name}: presets = default, {', '.join(cls.PRESETS) or '-'}")
        print("  parameters:")
        for k, v in cls.DEFAULT_PARAMS.items():
            rng = cls.PARAM_SPACE.get(k)
            print(f"    {k:<28}{v!s:>6}   {'tunable ' + str(rng) if rng else ''}")


def cmd_simulate(args):
    params = _params(args)
    labels = make_game(args.game, params).all_action_labels()
    t = time.time()
    with Simulator(args.workers) as sim:
        recs = sim.match(args.game, params, args.agents, args.games, args.seed)
        luck = None
        if args.luck:
            luck = skill_gap(args.game, params, args.strong, "random", args.luck_games, sim=sim)
    rep = analyze(recs, labels)
    print(format_report(rep, f"{args.game} / {args.preset} / {' vs '.join(args.agents)}"))
    if luck:
        print(f"\nSkill vs luck: {luck['strong']} beats random {luck['score']:.1%} "
              f"(CI {luck['ci'][0]:.1%}-{luck['ci'][1]:.1%})")
        if luck["issue"]:
            print(f"  [luck] {luck['issue'].message}")
    print(f"\n({len(recs)} games in {time.time() - t:.1f}s)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"params": params, "report": rep.to_dict(), "luck": luck},
                      f, indent=2, default=str)
        print(f"Saved {args.json}")


def cmd_ablate(args):
    params = _params(args)
    labels = make_game(args.game, params).all_action_labels()
    t = time.time()
    try:
        if args.skill:
            rep = ablation_by_skill(args.game, params, labels, args.skill, args.reference,
                                    args.seeds, workers=args.workers, log=print)
        else:
            rep = run_ablation(args.game, params, labels, args.agent, args.reference,
                               args.seeds, workers=args.workers)
    except (NotImplementedError, ValueError) as e:
        sys.exit(str(e))
    print(format_skill(rep) if args.skill else format_ablation(rep))
    if args.skill and args.figure:
        from .evaluation.figures import skill_figure
        print(f"Saved {skill_figure(rep, args.figure)}")
    print(f"\n({time.time() - t:.1f}s)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"params": params, "ablation": rep.to_dict()}, f, indent=2, default=str)
        print(f"Saved {args.json}")


def cmd_power(args):
    from .analysis import (games_for_card_lift, games_for_seat_effect,
                           minimum_detectable_seat_effect, seeds_for_paired_effect)
    params = _params(args)
    labels = make_game(args.game, params).all_action_labels()
    tests = len(labels)
    pct = lambda x: f"{x:.0%}"
    print(f"=== How many games? ({args.game}, alpha {args.alpha}, power {pct(args.power)}) ===")
    print("\nFirst-player advantage (one test)")
    for e in args.seat_effect:
        n = games_for_seat_effect(e, args.alpha, args.power)
        print(f"  detect {50 + 100 * e:.0f}% vs 50%: {n:>7,} games")
    if args.games:
        mde = minimum_detectable_seat_effect(args.games, args.alpha, args.power)
        print(f"  with {args.games:,} games the smallest detectable edge is "
              f"{mde:.1%} (seat 1 at {0.5 + mde:.1%})")
    if tests:
        # Estimate how often a card is in the opening hand from a short sample.
        with Simulator(args.workers) as sim:
            recs = sim.match(args.game, params, ["random", "random"], 200, args.seed)
        rates = analyze(recs, labels).cards
        hand = sum(c.oh_rate for c in rates) / len(rates)
        print(f"\nCard strength by opening-hand lift ({tests} cards tested together, "
              f"Holm-corrected; a card starts in hand {hand:.0%} of the time)")
        for e in args.card_effect:
            n = games_for_card_lift(e, hand, alpha=args.alpha, power=args.power, tests=tests)
            print(f"  detect a lift of {e:+.0%}: {n:>7,} games")
        if args.pilot:
            print(f"\nCard ablation (pilot of {args.pilot} paired seeds with {args.agent})")
            try:
                rep = run_ablation(args.game, params, labels, args.agent, args.reference,
                                   args.pilot, workers=args.workers)
            except (NotImplementedError, ValueError) as e:
                sys.exit(str(e))
            sd = max(c.se for c in rep.cards) * (2 * args.pilot) ** 0.5
            for e in args.card_effect:
                n = seeds_for_paired_effect(e, sd, args.alpha, args.power, len(rep.cards))
                print(f"  detect a card value of {e:+.0%}: {n:>7,} paired seeds per seat")
            print(f"  (SD of one paired difference, from the pilot: {sd:.2f})")
    print(f"\nA run of this size finds an effect of that size statistically significant "
          f"about {pct(args.power)} of the time. Reports also require a minimum size "
          f"before flagging (seat: outside 50% +/- 2 points; lift: 10 points; "
          f"ablation value: 5 points).")


def cmd_probe(args):
    res = card_focus_probe(args.game, _params(args), args.opponent, args.games,
                           workers=args.workers)
    print(format_probe(res))


def cmd_search(args):
    print("Evolving strategies...")
    res = ga_search(args.game, _params(args), tuple(args.opponents), args.pop,
                    args.generations, args.games, seed=args.seed, workers=args.workers,
                    verify_games=args.verify_games)
    print(format_ga(res))


def cmd_tune(args):
    params = _params(args)
    cfg = TuneConfig(tunables=args.params, agents=tuple(args.agents), games=args.games,
                     iterations=args.iterations, seed=args.seed,
                     verify_games=args.verify_games, method=args.method,
                     budget=args.budget, prune=args.prune)
    print(f"Tuning {', '.join(args.params)} with {args.method} ...")
    try:
        res = tune(args.game, params, cfg, workers=args.workers)
    except ValueError as e:
        sys.exit(str(e))
    print(format_tune(res))


def cmd_bench_tuners(args):
    from .evaluation.tuner_bench import (bench_figure, benchmark_tuners, format_bench,
                                         runs_to_dicts, summarize)
    if args.quick:
        args.repeats, args.budget, args.games, args.verify_games = 2, 12, 200, 600
    t = time.time()
    print(f"Benchmarking {', '.join(args.methods)}: {args.repeats} runs per case, "
          f"{args.budget} candidates each ...")
    runs = benchmark_tuners(args.methods, args.repeats, args.budget, args.games,
                            args.verify_games, workers=args.workers, prune=args.prune)
    rows = summarize(runs)
    print()
    print(format_bench(rows, args.budget))
    print(f"\n({time.time() - t:.0f}s)")
    if args.figure:
        path = bench_figure(rows, args.figure)
        print(f"Saved {path}" if path else "matplotlib not installed; no figure saved")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"summary": rows, "runs": runs_to_dicts(runs)}, f, indent=2,
                      default=str)
        print(f"Saved {args.json}")


def cmd_play(args):
    game = make_game(args.game, _params(args))
    seat = args.seat - 1
    agents = [None, None]
    agents[seat] = make_agent("human")
    agents[1 - seat] = make_agent(args.opponent)
    seed = args.seed or random.randrange(10**6)
    rec = play_game(game, agents, seed)
    print("\n=== Game over ===")
    print(f"Final scores: {rec.scores}")
    if rec.winner is None:
        print("Draw.")
    else:
        print("You win!" if rec.winner == seat else f"{args.opponent} wins.")


def cmd_web(args):
    from .web.server import serve
    serve(args.host, args.port, not args.no_browser, args.workers)


def cmd_evaluate(args):
    from .evaluation import run_all
    run_all(workers=args.workers, quick=args.quick)


def cmd_figures(args):
    from .evaluation.figures import make_figures
    make_figures(args.out, n_seeds=args.seeds, ladder_games=args.ladder_games,
                 workers=args.workers)


def cmd_compare(args):
    from .evaluation.compare import (compare_figure, compare_games, format_compare,
                                     rows_to_dicts)
    t = time.time()
    rows = compare_games(args.games_list, args.agent, args.strong, args.games,
                         args.skill_games, workers=args.workers)
    print(format_compare(rows, args.agent, args.strong))
    print(f"\n({time.time() - t:.1f}s)")
    if args.figure:
        print(f"Saved {compare_figure(rows, args.figure)}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows_to_dicts(rows), f, indent=2, default=str)
        print(f"Saved {args.json}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="balancer",
                                 description="Automated playtesting and balance tuning")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="show games, presets and parameters")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("simulate", help="play many games and print a balance report")
    _common(p)
    p.add_argument("--agents", nargs=2, default=["greedy", "greedy"])
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--luck", action="store_true", help="also measure skill vs luck")
    p.add_argument("--strong", default="mcts:200")
    p.add_argument("--luck-games", type=int, default=100)
    p.add_argument("--json", help="save the report as JSON")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("ablate", help="measure each card's value by swapping it out")
    _common(p)
    p.add_argument("--agent", default="greedy", help="agent used in both seats")
    p.add_argument("--skill", nargs="+", metavar="AGENT",
                   help="compare card value across agents, weakest first, "
                        "e.g. --skill random greedy mcts:50")
    p.add_argument("--figure", metavar="DIR",
                   help="with --skill: also save a chart (needs matplotlib), e.g. docs/figures")
    p.add_argument("--reference", default="ember", help="card swapped in as the baseline")
    p.add_argument("--seeds", type=int, default=500, help="paired seeds per card and seat")
    p.add_argument("--json", help="save the report as JSON")
    p.set_defaults(fn=cmd_ablate)

    p = sub.add_parser("power", help="how many games are needed to detect an effect")
    _common(p)
    p.add_argument("--seat-effect", type=float, nargs="+", default=[0.02, 0.03, 0.05],
                   help="first-player edges to detect, e.g. 0.03 for 53%%")
    p.add_argument("--card-effect", type=float, nargs="+", default=[0.05, 0.10],
                   help="card lifts/values to detect")
    p.add_argument("--games", type=int, help="also show the smallest edge this many detect")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--pilot", type=int, default=0, metavar="SEEDS",
                   help="run a short ablation to size ablation runs too, e.g. 100")
    p.add_argument("--agent", default="greedy")
    p.add_argument("--reference", default="ember")
    p.set_defaults(fn=cmd_power)

    p = sub.add_parser("probe", help="card-focus probe for dominant strategies")
    _common(p)
    p.add_argument("--opponent", default="greedy")
    p.add_argument("--games", type=int, default=300)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("search", help="genetic search for dominant strategies")
    _common(p)
    p.add_argument("--opponents", nargs="+", default=["greedy"])
    p.add_argument("--pop", type=int, default=16)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--games", type=int, default=40, help="games per evaluation")
    p.add_argument("--verify-games", type=int, default=400)
    p.set_defaults(fn=cmd_search)

    p = sub.add_parser("tune", help="propose and verify parameter changes")
    _common(p)
    p.add_argument("--params", nargs="+", required=True, help="parameters the tuner may change")
    p.add_argument("--agents", nargs=2, default=["greedy", "greedy"])
    p.add_argument("--games", type=int, default=800, help="games per candidate")
    p.add_argument("--iterations", type=int, default=25)
    p.add_argument("--verify-games", type=int, default=3000)
    p.add_argument("--method", default="hill", choices=METHODS,
                   help="search method: hill climbing, random search, or cross-entropy")
    p.add_argument("--budget", type=int, default=None,
                   help="max candidates to evaluate (default: iterations x 6)")
    p.add_argument("--prune", action="store_true",
                   help="afterwards, undo changes that make no difference (on separate seeds)")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("bench-tuners",
                       help="compare the tuner's search methods on planted problems")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--repeats", type=int, default=5, help="runs per method and case")
    p.add_argument("--budget", type=int, default=40, help="candidates per run")
    p.add_argument("--games", type=int, default=300, help="games per candidate")
    p.add_argument("--verify-games", type=int, default=1500)
    p.add_argument("--quick", action="store_true", help="small run for a smoke test")
    p.add_argument("--prune", action="store_true", help="prune each run's proposal")
    p.add_argument("--figure", metavar="DIR", help="also save a chart, e.g. docs/figures")
    p.add_argument("--json", help="save every run as JSON")
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=cmd_bench_tuners)

    p = sub.add_parser("play", help="play against an agent in the terminal")
    _common(p)
    p.add_argument("--opponent", default="mcts:200")
    p.add_argument("--seat", type=int, choices=[1, 2], default=1)
    p.set_defaults(fn=cmd_play)

    p = sub.add_parser("web", help="open the browser front end (play + balance lab)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=cmd_web)

    p = sub.add_parser("evaluate", help="run the full evaluation suite")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--quick", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("figures", help="make report charts (needs matplotlib)")
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--seeds", type=int, default=500, help="paired seeds for ablation")
    p.add_argument("--ladder-games", type=int, default=120)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=cmd_figures)

    p = sub.add_parser("compare", help="run the same balance checks on every game")
    p.add_argument("--only", dest="games_list", nargs="+", choices=sorted(GAMES),
                   help="compare only these games")
    p.add_argument("--agent", default="mcts:50", help="self-play agent for each game")
    p.add_argument("--strong", default="mcts:100", help="agent tested against random")
    p.add_argument("--games", type=int, default=600, help="self-play games per variant")
    p.add_argument("--skill-games", type=int, default=200)
    p.add_argument("--figure", metavar="DIR", help="also save a chart, e.g. docs/figures")
    p.add_argument("--json", help="save the results as JSON")
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=cmd_compare)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
