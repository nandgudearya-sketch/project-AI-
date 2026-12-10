"""Summarize human playtest sessions logged in a CSV file.

    python -m balancer.evaluation.playtests docs/playtests.csv

One row per game, with these columns (see docs/PLAYTESTS.md):

    date, player, game, difficulty, human_seat, winner, human_score, ai_score, notes

``winner`` is ``human``, ``ai`` or ``draw``. The summary gives the AI's score
(a draw counts as half a win) with a 95% Wilson interval, overall and per
game, difficulty and seat, so the report can state how the agents fared
against people with the same statistics used everywhere else.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

from ..analysis.balance import wilson

COLUMNS = ["date", "player", "game", "difficulty", "human_seat", "winner",
           "human_score", "ai_score", "notes"]
RESULTS = {"ai": 1.0, "human": 0.0, "draw": 0.5}


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        rows = []
        for n, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values()):
                continue                       # skip blank lines
            winner = (row["winner"] or "").strip().lower()
            if winner not in RESULTS:
                raise ValueError(f"line {n}: winner must be human, ai or draw, not '{row['winner']}'")
            row["winner"] = winner
            rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        ai = RESULTS[r["winner"]]
        groups[("all", "all games")].append(ai)
        groups[("game", r["game"].strip())].append(ai)
        groups[("difficulty", r["difficulty"].strip())].append(ai)
        groups[("human seat", r["human_seat"].strip())].append(ai)
        groups[("player", r["player"].strip())].append(ai)
    out = []
    for (kind, name), vals in groups.items():
        k, n = sum(vals), len(vals)
        out.append({"group": kind, "name": name, "games": n, "ai_score": k / n,
                    "ci": wilson(k, n)})
    order = ["all", "game", "difficulty", "human seat", "player"]
    return sorted(out, key=lambda d: (order.index(d["group"]), d["name"]))


def format_summary(summary):
    if not summary:
        return "No games logged yet."
    lines = ["AI score against human players (draw = half a win), 95% Wilson interval", "",
             f"  {'group':<12}{'name':<18}{'games':>6}{'AI score':>10}{'95% CI':>16}"]
    for s in summary:
        lo, hi = s["ci"]
        lines.append(f"  {s['group']:<12}{s['name']:<18}{s['games']:>6}"
                     f"{s['ai_score']:>10.1%}{f'{lo:.0%}-{hi:.0%}':>16}")
    lines += ["", "With a few dozen games the intervals are wide; report them, not just the rate."]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "docs/playtests.csv"
    print(format_summary(summarize(load(path))))


if __name__ == "__main__":
    main()
