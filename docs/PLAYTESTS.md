# Human playtests

The proposal claims that our agents play reasonably against people. These
sessions test that claim. Log every game, including losses and draws, so the
results are not cherry-picked.

## How to run a session

1. Start the web demo: `python -m balancer web`.
2. Choose a game and set the opponent to **Hard** (MCTS). Play some games
   going first and some going second.
3. After each game, add one row to `docs/playtests.csv`:

| Column | What to write |
| --- | --- |
| `date` | Date of the game, e.g. `2026-12-10` |
| `player` | Who played |
| `game` | `ember`, `claim`, `pig` or `nim` |
| `difficulty` | `easy`, `medium` or `hard` |
| `human_seat` | `1` if you went first, `2` if second |
| `winner` | `human`, `ai` or `draw` |
| `human_score`, `ai_score` | Final scores |
| `notes` | One line, e.g. "AI saved Siphon until I was close to 40" |

Aim for about 10 games per person, at least 30 in total.

## Summarize the results

```bash
python -m balancer.evaluation.playtests docs/playtests.csv
```

This prints the AI's score against people, overall and by game, difficulty,
seat and player, each with a 95% confidence interval. Put the overall line and
any notable notes in the report's "Human playtests" section.
