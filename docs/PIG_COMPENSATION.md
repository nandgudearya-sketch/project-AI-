# How many points should Pig Race give the second player?

**Two.** With 2 bonus points the first player scores 50.3% under greedy play
(95% CI 48.5–52.1%, 3,000 games) and 51.0% under MCTS-50 (47.9–54.1%,
1,000 games). The current `compensated` preset gives 4 points, which
over-corrects for both agents: the first player scores only 47.5% under
greedy (45.8–49.3%) and 44.6% under MCTS-50 (41.6–47.7%).

![Pig Race compensation](figures/pig_compensation.png)

Numbers: [`figures/pig_compensation.csv`](figures/pig_compensation.csv).
Each point is the first player's score in self-play, seats swapped every
second game, with a 95% Wilson interval.

What the sweep shows:

- **Going first is worth about 5 points of win rate under greedy play**
  (54.9% with no bonus), and each bonus point removes about 2 of them.
- **MCTS-50 is noisier but agrees.** Its scores for 0–3 points (51–57%) all lie
  above or around 50%, and every value from 4 points up is below 46%.
  Read the 1-point MCTS value (56.6%) with care: neighbouring values are lower,
  so it is probably noise at 1,000 games rather than a real bump.
- **Suggested change:** set the `compensated` preset to `p2_start_points: 2`.
  This file only reports the measurement; the preset is left unchanged until
  the game's author agrees.

Reproduce:

```bash
python -m balancer simulate --game pig --set p2_start_points=2 --agents greedy greedy --games 3000 --seed 101
python -m balancer simulate --game pig --set p2_start_points=2 --agents mcts:50 mcts:50 --games 1000 --seed 101
```
