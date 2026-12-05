# Undervisited Radar v2 (rebuild)

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sintajojoo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/sintajojoo/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Breakout](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of Roblox games (14 days of daily visits each), rank the
undervisited games (under 25,000 visits) most likely to reach 100,000
visits within 30 days.

## Model

An ensemble of two OLS regressions on `log(future30 + 1)`, fitted from the
12 public practice snapshots (2,325 eligible games):

- **Model D** — level, log-slope, momentum, live mean, favourites,
  session length, and the last-3-days / live-mean ratio.
- **Model F** — D plus `log(visits + 1)` and `log(days since release)`.

`P(breakout)` is the average of the two models'
`1 - Phi((log(100000 - visits) - pred) / sigma)`. The answer lists the
games with `P > 0.15`, clamped to 3–10 picks.

Three corrections on top of the plain OLS:

1. **Spike penalty.** A one-day spike (`max/median > 4`) with no follow
   through (`momentum < 1.2`) is a flash, not growth: prediction −0.5
   and probability × 0.5.
2. **Steady-grower correction (new in v2).** A game growing steadily
   (log-slope > 0.10 over at least 7 live days, no spike) compounds, and
   a linear-in-logs OLS underestimates that compounding. Its
   log-future prediction is lifted by +0.40 before the probability is
   computed.
3. **No-breakout-week gate (soft z-score, new in v2).** Three snapshot
   signals — platform last-7/first-7, mean last-3/live-mean drift, and
   the share of eligible games with a positive slope — combine into one
   z-score. On a snapshot of 100+ games with z < 0 the week looks like a
   no-breakout week and the answer is empty.

## Scores (public examples, reference checker)

| Case | Score | Bar | Result |
| --- | --- | --- | --- |
| ex1 | 1.0000 | 1.0 | pass |
| p01 | 0.4693 | 0.4 | pass |
| p02 | 0.4693 | 0.4 | pass |
| p03 | 0.6367 | 0.4 | pass |
| p04 | 0.5531 | 0.4 | pass |
| p05 | 0.6367 | 0.4 | pass |
| p06 | 0.4791 | 0.4 | pass |
| p07 | 0.5072 | 0.4 | pass |
| p08 | 0.7168 | 0.4 | pass |
| p09 | 0.6055 | 0.4 | pass |
| p10 | 1.0000 | 0.4 | pass |
| p11 | 1.0000 | 0.4 | pass |
| p12 | 1.0000 | 0.4 | pass |

Dev total **100/100** (practice 96/96 + ex1 4/4). Leave-one-snapshot-out
(weights refit without the tested snapshot): **96/96** — all 12 pass,
including p06 (0.49). v1 scored 92/100 dev and 88/96 LOO; v2's gain is
the steady-grower correction flipping p06 plus wider margins on the
normal and viral weeks.

## Files

- `main.ts` — the entry (Node 22, no dependencies, no stdout, no
  randomness, no wall clock). Reads `/input/<id>.in`, writes
  `/output/<id>.out`.
- `weights.json` — fitted OLS weights, sigmas, thresholds, and the
  gate/correction parameters.
- `LICENSE` — MIT.
