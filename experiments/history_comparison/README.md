# Startups · Comparing 16 completed runs

15 December 2026 · [Scores and sensitivity checks](scores.csv) · [All 176 progress checks](checkpoints.csv)

**Use the 25% blend for the tested Q-learning continuations. Choose GRU for the two actor methods.** GRU PPO had the best coverage of rivals. GRU A2C had the highest average placement score. Neither cleared the study’s all-rivals requirement.

## How to read the scores

Each metric gets 30% of its separate 5,000-table final and 70% of the mean of its three highest 1,000-table progress checks. Each selected check contributes 23⅓%. We selected the three independently for each column, using the earliest game in an exact tie. Scores use unrounded data. A row describes a run and can combine several different model states.

Higher is better in every column. Placement is half the sum of three head-to-head results, ranging from −1.5 to +1.5. Softmin emphasizes margins against the toughest rivals. A positive rival is one the policy finished ahead of more often than it finished behind. Weighted counts can be fractional.

| Run | Method | Variant | Mean placement | Softmin | Positive / 54 |
|---:|---|---|---:|---:|---:|
| 1 | DQN · Snapshot | Base / S1 | 0.4197 | 0.1168 | 49.27 |
| 3 | DQN · Snapshot | Blend / S1 | 0.4553 | 0.1033 | 47.83 |
| 2 | DQN · Snapshot | Base / S2 | 0.4194 | 0.0812 | 47.77 |
| 4 | DQN · Snapshot | Blend / S2 | 0.4332 | 0.0935 | 49.00 |
| 5 | Double DQN · Snapshot | Base / S1 | 0.4423 | 0.1000 | 47.23 |
| 7 | Double DQN · Snapshot | Blend / S1 | 0.4356 | 0.0848 | 48.17 |
| 6 | Double DQN · Snapshot | Base / S2 | 0.3954 | 0.0677 | 46.40 |
| 8 | Double DQN · Snapshot | Blend / S2 | 0.4391 | 0.0862 | 47.53 |
| 10 | Double DQN · Full history | Base / S1 | 0.3834 | 0.0654 | 45.03 |
| 12 | Double DQN · Full history | Blend / S1 | 0.4021 | 0.0587 | 46.53 |
| 11 | Double DQN · Full history | Base / S2 | 0.3637 | 0.0529 | 44.77 |
| 13 | Double DQN · Full history | Blend / S2 | 0.3845 | 0.0566 | 45.80 |
| 9 | PPO · Full history | GRU | 0.6189 | 0.2132 | 53.23 |
| 20 | PPO · Full history | Transformer | 0.4656 | 0.0487 | 46.17 |
| 16 | A2C · Full history | GRU | 0.6374 | 0.1949 | 52.47 |
| 19 | A2C · Full history | Transformer | 0.5273 | 0.0793 | 48.00 |

## Experiment 1 · Reward

We compared blend with base six times, each at the same seed, starting model and input type. Each pair has the same weight. S1 and S2 identify seeds 2026121301 and 2026121302. The four actor runs all used base and contribute nothing to this comparison.

| Cohort | Placement | Softmin | Positive / 54 |
|---|---:|---:|---:|
| Base, six runs | 0.40397 | 0.08066 | 46.744 |
| Blend, six runs | 0.42495 | 0.08051 | 47.478 |
| Blend minus base | +0.02098 | −0.00015 | +0.733 |
| Pairs won by blend | 5 of 6 | 3 of 6 | 5 of 6 |

| Blend minus base, two seeds per row | Placement | Softmin | Positive rivals |
|---|---:|---:|---:|
| Snapshot DQN | +0.02469 | −0.00064 | −0.100 |
| Snapshot Double DQN | +0.01848 | +0.00164 | +1.033 |
| Full-history Double DQN | +0.01976 | −0.00145 | +1.267 |

The placement gain was consistent across the three families. Double DQN accounts for the coverage gain. Softmin favored base in all three seed-1 pairs and blend in all three seed-2 pairs. With just two training seeds, the evidence for an improvement against the toughest rivals is inconclusive. There is no direct test of blend in A2C or PPO.

## Experiment 2 · GRU or Transformer

Within each algorithm the two models trained for 24,000 games from scratch with the same seed, 2026121303. All four used full histories and base rewards. The GRU A2C learner used IEEE FP32 for its recurrent operations. Transformer A2C used deterministic operations. These are results for the tested configurations, with one training seed each.

| GRU minus Transformer | Placement | Softmin | Positive rivals | Placement leads in training |
|---|---:|---:|---:|---:|
| A2C | +0.11007 | +0.11553 | +4.47 | 19 of 20 |
| PPO | +0.15326 | +0.16447 | +7.07 | 19 of 20 |

- **For coverage, choose #9 GRU PPO.** It led on weighted softmin and positive rivals. In the final it had positive margins against 53 of 54. Its sole deficit was against RankingPlayer9 with 136 wins, 4 ties and 138 losses. Across all 20 progress checks it averaged 0.5867 placement.
- **For placement, choose #16 GRU A2C.** It finished strongly, averaging 0.6332 across its last three progress checks versus 0.6100 for GRU PPO. Its 5,000-table final also led in placement (0.6034 versus 0.5700) and slightly in softmin (0.1891 versus 0.1855). It had 52 positive rivals, falling short against ThresholdPlayer3 and ThresholdPlayer4.
- **Among Transformers, #19 A2C wins on all three weighted scores.** #20 PPO had higher best-three means on all three. Its placement went from 0.5980 at 21,600 games through 0.3995 at 22,800 to 0.2415 at 24,000. The separate final scored 0.2322. Weak results on both endpoint evaluations make a single unlucky final draw a less convincing explanation. Weighting raises #20’s placement score to 0.4656. Even comparing only best-three means, GRU leads in both algorithms on every metric.

## Sensitivity to checkpoint choice

The regular check at the training endpoint evaluates the same model as the final using a separate schedule. Only the regular check is eligible for the top three. The second row below removes it as well. The final never enters the selection pool.

| Scoring rule | Blend − base placement | Blend − base softmin | Blend − base rivals | GRU placement lead, A2C | GRU placement lead, PPO |
|---|---:|---:|---:|---:|---:|
| Requested 30/70 | +0.02098 | −0.00015 | +0.733 | +0.11007 | +0.15326 |
| 30/70 excluding both endpoint checks from selection | +0.01890 | −0.00085 | +0.539 | +0.11591 | +0.15326 |
| Final only | +0.01937 | +0.01052 | +1.667 | +0.08030 | +0.33780 |
| Best three only | +0.02167 | −0.00473 | +0.333 | +0.12283 | +0.07417 |
| Mean of all training checks | +0.01119 | +0.00883 | +0.208 | +0.12944 | +0.14123 |

Taking the three highest checks cushions a weak finish and also gives extra weight to favorable draws. The twelve Q-learning continuations had eight chances each. The four actor runs had twenty. Within each comparison both sides had the same number of chances. Multiple checkpoints on one training path are correlated. Counting them as independent training seeds would overstate the evidence.

## Verification

- We matched checkpoint and final records by run, file hash and model hash. Only the approved deterministic #19 contributes. The stopped #19 and all pilots are excluded.
- All 16 finals used the same 5,000 tables, opponents, seats and seeds. Recalculation from 80,000 games and 240,000 seat comparisons reproduced placement, softmin at temperature 0.10 and positive counts. All final games settled. Of 176,000 progress tables, three hit the action limit, at #6 game 32,400 and #19 games 9,600 and 12,000. We kept the recorded metrics under the original settlement rule.
- The [scores file](scores.csv) gives the weighted scores, finals, best-three means, selected game numbers, scores excluding the last progress check and full progress means. The [checkpoint file](checkpoints.csv) marks each contributing score with 1.

## Reproducing the comparison

[Experiment 1](../full_history/experiment1.md) covers the twelve continuations. [Experiment 2](../experiment2/README.md) covers the four actor models. The three extra [opponent exports](../../players/neural/history_weights/) are inference inputs. The learned checkpoints and game records remain private.

For each run and metric, sort the progress rows by that metric descending, using ascending game number to break ties. Sum the first three values. Add seven times that sum to nine times the corresponding final value from the scores file, then divide by 30. This uses the full precision in the CSV files. The separate final has no row in the progress file.
