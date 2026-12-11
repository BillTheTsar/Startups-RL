# Lowering the demonstration share did not establish an improvement

The 16/112 challenger finished ahead of 37 of 51 rivals on average, the same count as the 64/64 control. It lost ground against M3, its weakest opponent. Neither model reached the all-rivals goal. Keep the existing reference checkpoints. No policy was promoted.

## Held-out results

Each frozen policy played the same 5,000 new tables. All 20,000 games settled. Each rival occupied 294 or 295 seats per policy. A margin is the fraction of encounters the learner finished above that rival minus the fraction below. Larger values are better.

| Checkpoint | Placement | Soft minimum | Positive margins | Simultaneous lower bounds above zero | M3 margin |
|---|---:|---:|---:|---:|---:|
| 9,600 reference | +0.2137 | −0.0439 | 34/51 | 21/51 | −0.2211 |
| 14,400 frozen parent | +0.2762 | −0.0101 | 38/51 | 26/51 | −0.2653 |
| 19,200 control, 64/64 | +0.2502 | −0.0278 | 37/51 | 28/51 | −0.2551 |
| 19,200 challenger, 16/112 | +0.2699 | −0.0970 | 37/51 | 26/51 | −0.4524 |

| Challenger minus control | Change | Paired 95% interval |
|---|---:|---:|
| Soft minimum, primary | −0.0692 | [−0.1436, +0.0091] |
| Placement | +0.0197 | [−0.0195, +0.0580] |
| M3 margin | −0.1973 | [−0.3447, −0.0464] |

The two aggregate intervals include zero. Relative to its own 14,400 parent, the challenger lost 0.0869 on the soft minimum with paired 95% interval [−0.1587, −0.0105]. Its placement change was −0.0063 [−0.0461, +0.0321]. Against 9,600 it gained 0.0562 placement [+0.0168, +0.0963], while its soft-minimum change was −0.0531 [−0.1316, +0.0257].

## Where performance moved

The challenger improved 34 observed margins, held one unchanged and lost ground on 16. The largest decline was against M3. Across its 294 seats the control finished ahead 106 times, tied 7 and trailed 181. The challenger finished ahead 78 times, tied 5 and trailed 211.

These twelve rivals had negative observed margins for every policy in the previous 24,000-game comparison. Each new endpoint led just one of the twelve. The control led RankingPlayer5 and the challenger led RankingPlayer17.

| Rival | 9,600 | 14,400 | Control | Challenger | Change [paired 95%] |
|---|---:|---:|---:|---:|---:|
| ThresholdPlayer2 (M3) | −0.2211 | −0.2653 | −0.2551 | −0.4524 | −0.1973 [−0.3447, −0.0464] |
| ThresholdPlayer3 | −0.0204 | −0.1020 | −0.1599 | −0.1565 | +0.0034 [−0.1344, +0.1382] |
| ThresholdPlayer4 | −0.1020 | −0.0612 | −0.0680 | −0.1259 | −0.0578 [−0.2040, +0.0878] |
| RankingPlayer2 | −0.0612 | −0.0374 | −0.0442 | −0.0068 | +0.0374 [−0.1181, +0.1931] |
| RankingPlayer4 | −0.2279 | −0.0408 | −0.1463 | −0.0918 | +0.0544 [−0.0952, +0.2000] |
| RankingPlayer5 | +0.0238 | +0.0408 | +0.0340 | −0.0068 | −0.0408 [−0.1929, +0.1074] |
| RankingPlayer7 | −0.1224 | −0.1224 | −0.1259 | −0.0782 | +0.0476 [−0.1038, +0.1971] |
| RankingPlayer9 | −0.1871 | −0.1973 | −0.0068 | −0.1361 | −0.1293 [−0.2857, +0.0172] |
| RankingPlayer12 | −0.3129 | −0.2075 | −0.2721 | −0.2109 | +0.0612 [−0.0852, +0.2007] |
| RankingPlayer15 | −0.1224 | −0.1429 | −0.1803 | −0.1122 | +0.0680 [−0.0823, +0.2174] |
| RankingPlayer17 | −0.0510 | +0.0204 | −0.1122 | +0.0306 | +0.1429 [−0.0137, +0.2930] |
| RankingPlayer18 | −0.0374 | −0.0646 | −0.0748 | −0.0714 | +0.0034 [−0.1541, +0.1634] |

Intervals use 5,000 paired resamples of entire tables. Individual rival intervals are pointwise. Only the separate simultaneous bounds support a claim about all 51 margins together. One training seed limits conclusions about repeatability.

## Diagnostic checks after evaluation

M3 had a large influence on the primary result. Recomputing the soft minimum over the other 50 margins on the same tables gave a change of +0.0252 [−0.0250, +0.0759]. The average margin change across the twelve difficult rivals was −0.0006 [−0.0467, +0.0453]. The change in mean return using the original frozen weights was −0.00125 [−0.01249, +0.00940]. These sensitivity checks reuse the paired bootstrap draws. The all-rivals decision includes M3.

On the 1,286 held-out tables where the learner moved first, the opening draw was compulsory. We reconstructed the first play from the deck seed and evaluated each saved online network on that same observation with the legal mask. Realised returns use the original fixed weights and outcomes joined by game number. Beating every opponent on every one of these tables would average +0.3088.

| Checkpoint | Mean predicted best opening value | Mean realised return | Prediction error on the parent's terminal rows (RMSE) |
|---|---:|---:|---:|
| 14,400 parent | +0.2582 | +0.0210 | 0.1316 |
| 64/64 control | +0.3647 | +0.0034 | 0.2717 |
| 16/112 challenger | +0.3192 | +0.0140 | 0.2877 |

Lower demonstration sampling reduced the average opening overestimate. Both continuations remained optimistic and lost accuracy on the same 1,460 historical terminal state-action pairs from the parent's recent buffer. Those rows were previously used for learning, so this measures retention. The challenger still fit its own recent terminals closely (RMSE 0.0976). The replay change alone did not resolve either the retention problem or the M3 weakness.

## Execution and verification

The queue ran locally from 09:48 to 11:14 GMT on 11 December 2026. Both arms completed 4,800 new settled games using identical training plans. All 9,600 training rewards matched the fixed vector. Each arm had twelve separate 1,000-game progress evaluations. No training, progress or held-out attempts were capped. No admissions, promotions or replay refreshes occurred.

| Arm | Updates | Actual demonstration rows | Actual recent rows |
|---|---:|---:|---:|
| Control | 127,882 | 8,184,448 | 8,184,448 |
| Challenger | 127,688 | 2,043,008 | 14,301,056 |

The fresh control reproduced the previous 19,200 fixed checkpoint exactly in its online and target networks, optimizer, replay buffers, random streams, game history and evaluations. The two serialized recovery files have different hashes because the run metadata differs. The 194-update difference between arms follows from different numbers of focal decisions under the unchanged one-update-per-transition rule.

[Experiment design](README.md) · [Launch receipt](../../results/training/m3_replay_proportion_14400_19200/launch.json) · [Control checks](../../results/training/m3_replay_proportion_14400_19200/control/verification.json) · [Challenger checks](../../results/training/m3_replay_proportion_14400_19200/challenger/verification.json) · [All paired comparisons](../../results/evaluation/m3_replay_proportion_19200_heldout_5000/report.md) · [Machine-readable results](../../results/evaluation/m3_replay_proportion_19200_heldout_5000/comparison.json)
