# Double DQN recovered some lost ground at 24,000 games

**Keep the frozen 14,400 model as the benchmark.** With the original 64/64 replay split, Double DQN improved the soft minimum over plain DQN at the same training length. Neither Double DQN continuation established an improvement over the parent. Reducing demonstrations to 16 rows per batch gave no demonstrated benefit on the primary metric. No policy reached the goal of beating every reproducible rival.

## Five policies on the same 5,000 fresh tables

All 25,000 games settled. Higher scores are better. Placement is half of the number of opponents beaten minus half of the number lost to. Soft minimum gives the weakest margins the most influence. A margin is the proportion of rival seats beaten minus the proportion lost. The simultaneous column counts rivals whose lower 95% bounds exceed zero after accounting for all 51 comparisons.

| Checkpoint | Soft minimum | Placement | Positive margins | Simultaneous | M3 margin | Mean of 12 difficult margins |
|---|---:|---:|---:|---:|---:|---:|
| 9,600 reference | −0.0434 | +0.2175 | 35/51 | 24/51 | −0.1837 | −0.1366 |
| 14,400 frozen parent | −0.0095 | +0.2805 | 36/51 | 28/51 | −0.2449 | −0.1015 |
| 24,000 plain DQN 64/64 | −0.1201 | +0.1608 | 32/51 | 21/51 | −0.3435 | −0.2063 |
| 24,000 Double DQN 64/64 | −0.0413 | +0.2294 | 37/51 | 25/51 | −0.2755 | −0.1358 |
| 24,000 Double DQN 16/112 | −0.0815 | +0.1879 | 35/51 | 20/51 | −0.2687 | −0.1874 |

The primary contrast was fixed before either Double DQN endpoint was evaluated. All changes below are first policy minus second, with paired 95% intervals.

| Comparison | Soft minimum | Placement | M3 margin |
|---|---:|---:|---:|
| Double 16/112 vs Double 64/64 | −0.0402 [−0.0893, +0.0083] | −0.0415 [−0.0809, −0.0018] | +0.0068 [−0.1361, +0.1490] |
| Double 64/64 vs plain 64/64 | +0.0789 [+0.0275, +0.1286] | +0.0686 [+0.0296, +0.1079] | +0.0680 [−0.0734, +0.2099] |
| Double 64/64 vs parent | −0.0318 [−0.0828, +0.0226] | −0.0511 [−0.0906, −0.0120] | −0.0306 [−0.1771, +0.1164] |
| Double 16/112 vs parent | −0.0720 [−0.1235, −0.0193] | −0.0926 [−0.1336, −0.0538] | −0.0238 [−0.1809, +0.1323] |
| Double 64/64 vs 9,600 | +0.0021 [−0.0485, +0.0564] | +0.0119 [−0.0276, +0.0508] | −0.0918 [−0.2349, +0.0505] |

The primary interval includes zero and allows only a small positive effect at its upper end. The secondary placement interval narrowly excludes zero. The reference comparison matters because plain DQN itself regressed by −0.1106 [−0.1653, −0.0527] on soft minimum versus 14,400. Double DQN 64/64 recovered much of that loss and ended close to 9,600.

[All ten comparisons and the twelve individual difficult rivals](../../results/evaluation/m3_double_dqn_24000_heldout_5000/joint_report.md) · [Full results for all 51 rivals](../../results/evaluation/m3_double_dqn_24000_heldout_5000/joint_comparison.json) · [Diagnostic estimates](../../results/evaluation/m3_double_dqn_24000_heldout_5000/diagnostics.json)

Each rival occupied 294 or 295 seats. The game log can arrive out of order. Verification joined on game number, masked the focal ID, compared the full schedules and recomputed outcomes from final scores. Five thousand bootstrap draws resampled whole tables together across policies, preserving repeated opponent seats. A separate calculation reproduced all 530 point estimates and intervals across ten contrasts. These intervals capture evaluation sampling for **one training seed**. Secondary and per-rival intervals are pointwise. Only the simultaneous test addresses the full 51-rival goal.

## Why longer training still stalls

**The weak matchups persist.** Both Double DQN policies beat M3 (ThresholdPlayer2) in 103 of 294 seats across 288 tables. The 64/64 policy tied seven and lost 184. The 16/112 policy tied nine and lost 182. Its small M3 increase came from two more ties. Among the 12 previously negative rivals, 64/64 led only RankingPlayer17 and 16/112 led none. The 16/112 model lost ground on 33 of 51 observed margins, including nine of the 12 difficult rivals. Its worst margin was −0.2891 against RankingPlayer12. RankingPlayer4 also remained negative at −0.2483 versus −0.1497 for 64/64.

As an exploratory summary, switching from plain to Double DQN at 64/64 increased the simple mean of those 12 margins by +0.0706 [+0.0255, +0.1156]. Switching Double DQN to 16/112 then reduced it by −0.0516 [−0.1000, −0.0063]. This broader loss matters independently of M3.

**The models still overvalue the opening.** On the 1,244 held-out tables where the learner started, the draw was compulsory. The first play therefore gives identical observations and legal choices for every policy. Beating all three rivals every time would average +0.3122 under the fixed weights. The 9,600 reference predates that reward, so we only rescored its outcomes.

| Checkpoint | Best legal opening prediction | Actual opening return | All-table fixed return | Parent terminal RMSE | Own terminal RMSE |
|---|---:|---:|---:|---:|---:|
| 9,600 | — | +0.0037 | −0.0140 | — | — |
| 14,400 | +0.2586 | +0.0010 | −0.0032 | 0.1316 | 0.1316 |
| Plain 64/64 | +0.5081 | −0.0270 | −0.0340 | 0.3156 | 0.1174 |
| Double 64/64 | +0.4914 | −0.0073 | −0.0131 | 0.3258 | 0.1169 |
| Double 16/112 | +0.2952 | −0.0202 | −0.0264 | 0.3312 | 0.0872 |

Double DQN 64/64 still predicted more than the average available for perfect results on those openings. The 16/112 split brought its average prediction down substantially, yet its realised fixed reward over all tables fell by −0.0133 [−0.0248, −0.0026] relative to 64/64. The two networks chose different opening moves on 161 of 1,244 observations. Lower average prediction error alone cannot establish better move selection.

**Recent fit and retention diverge.** On the same 1,460 labelled terminal state-action pairs from the parent's recent replay, prediction error grew to more than twice the parent's level for every continuation. The 16/112 model fit its own recent terminal rows most closely and had the largest error on the parent's rows. This is consistent with forgetting. Those rows were used for learning, and own-buffer distributions differ, so this diagnostic cannot prove that forgetting caused the game losses.

**The objective gives weak rivals different influence as performance changes.** M3 receives 9.3% of the total fixed coefficient weight under uniform opponent sampling. On the held-out 64/64 Double DQN endpoint, 20.4% of the local sensitivity of the soft minimum was on M3. Improving the average reward can leave a weak rival behind. The 16/112 result also declined under the original reward itself, so the difference in objectives explains only part of the problem.

The most useful next diagnostic would compare the ranking of plausible actions against realised outcomes at the same decision points, especially in the persistent losing matchups. The current data measure the value of the chosen action. They do not reveal what would have happened under an unchosen action. No further training or counterfactual games were run.

## Earlier comparisons

On the [earlier reward-cadence holdout](../../results/evaluation/m3_fixed_slow_fast_24000_heldout_5000/report.md), fixed, slow and fast lost ground against 40, 47 and 37 of the 51 rivals relative to 14,400. These are directions of observed changes. They are not individual significance tests. Under the original frozen weights, mean return was −0.0063 at 9,600 and −0.0101 at 14,400, then −0.0289 for fixed, −0.0399 for slow and −0.0223 for fast. This deterioration survived rescoring all five policies under one reward.

The [earlier plain DQN replay comparison](../replay_proportion/RESULTS.md) stopped at 19,200. There, changing to 16/112 reduced the M3 margin by 0.1973, with a paired 95% interval of −0.3447 to −0.0464 for the change. That test used a different horizon and separate held-out tables. Without a plain 16/112 endpoint at 24,000, these studies do not establish a replay-by-algorithm interaction.

## Execution checks

The local RTX 5080 ran 64/64 first and then 16/112 on 11 December 2026. Each branch independently inherited the 14,400 recovery, including both networks, optimizer, replay contents and random streams. The [design and receipts](README.md) describe the zero-game CLI checks and disposable CUDA updates. Masked online values selected the legal action and target weights scored that same action. Terminal rewards bypassed next-state inference. Both training continuations used the same 9,600 plans and original reward vector. Neither had a training cap, promotion, pool admission or replay refresh.

| Arm and retained checkpoint | New settled games | Updates | Demonstration rows | Recent rows |
|---|---:|---:|---:|---:|
| [64/64 at 19,200](../../results/training/m3_double_dqn_14400_24000/milestones/19200/receipt.json) | 4,800 | 127,906 | 8,185,984 | 8,185,984 |
| [64/64 at 24,000](../../results/training/m3_double_dqn_14400_24000/milestones/24000/receipt.json) | 9,600 | 256,000 | 16,384,000 | 16,384,000 |
| [16/112 at 19,200](../../results/training/m3_double_dqn_14400_24000/recent_112/milestones/19200/receipt.json) | 4,800 | 127,322 | 2,037,152 | 14,260,064 |
| [16/112 at 24,000](../../results/training/m3_double_dqn_14400_24000/recent_112/milestones/24000/receipt.json) | 9,600 | 255,280 | 4,084,480 | 28,591,360 |

Counts are cumulative from the branch point. The policies made different numbers of decisions under the same one-update-per-transition rule. The saved [plain control](../../results/training/m3_double_dqn_14400_24000/comparator.json) matched the parent, training schedules, reward settings and gameplay. Its paths, cadence identifiers and frozen-schedule marker differed. The earlier fresh plain DQN 64/64 run reproduced the fixed 19,200 state, including optimizer, replay and RNG. We used the existing plain 24,000 checkpoint without training another control.

The [dashboard](../../results/training/m3_double_dqn_14400_24000/combined_dashboard.json) contains 24 progress blocks of 1,000 attempts per arm. M3 margins were negative in 23 blocks for each arm. RankingPlayer4 margins were negative in 23 blocks for 64/64 and 21 for 16/112. One [16/112 progress game at 23,200](../../results/training/m3_double_dqn_14400_24000/recent_112/challenger/cap_traces/evaluation_23200_108.json) repeated a 16-action sequence and reached the 1,000-action cap. That progress check used 999 settled results. All progress games are separate from the final comparison.
