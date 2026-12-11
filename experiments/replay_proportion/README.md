# Does reducing the fraction of demonstrations improve play?

[Completed results and the twelve difficult rivals](RESULTS.md)

This is a single-seed experiment on the laptop RTX 5080. Both runs start from the frozen scalar 14,400 recovery after 408,100 optimizer updates. Each adds 4,800 settled games and stops at 19,200. Only the proportions sampled for a 128-row gradient update differ.

| Arm | M3 demonstration rows | Recent rows | Fraction from demonstrations |
|---|---:|---:|---:|
| Control | 64 | 64 | 50% |
| Challenger | 16 | 112 | 12.5% |

The primary result is the challenger minus control change in held-out soft minimum at temperature 0.10. A positive lower 95% bound would be evidence of improvement in this lineage. Check both references, placement and individual rivals before drawing a broader conclusion. The all-rivals goal requires all 51 simultaneous lower bounds above zero. There is no automatic promotion or extension.

## What is held constant

The [protocol](../../results/training/m3_replay_proportion_14400_19200/protocol.json) pins the checkpoint hashes, original configuration, frozen reward weights, 51 opponent IDs, deal schedules and private runtime. The [parent](../../results/training/m3_scalar_frozen_adaptive_9600_to_14400/frozen/latest.pt) and [9,600 reference](../../results/training/m3_reward_ab_7200_9600/control/latest.pt) stay in their original folders. The [previous 19,200 control](../../results/training/m3_fixed_slow_fast_14400_24000/milestones/fixed/19200/receipt.json) is used only to check reproducibility after the fresh control finishes.

Both arms keep ordinary DQN, AdamW, the target update schedule, epsilon schedule, clipping, the parent's fixed weights calibrated at training temperature 0.20, and the original training seed 20261209. The two replay partitions start with the same 9,336 demonstration and 40,000 recent transitions. Each keeps its own sampling RNG stream. Changing the draw count changes that stream's subsequent position. Changing the policy can also change game length, so the count of optimizer steps may differ. Both arms retain one update per completed focal transition, with the current trajectory inserted into recent replay only after settlement.

Training draws three independent uniform opponents with replacement. Focal seat, starter, opponents, deal and player seeds are checked by attempt against the parent's saved RNG. A 1,000-action cap discards an unsettled trajectory and consumes the attempt. The run continues to the requested settled count. The pool remains fixed, the promotion threshold remains unreachable and archive refresh remains disabled. Each arm uses a private archive and separate local best and latest checkpoints. Final evaluation uses the endpoint, irrespective of the local best score.

## Checks and operation

Run from the repository root with the local Startups Python environment. The staging command is `python -B -u experiments/replay_proportion/stage.py`. It copies the hash-pinned runtime from the earlier cadence study. The two added observation calls count real partition lengths immediately before concatenation and write one audit record per attempted game. Neither draws random numbers. The evaluation helper, paired bootstrap, schedule builder and subprocess logging come from the earlier scalar experiments.

Staging updates the horizon in each private recovery and writes the chosen partition sizes to both the configuration and the replay snapshot. It opens both recoveries through the real CUDA trainer with a zero-game limit. The [preflight receipt](../../results/training/m3_replay_proportion_14400_19200/preflight.json) records state equality and three disposable batches per arm checked field by field against independent partition samples. The Q-monitor continues to draw its own balanced diagnostic sample. Its partition counts describe a different sample from optimizer minibatches.

The queue command is `python -B -u experiments/replay_proportion/run.py`. The [launch receipt](../../results/training/m3_replay_proportion_14400_19200/launch.json) identifies the supervisor and order. A file lock prevents duplicate supervisors. A STOP file in the training output folder pauses before the next subprocess. After an interruption, check the [active process](../../results/training/m3_replay_proportion_14400_19200/process.json) and its log, then use the same queue command with `--recover` once the previous process has exited and any STOP marker has been cleared. A restart resumes from the last durable checkpoint. Repeated attempt IDs in the append-only sampling log are resolved by the final occurrence. Incomplete held-out directories are retained and rerun on the identical schedule.

The [dashboard](../../results/training/m3_replay_proportion_14400_19200/dashboard.json) is updated about every six seconds. Each arm has live progress under `last_attempt` and saved progress under `completed_games`. The `history` list contains only new 1,000-game evaluations at intervals of 400 settled games. The initial `latest` row is labelled `inherited_parent_1000`. The [control](../../results/training/m3_replay_proportion_14400_19200/control/) and [challenger](../../results/training/m3_replay_proportion_14400_19200/challenger/) directories contain `latest.pt`, `best.pt`, `metrics.json`, `sampling.jsonl`, evaluation plans and an endpoint `verification.json`. The verification reconciles sampled rows, updates, rewards, training plans and evaluation schedules.

## Held-out comparison

A separate balanced set of 5,000 fresh tables uses seed 202612110941. Staging checked shuffled decks against the prior held-out lineups, the teacher archive and all twelve regular evaluation blocks. Each policy has 1,250 appearances in every focal seat. The four policies use identical deals, lineups, starting seats and controller seeds. Outcomes are joined by game number, then reconstructed from the final balances.

The [final report](../../results/evaluation/m3_replay_proportion_19200_heldout_5000/report.md) gives six paired contrasts with 5,000 whole-table resamples each. The [comparison data](../../results/evaluation/m3_replay_proportion_19200_heldout_5000/comparison.json) include all 51 rival contrasts, cap sensitivity and training checks. The preselected twelve are ThresholdPlayer2 (M3), 3 and 4, plus RankingPlayer2, 4, 5, 7, 9, 12, 15, 17 and 18. All had negative observed margins for all five policies in the [previous study](../../results/evaluation/m3_fixed_slow_fast_24000_heldout_5000/report.md). Per-rival paired intervals are pointwise. The simultaneous bounds use the separate family-wide test. These intervals quantify evaluation uncertainty for a single training seed.
