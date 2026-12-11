# How often should opponent rewards change?

All three scalar policies start from the same frozen game-14,400 recovery. Each adds 9,600 settled games. An opponent win earns up to 0.5, with training temperature 0.20 and evaluation temperature 0.10. Initially all 51 weights come from the parent's original calibration. The fast arm also uses those exact weights through game 14,800.

| Arm | Which results set the next training rewards? |
|---|---|
| Fixed | Keep the inherited weights for all 9,600 new games. |
| Slow | At 19,200, freeze the midpoint network and play 5,000 separate tables. Recompute the weights once from those settled rival margins, then keep them through 24,000. |
| Fast | After each regular 1,000-game evaluation, use that arm's latest measured margins as in the parent adaptive procedure. |

The comparison measures the practical effect of these three procedures. Slow changes both the update frequency and the number of tables used to estimate the weights. A slow-arm advantage on its own would not tell us which of those two differences caused it.

## Schedule and recovery

One local RTX 5080 runs fixed, slow, then fast to 19,200. It repeats that order to 24,000. Every arm runs a matched 1,000-game diagnostic every 400 settled games. Each starts with identical networks, optimizer, replay, training and evaluation random streams, exploration schedule and 51 opponents drawn independently with replacement. The maximum is 1,000 actions. Unsettled games have no winner and supply no replay trajectory. Replay refresh is off. Pool membership is fixed and the promotion threshold exceeds every attainable qualifying score. The fixed-pool best-model bookkeeping continues locally.

The [protocol](../../results/training/m3_fixed_slow_fast_14400_24000/protocol.json) pins all 24 regular schedule hashes and two separate 5,000-table schedules. Both special cohorts balance focal seats and rival appearances. The recalibration runs in a separate process using its own seed. It consumes none of the training or regular evaluation RNG. The [preflight](../../results/training/m3_fixed_slow_fast_14400_24000/preflight.json) and [smoke receipt](../../results/training/m3_fixed_slow_fast_14400_24000/smoke.json) cover all three zero-game CLI resumes, inherited state equality and relocation of a recovery with its own archive.

Each boundary has a named folder at `results/training/m3_fixed_slow_fast_14400_24000/milestones/<arm>/<game>/`. It contains the exact `latest.pt`, separate archive, local `best.pt`, metrics and a checksum receipt. The slow 19,200 recovery carries the new weights for game 19,201. Its original frozen checkpoint and all 5,000 calibration outcomes are preserved separately. The slow 24,000 snapshot keeps the midpoint weights. To copy a milestone to a new folder and point its recovery at the copy's archive, run `python experiments/scalar_reward_cadence/boundary.py <milestone-folder> <new-folder>` in the Startups environment. All recoveries depend on the private runtime and the existing saved opponent artifacts.

## Dashboard and operation

Read [dashboard.json](../../results/training/m3_fixed_slow_fast_14400_24000/dashboard.json) for a small local snapshot. Its arms are keyed by `fixed`, `slow`, and `fast`. Each has a state, last saved completed training game, latest evaluation and regular evaluation history. An evaluation row contains `game`, `cohort`, `mean_placement`, `soft_minimum`, `positive_rivals`, `denominator`, `observed_rivals`, `attempts` and `capped`. Positive means a signed margin strictly above zero. The denominator is the full roster of 51. An arm with no new evaluation shows the parent result labeled `inherited_parent_1000`. The separate slow 5,000-table result appears under `slow_recalibration`. The per-arm `metrics.json` files preserve full details. Dashboard figures advance at durable saves, so an active trainer may be ahead of the displayed game count.

The single queue command is `python -B -u experiments/scalar_reward_cadence/supervisor.py`. Its [launch receipt](../../results/training/m3_fixed_slow_fast_14400_24000/launch.json), [current process and log](../../results/training/m3_fixed_slow_fast_14400_24000/process.json) and [stage history](../../results/training/m3_fixed_slow_fast_14400_24000/events.jsonl) identify each child. A duplicate launcher cannot take the supervisor lock. To stop before the next child, create an empty file called `STOP` in the experiment's results directory. For an immediate stop, create that file first, then end only the child process tree identified in the current process receipt. Resume from the last durable checkpoint by removing that marker and using `supervisor.py --recover`. A partial external evaluation is kept and repeated on the exact same tables. Verified milestones are skipped. Never run a second trainer against these directories.

## Final comparison

The final test uses 5,000 fresh matched tables per policy for all three endpoints plus the unchanged 14,400 parent and 9,600 reference. All five share deals, seats, opponents and controller seeds. The final folder is `results/evaluation/m3_fixed_slow_fast_24000_heldout_5000/`. Each policy gets its own per-game data, settled placement, soft minimum, cap sensitivity and 51 rival margins with simultaneous lower bounds. The overall report compares the policies using paired whole-table intervals. Those intervals describe uncertainty over tables for this one training seed. There is no automatic extension or promotion.

