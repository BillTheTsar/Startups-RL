# Frozen versus adaptive scalar rewards

Both players start from the same scalar game-9,600 recovery and add exactly 4,800 settled training games. The question is whether keeping matchup rewards stable helps the player improve against its weakest opponents. The only difference between the two arms is when those weights change.

## Which weights do we use?

Evaluate the original checkpoint once on 10,000 reserved tables. For each rival, count a higher final balance as +1, a tie as 0 and a lower balance as −1. Average its settled seats to get its margin. A duplicate rival counts once per seat. Unfinished tables have no winner and contribute no signed result.

For rival (i), the reward per win is `0.5 * exp((lowest_margin - rival_margin) / 0.20)`. A loss costs the same amount and a tie contributes zero. Add the three signed amounts to score a game. Both arms use the same measured starting vector and scale. At a margin difference of 0.20, the harder opponent is worth about 2.72 times as much. The training temperature of 0.20 softens the emphasis relative to the source's 0.10. Choosing the same temperature throughout both arms lets us isolate the effect of refreshing the weights. Evaluation still reports soft minimum at 0.10 and ordinary placement.

* **Frozen** keeps the calibrated vector for the whole run, including when sampling old replay.
* **Adaptive** starts with those exact same weights. After each 400 settled games it recomputes them from its latest evaluation, using the same formula and temperature. An update at 10,000 first affects training game 10,001. An exact resume at a pending evaluation boundary preserves which evaluations actually finished.

Both arms inherit identical networks, optimizer state, FIFO contents, sampling RNGs and exploration. The frozen 51-player pool supplies three independent uniform opponent draws with replacement. The 1,000-action cutoff voids unfinished games. The archive is private to each arm. Refresh is disabled, and admission and promotion are frozen. Search is off. Each arm uses four CUDA evaluation workers, one CPU thread and 1,000 evaluation tables every 400 settled games.

The maximum reward per rival stays at 0.5. The adaptive rule can change both the relative weights and their average magnitude over time. Compare playing strength using the common evaluation scores.

## How we check it

All 10,000 calibration games settled. The source scored +0.21335 on placement and −0.03364 on the soft minimum. The weakest rival was ThresholdPlayer2 (M3), with a signed margin of −0.272 and initial weight 0.500. The next four initial weights were 0.429 for RankingPlayer12, 0.350 for RankingPlayer15, 0.290 for RankingPlayer4 and 0.276 for RankingPlayer9. The average initial weight across the pool was 0.1054. [All 51 starting weights and outcome counts](../../results/training/m3_scalar_frozen_adaptive_9600_to_14400/initial_weights.json)

The [schedule manifest](../../results/training/m3_scalar_frozen_adaptive_9600_to_14400/protocol.json) records seeds and hashes for calibration, all 12 training evaluation boundaries and a separate final test. Each final checkpoint plays exactly the same 5,000 held-out tables as the original source. Four-player games stay together when calculating paired uncertainty. Report the settled soft minimum, ordinary placement, losses to the preselected weak rivals, M3, cap rates and the separate 51-rival simultaneous confidence check. The primary contrast is frozen minus adaptive. These intervals describe evaluation uncertainty in one training lineage.

The preparation step compares the inherited training state and applies a real first update and full game to disposable copies. Each production game records its three signed outcomes. The verifier reconstructs its opponents from the original training RNG and checks its earned reward against the expected vector. After every evaluation it recomputes the expected weights from independent counts and compares all 51 double-precision values byte for byte. The initial frozen and adaptive vectors have the same checksum. Historical checkpoints, metrics and archive files stay at their original paths.

## Where to look

The [current process](../../results/training/m3_scalar_frozen_adaptive_9600_to_14400/process.json) names the active stage, PID, command and log. Each arm has a separate `latest.pt`, metrics and archive under [the experiment directory](../../results/training/m3_scalar_frozen_adaptive_9600_to_14400). The supervisor starts each stage only after the previous one succeeds. A failure stops the queue. To interrupt the whole experiment on Windows, verify the supervisor command line against this directory, then use `taskkill /PID <supervisor PID> /T /F`. Its last atomic checkpoints remain usable.

[Supervisor](supervisor.py) · [Runtime changes](install_runtime.py) · [Recovery and first-update checks](prepare.py) · [Reward and lineup audit](verify.py) · [Paired report generator](report.py)

The final report path is `results/evaluation/m3_scalar_frozen_adaptive_14400_heldout_5000/report.md`. Its directory also holds per-game results, paired differences for all 51 rivals and per-arm confidence bounds. Training or evaluation performance in this experiment does not trigger promotion or further training.
