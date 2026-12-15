# Does the whole game history improve play?

[Completed 16-run comparison](../experiments/history_comparison/README.md)

### Current training and benchmark pool

Use **`training54-v1`** for both future training and benchmarking in `python -m training.history`. Run from the repository root. The 51-player benchmark remains available as `benchmark51` for historical runs. No second benchmark is required. Always name the pool explicitly.

```powershell
python -m training.history preflight --pool training54-v1 --device cpu
```

Preflight loads every model, checks the files and builds the schedule without playing. A successful preflight means the roster is ready for evaluation. Read `training_rewards_ready` separately. The [historical vector](../configs/history_frozen_14400.json) remains fixed and lacks three opponents. The original trainer, resume and seed builder still reject incompatible inputs. No missing weight is filled in automatically.

[Experiment 1](../experiments/full_history/experiment1.md) has a separate continuation command. It takes a verified calibration from the frozen 14,400 player against all 54, checks the parent under its original objective and recalculates terminal rewards for both buffers. Use `python -B -m training.history.experiment1 plan` to inspect the study without playing or changing the old objective.

The [versioned roster](../configs/history_training_54_v1.json) keeps the [original order](../configs/training_pool_1_21.json) and adds exactly three entries. Their source is `startups-gru-3520-1212-v1`, with 3,520 M3 wins, 88,854 demonstration decisions and 24,000 settled training games per endpoint.

| Member ID | Input at a decision | Source optimizer updates |
|---|---|---:|
| `gru_3520_v1_dqn_snapshot_24000` | Current frame | 663,082 |
| `gru_3520_v1_double_dqn_snapshot_24000` | Current frame | 654,006 |
| `gru_3520_v1_double_dqn_full_24000` | Setup and every move through the current frame | 674,370 |

Only the online network's six tensors are exported from each verified `main/<arm>/checkpoint-0.zip` member `latest.pt`. The roster pins the archive, checkpoint, ZIP and inference file hashes. The [loader](../training/history/opponents.py) verifies the roster digest, encoder, codec, tensor file and model shape. Each frozen network is shared. Each new seat gets a separate `TracePlayer` with zero exploration. It sees only its own legal view after setup and every action. Reset clears its entire stream. Greedy play picks the highest legal Q-value and breaks ties by lowest action ID. No new model enters the legacy MLP catalogue.

For a small local check use a new output directory. This command plays 18 smoke tables and consumes none of the final deals.

```powershell
python -m training.history evaluate --pool training54-v1 --member gru_3520_v1_double_dqn_full_24000 --device cpu --smoke-games 18 --output results/history54_smoke
```

For an approved full benchmark, omit `--smoke-games 18` and choose a new output folder. Use `--checkpoint PATH` instead of `--member ID` for an eligible history checkpoint, or `--reference --checkpoint PATH` for the original 14,400 reference. All share 5,000 tables, with 1,250 per focal seat. Of 15,000 rival seats, 12 opponents get 277 each and 42 get 278 each. The benchmark seed is 2026121254 with deck seeds starting at 2⁷⁵. Smoke uses 2026121255 and 2⁷⁶. Random starters and duplicate seats are allowed. Training retains three independent uniform draws with replacement and randomized seats. The 1,000-action cap still leaves unfinished games without placements.

If the focal player is a roster member, the manifest identifies it, the game rows mark its opposing seats and the full report labels its self-match. A copied GRU with the same view and exact tensors counts as the same player. Positive, tied and negative rival counts and the simultaneous milestone cover the other **53**. A distinct learner must clear **54**. Placement, soft minimum and its uncertainty still use the complete common schedule. The simultaneous bounds retain the conservative correction over all 54. Smoke output has no strength claim.

For staged workers, mirror the checkout layout and use the current `training/history/` modules, `heldout_evaluation.py`, the three configuration files linked above, the original neural weights and [three inference files](../players/neural/history_weights/). Use `runner.inputs(device, pool_name="training54-v1")` before constructing a trainer. For inspection or evaluation only, add `for_training=False` and pass the same pool name to `evaluate`. Paths resolve relative to the code. Historical worker bundles have their own frozen code and pinned payloads. Do not reuse their 51-player staging lists for future jobs.

### Historical four-arm experiment

Compare four new policies. Each learns from scratch for 24,000 **settled** games. The historical 14,400-game policy supplies the frozen reward weights and plays as a fifth reference in the final evaluation. None of its network or optimizer parameters initialize a learner.

| Arm | Information available at decision time | Target rule |
|---|---|---|
| dqn_snapshot | Current frame only | DQN |
| dqn_full | Setup through the current frame | DQN |
| double_dqn_snapshot | Current frame only | Double DQN |
| double_dqn_full | Setup through the current frame | Double DQN |

### What the model sees

One frame is the existing 332-value encoding from the focal seat. The game loop delivers setup and one observation after every successful action, including other players' takes and plays. A player acting fourth therefore already has a history before its first decision. Each decision reads the prefix ending at that frame. There are no action labels, controller identities, hidden card identities, or future reveals in that input. The legal mask filters the 41 output values. In replay, actions, masks and outcomes are supervision kept outside the feature tensor.

Both controls use the same one-layer GRU with 128 hidden units and a linear 41-action head. The snapshot control runs the GRU for one step from zero at each decision. The full arm starts from zero at setup and reconstructs the whole prefix with the current network each time. This avoids stale hidden states during learning. Packed batches respect individual sequence lengths. Each game has an independent stream. The model interface accepts a batch of variable-length prefixes, which a future Transformer can reuse. The historical reference uses its original MLP.

### Reward and learning

The 51 weights come from the frozen parent’s saved training settings. They equal all 51 weights in its last evaluation record. Training uses the terminal sum of weight times win (+1), tie (0), or loss (−1) for each of the three rival seats. Duplicate rivals retain both seat outcomes. Intermediate reward is zero. Training draws three rivals independently with replacement, with randomized focal seat and starter. Evaluations never change the training weights.

A replay row refers to one decision within a settled episode. Its next input ends at the same seat's next decision, including intervening opponent moves. Each replay partition samples uniformly over decisions, retains 40,000 decisions FIFO, and stores each shared episode stream once. A cap after 1,000 actions creates no winner, terminal reward or replay rows. The learner can already have made updates from *earlier settled games* while that attempt was in progress. Natural settlement on action 1,000 counts normally.

Both algorithms fit the chosen action with mean squared error. DQN uses the target network's highest legal next value. Double DQN selects the legal next action with the online network and reads that action's value from the target network. Terminal rows use only the reward. Discount is 1, targets are clipped to [−1.5, 1.5], and target parameters move 10% toward online every 1,000 optimizer steps. AdamW uses learning rate 0.00005 and weight decay 0.00002. Epsilon declines linearly from 0.50 to 0.01 over 50,000 settled games, so the historical post-decay burst condition is never reached in a 24,000-game arm.

### Shared demonstration archive for all four arms

Use the single verified `buffer_data/history_m3_v1.pt` seed for every arm. M3 (ThresholdPlayer2) played 825 fresh games against the frozen 51-rival roster with CPU inference and master seed 202612112209. All settled. Its 352 outright wins supply 8,878 demo decisions. The other 473 games supply 11,138 non_demo decisions. Keeping the last game whole gave 20,016 decisions. Each update samples 64 from each partition, and settled learning games later enter non_demo. Snapshot controls read the current frame of the same decisions. [Machine-readable archive pin](../experiments/full_history/shared_archive_v1.json)

An independent replay reproduced all 80,759 focal observation frames and all decisions, legal masks and outcomes. In 16 counterfactual rival deck draws, substituting a different hidden card changed the rival's hand and preserved the focal frame. The build and verification scripts, per-game plans and receipt are under `results/archives/history_m3_v1/` in the local data checkout.

The old M3 SQLite stores decision transitions, which omit opponent-move observations. Historical games could supply equivalent traces only after exact reconstruction from their plans and verification against the original recorded actions, outcomes and decision states. That conversion has not been implemented. Existing transition rows are rejected as a history archive.

### Commands and benchmark handoff

These commands reproduce the initial 51-player experiment only. The paired comparison command checks its original five policies and schedule.

Run from the repository root with the Startups environment. Supply the private archive separately. Use its local mounted path on any separately approved compute target. Verify the file before starting the four runs. Procedure benchmarks can use the smaller smoke file in a separate run directory.

```powershell
$archive = 'buffer_data\history_m3_v1.pt'
$pin = Get-Content -Raw 'experiments/full_history/shared_archive_v1.json' | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $pin.sha256) { throw 'Shared M3 archive checksum mismatch' }
python -m training.history train --pool benchmark51 --view full --algorithm double_dqn --trace-archive $archive --run results/history/double_dqn_full --until-games 24000 --device cuda
python -m training.history resume --pool benchmark51 --run results/history/double_dqn_full --until-games 24000 --device cuda
```

For each additional arm, change `--algorithm` and `--view` according to the table and give it its own output directory. Pass the same verified archive to each fresh run. There is no automatic batch launch. All four use the same model-initialization and deal seeds. Each arm has a separate checkpoint containing both networks, AdamW state, replay, counters and sampler states. The public CLI refuses to overwrite a fresh run, accepts CPU or CUDA, and limits the absolute endpoint to 24,000. Existing snapshot checkpoints and commands keep their historical format.

Every 400 settled games, a sequential greedy evaluation plays 1,000 tables from a separate, boundary-specific random stream. These are shared across arms, with uniform independent opponents. The local runner favors transparent measurements. Benchmark matched end-to-end progress, including prefix processing, replay, checkpointing and evaluation. Record initial archive checksum, device, wall time, updates, settled games, caps, peak host/GPU memory and the history lengths actually seen. Throughput at long prefixes and the feasibility of four concurrent jobs require measurement.

For the final comparison, use a new evaluation directory with the arm names in the table. Repeat the first command for each completed arm.

```powershell
python -m training.history evaluate --pool benchmark51 --checkpoint results/history/double_dqn_full/latest.pt --output results/history_final/double_dqn_full --device cuda
python -m training.history evaluate --pool benchmark51 --reference --checkpoint results/training/m3_scalar_frozen_adaptive_9600_to_14400/frozen/latest.pt --output results/history_final/reference_14400 --device cuda
python -m training.history.compare results/history_final
```

Each frozen policy plays the same 5,000 fresh tables, balanced by focal seat and rival exposure. A smoke evaluation uses a separate seed. The evaluator records lineups, every result, settled placement, soft minimum at temperature 0.10, cap sensitivity, and simultaneous lower bounds for all rival margins. The comparison verifies the schedules and matched training settings, then reports paired whole-table intervals for history versus snapshot within each algorithm and for each endpoint versus the reference. One training seed measures table uncertainty only.

[Reward vector](../configs/history_frozen_14400.json) · [Trainer](../training/history/runner.py)
