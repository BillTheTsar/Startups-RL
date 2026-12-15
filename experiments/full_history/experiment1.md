# Experiment 1 · fixed rewards and a 25% uniform blend

All twelve continuations finished. See [the combined study](../history_comparison/README.md). The [protocol](../../configs/history_experiment1_v1.json) and [54-member roster](../../configs/history_training_54_v1.json) define this experiment. Use `python -B -m training.history.experiment1`. The legacy `training.history train` and `resume` commands keep their original objective checks.

## What we are comparing

Start with the frozen 24,000-game endpoints from the expanded 3,520-win M3 study. For each parent and seed, compare fixed base weights with fixed blended weights. Three parents, two seeds and two objectives give **12 independent continuations**. Each stops at **33,600 settled training games**. The earlier two-parent proposal to train to 48,000 is superseded.

| Parent | Starting updates | Recent replay cursor | Parent final benchmark ID |
|---|---:|---:|---|
| DQN snapshot | 663,082 | 34,220 | `dqn_snapshot` |
| Double DQN snapshot | 654,006 | 25,144 | `double_dqn_snapshot` |
| Double DQN full history | 674,370 | 5,508 | `double_dqn_full` |

### Freeze the rewards once

The [calibration code](../../training/history/calibration.py) plays the verified game-14,400 model greedily on **5,000 balanced tables**. Let `s_i` be its wins minus losses divided by settled encounters against rival i. A tie counts in the denominator. Two seats with the same rival both count. A cap contributes no encounter. Stop if any rival has no settled encounters.

```text
base_i  = 0.50 × exp((min(s) − s_i) / 0.20)
blend_i = 0.75 × base_i + 0.25 × mean(base)
```

The second term is the same for every rival. It preserves the pool-wide mean weight and reduces each gap by 25%. The highest blended weight can fall below 0.50. Do not rescale by the table or the largest blended weight. The terminal reward is the sum of the three seat weights multiplied by +1, 0 or −1 for beating, tying or losing to that seat. Intermediate rewards remain zero. Neither progress nor final results update these weights.

The calibration receipt includes the exact four seat balances per settled table, null for caps, the reference, roster and schedule identities, counts, margins and both weight vectors. Keep the lineups and per-game evidence with it. Each loader checks the file, reconstructs all margins and verifies both formulas. It consumes the recorded floats to avoid platform differences in the last digit. A smoke calibration uses a different schedule and cannot be used in production.

### Verified calibration on 12 December 2026

One local, low-priority CPU worker evaluated the frozen model. All 5,000 attempts settled. The [offline check](check_calibration.py) matched the actual lineups to the reserved schedule, derived all 15,000 comparisons from absolute seat balances, and reproduced both vectors. The 54 rivals had 277 or 278 encounters each. Each focal seat appeared exactly 1,250 times.

| Item | Verified value |
|---|---|
| Frozen input for both studies | `configs/history_calibration_v1.json` |
| SHA-256 of the exact 305,739 bytes | `cf3c509c5d3cf0b93995ac30096de285366ac56c6a9e0376c96a253ffef6fd87` |
| Source checkpoint SHA-256 | `ec779763be37078b0e77ccfc0226db68ef63e9d0c6151e0c378606db9504479a` |
| Canonical schedule SHA-256 | `0549a584626ef221a1149270020f9e99dad36fedd4b894d2941744db4d461766` |
| Canonical base vector SHA-256 | `f9f3bc3d4378d3461569bcbd670e5297820a307e60e3d231b8616657e5188019` |
| Canonical blend vector SHA-256 | `9a4b04b0c52b8e50b0f006714c4e3356f1a792eb983c8a91aea5662e9144820e` |

Use the file byte for byte. Its `model_ids` array defines the order for the two dictionaries `weights.base` and `weights.blend`. Each maps a rival ID to one positive number. The receipt also contains `protocol_sha256`, `roster_sha256`, `reference_sha256`, `schedule_sha256`, `smoke` (false), `attempts`, `settled`, `capped`, `scores`, `counts` and `margins`. Canonical digests use `runner.digest` on parsed data. The file digest uses raw bytes including newlines.

The frozen reference's lowest margin was −0.33574 against ThresholdPlayer2 (M3). Its weight goes from 0.50000 to 0.39837. The smallest weight goes from 0.00373 to 0.02617. Both means are 0.0934986561. These are calibration results. The combined study reports the trained learners separately.

### What carries over

Verify the expanded source ZIP and its sole `latest.pt` member against the [roster pins](../../configs/history_training_54_v1.json). Load it first with the historical 51 weights, preserving their indices 0–50. The three new opponents occupy indices 51–53. Recalculate the terminal reward of every distinct stored episode from its signed, ID-keyed outcomes. Do this for all 88,854 demo decisions and 40,000 recent decisions without moving their rows or changing their frames, decisions, actions or FIFO positions. Partial tapes at the FIFO boundary stay intact. The checkpoint contains both partitions, so no replay refresh or new teacher corpus is needed.

Keep both networks and all AdamW state. The learning rate stays at 0.00005, weight decay at 0.00002, discount at 1 and the target clip at ±1.5. Move the target 10% toward online every 1,000 total optimizer updates. The next target update therefore depends on the parent. The epsilon schedule continues from 26.48% at 24,000 to about 17.07% at 33,600. Retain the same legal action and observation rules, 64/64 sampler and no admissions or promotions. Both networks and the AdamW moments initially reflect the old reward scale.

Reseed only on migration. Seeds `s1` and `s2` are 2026121301 and 2026121302. A separate replay sampler uses the established `history-v1-replay-{seed}` string. Base and blend start with matched deal, seat, action and replay random streams. Each training attempt draws three opponents independently and uniformly with replacement. The focal seat and starter are randomized. Equal seeds match plans by **attempt**. Policies can take different numbers of actions, sample different later replay rows and finish different numbers of games after caps. They are not expected to have identical trajectories. Recovery restores the job's saved RNG states without reseeding.

An unfinished attempt at action 1,000 has diagnostic moves, no placement and no replay insertion. Earlier optimizer steps from settled replay still stand. Natural settlement on the final allowed action counts. Stop on 100 consecutive capped attempts and preserve recovery. The frozen source retains the 60 historical diagnostic blocks. The child reports only its new 54-player blocks.

### Which games count where

| Purpose | Attempts | Deal stream |
|---|---:|---|
| One calibration | 5,000 | Seed 2026121256, deck offset 2⁷⁷ |
| Training | 9,600 additional settlements per job | Paired seed, offset 2⁷⁸ |
| Progress | 1,000 at each of 8 boundaries per job | Fresh uniform draws keyed to the absolute game, offset 2⁶⁶ |
| Final | The same 5,000 tables for all 15 policies | Seed 2026121254, offset 2⁷⁵ |
| Smoke only | 36 calibration, at most one extra settlement, 36 final | Separate offsets 2⁷⁹, 2⁸⁰ and 2⁷⁶ |

Each balanced 5,000-table schedule places the focal model in each seat 1,250 times. Twelve rivals appear 277 times each and 42 appear 278 times each. The schedule hashes are pinned in the protocol. The first 9,600 training attempts under both seeds, calibration and final comprise 29,200 distinct deck seeds. Additional attempts after caps continue the same training stream. Progress runs at games 25,200, 26,400, 27,600, 28,800, 30,000, 31,200, 32,400 and 33,600. Final tables are independent of those diagnostics.

The full scope is 115,200 extra settled training games, 96,000 progress attempts, 75,000 final attempts and one 5,000-table calibration. Costing must also allow for caps, initialization, recovery, verification and transfer. A local calibration is outside the worker workload. The separate harness owner must verify the aggregate authorization and expenses before any paid request.

### Reading the final report

Rank only the 12 learners. First minimize the number of margins at or below zero, then maximize the smallest margin. Exact ties share a rank. Positive counts use strictly positive margins. Report ordinary placement and the temperature-0.10 soft minimum over all 54 separately. For a frozen parent, keep self encounters in placement and soft minimum and mark them in the game records. Exclude them from rival counts and the external-rival milestone. Learner-minus-parent margin, count and worst-rival comparisons use the same 53 external opponents. The two learners in a base-versus-blend pair use all 54.

[Offline analysis](../../training/history/blend_report.py) verifies the 15 manifests, ordered lineups, settled balances, comparisons, caps and winners. It reports each seed separately. Differences are blend minus base and learner minus parent. Lower is better for the nonpositive count. Higher is better for margins. Paired 95% intervals use 2,000 identical whole-game resamples within focal seats across policies, retaining duplicate encounters and caps together. These describe table uncertainty. They cannot establish that the effect replicates across new training seeds. Intervals for the worst rival and the count near zero are descriptive because both can change abruptly.

The all-rivals test is independent of rank. Its conservative one-sided 95% bounds treat caps as losses and allow all repeated encounters in a table to move together. The per-policy gate corrects over 54 opponents. A second check, `all_54_after_selection`, corrects over all 12 learners and 54 opponents, for claims about a selected winner. A frozen parent has no selected-learner claim. No result triggers promotion or further training.

## Local commands

Run from the repository root. The first command is read-only. The remaining example uses only a bounded smoke fixture in a new directory. Use the existing calibration for Experiment 1.

```powershell
python -B -m training.history.experiment1 plan
$ref = 'results\training\m3_scalar_frozen_adaptive_9600_to_14400\frozen\latest.pt'
python -B -m training.history.experiment1 calibrate --checkpoint $ref --output results/experiment1_smoke --device cpu --smoke
```

The full calibration used the same entry point without `--smoke`, in its own directory. Never promote the smoke output. To audit all migrations without playing or updating, run `python -B -m experiments.full_history.check_migration --sources MAIN --calibration FILE --calibration-sha256 HEX`. Use `--smoke` only with smoke data. This reads the three parent ZIPs, compares all state and replay fields, and reports ordered row and reward hashes per job.

To verify the existing calibration offline, set `$ref` as above and run the following from the repository root.

```powershell
$folder = 'results\history_blend_v1\calibration-v1'
$pin = 'cf3c509c5d3cf0b93995ac30096de285366ac56c6a9e0376c96a253ffef6fd87'
python -B -m experiments.full_history.check_calibration --folder $folder --reference $ref --calibration-sha256 $pin
```

The repository includes the [frozen calibration](../../configs/history_calibration_v1.json). Repeating the reference audit also requires the original reference checkpoint and game logs, which remain private.

### Checks completed before launch

The local receipts are under `results\history_blend_v1`. The [migration audit](check_migration.py) passed for all 12 jobs using the full calibration. Each parent kept its two networks, AdamW tensors and counters. Every stored tape and row matched the source except for the expected terminal reward. Both seeds produced the same relabeled rows for each objective, different RNG states between seeds and matching RNG states within each pair.

| Receipt | What it checks |
|---|---|
| `checked-plan.json` | Ordered job IDs, frozen roster, schedules and deal separation |
| `check-calibration.json` | Reference and data hashes, settled outcomes, seat counts and both reward vectors |
| `actual-migrations.jsonl` | Twelve zero-update imports with FIFO, RNG and reward hashes |
| `zero-readback.json` | Full-history Double DQN, seed 2, blend. Saved and reloaded via the CLI with the actual calibration at 24,000 games and 674,370 updates. Recovery bytes, metrics and lineage matched. The temporary checkpoint was discarded. |
| `recovery_check.log` | A one-game snapshot smoke test with direct and resumed paths. All 11 checkpoint fields matched, including both samplers. |
| `history-tests.log` and `regression-tests.log` | 30 history tests and 52 related evaluation, catalogue and encoder tests |

The smoke-only full-history job also completed one settlement and a 36-table check paired with its frozen parent. The full 15-policy comparison was tested on synthetic results. The original report command expects the three parents alongside the twelve continuations. The published comparison covers the twelve learners and the four actor models.

## Interface for the private worker

The input root contains three independently verified `<parent>/checkpoint-0.zip` files under the expanded study’s `main` folder. Each ZIP contains only `latest.pt`. Pass one ZIP per worker. Keep the frozen 14,400 reference local to calibration when possible. Each worker needs the runtime, its parent ZIP, a single reviewed `calibration.json` and its SHA-256. No seed archive, private result directory, source optimizer export or other parent ZIP is required in that worker.

Stage the 54-player runtime with all `training/history/*.py`, `heldout_evaluation.py`, existing runtime dependencies, the original 21 MLP directories, three new GRU files, `configs/training_pool_1_21.json`, `configs/history_frozen_14400.json`, `configs/history_training_54_v1.json` and `configs/history_experiment1_v1.json`. Keep the relative directory layout. Source files may be imported with the staged root on PYTHONPATH. Use a fresh private output path per job.

- `plan` prints the exact job IDs and schedule checks. Jobs are `<parent>_<s1|s2>_<base|blend>`. The three parent IDs are `dqn_snapshot`, `double_dqn_snapshot` and `double_dqn_full`.
- `calibrate --checkpoint PATH --output DIR --device cpu` writes `DIR/calibration.json` and game evidence. `--smoke` uses a distinct short schedule and produces a smoke-only artifact.
- `run --job ID --source ZIP --calibration FILE --calibration-sha256 HEX --run DIR --until-games 33600 --device cuda` runs exactly one continuation. To restart from a validated copy of `DIR/latest.pt`, replace `--source ZIP` with `--resume`. Use `--until-games 24000` for migration without updates. Intermediate stops must align with recovery boundaries.
- `final --job ID --checkpoint DIR/latest.pt --calibration FILE --calibration-sha256 HEX --output FINAL/ID --device cuda` evaluates a completed job. For each frozen parent use `final --parent PARENT --output FINAL/PARENT --device cuda` with no learner checkpoint. The final schedule is shared by 12 learners and 3 frozen parents.
- `compare --results FINAL --calibration FILE --calibration-sha256 HEX` checks the complete set offline.

The harness owns compute limits, restart, receipts, retention and transfer. Use a new budget and separate paths. Keep validated checkpoints at game 24,000, recovery every 400 and final game 33,600. Only boundaries divisible by 1,200 after the parent have a progress evaluation. No rollout may exceed game 33,600. Historical worker scripts with hardcoded 24,000 stops or 51 opponents cannot run this study unchanged.

### Worker import contract

Use the same APIs as the [command](../../training/history/experiment1.py). All file arguments are `pathlib.Path` values. Pin one independently reviewed calibration file hash in every production job. Do not derive the expected hash from an untrusted copy.

```python
from training.history import experiment1 as ex

pool, historical = ex.inputs(device)
vectors = ex.read_calibration(calibration_path, calibration_sha, [s.model_id for s in pool])
parent, seed, mode = ex.JOBS[job]
weights = vectors[mode]
run = ex.migrate(parent_zip, job, historical, weights, calibration_sha, device)
# For a restart use this instead, after checking both recovery hashes.
# run = ex.recover(latest_pt, job, weights, calibration_sha, device)
run.save(work)
while run.games < ex.STOP:
    goal = run.games + 400
    # The harness can wrap advance in its verified single_prefix and direct_replay contexts.
    await ex.advance(run, pool, work, goal)
    await ex.progress(run, pool, work)
    run.save(work)
    # Verify and publish this boundary before continuing.
```

The official run path caps each job at 33,600. Recovery restores both sampler states from that job. Do not call migration on a restart. Rebuild any approved frame cache per 400-game block. Use the ordinary scalar evaluation outside the training adapters. The local `run` command writes `lineage.json`, `metrics.json`, `latest.pt` and any `cap_traces/`. A direct worker can record `run.spec`, `run.weights` and `run.summary()` in its own receipts. Verified raw checkpoints are the restore interface. The harness wraps them in its own bounded ZIP format for transport.

For an endpoint use `await ex.final(out, pool, device, job=job, checkpoint=latest_pt, weights=weights, calibration_sha=calibration_sha)`. For each frozen parent use `await ex.final(out, pool, device, parent=parent)`. The destination must be unused. Collect `manifest.json`, `lineups.jsonl`, `games.jsonl` and `summary.json` from each of the 15 outputs. Keep the paired report off paid workers.
