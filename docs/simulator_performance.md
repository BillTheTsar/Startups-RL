# Simulator observation optimization — 9 December 2026

The isolated candidate constructs current observations directly from visible
live fields. The previous implementation constructed a complete SimulatorState
(including private deck order, removed cards, every hand, and Random.getstate())
and then discarded the private information. A four-player notification repeated
that unnecessary work four times per action.

## Scope and decisions

Only `Simulator.get_observation` changes production behavior internally. Public
value types, ordering, validation, historical projections, and immutable history
recording stay intact. The new path still copies its visible mutable collections;
it does not cache observations or reuse stale history. Tests and diagnostic tools
can therefore still inspect a directly modified live state correctly. There are
two observation construction paths, so a regression test compares them through
64 games, including continued-RNG resets and retained observations.

No policy, action, score, transition, RNG, training configuration, or neural code
was changed. Optimizing ranking-policy arithmetic is outside this patch. It was
the largest remaining cost in the sampled mixed games.

## Snapshot and provenance

The working directory is
`D:\Startups\.simulator-optimization\20261209-isolated`.
`baseline/` and `candidate/` started as byte-identical copies of 223 current files,
including uncommitted and untracked source, configs, docs, and locally ignored
tests. HEAD was `d45b450d9ae6bb7d5ce34ef8fad5636aa5f0b09a`.
`snapshot-manifest.json` contains every copied file's SHA-256 and size;
`snapshot-provenance.json` records the original dirty status and snapshot time.
Each original was checked before and after copying both versions.

Generated results, replay databases, caches, binary weights, and private remote
benchmark bundles were excluded. No original checkout file, branch, configuration,
checkpoint, or archive was modified. No trainer was started.

## Measurement

Windows 11, the installed Startups Python 3.13.18 environment, one logical CPU
(affinity mask 8388608, CPU 23), idle process priority, one numerical-library thread,
and CUDA disabled in each measurement process. Games ran sequentially; imports
and four-game warmup were outside the timer. The harness refuses a starting CPU
load over 30%, and the comparison rejects a measured average load over 30%.
Each child has a 60-second watchdog. Samples were short, with pauses between
processes, to avoid competing materially with the concurrent training job.

Seven repeated pairs alternated baseline/candidate order. Both versions used the
same script, seeds, caps, actions, history recording, observation requests, masks,
policies, and transition construction. Timed runs had no profiler or trace hashing.
Result fingerprints and action/cap/transition counts matched in every pair.
The table reports median whole-workload wall time, not an isolated method timing.

| Workload | Baseline | Candidate | Speedup | Less elapsed time |
| --- | ---: | ---: | ---: | ---: |
| 96 random-policy simulator games, four views and masks per action | 0.913 s | 0.534 s | 1.71x | 41.5% |
| 48 mixed rule-based games through `game_loop.run_game` | 1.233 s | 1.021 s | 1.21x | 17.2% |
| 48 sampled rule-based episodes through `training.episodes.collect_episode` | 1.495 s | 1.302 s | 1.15x | 12.9% |

Paired speedups ranged 1.666–1.749x, 1.200–1.218x, and 1.135–1.201x respectively.
Raw wall/CPU times, system loads, fingerprints, counts and controls are in
`evidence/*-{0..6}.json`, with aggregate results in `benchmark-summary.json`.
The separate 24-game baseline profile attributes about 0.325 of 1.588 profiled
seconds to current observations, including 0.250 seconds in full snapshots
(snapshot time also includes required history recording).

These are idle-priority CPU simulator/collection measurements. They are not a
verified speedup to a complete neural training run. GPU inference, optimizer
updates, replay I/O, checkpointing, production mixtures, and unrestricted
training wall time were not benchmarked.

## Verification and reproduction

The same harness also hashes complete same-seed traces in separate processes.
It includes initial and per-action states (ordered decks, hands, RNG), all four
views, ordered legal actions and masks, final histories and historical views,
policy RNG, setup seats/seeds, scores, capped results and full transitions.
`run_verification.py` asserts matching hashes and counters for 64 games each of
the simulator, mixed game loop, and episode collection, plus the recorded game
428 replay described below. Trace timing is never used as performance evidence.

Full traces matched for 6,216 simulator actions, 6,532 mixed-loop actions, 2,656
episode actions (52 capped episodes and 296 retained transitions), and all 1,000
forced fixture actions. The focused existing suite passed 336/336 tests on the
baseline and 337/337 on the candidate, including the new regression test. It
covers simulator setup, legal moves and ordering, history, masks, scoring,
observations and encoding, player/loop lifecycle, CLI, evaluation, transitions,
callbacks, and timeouts. The existing natural-settlement-on-action-1000 and
still-live-at-action-1000 fixture passed on both versions. This is the relevant
focused suite, not the entire training test suite.

`tests/fixtures/simulator-game-428.json` joins held-out records by `game=428` and
`game_number=428`, not line position. Its deck seed is 43503888976488388382 and
starting seat is 3. The harness replays its 1,000 recorded seat/action pairs
through `collect_episode`, checks each mask, and verifies a live capped ending,
no transitions or reward, and unsettled balances `[6, 20, 17, 17]`. This replays
the frozen actions; it does not rerun the saved neural policies.

Run from the isolated directory in an idle window:

```powershell
$python = 'C:\Users\HP\miniconda3\envs\Startups\python.exe'
& $python -B run_verification.py
& $python -B run_verification.py baseline
& $python -B run_verification.py candidate
& $python -B run_verification.py baseline --cli
& $python -B run_verification.py candidate --cli
```

The CLI checks execute the actual `evaluate` module with `--games 8 --seed
20261209 --max-actions 1000 --evaluation-workers 1 --progress-every 0`, preserving
the same CPU controls and writing into separate isolated evidence directories.
The terminal-play CLI is covered by `test_run_game`; no interactive human game
or full training continuation was started.
All eight saved CLI game records matched exactly. Overall, position and
head-to-head CSVs matched after excluding only their generated run IDs.

Python's Windows event loop needs its local socketpair. The restricted runner
blocked that socket, so measurements ran with permission for normal local
execution, retaining the one-CPU, idle-priority and no-GPU controls. Interrupted
attempts before that fix produced no benchmark samples.

## Integration after training stops

Do not apply this patch to the running trainer. Review `simulator-speedup.patch`,
then, once the current run finishes, compare the current `simulator.py` with the
baseline manifest and resolve any intervening edits. From `D:\Startups`:

```powershell
git apply --check .simulator-optimization/20261209-isolated/simulator-speedup.patch
git apply .simulator-optimization/20261209-isolated/simulator-speedup.patch
```

The patch contains only the simulator edit. `validation-and-docs.patch` separately
contains this note, the harness, regression test and rare-case fixture. Existing
tests are locally ignored; preserve them during integration. After applying the
desired validation artifacts, run the relevant tests again. No commit, merge,
push, or live application has been performed here.

For a production wall-time claim, wait for the current 7,200-game run to finish.
In separate disposable directories, restore the same frozen starting checkpoint
and consistent replay/archive copy under baseline and candidate, use the exact
same continuation configuration, seeds, GPU, thread count and fixed episode/update
budget, warm both equally, and alternate at least five paired runs. Include
collection, inference, updates, replay writes, evaluation and checkpoints in the
timer; compare actions, caps, transitions, update counts and resulting state.
This requires the separately authorized training workflow and is pending, not
part of the speedup verified here. No training configuration change is proposed.
