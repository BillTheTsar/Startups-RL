# Concurrent games in frozen checkpoint evaluation

On 10 December 2026 we retained four games per worker as an **opt-in** mode
for frozen checkpoint evaluation. With the Startups environment active, run
from the project root:

```powershell
python -m benchmarks.frozen_checkpoint --checkpoint results/training/m3_control_4800_to_7200/run/latest.pt --games 8 --seed 42 --games-per-worker 4
```

Omit `--games-per-worker` to use the original one-game path. The command
reads the checkpoint's frozen model and saved pool and prints a JSON result,
including a digest of the ordered episodes. For comparisons use the same
checkpoint, seed, and game count. The public Python API accepts
`games_per_worker=4` on `training.evaluation.evaluate_checkpoint`, including
when passing explicit saved plans. The option accepts 1, 2 or 4. Multiple
games per worker require parallel CUDA evaluation. The training loop calls
the evaluator with its default. No training setting is needed. The separate
`evaluate heldout` command uses its own balanced-table scheduler.

## Why retain width four?

On the laptop RTX 5080, the four workers evaluated identical sets of 1,000
saved plans three times per width, with the order rotated. The median
evaluator time fell from 23.48 to 18.79 seconds at width four, and the
median from launching Python through receiving the results fell from 27.16
to 22.34 seconds. Width two took 21.29 and 24.38 seconds respectively.
These measurements describe collection with frozen policies on this laptop.

Each worker advances independent games until they need neural decisions,
then sends the ready observations in one packet. The coordinator groups them
by frozen model and returns predictions to their originating games. Each game
owns its RNG and controllers. Results return in plan order. Near-tied **legal**
scores trigger an individual forward pass before the normal greedy selector;
the tie-breaking rule and action mask stay the same. On the saved plans, all
102,038 actions, masks, legal-action order, checked RNG states, transitions
and outcomes matched. The isolated test also exercised caps and close scores.
Repeat parity checks when changing hardware, precision or checkpoint families.

The retained [isolated design](../.simulator-optimization/frozen-eval-batching/DESIGN.md)
and [measurement report](../.simulator-optimization/frozen-eval-batching/RESULTS.md)
record scheduling, fallback behavior, raw timings, test coverage and limitations.
This repository copy preserves the original default and adds a standalone
invocation for the verified evaluator path.
