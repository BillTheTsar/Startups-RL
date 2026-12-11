# Startups / Modal comparison draft

**Trial outcome, 9 December 2026.** The approved L4 attempt stopped at the input
upload deadline before training. [Result, termination and billing](L4-RESULT.md).

**Current L4 trial:** Bill approved private transfer to `nagi-ovo/main` for one
benchmark under $20 total gross usage. The real game-2,400 control checkpoint
and a laptop comparison block are now frozen. Use the [launch preflight and
decision record](L4-PREFLIGHT.md) and [exact manifest](l4-preflight.json).
The older continuation draft below documents the initial investigation.

Status: **offline preparation only, 9 December 2026**. No benchmark has run.
The public launcher deliberately refuses before importing the Modal SDK.
The SDK recipes and worker contract are review material, not a working migration.
Bill remains in manual control of choosing a GPU, transferring data and spending credits.

This directory is the entire change. Training, evaluation, archive code and shared
documentation belong to Wren and were not edited. The source was being edited
concurrently; the inspected Git HEAD was
`d45b450d9ae6bb7d5ce34ef8fad5636aa5f0b09a`, **not** an identity for those uncommitted
changes. Freeze and hash the reviewed files after Wren finishes.

## Files and safe verification

| File | Purpose |
| --- | --- |
| `preflight.py` | Standard-library-only manifest validation, plan printing, result audit and paired comparison. Never starts a process or imports training/Modal. |
| `modal_draft.py` | Guarded entry point plus unexecuted image/function recipes. No deployment, local entrypoint, remote invocation, credentials or upload code. |
| `manifest.example.json` | Deliberately incomplete template. Hashes, SDK version, budget and checked prices must be supplied; placeholders fail validation. |
| `test_offline.py` | Synthetic file and result tests. No real checkpoint deserialization, database access, GPU query or training. |
| `README.md` | Usage, worker integration contract, measurement protocol and decision record. |

From the repository root, using the existing Python 3.13 interpreter:

```powershell
python -B -m unittest discover -s benchmarks/modal -p test_offline.py -v
python -B benchmarks/modal/preflight.py --help
```

Tests create temporary synthetic files inside this directory and remove them.
`-B` prevents bytecode files. No package installation is needed for these checks.
Verification on 9 December 2026: all 19 offline tests passed; the three Python
files and example JSON parsed successfully, and the offline CLI help worked.

Future **offline** preflight, once Bill supplies a reviewed private bundle:

```powershell
python -B benchmarks/modal/preflight.py plan --manifest benchmarks/modal/my-manifest.json --bundle D:/private/benchmark-input --output D:/private/benchmark-results/a100-1
```

This only prints JSON. Save the plan separately if desired. Success means the
offline checks passed, **not** permission or readiness to launch: the output
always says `launch_ready: false` and lists the remaining blockers. Running
`modal_draft.py` directly exits with an explanatory error. Do not use `modal run`
or `modal deploy` on this draft. The helper recipes must not be called yet.

## Inputs, isolation and bounds

Each future bundle contains only explicitly inventoried `source/` and `inputs/`
files, with SHA-256 for every file. `source/` contains reviewed Python modules and
optionally `environment.yml`; it must include the entire runtime import closure,
including the current root evaluation modules, `training/` and `players/` code.
Never mount the repository wholesale. `inputs/` contains the full recovery
checkpoint (`latest.pt`, not `best.pt`), a consistent SQLite archive snapshot,
complete training config and every frozen opponent's JSON/weight files.
Include the same byte-for-byte files on Windows and Modal.

No copying, archive snapshot creation or checkpoint inspection is performed by
this draft. An operator must supply a consistent archive snapshot after writers
stop, or through the project's supported snapshot mechanism. Copying just an
actively written SQLite main file is insufficient. WAL/journal sidecars, unknown
files, links/junctions, traversal paths, case collisions, hash mismatches and
missing inventoried files are rejected. Hashes cover bytes, not semantic validity
or trustworthiness; Wren's existing loaders must validate the actual formats.
Preflight validates the config's scheduling/device subset, not the complete
`TrainingConfig` schema, checkpoint contents or runtime import closure.
Only use checkpoints and source trusted by Bill.

Use a distinct run ID for every attempt; pair ID, repeat index and seed match
across platforms. The output directory must not exist or overlap the bundle.
The wrapper records both the requested run ID and, in the future results, the
training-generated UUID. Do not reuse a failed run directory or silently resume.

The future worker must keep originals read-only and put its **own mutable archive
copy**, promoted opponents, new checkpoints and logs under that run's output.
Archive promotions are normal training behavior; sharing the original or the
same mutable copy between repeats would contaminate the comparison.
Do not rewrite checkpoint internals, replace opponents or disable promotions to
make paths work. The command planner keeps the inherited pool and uses the
public `training.continue_training` CLI, including `--weights-root` for new
admissions. There is currently no public archive relocation flag.

The manifest requires completed-game count, work/startup/retrieval time limits,
input/output byte limits, CPU and memory bounds, a positive budget and dated
rates. It also requires explicit CUDA learner/evaluation/opponent choices and
at least one scheduled evaluation boundary. The complete paired config is
hashed and must already contain the selected seed and game total; the wrapper
does not tune training settings. The draft ceilings (100,000 games, 3,600 seconds
per phase, 100 GiB per byte limit) are validation ceilings, not approved targets.

## Integration checklist for Wren

The inspection and offline validator are complete. **Execution remains blocked**
by the following work; none is silently substituted or implemented in shared code:

1. **Portable continuation paths.** `create_continuation()` retains the saved
   archive and existing opponent paths. `TrainingRun._validate_extension()`
   requires an absolute `weights_root`; refresh/admission history also contains
   path-sensitive metadata. Windows drive paths cannot simply be used in Linux.
   Provide a public, validated relocation option covering archive, frozen
   opponents and relevant historical records. Keep model/replay/AdamW/RNG state
   intact. The original checkpoint hash stays identical on all platforms; record
   a separate relocation map and verify opponent fingerprints. Continuation must
   point to the per-run archive copy before its first read/write.
2. **Paired diagnostic randomness.** Continuation generates a UUID and
   `q_monitor.monitoring_seed(run_id, game)` uses it. With Q monitoring enabled,
   equal `--seed` does not give equal diagnostic samples. Expose an appropriate
   public deterministic identity/diagnostic-seed option or another agreed
   mechanism. Do not disable the configured diagnostics in only one platform.
   Explicit `--seed` intentionally reseeds both continuations; this is a paired
   continuation benchmark, not exact parent resume.
3. **Bounded worker and retrieval.** Wire the command from `prepare()` only after
   the previous two items, add a portable process supervisor, telemetry collector
   and private artifact transfer. `function_recipe()` currently raises before
   any training. Do not remove either guard without implementing and verifying
   this contract:
   - Revalidate source/input hashes immediately before submission and in the
     worker. Run the same reviewed code on Windows; no live moving checkout.
   - Copy the archive into output, use public relocation, then invoke the public
     CLI as an argument list, never a shell command. Bound the whole worker
     including staging, evaluation/checkpoint work and output packaging.
   - Enforce a wall deadline, output quota and cancellation of the entire child
     process tree (including evaluation workers) on Windows and Linux. A timeout,
     missing input or partial result is a failed attempt, never a speed result.
     The current draft validates limits but does **not** enforce a running job's
     deadline or disk quota because no worker is enabled.
   - One container, one input, no warm pool, no retries/fallback GPUs; record
     preemption/platform restarts separately. Add a client deadline and explicit
     cancellation so a disconnected client cannot leave paid work running.
   - Transfer inputs only through a private account-scoped mechanism approved by
     Bill. No public URLs/endpoints, shared buckets, secrets in images, whole-home
     mounts, or data embedded in the image. Source-only image recipes are shown;
     actual source enumeration, private transfer and permissions need verification.
   - Retrieve required checkpoints, metrics, logs, GPU samples, archive copy and
     newly admitted opponents; verify a returned artifact hash inventory locally.
     Record output bytes and persist a failure record even for timeouts. Define
     retention and cleanup with Bill; do not delete source data.
4. **Dependencies and real validation.** The recipe mirrors `environment.yml`:
   Python 3.13, NumPy 2.5.4, Torch 2.14.1+cu130, using the official CUDA 13 wheel
   index for Torch and the normal package index for NumPy. These are observed
   declarations, not verified installed versions or available Linux wheels.
   Verify Windows/Linux availability and A100/L4/RTX 5080 support with identical
   Torch/NumPy versions before authorized execution. Pin the actual Modal SDK
   and resolved transitive dependencies for each OS; record Python patch versions,
   driver, CUDA runtime, Torch build, OS, image ID and dependency lock hashes.
   No SDK version query/update, dependency install, CUDA probe, checkpoint load,
   training, archive generation, upload, cloud API call or deployment was done.

## Measurement and comparison protocol

Use the same source inventory, original checkpoint/archive/opponent bytes, full
config, seed, replay state, CPU threads, evaluation workers/devices and diagnostic
settings. Keep learning rate, batch sizes, precision, compilation mode and
algorithm unchanged. Proposed study: at least three paired repetitions per GPU,
restoring a fresh working copy every time, interleaving platform order and
reporting every failure. This is a protocol proposal, not authorization to run.

Measure with a monotonic client clock starting **before preflight, input staging,
image resolution/build and app startup**, and stop only after all required
artifacts are retrieved, hashed and written locally. Record initial image build
and cold start as well as a separately labelled cached-image series. Do not
present a warm-run-only ratio as end-to-end. The same Windows measurement includes
its startup, private-copy preparation and final artifact collection/verification.
Any reused one-time setup must have its cost/time shown separately on both sides.

The future collector should write an observation JSON with the exact fields
accepted by `audit_result()`: `run_id`, `comparison_sha256`, `platform`
(`windows-rtx5080` or `modal`), `hardware`, `end_to_end_seconds`, `work_seconds`,
`retrieval_seconds`, `output_bytes`, `retrieval_verified`, `cpu_seconds`,
`gpu_samples`. `work_seconds` covers worker staging through final checkpoint and
packaging; startup is part of end-to-end and should also be broken out in logs.
The audit trusts the collector's clock/hardware/retrieval attestations; it cannot
prove them from training metrics. Preserve the raw logs and artifact inventory.

| Signal | Collection and interpretation |
| --- | --- |
| VRAM used / total | Sample the selected device's `memory.used` and `memory.total` in MiB, e.g. `nvidia-smi`, about once per second. Record baseline, peak and raw series, GPU UUID/name and device index. Total device memory includes non-training allocations; use an otherwise idle Windows GPU and record display/background usage. Optionally add PyTorch peak allocated/reserved, labelled separately. |
| GPU busy time | Sample `utilization.gpu` separately from memory. Each row has `seconds`, `used_mib`, `total_mib`, `busy_percent`. Audit requires coverage of work within 2 seconds and gaps no longer than 5 seconds. Trapezoidal integration gives an **estimate** of busy GPU-seconds, not exact kernel time or VRAM occupancy. Preserve sampling failures; missing samples cannot become zero. |
| CPU | Record CPU model, allocated physical/vCPU count, thread/worker settings, total process-tree CPU-seconds and sampled utilization/RSS if practical. Linux child accounting and Windows process counters need different collectors. `cpu_seconds: null` explicitly means not available. |
| Work | Read completed games, cap counts and lifetime optimizer steps from final `metrics.json`; subtract `parent.optimizer_steps`, not the total lifetime count. Also verify evaluation boundaries and completed evaluation games. Keep per-game action/update counts and opponent signatures for divergence review. |
| Throughput | Audit reports games and optimizer updates per **end-to-end** second. Separate training/evaluation throughput stays null until real phase timings exist; do not divide evaluation games by total run time and label it evaluation speed. |

Once genuine results exist, offline commands are:

```powershell
python -B benchmarks/modal/preflight.py audit --plan plan.json --metrics retrieved/training/metrics.json --observation observation.json
python -B benchmarks/modal/preflight.py compare --windows windows-audit.json --modal modal-audit.json
```

The audit rejects partial runs, differing config/counts, inconsistent optimizer
updates, missed evaluation boundaries, exceeded recorded work/output limits,
unverified retrieval and missing GPU data. Comparison requires equal identity,
training/evaluation games, cap counts and optimizer-update **delta**. Float
differences can change choices and game lengths across GPU architectures; equal
seeds do not guarantee equal work. Reject such pairs rather than changing batch
size or stopping mid-game to manufacture matching work. Agree any alternative
fixed-work benchmark with Bill and Wren separately.

## GPU, price and decision record

Candidates remain **A100-40GB** and **L4**, with Windows RTX 5080 as the baseline.
Use the exact `A100-40GB` string: generic `A100` can be upgraded to 80 GB, which
would confound memory/cost comparisons. No fallback list or final GPU selection
is embedded. See [Modal GPU options](https://modal.com/docs/guide/gpu).

Public list-price snapshot checked 9 December 2026:

| Resource | USD rate |
| --- | ---: |
| A100 40 GB | 0.000608 / second (2.1888 / hour) |
| L4 | 0.000206 / second (0.7416 / hour) |
| CPU | 0.0000131 / physical core-second |
| Memory | 0.00000222 / GiB-second |
| Network egress | 0.04 / GiB before applicable included usage |

These are reference values, not a quote or spend permission. Refresh rates for
the chosen account, region and execution mode immediately before any authorized
run. [Modal pricing](https://modal.com/pricing) also lists storage and plan costs;
do not infer that credits make a run free. The manifest intentionally does not
prepopulate prices or a budget. The estimate charges the bounded startup, work
and retrieval interval at the requested maximum CPU/memory/GPU rate, adds the
maximum output egress and an explicit reserve for build/storage/other overhead.
It is an estimate, **not a billing cap**: image builds, stalled clients, platform
restarts, storage and retained resources need separate controls and reconciliation.

Before authorizing any execution, Bill should check available credit/expiry,
workspace usage budget, applicable environment budget, spend limit, prices,
tax/currency effects and a total experiment cap including repeats/failures.
Workspace usage and net-spend limits are distinct; environment budgets may not
cover all costs. Verify actual settings manually and inspect the bill afterwards.
See [Modal budgets](https://modal.com/docs/guide/budgets). No account or billing
settings were inspected or changed here.

**Proposed interpretation only; not authorized or enforced:** a repeatable
end-to-end speedup of at least 3x waives the 40% VRAM gate; otherwise migration
requires a speedup greater than 1x and at least 40% VRAM use. Confirm what
“repeatable” means, whether the 40% uses peak or sustained VRAM and which device's
total is the denominator. GPU busy percentage is not VRAM percentage. The audit
reports measurements and the ratio, and deliberately emits no pass/fail decision
on this proposal. Review paired ratios, median and spread, failures and total
cost before choosing between either candidate and the existing RTX 5080.

Modal definition references: [App options](https://modal.com/docs/sdk/py/latest/App),
[image/package/source handling](https://modal.com/docs/guide/images), and
[Image API](https://modal.com/docs/sdk/py/latest/Image). The draft SDK recipes were
checked against documentation only; no Modal SDK was imported or executed.
