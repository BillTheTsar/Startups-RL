# First L4 trial for Wren

Prepared 9 December 2026. Bill approved one private benchmark in `nagi-ovo/main`
within $20 aggregate gross usage. Wren owns the reservation and launch decision.
This preparation made read-only account queries. No private transfer, deployment,
GPU job or billing change occurred.

## Exact handoff

The [machine-readable preflight](l4-preflight.json) pins the payload, lock file,
launcher, workload, rates and limits. The per-file [private inventory](private/l4-control-01/bundle/files.json)
lists every runtime and input byte by hash. From the repository root, this
command rechecks the real frozen inputs and prints the review fingerprint offline.

```powershell
python -B benchmarks/modal/l4_launch.py preflight
```

After acceptance, the following command is for Wren **only if the first-launch
ledger shows $0 previously spent or reserved for this trial**. Otherwise supply
the reconciled amount, including any unresolved attempts. The launcher requires
$3 available under the aggregate $20 ceiling and a new single-use receipt. Every
new attempt or experiment would need separate review.

```powershell
python -B benchmarks/modal/l4_launch.py launch --accepted c8ac43d19f2765b8fee1fb162a5566a2834db87dde6278a67b56e797734e6cb0 --prior-trial-usd 0
```

The base environment provides Modal 1.7.0. The Startups environment provides
the CPU-only checkpoint verifier. The launcher defaults to the verified path
`C:/Users/HP/miniconda3/envs/Startups/python.exe`. Private files and receipts
live under the Git-ignored `benchmarks/modal/private/l4-control-01/`.

## Destination, account and gross reserve

Authenticated profile and workspace both resolved to `nagi-ovo`, with active
environment `main`. December's account-wide billing summary showed $3.32304642
metered, $3.16 applied credits, and $0 billed. The summary describes consumption.
It does not expose the remaining prize balance, expiry or effective gross usage
headroom. Bill's destination approval is on record. The trial estimate uses gross
rates before any credit or free allowance.

The account rates endpoint returned L4 $0.74/hour, A100-40GB $2.19/hour, Linux
Sandbox CPU $0.1419/core-hour, RAM $0.024/GiB-hour and egress $0.04/GiB.
The worker requests one L4, four capped cores, and 8 GiB capped RAM. Total
active-container rate is $1.4996/hour. One full 780-second lifetime costs about
$0.325 at those rates. The client checks these ceilings against live rates before
creating the ephemeral App. A100 remains a later candidate. [Modal pricing](https://modal.com/pricing)

| Gross reserve calculation | USD |
| --- | ---: |
| Full 900-second client window at the full container rate | 0.375 |
| One additional 780-second lifetime for provider replacement or lost acknowledgement | 0.325 |
| Egress of up to 256 MiB twice, ignoring free allowances | 0.020 |
| Extra allowance for base-image preparation, transient storage and ancillary charges | 1.000 |
| Modelled exposure under those assumptions | 1.720 |
| Orchestrator reservation, including additional margin | **3.000** |

The $3 reservation is an estimate and ledger constraint. Modal does not expose a
per-trial dollar cutoff through this client. Rate bounds and timeouts constrain
known execution. They do not prove an unconditional dollar maximum if the
provider replaces resources multiple times or control-plane acknowledgement is
lost. Wren must keep the reservation outstanding until termination and metered
usage are reconciled. If an absolute provider-enforced $20 ceiling is required,
verify existing gross usage headroom and scope at orchestration before submission.
A monthly spend limit measures charges after credits. No account settings were
changed. [Modal budgets](https://modal.com/docs/guide/budgets)

## Workload and Windows evidence

The private input is the frozen scientific **control arm at game 2,400**, SHA-256
`1744d35a7769cfed57d575b275b58a7191f38da5725fa569635afc00eae5b673`.
Its parent pilot hash is `a61d9a033c04d9ab1048f0a8350bbc9231a458815dbafeb116c01c43af1793a0`.
The archive hash is `0036c3f83ce093c9f9c4480b7b29bde3bcd7a76f84e5d4e041f4cfeca42a3391`.
Exact resume keeps control run ID `62a0bc0336594382987c3b893681a5da` and
comparison ID `65ac92b394c74df988b10389eeaf6f61`. That preserves RNG streams,
AdamW state, replay, training temperature 0.10, learning schedule, evaluation
deals and Q-monitor identity. Both runs use CUDA learner and opponents, four
CUDA evaluation workers, one Torch CPU thread and the same ordered 51 models.

The trial wrapper changes only filesystem references on a derived checkpoint:
archive, historical refresh archive location, admission destination and neural
artifact locations in current/historical pool records. It rejects admissions or
promotions outside this control snapshot. Parent provenance remains historical.
The worker uses a private archive copy and requires its final SHA-256 to match.
Its public execution path is `TrainingRun.resume(...)` then
`run(until_games=2800)`. Runtime instrumentation wraps existing calls for timing.
Shared training files were untouched.

The laptop control already completed this block during the separately scheduled
science run. The copied game-2,800 checkpoint restores all 51 opponents and
86,634 lifetime updates. The initial checkpoint restores 74,318. Both platforms
must show **400 settled training games, 12,316 optimizer updates, 49,344 training
actions, 1,000 evaluation attempts and zero training/evaluation caps**. The
launcher retains a mismatching result for diagnosis and rejects a speed claim.

The laptop process receipt was written at 21:12:00.331 UTC. The copied metrics
containing the completed evaluation were written at 21:14:19.078 UTC, giving
**138.747 seconds** between writes. This is an approximate segment duration.
The receipt follows process creation. The local run continued after the block,
and the records do not bracket a matched artifact retrieval or provide
historical GPU process/utilization samples. No second laptop GPU job was run
here. Use this record for work equivalence and provisional timing. A migration
decision still needs a repeatable, timed end-to-end local reference with GPU
availability confirmed. An exclusive window can be scheduled after the science
queue if that evidence is needed.

## Transfer and workload controls

| Direction | Allowed contents |
| --- | --- |
| Before private transfer | Public dependency lock only. Install 30 hash-pinned Linux wheels in the time-limited container, verify Python 3.13.18, NumPy 2.5.4, Torch 2.14.1+cu130, one visible L4, then block all worker outbound traffic. A failure here stops private transfer. |
| Upload | One SHA-256-verified ZIP, **161,675,011 bytes**, containing the reviewed Python source, measurement wrapper, checkpoint, matching SQLite archive, 21 neural opponent manifests and weight files, and inventory. The other 30 opponents come from the included rule code. The ZIP has 93 inventoried files plus its inventory. |
| Retrieve | One ZIP up to 256 MiB containing exactly `latest.pt`, `metrics.json` and `observation.json`. Check size, remote/local SHA-256, members, checkpoint hash, work counters and a real CPU restore on Windows. The immutable archive and opponents are already available locally. |

Sandbox name `startups-l4-control-01`; one explicit create; zero configured
retries; ephemeral App; no volumes, secrets, public endpoints or deployment.
The OS package image is the standard Modal Debian slim Python image. Its first
resolution can require base-image preparation. Project dependencies are installed
inside the trial lifetime. The older Function recipe is not used.

The parent watchdog starts before local preflight and covers client startup,
image resolution, package installation, data transfer, training, evaluation,
checkpointing, retrieval and CPU restore. It allows 900 seconds plus up to 60
seconds for independent cancellation/reconciliation. The sandbox has a server
lifetime of 780 seconds. Dependency installation has 300 seconds, the worker 360
seconds, each private file transfer 75 seconds. Each phase also shares the outer
deadline. A timeout or error leaves the single-use receipt in place.

The launcher records the App ID before requesting the sandbox and records the
sandbox ID on acknowledgement. It terminates the whole sandbox, waits, checks
terminal status, and records the result. On a failed client run it reconciles by
App ID, stops the App and checks for live sandboxes. If the provider is unreachable
or create acknowledgement is uncertain, terminal status remains unresolved.
Wren can retry the following **cancellation-only** entry point and inspect the
exact App ID in the dashboard before releasing the reservation. A missing App
receipt after a control-plane failure requires checking the named ephemeral App
and the usage report. No automatic second experiment follows.

```powershell
python -B benchmarks/modal/l4_launch.py reconcile
```

## Measurement and decision

The client records cold end-to-end wall time, startup, upload/unpack, remote
execution, retrieval/termination and local checkpoint verification. Worker
telemetry includes restore, training-game time, replay/optimizer callback time,
simulation plus game bookkeeping, evaluation, checkpoint writes, CPU seconds
and sample-level physical VRAM used/total and GPU utilization. Evaluation and
checkpoint timings can overlap. Callback timing includes host-side waits and
does not isolate CUDA kernel time. GPU-busy seconds integrate successive
utilization samples independently of physical VRAM share. Use raw samples to
distinguish peak and sustained occupancy. Report phase throughput from completed
games or update counts and the matching phase duration.

Bill's migration rule requires faster end-to-end execution and at least 40% of
physical VRAM used, unless reproducible end-to-end speedup is at least 3×. A
single trial with this partial Windows clock cannot establish that exception.
Do not migrate on a tie, slowdown, unmatched workload, or missing timing
evidence. The L4 trial currently has no measured speedup or VRAM result.

## Verification

The normal offline preflight command reproduced the saved fingerprint.
Twenty-six offline tests passed, including wrong workspace, insufficient ledger
headroom, stale acceptance, timeout, independent cancellation, duplicate attempt,
unconfirmed termination and partial download. The real start and end checkpoints
both restored on CPU. A copy of the real end checkpoint with Linux-style paths
also relocated back and restored on Windows. The pinned dependency metadata was
read from the [official Torch CUDA index](https://download.pytorch.org/whl/cu130/torch/)
and [PyPI](https://pypi.org/). Live Linux package installation, sandbox network
policy, live cancellation, GPU behavior, actual transfer and final billing still
require the accepted paid trial.
