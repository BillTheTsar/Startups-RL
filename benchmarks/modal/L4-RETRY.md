# Privately staged L4 retry, 9 December 2026

Bill authorized one retry in `nagi-ovo/main` with a $3 gross reservation inside the original $20 aggregate. A read-only check confirmed the first App's $0.05152314 charge, return code 137, and zero live sandboxes. Before the retry there was no retry Volume or matching billing row. The first attempt's receipts remain in their original directory.

## Result

**The checkpoint restored on Windows at 2,800 completed games. Keep the current platform decision.** The L4 took 323.49 seconds from cold launch to verified recovery and 172.53 seconds from worker readiness to verified recovery. The laptop's recorded 138.747-second segment has different timing boundaries. Even with identical starting state, the L4 performed 16 fewer optimizer updates and 50 fewer simulated actions. There is no qualifying speedup comparison.

| Observed work | Modal L4 | Windows RTX 5080 Laptop |
| --- | ---: | ---: |
| Settled games | 400 | 400 |
| Optimizer updates | 12,300 | 12,316 |
| Simulated training actions | 49,294 | 49,344 |
| Evaluation attempts | 1,000 | 1,000 |
| Capped training / evaluation attempts | 0 / 0 | 0 / 0 |
| Lifetime optimizer count at game 2,800 | 86,618 | 86,634 |

The first difference in per-game action counts occurred at game 2,438, with 108 actions on the L4 and 106 on the laptop. The receipts establish the difference but do not identify its cause. Wren would need a comparator with matched recorded work, equivalent launch-to-verified-checkpoint timing, and repeated runs to establish the 3× exception. No additional laptop job or reward comparison was run.

| Stage | Measured time |
| --- | ---: |
| Cold start to verified private payload | 19.79 s |
| Upload of 22,222,056 bytes | 13.07 s |
| Volume readback and original SHA-256 verification after upload | 1.92 s |
| CPU request through wheel verification and CPU termination | 38.56 s |
| L4 request through offline install, input recheck and worker readiness | 91.94 s |
| Worker invocation, including Python startup and output packaging | 152.66 s |
| Instrumented interval within worker | 147.00 s |
| Linux checkpoint restore | 5.56 s |
| Training games, inclusive | 99.40 s |
| Simulation and game bookkeeping within training games | 50.86 s |
| Replay and optimizer callbacks within training games | 48.53 s |
| Evaluation, inclusive | 41.26 s |
| Checkpoint writes | 2.42 s |
| Worker completion through return ZIP staged and synced | 5.39 s |
| Staged return through verified GPU termination | 3.83 s |
| Windows download of 99,796,298 bytes | 2.72 s |
| Download completion through hash checks and Windows CPU restore | 7.56 s |
| Cold start through verified checkpoint | **323.49 s** |
| Warm-ready through verified checkpoint | **172.53 s** |
| Cold start through staging cleanup and initial billing receipt | 328.91 s |

The nested stage timings overlap. Training averaged 4.02 settled games/s and 123.75 optimizer updates/s over the inclusive training-game interval. Evaluation averaged 24.24 attempts/s. Linux reported 218.84 process-tree CPU seconds for the worker and its completed children through sampling. The 176 GPU samples spanned 146.69 seconds. Integrating device utilization gave **6.96 estimated busy seconds (4.75%)**. Sampled peak physical VRAM was **313 / 23,034 MiB (1.36%)**, below 40%. Sampled utilization is device-wide and cannot provide exact per-kernel time. The laptop has no equivalent telemetry record.

The returned [checkpoint](private/l4-control-01/attempt-v2/retrieved/latest.pt) is 96,093,989 bytes, SHA-256 `30f1972c8b2c680bf2adb8a2e42080ec4466287d2ef85edf253dd77acefbf672`. Its [return ZIP](private/l4-control-01/attempt-v2/return.zip) has SHA-256 `89a7ca479135b39ce1ba6de3b40c9ad7cd6174abe552ab236a5a275f2bba2a7f`. The [restore receipt](private/l4-control-01/attempt-v2/restored.json), [observation](private/l4-control-01/attempt-v2/retrieved/observation.json) and [metrics](private/l4-control-01/attempt-v2/retrieved/metrics.json) are local and private.

## Shutdown and metering

The [provider audit](private/l4-control-01/attempt-v2/provider-audit.json) at 21:48:37 UTC shows App `ap-6n6IT4ap4rWD8MKXDdqPhP` stopped with zero tasks. CPU `sb-01M9EC48K7TE4DP100Q2BD1EPR` and L4 `sb-BDep46A96jO3TRC651xLCu` both returned 137 following explicit termination. No live sandbox remained. The private Volume `startups-l4-control-02-0b2ca018b8f8`, ID `vo-oHPLOsa3ezhcxksLptxTSA`, was deleted after successful local restore and was absent on independent recheck.

Modal's open-hour report attributed **$0.07231079 gross** to the retry App, comprising $0.05097774 L4, $0.01583223 CPU, $0.00535551 memory and $0.00014531 egress. The original App `ap-EfQ0fJBrwaRAhI7JbC4mhY` still showed **$0.05152314**, giving **$0.12383393 observed across both Apps**. No separate Volume charge had posted under its ID. The hourly figures can change as usage settles. Monthly workspace totals and credits are excluded.

## Inputs and transfer

The [launcher](l4_retry.py) reads the original [reviewed inventory](private/l4-control-01/bundle/files.json) and frozen ZIP. It rechecks the input SHA-256, every ZIP member, the wheel lock, the prior launcher and preparation helpers, and the recorded Windows work. Gzip changes only the transport encoding. The private Volume receives the compressed ZIP and the public wheel lock. A local download must decompress to exactly 161,675,011 bytes with SHA-256 `3e14c8709076a243772662e24cb879b2b281631c5b3f252c4a6ddb0813a6e9d6` before either sandbox is requested.

A CPU sandbox sees only the dependencies directory. It downloads and verifies the 30 pinned Linux wheels. The L4 uses the staged wheels with outbound network access blocked. It rechecks the original ZIP hash, unpacks it to ephemeral disk, then runs the frozen worker. The only expected return files are the checkpoint, metrics and observation. A successful return requires matching hashes, work counters and a local CPU restore through the public training entry point.

## Limits

The single-use receipt directory is `private/l4-control-01/attempt-v2/`. The launcher requests one CPU sandbox and then one GPU sandbox with no job retries. The SDK may retry individual network transfers. The maximum provider lifetimes are 660 seconds on two capped CPU cores with 4 GiB and 1,320 seconds on one L4 with four capped cores and 8 GiB. The worker timeout is 840 seconds. The parent watchdog is 2,400 seconds, followed by up to 90 seconds of independent cancellation and verification. An unresolved cancellation remains subject to the provider lifetimes.

The refreshed rate ceilings give $0.06963 for a full CPU stage and $0.54985 for a full L4 stage. The $2.789 model covers twice both compute lifetimes, a month of 9 GiB Volume storage, 1 GiB egress and $0.70 ancillary margin. The $3 is a ledger reservation. Modal's monthly account limit does not enforce it per job. Only charges attributed to trial objects count toward the reported trial total. A finalized output awaiting verified local recovery is retained and identified for recovery.

## Comparator

The recorded Windows RTX 5080 Laptop control ran from game 2,400 through 2,800. Matching requires 400 settled games, 12,316 optimizer updates, 49,344 training actions and 1,000 evaluation attempts, with zero capped attempts. The recorded segment lasted 138.747 seconds and lacks matched startup, checkpoint retrieval and restore timing. Report cold time from client start, warm time from worker readiness through verified retrieval, worker phases, sampled GPU busy seconds, peak used/total physical VRAM and process CPU seconds when available. A single sample cannot establish the reproducible 3× exception to the 40% physical VRAM criterion.

## Offline check

From the repo root with the installed Modal 1.7.0 Python environment, `python -B benchmarks/modal/l4_retry.py preflight` checks the frozen inputs and computes the cost envelope without a provider call. The one-use launcher invocation for this trial is `python -B benchmarks/modal/l4_retry.py launch`.

Three [offline tests](test_l4_retry.py) passed using `python -B -m unittest discover -s benchmarks/modal -p test_l4_retry.py`. They cover corrupted transport, all five price ceilings, and refusal to repeat a consumed attempt after failure. The actual launch exercised provider staging, GPU execution, checkpoint restore and independent shutdown verification.
