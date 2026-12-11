"""Fixed 2,400 -> 2,800 exact-resume trial. Input and output are private copies."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import shutil
import subprocess
import sys
from threading import Event, Thread
import time
from unittest.mock import patch
import zipfile

START, STOP, UPDATES = 2400, 2800, 74318
START_HASH = "1744d35a7769cfed57d575b275b58a7191f38da5725fa569635afc00eae5b673"
ARCHIVE_HASH = "0036c3f83ce093c9f9c4480b7b29bde3bcd7a76f84e5d4e041f4cfeca42a3391"
GIB = 1024 ** 3
MAX_INPUT, MAX_OUTPUT = 180 * 1024**2, 256 * 1024**2


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def convert(state, archive, weights, admitted):
    """Translate only the three known filesystem references in this fixed-pool snapshot."""
    ids = [row["model_id"] for row in state["opponents"]]
    check(len(ids) == len(set(ids)) == 51 and sum(i.startswith("neural_") for i in ids) == 21,
          "unexpected pool")
    check(not state["admissions"] and not state["promoted_blocks"], "unexpected promotion or admission")
    saved_archive = state["archive_path"]
    state["archive_path"], state["weights_root"] = str(archive), str(admitted)
    for row in state["refreshes"]:
        snap = row["archive_snapshot"]
        check(snap["archive_path"] == saved_archive, "inconsistent archive reference")
        snap["archive_path"] = str(archive)
    pools = [state["opponents"]] + [row["evaluated_opponents"] for row in state["evaluations"]]
    for pool in pools:
        check([r["model_id"] for r in pool] == ids, "historical pool changed")
        for row in pool:
            if row["kind"] == "neural":
                ident, conf = row["model_id"], row["config"]
                check(PureWindowsPath(conf["artifact_path"]).name == ident, "unexpected opponent path")
                conf["artifact_path"] = str(weights / ident)
    # parent.checkpoint_path is provenance, never opened by exact resume.


def restore(inputs, output, *, cpu, returned=None):
    import torch
    from training.train import TrainingRun
    from training.checkpoints import _read_weights_only
    path = returned or inputs / "start.pt"
    check(returned is not None or sha(path) == START_HASH, "unreviewed starting checkpoint")
    check(sha(inputs / "archive.sqlite3") == ARCHIVE_HASH, "archive changed")
    payload = _read_weights_only(path)
    state = payload["run_state"]
    check(state["completed_games"] == (STOP if returned else START), "checkpoint boundary differs")
    check(payload["config"]["opponent_pool_mode"] == "fixed" and payload["config"]["promotion_threshold"] == 1.5
          and payload["config"]["evaluation_games"] == 1000 and payload["config"]["evaluation_interval_games"] == 400
          and payload["config"]["replay_refresh_interval_games"] == 2400, "unexpected control workload")
    check(state["comparison_id"] == "65ac92b394c74df988b10389eeaf6f61" and
          state["run_id"] == "62a0bc0336594382987c3b893681a5da", "unexpected control identity")
    check(returned is not None or payload["optimizer_steps"] == UPDATES, "unexpected starting optimizer state")
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "archive.sqlite3"
    shutil.copyfile(inputs / "archive.sqlite3", archive)
    convert(state, archive, inputs / "weights", output / "admitted")
    target = output / "latest.pt"
    torch.save(payload, target)
    del payload
    return TrainingRun.resume(target, device="cpu" if cpu else "cuda", cpu_threads=1,
                              opponent_device="cpu" if cpu else "cuda")


def audit_work(metrics):
    rows = metrics["games"][START:STOP]
    check(len(rows) == STOP - START and [r["game"] for r in rows] == list(range(START + 1, STOP + 1)),
          "incomplete training interval")
    (evaluation,) = [r for r in metrics["evaluations"] if START < r["game"] <= STOP]
    check(evaluation["game"] == STOP and evaluation["attempted_games"] == 1000, "incomplete evaluation")
    discarded = [r for r in metrics["discarded_attempts"] if START <= r["after_settled"] < STOP]
    updates = sum(r["updates"] for r in rows + discarded)
    check(rows[-1]["optimizer_steps"] == UPDATES + updates and updates > 0, "optimizer delta mismatch")
    return dict(games=len(rows), training_caps=len(discarded), optimizer_updates=updates,
                simulated_actions=sum(r["actions"] for r in rows + discarded),
                eval_attempts=evaluation["attempted_games"], eval_caps=evaluation["capped_games"])


def gpu_sampler(stop, start, samples, errors):
    command = ["nvidia-smi", "-i", "0", "--query-gpu=name,uuid,memory.used,memory.total,utilization.gpu",
               "--format=csv,noheader,nounits"]
    try:
        while True:
            name, uuid, used, total, busy = subprocess.check_output(command, text=True, timeout=4).strip().split(", ")
            samples.append(dict(seconds=time.monotonic()-start, used_mib=int(used), total_mib=int(total),
                                busy_percent=int(busy), name=name, uuid=uuid))
            if stop.wait(0.8):
                break
    except Exception as error:
        errors.append(str(error))


def measure(inputs, output):
    import torch
    from training.episodes import _RecordingPlayer
    from training.train import TrainingRun
    check(torch.cuda.device_count() == 1, "expected one visible GPU")
    expected = "L4" if sys.platform == "linux" else "RTX 5080 Laptop"
    check(expected in torch.cuda.get_device_name(), "unexpected GPU")
    start = time.monotonic()
    samples, errors, phase = [], [], Counter()
    stop = Event()
    monitor = Thread(target=gpu_sampler, args=(stop,start,samples,errors), daemon=True)
    monitor.start()
    try:
        run = restore(inputs, output, cpu=False)
        phase["restore"] = time.monotonic() - start
        # Time existing calls without additional CUDA synchronization inside the training loop.
        def timed(fn, key, async_call=False):
            if async_call:
                async def wrapped(*a, **kw):
                    before = time.monotonic()
                    value = await fn(*a, **kw)
                    phase[key] += time.monotonic() - before
                    return value
            else:
                def wrapped(*a, **kw):
                    before = time.monotonic()
                    value = fn(*a, **kw)
                    phase[key] += time.monotonic() - before
                    return value
            return wrapped
        with ExitStack() as stack:
            for obj, attr, label, asynchronous in (
                (TrainingRun, "_training_game", "training_game_inclusive", True),
                (TrainingRun, "_evaluation", "evaluation_inclusive", True),
                (TrainingRun, "_save", "checkpoint", False),
            ):
                stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), label, asynchronous)))
            original = _RecordingPlayer.record_transition
            async def transition(player, *args):
                if player.on_transition is None:
                    return await original(player, *args)
                return await timed(original, "replay_and_optimizer", True)(player, *args)
            stack.enter_context(patch.object(_RecordingPlayer, "record_transition", transition))
            asyncio.run(run.run(until_games=STOP))
            torch.cuda.synchronize()
        phase["training_simulation_and_bookkeeping"] = phase["training_game_inclusive"] - phase["replay_and_optimizer"]
    finally:
        stop.set()
        monitor.join(5)
    duration = time.monotonic()-start
    check(not errors and len(samples) >= 2 and samples[0]["seconds"] <= 5 and
          duration-samples[-1]["seconds"] <= 5 and all(0 < b["seconds"]-a["seconds"] <= 5
          and a["uuid"] == b["uuid"] for a,b in zip(samples,samples[1:])), "GPU telemetry incomplete")
    check(sha(output/"archive.sqlite3") == ARCHIVE_HASH, "unexpected archive mutation")
    metrics = json.loads((output/"metrics.json").read_bytes())
    check(metrics["completed_games"] == STOP and metrics["status"] == "paused", "trial did not pause at target")
    work = audit_work(metrics)
    cpu_seconds = None
    if sys.platform == "linux":
        import resource
        cpu_seconds = sum(sum(resource.getrusage(who)[:2]) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return dict(work=work, phase_seconds=phase, work_seconds=duration, cpu_seconds=cpu_seconds, gpu_samples=samples,
                gpu_busy_seconds_estimate=sum((b["seconds"]-a["seconds"])*(a["busy_percent"]+b["busy_percent"])/200
                                               for a,b in zip(samples,samples[1:])),
                peak_vram_share=max(s["used_mib"]/s["total_mib"] for s in samples), python=platform.python_version(),
                torch=str(torch.__version__), cuda=torch.version.cuda, checkpoint_sha256=sha(output/"latest.pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("restore-only", "measure", "verify-return"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--returned", type=Path)
    args = parser.parse_args()
    root, out = args.bundle.resolve(), args.output.resolve()
    check(not out.is_relative_to(root) and not out.exists(), "output must be new and separate")
    if args.mode != "measure":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    verify = json.loads((root/"files.json").read_bytes())
    check(verify == {k:v for k,v in inventory(root).items() if k != "files.json"}, "bundle hashes differ")
    sys.path.insert(0, str(root / "source"))
    if args.mode != "measure":
        check(bool(args.returned) == (args.mode == "verify-return"), "verify-return requires a checkpoint")
        run = restore(root/"inputs", out, cpu=True, returned=args.returned)
        if args.returned:
            check(run.learner.optimizer_steps == UPDATES + audit_work(run.state)["optimizer_updates"],
                  "returned checkpoint optimizer state differs")
        print(json.dumps(dict(games=run.state["completed_games"], optimizer_steps=run.learner.optimizer_steps,
                              opponents=len(run.opponents), run_id=run.state["run_id"])))
        return
    report = measure(root/"inputs", out)
    (out/"observation.json").write_text(json.dumps(report), encoding="utf-8")
    files = ("latest.pt", "metrics.json", "observation.json")
    check(sum((out/name).stat().st_size for name in files) < MAX_OUTPUT, "output transfer exceeds quota")
    with zipfile.ZipFile(out/"return.zip", "x", compression=zipfile.ZIP_STORED) as archive:
        for name in files:
            archive.write(out/name, name)


if __name__ == "__main__":
    main()
