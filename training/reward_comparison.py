"""Prepare and run the two approved reward-temperature arms on the laptop."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import torch

from .train import TrainingRun, _atomic_json


PILOT = Path("results/training/m3_v1_pilot_2400/run/latest.pt")
CHECKPOINT_HASH = "a61d9a033c04d9ab1048f0a8350bbc9231a458815dbafeb116c01c43af1793a0"
ARCHIVE_HASH = "0036c3f83ce093c9f9c4480b7b29bde3bcd7a76f84e5d4e041f4cfeca42a3391"
ARMS = {"control": 0.10, "treatment": 0.20}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(directory):
    if digest(PILOT) != CHECKPOINT_HASH:
        raise ValueError("the pilot checkpoint differs from the reviewed game-2,400 checkpoint")
    if not torch.cuda.is_available() or "RTX 5080 Laptop" not in torch.cuda.get_device_name(0):
        raise RuntimeError("this comparison requires the laptop RTX 5080")
    directory.mkdir(parents=True, exist_ok=False)
    pair_id = uuid4().hex
    manifest = {"comparison_id": pair_id, "checkpoint": str(PILOT.resolve()),
                "checkpoint_sha256": CHECKPOINT_HASH, "archive_sha256": ARCHIVE_HASH,
                "start_settled": 2400, "stop_settled": 4800, "arms": {}}
    for arm, tau in ARMS.items():
        folder = directory / arm
        folder.mkdir()
        initial = folder / "pilot.pt"
        shutil.copyfile(PILOT, initial)
        if digest(initial) != CHECKPOINT_HASH:
            raise ValueError("pilot copy mismatch")
        run = TrainingRun.resume(initial, opponent_device="cuda")
        state = run.state
        if (run._cap_counts()["settled_games"] != 2400 or state["attempted_games"] != 2400
                or state["last_refresh_game"] != 2400 or state["last_evaluation_game"] != 2400
                or state["admissions"] or state["promoted_blocks"] or len(run.opponents) != 51):
            raise ValueError("unexpected pilot state")
        archive = Path(state["archive_path"])
        private = folder / "archive.sqlite3"
        if any(Path(str(archive) + ext).exists() for ext in ("-wal", "-journal")):
            raise ValueError("source archive has a transaction sidecar")
        shutil.copyfile(archive, private)
        if digest(private) != ARCHIVE_HASH:
            raise ValueError("archive copy mismatch")
        # Retain the schedule position, adaptive matchup history, all replay and RNGs.
        # Relocate historical refresh bounds only after verifying byte-identical archives.
        state["parent"] = {"source_run_id": state["run_id"], "checkpoint_path": str(PILOT.resolve()),
                           "completed_games": 2400, "optimizer_steps": run.learner.optimizer_steps,
                           "rng_mode": "inherited"}
        state.update(run_id=uuid4().hex, comparison_id=pair_id, archive_path=str(private),
                     weights_root=str(folder / "weights"))
        for refresh in state["refreshes"]:
            refresh["archive_snapshot"]["archive_path"] = str(private)
        run.learner.config = replace(run.config, training_games=4800, evaluation_games=1000,
                                     opponent_pool_mode="fixed", promotion_threshold=1.5,
                                     training_softmin_temperature=tau)
        run._set_training_weights()
        run._validate_extension(state, run.config)
        run._save()
        manifest["arms"][arm] = {"run_id": state["run_id"], "config": run.config.to_dict(),
                                 "initial_replay": run._buffer_sizes(), "initial_updates": run.learner.optimizer_steps,
                                 "initial_weights": run._weights.by_id, "archive": str(private)}
        del run
    _atomic_json(directory / "manifest.json", manifest)
    return manifest


def run_queue(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    # Exclusive launch receipt also prevents a second process from restarting this queue.
    with (directory / "queue.json").open("x", encoding="utf-8") as receipt:
        json.dump({"pid": os.getpid(), "comparison_id": manifest["comparison_id"]}, receipt)
    for arm in ARMS:
        folder = directory / arm
        command = [sys.executable, "-B", "-u", "-m", "training.train", "--resume",
                   str(folder / "latest.pt"), "--opponent-device", "cuda", "--until-games", "4800"]
        with (folder / "stdout.log").open("x") as out, (folder / "stderr.log").open("x") as err:
            process = subprocess.Popen(command, stdout=out, stderr=err)
            _atomic_json(folder / "process.json", {"pid": process.pid, "command": command})
            if process.wait():
                raise RuntimeError(f"{arm} failed; inspect its stderr.log")
        metrics = json.loads((folder / "metrics.json").read_bytes())
        if metrics["status"] != "complete" or metrics["settled_games"] != 4800:
            raise RuntimeError(f"{arm} stopped before 4,800 settled games")
    from .reward_comparison_report import write_report
    write_report(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "run", "report"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    directory = args.directory.resolve()
    if args.operation == "prepare":
        info = prepare(directory)
        print("Prepared", info["comparison_id"], {k:v["run_id"] for k,v in info["arms"].items()})
    elif args.operation == "run":
        run_queue(directory)
    else:
        from .reward_comparison_report import write_report
        write_report(directory)


if __name__ == "__main__":
    main()
