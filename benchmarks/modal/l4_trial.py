"""Prepare and inspect the single-container L4 trial. Default operations are offline."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from trial_worker import ARCHIVE_HASH, START_HASH, MAX_INPUT, MAX_OUTPUT, audit_work, check, inventory, sha

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIVATE = HERE / "private/l4-control-01"
ROOT_MODULES = "action_codec simulator game_loop evaluation evaluation_inference evaluation_workers".split()
TRAIN_MODULES = ("__init__ archive archive_sampling batches checkpoints config dataset dqn episodes evaluation "
                 "evaluation_worker matchups opponent_pool q_monitor replay replay_refresh rewards runtime train transitions").split()


def stage():
    start = PRIVATE / "start.pt"
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if not start.exists():
        source = REPO/"results/training/m3_reward_ab_2400_4800/control/latest.pt"
        check(sha(source) == START_HASH, "control advanced; supply the frozen, hash-matched starting checkpoint")
        with start.open("xb") as dst, source.open("rb") as src:
            shutil.copyfileobj(src, dst)
    check(sha(start) == START_HASH, "frozen start changed")
    bundle = PRIVATE/"bundle"
    check(not bundle.exists(), "bundle already frozen; run inspect")
    archive = REPO/"buffer_data/threshold_player_2_v1.sqlite3"
    check(sha(archive) == ARCHIVE_HASH and not any(Path(str(archive)+s).exists() for s in ("-wal","-journal")),
          "seed archive changed or has an active journal")
    with tempfile.TemporaryDirectory(dir=PRIVATE) as scratch:
        root = Path(scratch)/"bundle"
        inputs = root/"inputs"
        inputs.mkdir(parents=True)
        shutil.copyfile(archive, inputs/"archive.sqlite3")
        shutil.copyfile(start, inputs/"start.pt")
        check(sha(inputs/"start.pt") == START_HASH and sha(inputs/"archive.sqlite3") == ARCHIVE_HASH,
              "source changed during copy")
        models = json.loads((REPO/"configs/training_pool_1_21.json").read_bytes())["model_ids"]
        check(len(models) == len(set(models)) == 51, "invalid pool")
        for model in models:
            if not model.startswith("neural_"):
                continue
            check(re.fullmatch(r"neural_[a-f0-9]{64}",model), "invalid model ID")
            dest = inputs/"weights"/model
            dest.mkdir(parents=True)
            for name in ("weights.pt", "manifest.json"):
                shutil.copyfile(REPO/"players/neural/weights"/model/name, dest/name)
            manifest = json.loads((dest/"manifest.json").read_bytes())
            check(manifest["model_id"] == model and manifest["weights_sha256"] == sha(dest/"weights.pt"),
                  "model fingerprint mismatch")
        paths = [REPO/(n+".py") for n in ROOT_MODULES] + [REPO/"training"/(n+".py") for n in TRAIN_MODULES]
        paths.extend(REPO/"training/diagnostics"/n for n in ("__init__.py","probes.py"))
        for folder in ("players","players/neural","players/rule_based"):
            paths.extend(p for p in (REPO/folder).glob("*.py") if p.name != "export_model.py")
        for p in paths:
            target = root/"source"/p.relative_to(REPO)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
        shutil.copyfile(HERE/"trial_worker.py",root/"trial_worker.py")
        (root/"files.json").write_text(json.dumps(inventory(root),sort_keys=True,indent=2),encoding="utf-8")
        root.rename(bundle)
    pack = PRIVATE/"payload.zip"
    with zipfile.ZipFile(pack,"x",compression=zipfile.ZIP_STORED) as z:
        for p in sorted(bundle.rglob("*")):
            if p.is_file():
                z.write(p,p.relative_to(bundle).as_posix())
    return inspect_bundle()


def inspect_bundle():
    root, pack = PRIVATE/"bundle", PRIVATE/"payload.zip"
    files = json.loads((root/"files.json").read_bytes())
    check(files == {k:v for k,v in inventory(root).items() if k != "files.json"}, "frozen bundle changed")
    check(sha(root/"inputs/start.pt")==START_HASH and sha(root/"inputs/archive.sqlite3")==ARCHIVE_HASH, "wrong inputs")
    check(0 < pack.stat().st_size < MAX_INPUT, "input transfer exceeds quota")
    with zipfile.ZipFile(pack) as z:
        check(len(z.namelist()) == len(files)+1 and set(z.namelist()) == set(files) | {"files.json"},
              "unexpected payload contents")
        import hashlib
        for name, expected in (files | {"files.json":sha(root/"files.json")}).items():
            with z.open(name) as stream:
                check(hashlib.file_digest(stream,"sha256").hexdigest()==expected,"payload member differs")
    return dict(payload_bytes=pack.stat().st_size,payload_sha256=sha(pack),inventory_sha256=sha(root/"files.json"),
                file_count=len(files),checkpoint_sha256=START_HASH,archive_sha256=ARCHIVE_HASH,
                pool_size=51,gpu="L4",start=2400,stop=2800,evaluation_games=1000)


def verify_return(pack, expected, target, python):
    check(sha(pack)==expected and pack.stat().st_size <= MAX_OUTPUT,"returned package mismatch")
    target.mkdir(exist_ok=False)
    with zipfile.ZipFile(pack) as z:
        check(sorted(z.namelist()) == ["latest.pt","metrics.json","observation.json"]
              and sum(i.file_size for i in z.infolist())<=MAX_OUTPUT,"unexpected output package")
        z.extractall(target)
    report=json.loads((target/"observation.json").read_bytes())
    check(sha(target/"latest.pt")==report["checkpoint_sha256"] and
          audit_work(json.loads((target/"metrics.json").read_bytes()))==report["work"],"result differs")
    result = subprocess.run([python,"-B",PRIVATE/"bundle/trial_worker.py","verify-return",PRIVATE/"bundle",
                             target/"windows-recovery","--returned",target/"latest.pt"],check=True,capture_output=True,text=True)
    check(json.loads(result.stdout)["optimizer_steps"]==74318+report["work"]["optimizer_updates"],"returned counters differ")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["stage","inspect","restore-only","compare-work"])
    parser.add_argument("--metrics",type=Path)
    args=parser.parse_args()
    if args.operation=="stage":
        result=stage()
    elif args.operation=="inspect":
        result=inspect_bundle()
    elif args.operation=="compare-work":
        check(args.metrics is not None,"--metrics required")
        result=audit_work(json.loads(args.metrics.read_bytes()))
    else:
        inspect_bundle()
        with tempfile.TemporaryDirectory(dir=PRIVATE) as scratch:
            subprocess.run([sys.executable,"-B",PRIVATE/"bundle/trial_worker.py","restore-only",PRIVATE/"bundle",
                            Path(scratch)/"copy"],check=True,env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1"})
        return
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
