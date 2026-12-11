"""Paths and immutable protocol for the local scalar reward-stability comparison."""
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/training/m3_scalar_frozen_adaptive_9600_to_14400"
RUNTIME = BASE / "runtime"
SOURCE = ROOT / "results/training/m3_reward_ab_7200_9600/control"
SCALAR = ROOT / "results/training/m3_control_9600_to_50000"
OUT = ROOT / "results/evaluation/m3_scalar_frozen_adaptive_14400_heldout_5000"
CAL = BASE / "calibration"
SOURCE_HASH = "b2142e55a898a96d789d3afe338552c3ceca0d42928873e01d07ea1f5c2fe891"
ARCHIVE_HASH = "0036c3f83ce093c9f9c4480b7b29bde3bcd7a76f84e5d4e041f4cfeca42a3391"
ARMS = ("frozen", "adaptive")
START, END = 9600, 14400
TAU = .20
EVAL_TAU = .10
CAL_SEED, TEST_SEED = 202612101441, 202612101442
CAL_N, TEST_N = 10000, 5000
sys.path.insert(0, str(RUNTIME))


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,path)


def digest(path):
    with path.open("rb") as fp:
        return file_digest(fp,"sha256").hexdigest()


def fingerprint(record):
    return sha256(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def run_command(label, cmd, cwd=RUNTIME):
    """Keep one child active and publish its PID and current log path."""
    from datetime import datetime, timezone
    logpath=BASE/(label+".log")
    with logpath.open("x",encoding="utf8") as log:
        proc=subprocess.Popen(cmd,cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
        record=dict(stage=label,supervisor_pid=os.getpid(),child_pid=proc.pid,cwd=str(cwd),
                    command=list(map(str,cmd)),log=str(logpath),started_utc=datetime.now(timezone.utc).isoformat())
        save(BASE/"process.json",record)
        with (BASE/"stages.jsonl").open("a",encoding="utf8") as stream:
            stream.write(json.dumps(record)+"\n")
        code=proc.wait()
    record.update(exit_code=code,ended_utc=datetime.now(timezone.utc).isoformat())
    save(BASE/"process.json",record)
    if code:
        raise RuntimeError(f"{label} exited {code}. See {logpath}")


def heldout(checkpoint, directory, seed, games):
    return [sys.executable,"-B","-u","-m","evaluate","heldout","--checkpoint",str(checkpoint),
            "--output",str(directory),"--seed",str(seed),"--games",str(games)]
