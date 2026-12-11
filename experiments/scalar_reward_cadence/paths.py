"""Private locations for the single-seed three-arm scalar experiment."""
from datetime import datetime, timezone
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "results/training/m3_fixed_slow_fast_14400_24000"
OUT = ROOT / "results/evaluation/m3_fixed_slow_fast_24000_heldout_5000"
PREVIOUS = ROOT / "results/training/m3_scalar_frozen_adaptive_9600_to_14400"
PARENT = PREVIOUS / "frozen"
REFERENCE = ROOT / "results/training/m3_reward_ab_7200_9600/control"
RUNTIME = BASE / "runtime"
PARENT_HASH = "ec779763be37078b0e77ccfc0226db68ef63e9d0c6151e0c378606db9504479a"
REFERENCE_HASH = "b2142e55a898a96d789d3afe338552c3ceca0d42928873e01d07ea1f5c2fe891"
ARCHIVE_HASH = "0036c3f83ce093c9f9c4480b7b29bde3bcd7a76f84e5d4e041f4cfeca42a3391"
ARMS = ("fixed", "slow", "fast")
START, MID, END = 14400, 19200, 24000
SEEDS = {"recalibration": 202612102401, "heldout": 202612102402}
sys.path.insert(0, str(RUNTIME))

def now():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(path.read_bytes())

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
    os.replace(f.name, path)

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def milestone(arm, game):
    return BASE / "milestones" / arm / str(game)

def train_command(arm, game):
    return [sys.executable, "-B", "-u", "-m", "training.train", "--resume", str(BASE/arm/"latest.pt"),
            "--opponent-device", "cuda", "--until-games", str(game)]

