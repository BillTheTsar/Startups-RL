"""Local experiment paths and the parameters shared by the two continuations."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT))
from experiments.scalar_reward_cadence import paths as prior
from experiments.scalar_reward_cadence.paths import (
    PARENT, REFERENCE, PREVIOUS, PARENT_HASH, REFERENCE_HASH, ARCHIVE_HASH,
    digest, fingerprint, now, read, save, json, os,
)

# Reuse the cadence schedule, launch and outcome helpers with this experiment's paths.
sys.path.remove(str(prior.RUNTIME))
sys.path.append(str(prior.HERE))
BASE = ROOT / "results/training/m3_replay_proportion_14400_19200"
OUT = ROOT / "results/evaluation/m3_replay_proportion_19200_heldout_5000"
RUNTIME = BASE / "runtime"
sys.path.insert(0, str(RUNTIME))
START, END = 14400, 19200
ARMS = {"control": (64, 64), "challenger": (16, 112)}
SEEDS = {"heldout": 202612110941}
OLD_CONTROL = prior.BASE / "milestones/fixed/19200"
HARD = [f"ThresholdPlayer{n}" for n in (2,3,4)] + [f"RankingPlayer{n}" for n in (2,4,5,7,9,12,15,17,18)]
POLICIES = {"reference_9600": REFERENCE, "parent_14400": PARENT, **{a: BASE/a for a in ARMS}}

def train_command(arm, game):
    assert arm in ARMS and game in (START, END)
    return [sys.executable, "-B", "-u", "-m", "training.train", "--resume", str(BASE/arm/"latest.pt"),
            "--opponent-device", "cuda", "--until-games", str(game)]

def mix(arm):
    demo, recent = ARMS[arm]
    return dict(demo_batch_size=demo, non_demo_batch_size=recent)

def check_inputs():
    assert __debug__ and sys.flags.optimize == 0
    assert digest(PARENT/"latest.pt")==PARENT_HASH and digest(REFERENCE/"latest.pt")==REFERENCE_HASH
    assert digest(PARENT/"archive.sqlite3")==ARCHIVE_HASH
    assert digest(OLD_CONTROL/"latest.pt")=="412bbaae49732970cb9dc331d6b171b1ae9211f154c86d35fe2492e2a9729418"
