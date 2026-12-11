"""Isolated one-arm Double DQN continuation using the pinned scalar experiment helpers."""
from pathlib import Path
import sys
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT))
from experiments.scalar_reward_cadence import paths as prior
from experiments.scalar_reward_cadence.paths import (
    PARENT, REFERENCE, PREVIOUS, PARENT_HASH, REFERENCE_HASH, ARCHIVE_HASH,
    digest, fingerprint, now, read, save,
)

sys.path.remove(str(prior.RUNTIME))
REPLAY = HERE.parent/"replay_proportion"
sys.path.extend([str(REPLAY),str(prior.HERE)])
BASE = ROOT/"results/training/m3_double_dqn_14400_24000"
OUT = ROOT/"results/evaluation/m3_double_dqn_24000_heldout_5000"
RUNTIME = BASE/"runtime"
sys.path.insert(0,str(RUNTIME))
START, MID, END = 14400, 19200, 24000
ARM = "double_dqn"
ARMS = {ARM:(64,64)}
RUN = BASE/ARM
SEEDS = {"heldout":202612111118}
PLAIN = prior.BASE/"milestones/fixed/24000"
PLAIN_HASH = "e1fb581684a54d5d650ade7efc16d8d746ac8c0889215d8323dbe721b97090ca"
HARD = [f"ThresholdPlayer{n}" for n in (2,3,4)]+[f"RankingPlayer{n}" for n in (2,4,5,7,9,12,15,17,18)]

def milestone(game):
    return BASE/"milestones"/str(game)

POLICIES = {"reference_9600":REFERENCE, "parent_14400":PARENT, "plain_24000":PLAIN, "double_24000":milestone(END)}

def check_inputs():
    if not __debug__:
        raise RuntimeError("Run without optimisation so all experiment checks execute")
    for f,h in [(PARENT/"latest.pt",PARENT_HASH),(REFERENCE/"latest.pt",REFERENCE_HASH),
                (PARENT/"archive.sqlite3",ARCHIVE_HASH),(PLAIN/"latest.pt",PLAIN_HASH)]:
        assert digest(f)==h,f

def train_command(game):
    assert game in (START,MID,END)
    return [sys.executable,"-B","-u","-m","training.train","--resume",str(RUN/"latest.pt"),
            "--opponent-device","cuda","--until-games",str(game)]
