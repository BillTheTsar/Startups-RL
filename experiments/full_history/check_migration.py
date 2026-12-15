"""Offline replay and state audit. Loads the real source ZIPs and never plays a training game."""
import argparse
import gc
import json
from pathlib import Path
from random import Random

import torch

from training.history import experiment1 as ex
from training.history.calibration import require
from training.history.continuation import read_parent, checksum


def same(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(same(x,y) for x,y in zip(a,b))
    return a == b


def replay_proof(source, migrated, weights):
    current = migrated.pack()
    require(all(source[k] == current[k] for k in ("rows", "capacity", "cursor")), "FIFO changed")
    for before, after in zip(source["tapes"], current["tapes"], strict=True):
        # Independently compute each target from the original, seat by seat.
        expected = sum(weights[k] * sign for k,sign in before["outcomes"])
        require(same(dict(before, reward=expected), after), "tape changed beyond its terminal label")
    return dict(rows=len(current["rows"]), tapes=len(current["tapes"]), cursor=current["cursor"],
                order_sha256=ex.runner.digest(current["rows"]),
                reward_sha256=ex.runner.digest([t["reward"] for t in current["tapes"]]))


def audit(folder, calibration, sha, smoke):
    pool, old = ex.inputs("cpu")
    vectors = ex.read_calibration(calibration,sha,[p.model_id for p in pool],smoke=smoke)
    seen = {}
    for parent in ex.PARENTS:
        source = folder/parent/"checkpoint-0.zip"
        reference = read_parent(source,parent)
        for job,(arm,seed,mode) in ex.JOBS.items():
            if arm != parent:
                continue
            child = ex.migrate(source,job,old,vectors[mode],sha,"cpu",smoke=smoke)
            require(child.games == child.attempts == 24000 and child.learner.steps == reference["metrics"]["updates"],
                    "counters changed")
            for k in ("online", "target", "optimizer"):
                require(same(reference[k], getattr(child.learner,k).state_dict()), k+" changed")
            require(child.training_rng.getstate() == Random(seed).getstate()
                    and child.replay_rng.getstate() == Random(f"history-v1-replay-{seed}").getstate(), "bad reseed")
            proof = {k:replay_proof(reference[k],getattr(child,k),child.weights) for k in ("demo","non_demo")}
            paired = ex.runner.digest([child.training_rng.getstate(),child.replay_rng.getstate()])
            require(seen.setdefault(seed,paired) == paired, "unmatched continuation RNGs")
            print(json.dumps(dict(job=job, smoke=smoke, updates=child.learner.steps, rng_sha256=paired, **proof)),flush=True)
            del child
            gc.collect()
        require(checksum(source) == ex.PINS[parent]["zip_sha256"], "source changed")
        del reference
        gc.collect()
    require(len(set(seen.values())) == 2, "seeds are not distinct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,required=True)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--calibration-sha256",required=True)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.sources,args.calibration,args.calibration_sha256,args.smoke)
