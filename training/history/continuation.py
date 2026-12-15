"""Checked migration and recovery for the 12 fixed-reward continuations."""
from hashlib import file_digest, sha256
from io import BytesIO
import json
from random import Random
from zipfile import ZipFile

import torch

from . import runner
from .calibration import JOBS, PROTOCOL, PROTOCOL_SHA, TRAIN, progress_games, require
from .opponents import MANIFEST, MANIFEST_SHA

ROSTER = json.loads((runner.ROOT / MANIFEST).read_bytes())
require(runner.digest(ROSTER) == MANIFEST_SHA and ROSTER["run"] == PROTOCOL["source_run"],
        "unverified parent roster")
PINS = {meta["arm"]: dict(meta, model_id=key) for key,meta in ROSTER["additions"].items()}
require(list(PINS) == PROTOCOL["parents"], "unexpected source arms")
START, STOP = TRAIN["start"], TRAIN["stop"]


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_parent(source, parent):
    """Verify both the worker ZIP and its sole checkpoint before deserialization."""
    pin = PINS[parent]
    require(source.stat().st_size <= 64*1024**2, "oversize parent ZIP")
    archive = source.read_bytes()
    require(sha256(archive).hexdigest() == pin["zip_sha256"], "wrong source ZIP")
    with ZipFile(BytesIO(archive)) as z:
        require(z.namelist() == ["latest.pt"] and z.getinfo("latest.pt").file_size <= 896*1024**2,
                "wrong parent member")
        raw = z.read("latest.pt")
    require(sha256(raw).hexdigest() == pin["checkpoint_sha256"], "wrong parent checkpoint")
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def specification(job, weights, calibration_sha, smoke=False):
    parent, seed, mode = JOBS[job]
    algorithm, view = parent.rsplit("_",1)
    require(list(weights) == ROSTER["model_ids"], "wrong ordered reward IDs")
    return dict(view=view, algorithm=algorithm, seed=seed, weights_sha256=runner.digest(weights),
                seed_archive=ROSTER["seed_archive_sha256"], training_games=START+1 if smoke else STOP,
                experiment=PROTOCOL["experiment"], protocol_sha256=PROTOCOL_SHA, job=job, smoke=smoke,
                parent=parent, parent_game=START, parent_sha256=PINS[parent]["checkpoint_sha256"],
                parent_updates=PINS[parent]["updates"], parent_seed=runner.SEED,
                roster_sha256=MANIFEST_SHA, calibration_sha256=calibration_sha, reward_mode=mode,
                deck_namespace=1 << (80 if smoke else TRAIN["deck_power"]))


def relabel(replay, weights):
    """One stored terminal per distinct tape. Preserve row order, partial FIFO tapes and duplicates."""
    tapes = dict.fromkeys(tape for tape,_ in replay.rows)
    for t in tapes:
        t.reward = sum(weights[key]*sign for key,sign in t.outcomes)
    return len(tapes)


def validate(run):
    """Keep reference history separate from this 54-player series."""
    end = run.spec["training_games"]
    expected = progress_games(run.games)
    require(START <= run.games <= end and run.attempts >= run.games
            and 0 <= run.consecutive_caps <= run.attempts - run.games, "invalid training counts")
    require([m["game"] for m in run.evaluations] == expected, "missing or duplicated progress block")
    for m in run.evaluations:
        require(m["attempts"] == m["settled"] + m["caps"] == TRAIN["progress_attempts"]
                and set(m["counts"]) == set(run.weights)
                and sum(m["counts"].values()) == 3*m["settled"], "incorrect progress sample")
    require(run.demo.capacity == len(run.demo.rows) == 88854 and run.demo.cursor == 0 and
            run.non_demo.capacity == len(run.non_demo.rows) == 40000, "unexpected replay capacities")
    demos = dict.fromkeys(t for t,_ in run.demo.rows)
    require(len(demos) == 3520 and all(all(v == 1 for _,v in t.outcomes) for t in demos)
            and run.demo.rows == [(t,i) for t in demos for i in range(len(t.actions))],
            "incomplete or reordered M3 demonstrations")
    learner = run.learner
    optimizer = learner.optimizer
    group = optimizer.param_groups[0]
    require(len(optimizer.param_groups) == 1 and group["lr"] == 5e-5 and group["weight_decay"] == 2e-5
            and group["betas"] == (.9, .999) and group["eps"] == 1e-8
            and len(optimizer.state) == len(group["params"]) == 6
            and all(s["step"].item() == learner.steps for s in optimizer.state.values())
            and learner.steps >= run.spec["parent_updates"], "unexpected AdamW settings or counters")
    require(all(torch.isfinite(p).all() for m in (learner.online, learner.target) for p in m.parameters())
            and all(torch.isfinite(t).all() for state in optimizer.state.values() for t in state.values()),
            "nonfinite model or optimizer state")


def migrate(source, job, old_weights, weights, calibration_sha, device, *, smoke=False):
    """Restore the old objective first. Only the child receives new labels and paired RNGs."""
    spec = specification(job, weights, calibration_sha, smoke)
    parent = spec["parent"]
    data = read_parent(source, parent)
    require(list(old_weights) == ROSTER["model_ids"][:51], "old roster order differs")
    child = runner.Run(spec["view"],spec["algorithm"],runner.SEED,device,old_weights,spec["seed_archive"])
    child.restore_state(data)
    require(child.summary() == data["metrics"] and child.games == child.attempts == START
            and child.learner.steps == spec["parent_updates"]
            and [m["game"] for m in child.evaluations] == list(range(400,START+1,400)),
            "source lineage mismatch")
    del data
    for replay in (child.demo, child.non_demo):
        relabel(replay, weights)
    child.weights = weights
    child.spec = spec
    # The historical 60 evaluations stay in the immutable parent, never pooled with 54-rival blocks.
    child.evaluations = []
    child.training_rng = Random(spec["seed"])
    child.replay_rng = Random(f"history-v1-replay-{spec['seed']}")
    validate(child)
    return child


def recover(path, job, weights, calibration_sha, device, *, smoke=False):
    spec = specification(job, weights, calibration_sha, smoke)
    data = runner.load(path, runner.FORMAT)
    run = runner.Run(spec["view"],spec["algorithm"],spec["seed"],device,weights,spec["seed_archive"])
    run.spec = spec
    run.restore_state(data)
    validate(run)
    require(run.summary() == data["metrics"], "recovery metrics do not match replay")
    return run


async def advance(run, pool, folder, goal):
    """Advance one block only. A worker may wrap this in its validated replay context."""
    require(run.games < goal <= min(run.games + TRAIN["checkpoint_every"],run.spec["training_games"])
            and (goal % TRAIN["checkpoint_every"] == 0 or run.spec["smoke"]), "invalid recovery boundary")
    while run.games < goal:
        outcome = await run.one_attempt(pool)
        if outcome.capped:
            runner.save_cap(folder/"cap_traces", f"training_{run.attempts}", outcome)
            if run.consecutive_caps >= 100 or run.spec["smoke"]:
                run.save(folder)
                raise RuntimeError("attempt limit reached, recovery saved")


async def progress(run, pool, folder):
    if run.games > START and run.games % TRAIN["progress_every"] == 0:
        require([m["game"] for m in run.evaluations] == progress_games(run.games)[:-1],
                "progress already recorded or prior block missing")
        result = await runner.regular_evaluation(run.learner.online, pool, run.games,
                                                 n=TRAIN["progress_attempts"], cap_directory=folder/"cap_traces")
        if result["margin"]:
            result["nonpositive"] = sum(m <= 0 for m in result["margin"].values())
            result["worst_margin"] = min(result["margin"].values())
        run.evaluations.append(result)
    validate(run)
