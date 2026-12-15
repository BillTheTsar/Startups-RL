"""Experiment 1 protocol and the one immutable, independently auditable calibration."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from random import Random

from heldout_evaluation import balanced_plans, json_file
from players.neural.base import NeuralPlayer
from players.neural.encoder import FlatObservationEncoder
from training.checkpoints import read_inference_checkpoint
from . import runner
from .evaluate import heldout_plans, play_tables
from .opponents import CURRENT, MANIFEST_SHA

PROTOCOL = json.loads((runner.ROOT / "configs/history_experiment1_v1.json").read_bytes())
PROTOCOL_SHA = "17cd87e2cc1ca6afab1995baf8a67380bd8a740885c2dbdb91a82807c7ef0c74"
TRAIN = PROTOCOL["training"]
CAL = PROTOCOL["calibration"]
FINAL = PROTOCOL["final"]
PARENTS = PROTOCOL["parents"]
SMOKE_TABLES = 36


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


require(runner.digest(PROTOCOL) == PROTOCOL_SHA and PROTOCOL["pool"] == CURRENT
        and PROTOCOL["roster_sha256"] == MANIFEST_SHA and CAL["reference_sha256"] == runner.SOURCE_SHA
        and TRAIN["cap"] == runner.CAP and TRAIN["start"] == runner.LIMIT, "experiment protocol mismatch")

JOBS = {f"{arm}_{tag}_{mode}": (arm, seed, mode) for arm in PARENTS
        for tag, seed in PROTOCOL["seeds"].items() for mode in PROTOCOL["uniform_fraction"]}


def plans_for(ids, stage, smoke=False):
    """Smoke, calibration, training and final tables have disjoint deck-seed domains."""
    require(stage in ("calibration", "final") and len(set(ids)) == len(ids) == 54, "expected 54 rivals")
    settings = PROTOCOL[stage]
    if stage == "final":
        plans = heldout_plans(ids, SMOKE_TABLES if smoke else settings["attempts"], smoke)
    else:
        offset = 1 << (79 if smoke else CAL["deck_power"])
        plans = [replace(p, deck_seed=offset + p.deck_seed % (1 << 64)) for p in
                 balanced_plans(ids, "FOCAL", SMOKE_TABLES if smoke else CAL["attempts"], CAL["seed"] + int(smoke))]
    if not smoke:
        require(runner.digest([asdict(p) for p in plans]) == settings["schedule_sha256"], "table schedule mismatch")
    return plans


def plan_manifest(pool):
    ids = [p.model_id for p in pool]
    used = set()
    for stage in ("calibration", "final"):
        plans = plans_for(ids, stage)
        seats = Counter(p.model_ids.index("FOCAL") for p in plans)
        draws = Counter(k for p in plans for k in p.model_ids if k != "FOCAL")
        require(sorted(seats.values()) == [1250]*4 and Counter(draws.values()) == {277:12, 278:42},
                "unbalanced benchmark")
        used.update(p.deck_seed for p in plans)
    for tag, seed in PROTOCOL["seeds"].items():
        rng = Random(seed)
        schedule = [runner.plan_for(rng,pool,1 << TRAIN["deck_power"])
                    for _ in range(TRAIN["stop"] - TRAIN["start"])]
        require(runner.digest([asdict(p) for p in schedule]) == TRAIN["first_9600_plan_sha256"][tag],
                "continuation deal stream changed")
        used.update(p.deck_seed for p in schedule)
    require(len(used) == 29200, "duplicate planned deal seed")
    return dict(protocol=PROTOCOL, protocol_sha256=PROTOCOL_SHA, jobs=JOBS,
                planned_unique_deck_seeds=len(used), progress_games=progress_games(TRAIN["stop"]),
                parent_members={p.config["arm"]: p.model_id for p in pool[51:]})


def progress_games(end):
    return list(range(TRAIN["start"] + TRAIN["progress_every"], end+1, TRAIN["progress_every"]))


def signed_seats(plan, scores):
    """A duplicate rival contributes once for each seat. A cap has no signed outcomes."""
    if scores is None:
        return []
    require(type(scores) is list and len(scores) == 4 and all(type(v) is int for v in scores),
            "expected four settled seat balances")
    own = scores[plan.model_ids.index("FOCAL")]
    return [(k, int(own > v)-int(own < v)) for k,v in zip(plan.model_ids,scores) if k != "FOCAL"]


def reward_vectors(margins):
    lowest = min(margins.values())
    base = {k: CAL["maximum"] * math.exp((lowest-s)/CAL["temperature"]) for k,s in margins.items()}
    mean = math.fsum(base.values())/len(base)
    return {"base": base, "blend": {k: .75*w + .25*mean for k,w in base.items()}}


def calibration_record(ids, plans, scores, smoke):
    counts, sums = dict.fromkeys(ids, 0), dict.fromkeys(ids, 0)
    for plan, table in zip(plans, scores, strict=True):
        for key, sign in signed_seats(plan, table):
            counts[key] += 1
            sums[key] += sign
    require(all(counts.values()), "insufficient settled calibration coverage")
    margins = {k:sums[k]/counts[k] for k in ids}
    return dict(protocol_sha256=PROTOCOL_SHA, roster_sha256=MANIFEST_SHA, reference_sha256=runner.SOURCE_SHA,
                schedule_sha256=runner.digest([asdict(p) for p in plans]), smoke=smoke,
                attempts=len(scores), capped=scores.count(None), settled=len(scores)-scores.count(None),
                model_ids=ids, counts=counts, margins=margins, weights=reward_vectors(margins), scores=scores)


async def calibrate(reference, folder, pool, device, smoke=False):
    """A single reference cohort supplies both vectors. Never use final or progress scores."""
    ids = [s.model_id for s in pool]
    plans = plans_for(ids, "calibration", smoke)
    checkpoint = read_inference_checkpoint(reference)
    require(checkpoint.source_sha256 == runner.SOURCE_SHA, "wrong 14400 reference checkpoint")
    model = checkpoint.online.to(device).requires_grad_(False).eval()

    def factory(pid, *, seed):
        return NeuralPlayer(pid, model.predict, FlatObservationEncoder(), seed=seed)

    folder.mkdir(parents=True, exist_ok=False)
    rows = await play_tables(folder, pool, factory, plans)
    scores = [rows[p.game_number]["final_scores"] for p in plans]
    record = calibration_record(ids, plans, scores, smoke)
    path = folder/"calibration.json"
    json_file(path, record)
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                smoke=smoke, attempts=len(scores), capped=record["capped"], settled=record["settled"])


def read_calibration(path, checksum, ids, *, smoke=False):
    """Check evidence against a separately pinned artifact. Preserve its exact float values."""
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == checksum, "calibration file SHA-256 mismatch")
    data = json.loads(raw)
    require(data["smoke"] is smoke and len(data["scores"]) == (SMOKE_TABLES if smoke else CAL["attempts"]),
            "calibration purpose or size mismatch")
    expected = calibration_record(ids, plans_for(ids,"calibration",smoke), data["scores"], smoke)
    values = data.pop("weights")
    vectors = expected.pop("weights")
    require(data == expected and set(values) == set(vectors), "calibration evidence differs")
    for name, weights in values.items():
        # Last-bit exp differences across platforms must not change any replay label.
        require(list(weights) == ids and all(type(w) is float and 0 < w <= .5 and
                math.isclose(w, vectors[name][k], rel_tol=2e-14, abs_tol=0) for k,w in weights.items()),
                "incorrect frozen calibration weights")
    return values
