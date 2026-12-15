"""The cell definitions are fixed. A short calibration can only produce a smoke run."""
from collections import Counter
from dataclasses import asdict
from random import Random

from training.history import calibration as shared, runner
from training.history.calibration import require
from training.history.continuation import ROSTER
from training.history.opponents import CURRENT, MANIFEST_SHA
from . import actors
from .models import BLOCKS, HEADS, JOBS, Q_RULES, SEED, WIDTH, network

FORMAT = "startups.experiment2.v1"
STOP = 24000
CHECKPOINT, PROGRESS, TABLES = 400, 1200, 1000
ARCHIVE_SHA = ROSTER["seed_archive_sha256"]
CALIBRATION_SHA = "cf3c509c5d3cf0b93995ac30096de285366ac56c6a9e0376c96a253ffef6fd87"
BASE_SHA = "f9f3bc3d4378d3461569bcbd670e5297820a307e60e3d231b8616657e5188019"
TRAIN_SHA = "25d88ec0da67b5889b3d8976c4746fc2fb45763f18901ea84e1e7c1cb0568118"
PROTOCOL = dict(
    experiment="history-recipe-v1", shared_protocol_sha256=shared.PROTOCOL_SHA,
    pool=CURRENT, roster_sha256=MANIFEST_SHA, reward_mode="base",
    calibration=shared.CAL, final=shared.FINAL, seed=SEED,
    training=dict(start=0, stop=STOP, deck_power=81, first_24000_plan_sha256=TRAIN_SHA,
                  cap=runner.CAP, checkpoint_every=CHECKPOINT, progress_every=PROGRESS,
                  progress_attempts=TABLES, seats="uniform", rivals="uniform_with_replacement"),
    inputs="full_focal_observations", gru=dict(width=128, layers=1),
    transformer=dict(width=WIDTH, heads=HEADS, blocks=BLOCKS, ffn=4*WIDTH,
                     position="sinusoidal", dropout=0., causal=True),
    q=dict(archive_sha256=ARCHIVE_SHA, demos=3520, demo_capacity=88854,
           fifo_capacity=40000, initial_fifo=11138, draws=[64,64], lr=5e-5, weight_decay=2e-5,
           target_period=1000, target_mix=.1, gamma=1., epsilon=[.5,.01,50000], clip=1.5),
    actor=dict(rollout_games=actors.ROLLOUT, gamma=1., gae_lambda=actors.LAMBDA,
               lr=actors.LR, weight_decay=2e-5, entropy=actors.ENTROPY, critic=actors.VALUE,
               max_grad_norm=actors.GRAD_NORM, ppo_epochs=actors.PPO_EPOCHS,
               ppo_games=actors.PPO_GAMES, ppo_clip=actors.CLIP),
)
PROTOCOL_SHA = runner.digest(PROTOCOL)
require(CHECKPOINT % actors.ROLLOUT == PROGRESS % CHECKPOINT == STOP % PROGRESS == 0
        and shared.FINAL["attempts"] == shared.CAL["attempts"] == 5000
        and shared.FINAL["schedule_sha256"] != shared.CAL["schedule_sha256"]
        and STOP == runner.LIMIT and runner.CAP == 1000, "incompatible shared protocol")


def inputs(device):
    return runner.inputs(device, pool_name=CURRENT, for_training=False)


def rewards(path, sha, pool, smoke=False):
    weights = shared.read_calibration(path, sha, [p.model_id for p in pool], smoke=smoke)["base"]
    runner.require_rewards(pool, weights)
    if not smoke:
        require(sha == CALIBRATION_SHA and runner.digest(weights) == BASE_SHA,
                "production requires the shared, reviewed 5000-table base calibration")
    return weights


def specification(job, weights, calibration_sha, smoke=False):
    arch, rule = JOBS[job]
    q = rule in Q_RULES
    require(list(weights) == ROSTER["model_ids"], "incorrect reward order")
    if not smoke:
        require(calibration_sha == CALIBRATION_SHA and runner.digest(weights) == BASE_SHA,
                "unapproved calibration or reward vector")
    return dict(experiment=PROTOCOL["experiment"], protocol_sha256=PROTOCOL_SHA,
                roster_sha256=MANIFEST_SHA, seed=SEED, deck_namespace=1 << (82 if smoke else 81),
                job=job, view="full", architecture=arch, algorithm=rule,
                calibration_sha256=calibration_sha, weights_sha256=runner.digest(weights),
                reward_mode="base", seed_archive=ARCHIVE_SHA if q else None,
                smoke=smoke, training_games=(1 if q else actors.ROLLOUT) if smoke else STOP)


def plan_manifest(pool):
    ids = [p.model_id for p in pool]
    require(ids == ROSTER["model_ids"], "unexpected rivals")
    used = set()
    for stage in ("calibration", "final"):
        plans = shared.plans_for(ids, stage)
        seats = Counter(p.model_ids.index("FOCAL") for p in plans)
        draws = Counter(k for p in plans for k in p.model_ids if k != "FOCAL")
        require(sorted(seats.values()) == [1250]*4 and Counter(draws.values()) == {277:12, 278:42},
                "unbalanced shared schedule")
        used.update(p.deck_seed for p in plans)
    rng = Random(SEED)
    training = [runner.plan_for(rng, pool, 1 << 81) for _ in range(STOP)]
    require(runner.digest([asdict(p) for p in training]) == TRAIN_SHA, "training stream changed")
    used.update(p.deck_seed for p in training)
    counts = Counter(i for p in training for i in p.opponent_indices)
    require(len(counts) == 54 and len(used) == STOP + 10000, "training schedule mismatch")
    progress = list(range(PROGRESS, STOP+1, PROGRESS))
    for game in progress:
        rng = Random(f"history-v1-regular-{game}")
        used.update(runner.plan_for(rng, pool, 1 << 66).deck_seed for _ in range(TABLES))
    require(len(used) == STOP + 10000 + len(progress)*TABLES, "overlapping progress schedule")
    jobs = {job: dict(architecture=arch, algorithm=rule, archive=rule in Q_RULES,
                      parameters=sum(p.numel() for p in network(job, "cpu").parameters()))
            for job,(arch,rule) in JOBS.items()}
    return dict(protocol=PROTOCOL, protocol_sha256=PROTOCOL_SHA, jobs=jobs,
                calibration_sha256=CALIBRATION_SHA, base_weights_sha256=BASE_SHA,
                progress_games=progress, planned_unique_deck_seeds=len(used),
                initial_plan_rival_seats=[min(counts.values()), max(counts.values())],
                initial_focal_seats=dict(Counter(p.focal_id for p in training)))
