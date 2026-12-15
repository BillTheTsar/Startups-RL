"""Recovery boundaries contain no partial games or policy rollouts."""
import json
import math
import os
from random import Random

import torch

from training.history import runner
from training.history.calibration import require
from . import actors
from .archive import check_partition, import_seed
from .models import Q_RULES, SEED, q_learner
from .protocol import CHECKPOINT, FORMAT, PROGRESS, TABLES, specification


class Run:
    def __init__(self, spec, weights, device):
        self.spec, self.weights = spec, weights
        self.q = spec["algorithm"] in Q_RULES
        self.training_rng = Random(SEED)
        job = spec["job"]
        if self.q:
            self.learner = q_learner(job, device)
            self.replay_rng = Random(f"history-v1-replay-{SEED}")
        else:
            self.learner = actors.PolicyLearner(job, device)
            self.shuffle_rng = Random(f"experiment2-ppo-{SEED}")
        self.games = self.attempts = self.consecutive_caps = 0
        self.evaluations = []
        self.last_loss = None

    def summary(self):
        return dict(spec=self.spec, settled=self.games, attempts=self.attempts,
                    caps=self.attempts-self.games, consecutive_caps=self.consecutive_caps,
                    updates=self.learner.steps, last_loss=self.last_loss,
                    demo=len(self.demo.rows) if self.q else 0,
                    non_demo=len(self.non_demo.rows) if self.q else 0,
                    evaluations=self.evaluations)

    def save(self, folder):
        validate(self)
        learner = self.learner
        state = dict(**runner.header(FORMAT), metrics=self.summary(),
                     online=learner.online.state_dict(), optimizer=learner.optimizer.state_dict(),
                     training_rng=self.training_rng.getstate())
        if self.q:
            state.update(target=learner.target.state_dict(), demo=self.demo.pack(),
                         non_demo=self.non_demo.pack(), replay_rng=self.replay_rng.getstate())
        else:
            state["shuffle_rng"] = self.shuffle_rng.getstate()
        pending = folder/"metrics.pending"
        pending.write_text(json.dumps(state["metrics"], allow_nan=False, indent=2)+"\n", encoding="utf8")
        runner.atomic_checkpoint(folder/"latest.pt", state)
        os.replace(pending, folder/"metrics.json")


def fresh(job, old, weights, calibration_sha, device, archive=None, *, smoke=False):
    spec = specification(job, weights, calibration_sha, smoke)
    require((archive is not None) == (spec["seed_archive"] is not None),
            "only fresh Q jobs require the expanded M3 archive")
    run = Run(spec, weights, device)
    if run.q:
        run.demo, run.non_demo = import_seed(archive, old, weights, smoke)
    validate(run)
    return run


def validate(run):
    spec, learner = run.spec, run.learner
    stop = spec["training_games"]
    require(0 <= run.games <= stop and run.attempts >= run.games and run.consecutive_caps == 0
            and (run.games % CHECKPOINT == 0 or (spec["smoke"] and run.games == stop)),
            "incomplete recovery boundary")
    require([m["game"] for m in run.evaluations] == list(range(PROGRESS, run.games+1, PROGRESS)),
            "missing or duplicate progress evaluation")
    for m in run.evaluations:
        require(m["attempts"] == TABLES == m["settled"] + m["caps"]
                and set(m["counts"]) == set(m["margin"]) == set(run.weights)
                and sum(m["counts"].values()) == 3*m["settled"] and min(m["counts"].values()) > 0
                and math.isfinite(m["placement"]) and math.isfinite(m["softmin"]), "invalid progress sample")
    if run.q:
        require(len(run.demo.rows) == run.demo.capacity == 88854 and run.demo.cursor == 0
                and run.non_demo.capacity == 40000 and 11138 <= len(run.non_demo.rows) <= 40000,
                "unexpected replay capacities")
    else:
        expected = 1 if spec["algorithm"] == "a2c" else actors.PPO_EPOCHS * actors.ROLLOUT // actors.PPO_GAMES
        require(run.games % actors.ROLLOUT == 0 and learner.steps == run.games // actors.ROLLOUT * expected,
                "partial actor rollout or wrong update count")
    require((run.games == learner.steps == 0 and run.last_loss is None) or
            (run.games > 0 and learner.steps > 0 and math.isfinite(run.last_loss)), "invalid loss or update count")
    optimizer = learner.optimizer
    group = optimizer.param_groups[0]
    require(len(optimizer.param_groups) == 1 and group["lr"] == (5e-5 if run.q else actors.LR)
            and group["weight_decay"] == 2e-5 and group["betas"] == (.9, .999) and group["eps"] == 1e-8
            and len(optimizer.state) == (len(group["params"]) if learner.steps else 0)
            and all(s["step"].item() == learner.steps for s in optimizer.state.values()),
            "incompatible AdamW settings or counters")
    nets = [learner.online, learner.target] if run.q else [learner.online]
    require(all(torch.isfinite(p).all() for m in nets for p in m.state_dict().values())
            and all(torch.isfinite(t).all() for s in optimizer.state.values() for t in s.values()),
            "nonfinite training state")


def recover(path, job, old, weights, calibration_sha, device, *, smoke=False):
    spec = specification(job, weights, calibration_sha, smoke)
    state = runner.load(path, FORMAT)
    m = state["metrics"]
    require(m["spec"] == spec, "different cell, protocol or calibration")
    run = Run(spec, weights, device)
    learner = run.learner
    learner.online.load_state_dict(state["online"])
    learner.optimizer.load_state_dict(state["optimizer"])
    learner.steps, run.last_loss = m["updates"], m["last_loss"]
    run.games, run.attempts = m["settled"], m["attempts"]
    run.evaluations, run.consecutive_caps = m["evaluations"], m["consecutive_caps"]
    run.training_rng.setstate(state["training_rng"])
    if run.q:
        learner.target.load_state_dict(state["target"])
        run.replay_rng.setstate(state["replay_rng"])
        run.demo = runner.Replay.unpack(state["demo"], weights)
        run.non_demo = runner.Replay.unpack(state["non_demo"], weights)
        check_partition(run.demo, old, demo=True)
        if run.games == 0:
            check_partition(run.non_demo, old, demo=False)
    else:
        require(not {"target","replay_rng","demo","non_demo"}.intersection(state),
                "an on-policy checkpoint cannot contain replay or a target network")
        run.shuffle_rng.setstate(state["shuffle_rng"])
    validate(run)
    require(run.summary() == m, "checkpoint counts differ from stored state")
    return run


async def advance(run, pool, folder, goal):
    """Exactly one recovery block. Any validated GRU replay adapter belongs outside this call."""
    runner.require_rewards(pool, run.weights)
    step = run.spec["training_games"] if run.spec["smoke"] else CHECKPOINT
    require(goal == run.games + step and goal <= run.spec["training_games"], "invalid block boundary")
    pending = []
    while run.games < goal:
        if run.q:
            # Retain the trained-on-each-transition rule, including updates before a cap.
            result = await runner.Run.one_attempt(run, pool)
        else:
            plan = runner.plan_for(run.training_rng, pool, run.spec["deck_namespace"])
            result, trajectory = await actors.sample(plan, pool, run.learner.online, run.weights, runner.CAP)
            run.attempts += 1
            if result.capped:
                run.consecutive_caps += 1
            else:
                run.consecutive_caps = 0
                run.games += 1
                if trajectory is not None:
                    pending.append(trajectory)
                if run.games % actors.ROLLOUT == 0:
                    run.last_loss = run.learner.update(pending, run.shuffle_rng)
                    pending.clear()
        if result.capped:
            runner.save_cap(folder/"cap_traces", f"training_{run.attempts}", result)
            if run.consecutive_caps >= 100 or run.spec["smoke"]:
                raise RuntimeError("attempt limit reached, retain prior committed boundary")
    require(not pending, "unflushed actor rollout")


async def progress(run, pool, folder):
    if run.games and run.games % PROGRESS == 0:
        require(len(run.evaluations) == run.games // PROGRESS - 1, "unexpected progress boundary")
        model = run.learner.online
        model.eval()
        try:
            m = await runner.regular_evaluation(model, pool, run.games, n=TABLES,
                                                cap_directory=folder/"cap_traces")
        finally:
            model.train()
        m["nonpositive"] = sum(x <= 0 for x in m["margin"].values())
        m["worst_margin"] = min(m["margin"].values())
        run.evaluations.append(m)
    validate(run)
