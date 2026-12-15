"""Disposable CPU-only smoke. Match the next rollout or optimizer update after a file round-trip."""
import argparse
import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training import experiment2 as ex
from training.experiment2 import actors, models
from training.experiment2.archive import logical
from training.history import runner
from training.history.calibration import require
from training.history.continuation import checksum


def fingerprint(run):
    h = sha256()
    for model in ([run.learner.online, run.learner.target] if run.q else [run.learner.online]):
        for name, tensor in model.state_dict().items():
            h.update(name.encode())
            h.update(tensor.numpy().tobytes())
    optimizer = run.learner.optimizer.state_dict()
    h.update(repr(optimizer["param_groups"]).encode())
    for i, state in sorted(optimizer["state"].items()):
        for key in sorted(state):
            h.update(str((i,key)).encode())
            h.update(state[key].numpy().tobytes())
    h.update(repr((run.training_rng.getstate(), run.replay_rng.getstate() if run.q
                   else run.shuffle_rng.getstate(), run.learner.steps)).encode())
    return h.hexdigest()


def draw(run):
    return run.replay_rng.sample(run.demo.rows,64) + run.replay_rng.sample(run.non_demo.rows,64)


async def discarded_step(run, pool):
    # Advance independent test state only. No second checkpoint is written.
    h = sha256()
    if run.q:
        plan = runner.plan_for(run.training_rng, pool, run.spec["deck_namespace"])
        h.update(repr(plan).encode())
        batch = draw(run)
        for t,i in batch:
            h.update(repr((logical(t,run.weights),i)).encode())
        loss = run.learner.update(batch)
    else:
        trajectories = []
        for _ in range(actors.ROLLOUT):
            plan = runner.plan_for(run.training_rng, pool, run.spec["deck_namespace"])
            result, t = await actors.sample(plan,pool,run.learner.online,run.weights,runner.CAP)
            require(not result.capped and t is not None, "smoke requires a complete decision stream")
            h.update(repr((plan, logical(t.tape,run.weights), t.logp, t.values)).encode())
            trajectories.append(t)
        loss = run.learner.update(trajectories,run.shuffle_rng)
    return dict(decisions_sha256=h.hexdigest(), loss=loss, state_sha256=fingerprint(run),
                updates=run.learner.steps)


def check_cache(run):
    """Optional adapter from the verified local benchmark on PYTHONPATH. Never use on actors."""
    from history_fast import direct_replay, single_prefix
    saved = run.replay_rng.getstate()
    batch = draw(run)
    run.replay_rng.setstate(saved)
    direct, standard = deepcopy(run.learner), deepcopy(run.learner)
    standard_loss = standard.update(batch)
    with single_prefix(direct.online), direct_replay(direct,capacity=655360) as cache:
        direct_loss = direct.update(batch)
    require(direct_loss == standard_loss and cache.refills == 0, "GRU replay parity failure")
    for member in ("online","target","optimizer"):
        a = getattr(standard,member).state_dict()
        b = getattr(direct,member).state_dict()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    return dict(copied_frames=cache.copied, refills=cache.refills, loss=direct_loss)


async def check(job, args, pool, old, weights):
    arch,rule = ex.JOBS[job]
    q = rule in models.Q_RULES
    sha = args.calibration_sha256
    with TemporaryDirectory(prefix="experiment2-recovery-") as temp:
        folder = Path(temp)
        run = ex.fresh(job,old,weights,sha,"cpu",args.archive if q else None,smoke=True)
        cache = check_cache(run) if args.gru_cache and q and arch == "gru" else None
        await ex.advance(run,pool,folder,run.spec["training_games"])
        await ex.progress(run,pool,folder)
        run.save(folder)
        path = folder/"latest.pt"
        start = fingerprint(run)
        metrics = run.summary()
        expected = await discarded_step(run,pool)
        del run
        clone = ex.recover(path,job,old,weights,sha,"cpu",smoke=True)
        require(start == fingerprint(clone) and metrics == clone.summary(), "restored state differs")
        actual = await discarded_step(clone,pool)
        require(actual == expected, "next rollout, sample, loss, optimizer or model differs")
        return dict(job=job,smoke=True,checkpoint_sha256=checksum(path),bytes=path.stat().st_size,
                    updates=metrics["updates"],settled=metrics["settled"],before_sha256=start,
                    matched_discarded_step=actual,gru_cache=cache)


async def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--calibration-sha256",required=True)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--job",choices=ex.JOBS,action="append")
    parser.add_argument("--gru-cache",action="store_true")
    args = parser.parse_args()
    pool,old = ex.inputs("cpu")
    weights = ex.rewards(args.calibration,args.calibration_sha256,pool,True)
    jobs = args.job or list(ex.JOBS)
    require(any(ex.JOBS[j][1] in models.Q_RULES for j in jobs) == bool(args.archive),
            "supply --archive only when testing Q jobs")
    for job in jobs:
        print(json.dumps(await check(job,args,pool,old,weights),allow_nan=False),flush=True)


if __name__ == "__main__":
    asyncio.run(main())
