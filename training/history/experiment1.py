"""Experiment 1. Each command operates on exactly one named job or one offline report."""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path

import torch

from heldout_evaluation import json_file
from . import runner
from .calibration import (CURRENT, FINAL, JOBS, PARENTS, PROTOCOL_SHA, TRAIN, calibrate, plan_manifest,
                          plans_for, read_calibration, require)
from .continuation import PINS, START, STOP, advance, checksum, migrate, progress, recover
from .evaluate import _registered_gru, play_tables
from .opponents import MANIFEST_SHA
from .traces import TracePlayer


def inputs(device):
    # The historical vector validates the parent only. Each child requires its own checked calibration.
    return runner.inputs(device, pool_name=CURRENT, for_training=False)


async def train(args, pool, old_weights, weights):
    folder, stop = args.run, args.until_games
    require(stop in (START,START+1) if args.smoke else START <= stop <= STOP and stop % TRAIN["checkpoint_every"] == 0,
            "stop must be a recovery boundary in the approved range")
    runner.require_rewards(pool, weights)
    if args.resume:
        run = recover(folder/"latest.pt",args.job,weights,args.calibration_sha256,args.device,smoke=args.smoke)
        require(run.games <= stop and run.consecutive_caps < 100, "cannot rewind or resume a cap-limit stop")
    else:
        require(not folder.exists(), "use an unused run directory")
        run = migrate(args.source,args.job,old_weights,weights,args.calibration_sha256,args.device,smoke=args.smoke)
        folder.mkdir(parents=True)
        json_file(folder/"lineage.json", dict(spec=run.spec, weights=weights, models=[m.model_id for m in pool]))
        run.save(folder)
    while run.games < stop:
        goal = min(stop,run.games+TRAIN["checkpoint_every"])
        await advance(run,pool,folder,goal)
        await progress(run,pool,folder)
        run.save(folder)
        print(json.dumps(dict(job=args.job, settled=run.games, attempts=run.attempts, updates=run.learner.steps,
                              evaluations=len(run.evaluations), caps=run.attempts-run.games)), flush=True)
    return dict(checkpoint=str(folder/"latest.pt"), **{k:v for k,v in run.summary().items() if k!="evaluations"})


async def final(folder, pool, device, *, parent=None, job=None, checkpoint=None,
                weights=None, calibration_sha=None, smoke=False):
    """Score one frozen reference or one exact endpoint. Pool members retain their self seats."""
    ids = [s.model_id for s in pool]
    plans = plans_for(ids, "final", smoke)
    if parent:
        require(job is None and checkpoint is None and weights is None, "choose a single reference")
        member = PINS[parent]["model_id"]
        factory = pool[ids.index(member)].create
        checkpoint_sha = PINS[parent]["checkpoint_sha256"]
        spec = None
    else:
        require(checkpoint is not None, "a learner endpoint requires --checkpoint")
        checkpoint_sha = checksum(checkpoint)
        run = recover(checkpoint,job,weights,calibration_sha,device,smoke=smoke)
        require(run.games == run.spec["training_games"], "only the planned endpoint can enter final evaluation")
        spec = run.spec
        model = run.learner.online.requires_grad_(False).eval()
        del run
        member = _registered_gru(pool, model)

        def factory(pid, *, seed):
            return TracePlayer(pid,model=model,seed=seed)

    manifest = dict(policy=parent or job, checkpoint_sha256=checkpoint_sha, training_spec=spec, smoke=smoke,
                    roster_sha256=MANIFEST_SHA, pool=ids, protocol_sha256=PROTOCOL_SHA, attempts=len(plans),
                    schedule_sha256=runner.digest([asdict(p) for p in plans]), seed=FINAL["seed"]+int(smoke),
                    self_match_id=member, rival_denominator=len(ids)-int(member is not None))
    folder.mkdir(parents=True,exist_ok=False)
    json_file(folder/"manifest.json", manifest)
    rows = await play_tables(folder, pool, factory, plans, member)
    from .blend_report import summarize
    summary = summarize(plans, list(rows.values()), ids, member, smoke=smoke)
    json_file(folder/"summary.json",summary)
    return {k:v for k,v in summary.items() if k!="rivals"}


async def execute(args):
    torch.set_num_threads(1)
    pool, old_weights = inputs(args.device)
    ids = [p.model_id for p in pool]
    if args.command == "plan":
        return plan_manifest(pool)
    if args.command == "calibrate":
        return await calibrate(args.checkpoint, args.output, pool, args.device, args.smoke)
    if args.command == "final" and args.parent:
        require(not (args.calibration or args.calibration_sha256), "parent references need no calibration")
        return await final(args.output,pool,args.device,parent=args.parent,checkpoint=args.checkpoint,smoke=args.smoke)
    require(args.calibration and args.calibration_sha256, "require --calibration and its pinned --calibration-sha256")
    vectors = read_calibration(args.calibration,args.calibration_sha256,ids,smoke=args.smoke)
    if args.command == "compare":
        from .blend_report import compare
        return compare(args.results,ids,vectors,args.calibration_sha256,smoke=args.smoke)
    weights = vectors[JOBS[args.job][2]]
    if args.command == "run":
        return await train(args,pool,old_weights,weights)
    return await final(args.output,pool,args.device,job=args.job,checkpoint=args.checkpoint,
                       weights=weights,calibration_sha=args.calibration_sha256,smoke=args.smoke)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command",required=True)
    plan = subs.add_parser("plan",help="validate the 54 models and all schedules without playing")
    cal = subs.add_parser("calibrate")
    cal.add_argument("--checkpoint",type=Path,required=True)
    run = subs.add_parser("run")
    run.add_argument("--job",choices=JOBS,required=True)
    init = run.add_mutually_exclusive_group(required=True)
    init.add_argument("--source",type=Path,help="pinned expanded parent checkpoint-0.zip")
    init.add_argument("--resume",action="store_true")
    run.add_argument("--until-games",type=int,required=True)
    run.add_argument("--run",type=Path,required=True)
    ev = subs.add_parser("final")
    focal = ev.add_mutually_exclusive_group(required=True)
    focal.add_argument("--job",choices=JOBS)
    focal.add_argument("--parent",choices=PARENTS)
    ev.add_argument("--checkpoint",type=Path)
    report = subs.add_parser("compare")
    report.add_argument("--results",type=Path,required=True)
    for p in (ev,cal):
        p.add_argument("--output",type=Path,required=True)
    for p in (run,ev,report):
        p.add_argument("--calibration",type=Path)
        p.add_argument("--calibration-sha256")
    for p in (cal,run,ev,report):
        p.add_argument("--smoke",action="store_true",help="isolated calibration, one extra game, no production outputs")
    for p in (cal,run,ev,plan,report):
        p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    try:
        receipt = asyncio.run(execute(parser.parse_args(argv)))
    except (ValueError,FileNotFoundError,FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
