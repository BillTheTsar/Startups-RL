"""One isolated cell at a time. No dispatch, uploads, promotion or calibration."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from heldout_evaluation import json_file
from training.history.calibration import require
from .evaluate import compare, final
from .models import JOBS
from .protocol import CHECKPOINT, inputs, plan_manifest, rewards, specification
from .trainer import advance, fresh, progress, recover


async def train(args, pool, old, weights):
    folder, stop = args.run, args.until_games
    spec = specification(args.job, weights, args.calibration_sha256, args.smoke)
    end = spec["training_games"]
    require(stop in (0, end) if args.smoke else 0 <= stop <= end and stop % CHECKPOINT == 0,
            "stop must be a recovery boundary in this protocol")
    if args.resume:
        require(args.archive is None, "recovery uses the checkpoint only")
        run = recover(folder/"latest.pt", args.job, old, weights, args.calibration_sha256,
                      args.device, smoke=args.smoke)
        require(run.games <= stop, "cannot rewind a checkpoint")
    else:
        require(not folder.exists(), "choose a fresh run folder or resume a committed checkpoint")
        run = fresh(args.job, old, weights, args.calibration_sha256, args.device, args.archive,
                    smoke=args.smoke)
        folder.mkdir(parents=True)
        json_file(folder/"lineage.json", dict(spec=spec, weights=weights, models=[m.model_id for m in pool]))
        run.save(folder)
    while run.games < stop:
        await advance(run, pool, folder, min(stop,run.games+CHECKPOINT))
        await progress(run, pool, folder)
        run.save(folder)
        print(json.dumps(dict(job=args.job, settled=run.games, attempts=run.attempts,
                              updates=run.learner.steps, evaluations=len(run.evaluations),
                              caps=run.attempts-run.games)), flush=True)
    return dict(checkpoint=str(folder/"latest.pt"), **{k:v for k,v in run.summary().items() if k!="evaluations"})


async def execute(args):
    torch.set_num_threads(1)
    pool, old = inputs(args.device)
    if args.command == "plan":
        return plan_manifest(pool)
    sha = args.calibration_sha256
    weights = rewards(args.calibration, sha, pool, args.smoke)
    if args.command == "run":
        return await train(args, pool, old, weights)
    if args.command == "compare":
        comparison = compare(args.results, [p.model_id for p in pool], weights, sha, smoke=args.smoke)
        target = args.results/"comparison.json"
        with target.open("x", encoding="utf8") as f:
            json.dump(comparison, f, indent=2, allow_nan=False)
        return dict(output=str(target), ranking=comparison["ranking"], smoke=args.smoke)
    if args.command == "smoke":
        require(not args.output.exists(), "choose a fresh smoke directory")
        with TemporaryDirectory(prefix="experiment2-") as tmp:
            args.run = Path(tmp)/"cell"
            args.until_games = specification(args.job, weights, sha, True)["training_games"]
            receipt = await train(args, pool, old, weights)
            receipt.pop("checkpoint")
            result = await final(args.output, pool, args.device, args.job, args.run/"latest.pt",
                                 old, weights, sha, smoke=True)
            json_file(args.output/"smoke.json", receipt)
            return dict(training=receipt, evaluation=result)
    return await final(args.output, pool, args.device, args.job, args.checkpoint,
                       old, weights, sha, smoke=args.smoke)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    plan = subs.add_parser("plan", help="check runtime, jobs and schedules without playing games")
    smoke = subs.add_parser("smoke", help="disposable CPU training, restore and 36-table evaluation")
    smoke.set_defaults(smoke=True, resume=False, device="cpu")
    smoke.add_argument("--archive", type=Path)
    run = subs.add_parser("run")
    source = run.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument("--resume", action="store_true")
    run.add_argument("--run", type=Path, required=True)
    run.add_argument("--until-games", type=int, required=True)
    ev = subs.add_parser("final")
    ev.add_argument("--checkpoint", type=Path, required=True)
    report = subs.add_parser("compare")
    report.add_argument("--results", type=Path, required=True)
    for sub in (smoke, run, ev):
        sub.add_argument("--job", choices=JOBS, required=True)
    for sub in (smoke, ev):
        sub.add_argument("--output", type=Path, required=True)
    for sub in (smoke, run, ev, report):
        sub.add_argument("--calibration", type=Path, required=True)
        sub.add_argument("--calibration-sha256", required=True)
    for sub in (run, ev, report):
        sub.add_argument("--smoke", action="store_true", help="use the separate short protocol only")
    for sub in (run, ev, report, plan):
        sub.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    try:
        receipt = asyncio.run(execute(parser.parse_args(argv)))
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        parser.error(str(e))
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
