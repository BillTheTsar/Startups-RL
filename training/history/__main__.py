"""Local/remote entry point for the four scratch history arms. No automatic launches."""
import argparse
import asyncio
from hashlib import file_digest
import json
from pathlib import Path
import torch
from .evaluate import evaluate, schedule_check
from .opponents import CURRENT, HISTORICAL
from .runner import LIMIT, SEED, Run, build_seed, inputs, regular_evaluation, save_cap


async def execute(args):
    torch.set_num_threads(1)
    pool,weights = inputs(args.device, pool_name=args.pool, for_training=args.command not in ("preflight", "evaluate"))
    if args.command=="preflight":
        ids = [p.model_id for p in pool]
        print(json.dumps(dict(pool=args.pool, device=args.device, model_ids=ids, size=len(ids),
                              missing_weights=[k for k in ids if k not in weights],
                              training_rewards_ready=ids==list(weights),
                              benchmark=schedule_check(ids)),indent=2))
        return
    if args.command=="evaluate":
        return await evaluate(args.checkpoint,args.output,pool,weights,args.device,args.reference,args.smoke_games,
                              member=args.member, pool_name=args.pool)
    if args.command=="seed":
        return await build_seed(args.output,pool,weights,args.decisions,SEED+1)
    folder = args.run
    if args.command=="resume":
        run = Run.restore(folder/"latest.pt",args.device,weights)
    else:
        archive_hash = None
        if args.trace_archive:
            with args.trace_archive.open("rb") as f:
                archive_hash = file_digest(f,"sha256").hexdigest()
        run = Run(args.view,args.algorithm,SEED,args.device,weights,archive_hash)
        if args.trace_archive:
            run.initialize_archive(args.trace_archive)
        if folder.exists():
            raise ValueError("fresh run requires an unused output directory")
    if not run.games<=args.until_games<=LIMIT:
        raise ValueError("stop must be between the current settled count and 24000")
    if args.command=="train":
        folder.mkdir(parents=True)
        run.save(folder)
    while run.games<args.until_games:
        r = await run.one_attempt(pool)
        if r.capped:
            save_cap(folder/"cap_traces",f"training_{run.attempts}",r)
            print(f"Attempt {run.attempts} capped; {run.games} settled",flush=True)
            if run.consecutive_caps>=100:
                run.save(folder)
                raise RuntimeError("100 consecutive capped attempts; recovery saved")
            continue
        if run.games%400==0:
            b = await regular_evaluation(run.learner.online,pool,run.games,cap_directory=folder/"cap_traces")
            run.evaluations.append(b)
            run.save(folder)
            print(f"{run.games} settled, {run.learner.steps} updates, placement {b['placement']}, softmin {b['softmin']}",flush=True)
    run.save(folder)
    print(json.dumps({k:v for k,v in run.summary().items() if k!="evaluations"}),flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    check = sub.add_parser("preflight",help="verify models, planned table balance and reward coverage without playing")
    train = sub.add_parser("train")
    train.add_argument("--view",choices=["snapshot","full"],required=True)
    train.add_argument("--algorithm",choices=["dqn","double_dqn"],required=True)
    demos = train.add_mutually_exclusive_group(required=True)
    demos.add_argument("--online-only",action="store_true")
    demos.add_argument("--trace-archive",type=Path)
    resume = sub.add_parser("resume")
    for parser in (train,resume):
        parser.add_argument("--run",type=Path,required=True)
        parser.add_argument("--until-games",type=int,default=LIMIT)
    seed = sub.add_parser("seed")
    seed.add_argument("--decisions",type=int,default=20000)
    ev = sub.add_parser("evaluate")
    focal = ev.add_mutually_exclusive_group(required=True)
    focal.add_argument("--checkpoint",type=Path)
    focal.add_argument("--member",help="use one frozen pool member as the focal reference")
    ev.add_argument("--reference",action="store_true")
    ev.add_argument("--smoke-games",type=int,help="separate test seed; never uses the final schedule")
    for parser in (ev,seed):
        parser.add_argument("--output",type=Path,required=True)
    for parser in (train,resume,seed,ev,check):
        parser.add_argument("--pool",choices=[CURRENT,HISTORICAL],required=True,
                            help="training54-v1 for current work, benchmark51 for historical reproduction")
        parser.add_argument("--device",choices=["cpu","cuda"],required=True)
    args = p.parse_args(argv)
    if args.command == "evaluate" and args.reference and args.member:
        p.error("--reference requires --checkpoint")
    try:
        asyncio.run(execute(args))
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))

if __name__=="__main__":
    main()

