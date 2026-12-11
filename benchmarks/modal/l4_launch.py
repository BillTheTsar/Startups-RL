"""One L4 trial. Preflight is offline. An accepted launch is single-use."""
import argparse
import asyncio
from datetime import datetime, timezone
from decimal import Decimal
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from l4_trial import HERE, PRIVATE, inspect_bundle, verify_return
from trial_worker import MAX_OUTPUT, audit_work, check, sha

NAME = "startups-l4-control-01"
WORKSPACE, ENV = "nagi-ovo","main"
WALL, LIFETIME, CLEANUP = 900, 780, 60
RATES = {"gpu_hour_cost_l4":".74","cpu_hour_cost_sandbox":".1419","mem_gib_hour_cost_sandbox":".024",
         "egress_gib_cost":".04","volume_storage_gib_month_cost":".09"}
WORK = dict(games=400, training_caps=0, optimizer_updates=12316, simulated_actions=49344,
            eval_attempts=1000, eval_caps=0)
OUTPUT = PRIVATE/"attempt"
LOCK = HERE/"linux-wheels.txt"


def spec():
    plan=inspect_bundle()
    laptop=PRIVATE/"laptop-2800/metrics.json"
    check(audit_work(json.loads(laptop.read_bytes()))==WORK,"recorded comparator changed")
    check(importlib.metadata.version("modal")=="1.7.0","expected Modal SDK 1.7.0")
    check(LOCK.is_file() and len(LOCK.read_text().splitlines())>=3,"missing Linux wheel lock")
    return dict(**plan,run_id=NAME,workspace=WORKSPACE,environment=ENV,lock_sha256=sha(LOCK),
                cpu_cores=4,memory_mib=8192,work=WORK,whole_job_seconds=WALL,
                sandbox_lifetime_seconds=LIFETIME,cancellation_grace_seconds=CLEANUP,worker_timeout_seconds=360,
                configured_retries=0,gross_reservation_usd=3,aggregate_limit_usd=20,rate_ceilings=RATES)


async def command(sb, *args, seconds):
    proc=await sb.exec.aio(*args,timeout=seconds)
    result=await asyncio.wait_for(proc.wait.aio(),seconds+5)
    if result:
        raise RuntimeError(f"remote command failed ({result}): {(await proc.stderr.read.aio())[-900:]}")
    return (await proc.stdout.read.aio()).strip()


async def stop(sb):
    await sb.terminate.aio(wait=True)
    check(await sb.poll.aio() is not None,"sandbox termination unverified")


async def retrieve(sb,size):
    # Stream through exec so the Sandbox filesystem helper's per-file read cap
    # cannot truncate a recovery checkpoint. Check both byte count and SHA-256.
    proc=await sb.exec.aio("cat","/tmp/result/return.zip",text=False,timeout=75)
    data=await proc.stdout.read.aio()
    check(await proc.wait.aio()==0 and len(data)==size,"incomplete result transfer")
    with (OUTPUT/"return.zip").open("xb") as stream:
        stream.write(data)


def write_receipt(name, data):
    path=OUTPUT/name
    with path.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,indent=2)


async def transact(plan, python, start):
    import modal
    workspace=modal.Workspace.from_context()
    await workspace.hydrate.aio()
    check(workspace.name==WORKSPACE,"authenticated workspace differs")
    rates=await workspace.billing.rates.aio()
    check(all(0<rates[k]<=Decimal(v) for k,v in RATES.items()),"account rates exceeded preflight")
    monthly=await workspace.billing.summary.aio()
    write_receipt("billing-before.json",{"workspace":workspace.name,"metered_usd":str(monthly.metered_cost)})
    app=modal.App(NAME,include_source=False)
    sb=None
    async with app.run.aio(environment_name=ENV):
        write_receipt("app.json",{"app_id":app.app_id,"environment":ENV,"run_id":NAME})
        try:
            # No private source, image layers, secrets or volumes. All dependency installation
            # takes place in the lifetime-limited trial container, before private transfer.
            sb=await modal.Sandbox.create.aio("sleep",str(LIFETIME),app=app,name=NAME,environment_name=ENV,
                image=modal.Image.debian_slim(python_version="3.13.18"),gpu="L4",cpu=(4,4),memory=(8192,8192),
                timeout=LIFETIME,idle_timeout=LIFETIME,include_oidc_identity_token=False)
            write_receipt("sandbox.json",{"sandbox_id":sb.object_id})
            await sb.filesystem.copy_from_local.aio(LOCK,"/tmp/linux-wheels.txt")
            await command(sb,"python","-m","pip","--disable-pip-version-check","--quiet","install","--no-index",
                "--no-deps","--only-binary=:all:","--require-hashes","-r","/tmp/linux-wheels.txt",seconds=300)
            await command(sb,"python","-c","import platform,numpy,torch; assert platform.python_version()=='3.13.18' and numpy.__version__=='2.5.4' and torch.__version__=='2.14.1+cu130' and torch.cuda.device_count()==1 and 'L4' in torch.cuda.get_device_name()",seconds=30)
            await sb.set_outbound_policy.aio(modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()]))
            ready=time.monotonic()
            await asyncio.wait_for(sb.filesystem.copy_from_local.aio(PRIVATE/"payload.zip","/tmp/payload.zip"),75)
            actual=await command(sb,"sha256sum","/tmp/payload.zip",seconds=10)
            check(actual.split()[0]==plan["payload_sha256"],"payload transfer hash mismatch")
            await command(sb,"python","-m","zipfile","-e","/tmp/payload.zip","/tmp/bundle",seconds=20)
            before=time.monotonic()
            await command(sb,"python","-B","/tmp/bundle/trial_worker.py","measure","/tmp/bundle","/tmp/result",seconds=360)
            retrieval=time.monotonic()
            size=int(await command(sb,"stat","-c","%s","/tmp/result/return.zip",seconds=10))
            check(0<size<=MAX_OUTPUT,"output too large")
            checksum=(await command(sb,"sha256sum","/tmp/result/return.zip",seconds=10)).split()[0]
            await asyncio.wait_for(retrieve(sb,size),75)
            check((OUTPUT/"return.zip").stat().st_size==size and sha(OUTPUT/"return.zip")==checksum,"return hash mismatch")
        finally:
            if sb is None:
                # Creation acknowledgement can be lost. Use this run's unique App identity.
                async for candidate in modal.Sandbox.list.aio(app_id=app.app_id):
                    await stop(candidate)
            else:
                await stop(sb)
                write_receipt("terminated.json",{"sandbox_id":sb.object_id,"returncode":await sb.poll.aio()})
    # CPU-only semantic recovery is part of measured end-to-end time.
    report=await asyncio.to_thread(verify_return,OUTPUT/"return.zip",checksum,OUTPUT/"retrieved",python)
    match=report["work"]==WORK
    write_receipt("measured.json",dict(end_to_end_seconds=time.monotonic()-start,
        startup_seconds=ready-start,upload_and_unpack_seconds=before-ready,
        remote_worker_seconds=retrieval-before,retrieval_termination_verify_seconds=time.monotonic()-retrieval,
        matched_work=match,return_sha256=checksum,report=report))
    check(match,"work differs from the Windows control; exclude speed ratio")


async def reconcile(app_id):
    import modal
    w=modal.Workspace.from_context()
    await w.hydrate.aio()
    check(w.name==WORKSPACE,"workspace mismatch during cancellation")
    # Query by exact app ID. A command timeout with an unknown create result needs
    # operator follow-up even when the first query returns no running containers.
    async for candidate in modal.Sandbox.list.aio(app_id=app_id):
        await stop(candidate)
    proc=await asyncio.create_subprocess_exec(sys.executable,"-B","-m","modal","app","stop",app_id,
                                              "--yes","--env",ENV,"--profile",WORKSPACE)
    check(await proc.wait()==0,"app-stop unconfirmed; inspect recorded App ID")
    check(not [item async for item in modal.Sandbox.list.aio(app_id=app_id)],"sandbox still running")


def launch(python, accepted, prior, start):
    # Parent watchdog covers preflight, SDK network calls, build/startup, worker,
    # retrieval, app teardown and CPU verification, even if an SDK await stalls.
    OUTPUT.mkdir(exist_ok=False)
    write_receipt("reservation.json",{"run_id":NAME,"gross_usd":3,"prior_trial_usage_or_reservations_usd":str(prior),
        "accepted":accepted,"created":datetime.now(timezone.utc).isoformat()})
    env={**os.environ,"MODAL_PROFILE":WORKSPACE,"MODAL_ENVIRONMENT":ENV}
    check(not any(env.get(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")),
          "credential or server overrides present")
    try:
        subprocess.run([sys.executable,"-B",__file__,"_child","--start",str(start),"--python",str(python)],
                       env=env,timeout=max(1,WALL-(time.monotonic()-start)),check=True)
    except BaseException:
        if (OUTPUT/"app.json").exists():
            subprocess.run([sys.executable,"-B",__file__,"reconcile"],env=env,timeout=CLEANUP,check=True)
        raise


def main():
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["preflight","launch","reconcile","_child"])
    parser.add_argument("--accepted",help="paste the approved manifest fingerprint")
    parser.add_argument("--prior-trial-usd",type=Decimal,
                        help="orchestrator's reconciled gross prior usage plus other reservations against Bill's $20")
    parser.add_argument("--python",type=Path,default=Path.home()/"miniconda3/envs/Startups/python.exe")
    parser.add_argument("--start",type=float)
    args=parser.parse_args()
    if args.operation=="reconcile":
        app_id=json.loads((OUTPUT/"app.json").read_bytes())["app_id"]
        asyncio.run(asyncio.wait_for(reconcile(app_id),CLEANUP))
        return
    import hashlib
    plan=spec()
    plan["launcher_sha256"]=sha(Path(__file__))
    plan["preparation_sha256"]=sha(HERE/"l4_trial.py")
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if args.operation=="preflight":
        print(json.dumps(dict(**plan,approval_fingerprint=fingerprint),indent=2))
    elif args.operation=="launch":
        check(args.accepted==fingerprint,"Wren must accept this exact preflight")
        check(args.python.is_file(),"missing local verification interpreter")
        check(args.prior_trial_usd is not None and args.prior_trial_usd.is_finite()
              and 0 <= args.prior_trial_usd <= 17,"need reconciled room for a $3 reservation")
        launch(args.python,fingerprint,args.prior_trial_usd,started)
    else:
        receipt=json.loads((OUTPUT/"reservation.json").read_bytes())
        check(args.start is not None and 0 <= time.monotonic()-args.start < WALL
              and receipt["accepted"]==fingerprint and not (OUTPUT/"app.json").exists(),"invalid single-use reservation")
        write_receipt("child-started.json",{"accepted":fingerprint})
        asyncio.run(asyncio.wait_for(transact(plan,args.python,args.start),
                                     max(1,WALL-(time.monotonic()-args.start))))


if __name__=="__main__":
    main()
