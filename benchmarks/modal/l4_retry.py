"""Single privately staged retry in nagi-ovo/main. Child and cleanup have separate watchdogs."""
import argparse
import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import modal
from l4_launch import ENV, HERE, LOCK, PRIVATE, RATES, WORK, WORKSPACE, command, spec, stop
from l4_trial import verify_return
from trial_worker import MAX_OUTPUT, check, sha

OUT = PRIVATE / "attempt-v2"
APP = "startups-l4-control-02"
CPU_LIFE, GPU_LIFE, WALL, CLEANUP = 660, 1320, 2400, 90
PYTHON = Path.home() / "miniconda3/envs/Startups/python.exe"
FIRST_APP = "ap-EfQ0fJBrwaRAhI7JbC4mhY"
FIRST_CHARGE = Decimal("0.05152314")
RESERVATION = Decimal("3")


def read(name):
    return json.loads((OUT/name).read_bytes())


def stamp(event, **data):
    data.update(utc=datetime.now(UTC).isoformat(), clock=time.monotonic())
    with (OUT/(event+".json")).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
    print(event, json.dumps(data, default=str), flush=True)


def local_checks():
    reviewed=json.loads((HERE/"l4-preflight.json").read_bytes())
    proposal=spec()
    for key in ("payload_sha256","inventory_sha256","checkpoint_sha256","archive_sha256","lock_sha256","work"):
        check(proposal[key] == reviewed[key], f"original {key} changed")
    check(PYTHON.is_file(), "missing Windows recovery interpreter")
    check(sha(HERE/"l4_trial.py")==reviewed["preparation_sha256"] and
          sha(HERE/"l4_launch.py")==reviewed["launcher_sha256"], "reviewed helpers changed")
    return proposal


async def identity():
    w=modal.Workspace.from_context()
    await w.hydrate.aio()
    check(w.name==WORKSPACE and os.environ.get("MODAL_ENVIRONMENT")==ENV,"workspace/environment mismatch")
    return w


async def costs(w, ids):
    first=json.loads((PRIVATE/"attempt/provider-status.json").read_bytes())
    start=datetime.fromisoformat(first["report_start_utc"])
    end=datetime.now(UTC).replace(minute=0,second=0,microsecond=0)+timedelta(hours=1)
    rows=await w.billing.report.aio(start=start,end=end,resolution="h")
    return [dict(id=r.object_id, name=r.description, usd=str(r.cost), interval=r.interval_start.isoformat(),
                 resources={k:str(v) for k,v in r.cost_by_resource.items()}) for r in rows if r.object_id in ids]


def estimate(rates):
    r={k:Decimal(v) for k,v in RATES.items()}
    check(all(0 < rates[k] <= r[k] for k in r),"rate outside reserved envelope")
    cpu=CPU_LIFE*(2*r["cpu_hour_cost_sandbox"]+4*r["mem_gib_hour_cost_sandbox"])/3600
    gpu=GPU_LIFE*(r["gpu_hour_cost_l4"]+4*r["cpu_hour_cost_sandbox"]+8*r["mem_gib_hour_cost_sandbox"])/3600
    # Include a second full resource lifetime as a margin for provider recovery,
    # a full month of 9 GiB, 1 GiB egress and an uncached base-image allowance.
    return 2*(cpu+gpu)+9*r["volume_storage_gib_month_cost"]+r["egress_gib_cost"]+Decimal(".70")


async def upload(vol, path):
    async with vol.batch_upload.aio() as batch:
        batch.put_file(path,"/input/payload.zip.gz")
        batch.put_file(LOCK,"/deps/linux-wheels.txt")


async def download(vol,name,path,size):
    count=0
    with path.open("xb") as stream:
        async for chunk in vol.read_file.aio(name):
            count+=len(chunk)
            check(count<=size,"transfer exceeded declared size")
            stream.write(chunk)
    check(count==size,"incomplete Volume read")


def verify_envelope(path,plan):
    with gzip.open(path,"rb") as compressed:
        check(hashlib.file_digest(compressed,"sha256").hexdigest()==plan["payload_sha256"]
              and compressed.tell()==plan["payload_bytes"],"staged payload mismatch")


# Public wheel metadata and offline pip inputs only. CPU sees the deps subdirectory.
WHEEL_CHECK = """
from pathlib import Path
from urllib.parse import unquote, urlsplit
import hashlib
root=Path('/deps')
lines=(root/'linux-wheels.txt').read_text().splitlines()
out=[]
total=0
for line in lines:
    name,at,url,h=line.split()
    wheel=root/'wheels'/Path(unquote(urlsplit(url).path)).name
    total+=wheel.stat().st_size
    with wheel.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==h.split(':')[-1]
    out.append('/stage/deps/wheels/'+wheel.name+' '+h)
assert len(lines)==len(list((root/'wheels').iterdir()))==30 and total<8*1024**3
(root/'offline.txt').write_text(chr(10).join(out)+chr(10))
print(total)
"""


async def box(app, vol, name, life, gpu=False):
    stamp(name+"-request", app=app.app_id)
    options=dict(gpu="L4",cpu=(4,4),memory=(8192,8192),block_network=True,
                 volumes={"/stage":vol}) if gpu else dict(cpu=(2,2),memory=(4096,4096),
                 volumes={"/deps":vol.with_mount_options(sub_path="/deps")})
    sb=await modal.Sandbox.create.aio("sleep",str(life),app=app,name=APP+"-"+name,
                image=modal.Image.debian_slim(python_version="3.13.18"),environment_name=ENV,
                include_oidc_identity_token=False,timeout=life,idle_timeout=life,**options)
    stamp(name, sandbox_id=sb.object_id)
    return sb


async def finish_box(sb,name):
    await asyncio.wait_for(stop(sb),45)
    stamp(name+"-terminal",sandbox_id=sb.object_id,returncode=await sb.poll.aio())


async def run(start):
    plan=local_checks()
    record=read("reservation.json")
    stamp("started", name=APP)
    w=await identity()
    rates=await w.billing.rates.aio()
    envelope=estimate(rates)
    prior_rows=await costs(w,{FIRST_APP})
    prior=max(FIRST_CHARGE,sum(Decimal(row["usd"]) for row in prior_rows))
    check(envelope<=RESERVATION and RESERVATION+prior<=20,"insufficient gross envelope")
    stamp("account",workspace=w.name,environment=ENV,rates={k:str(rates[k]) for k in RATES},
          prior_rows=prior_rows,prior_gross_usd=str(prior),estimate_usd=str(envelope),
          workspace_metered_before=str((await w.billing.summary.aio()).metered_cost))
    compressed=OUT/"payload.zip.gz"
    with (PRIVATE/"payload.zip").open("rb") as inp, gzip.open(compressed,"xb",compresslevel=3) as dest:
        shutil.copyfileobj(inp,dest)
    verify_envelope(compressed,plan)
    volname=record["volume"]
    await modal.Volume.objects.create.aio(volname,version=2,allow_existing=False,environment_name=ENV)
    vol=modal.Volume.from_name(volname,environment_name=ENV)
    await vol.hydrate.aio()
    stamp("volume",name=volname,id=vol.object_id)
    stamp("upload-start",compressed_bytes=compressed.stat().st_size)
    await asyncio.wait_for(upload(vol,compressed),600)
    stamp("uploaded")
    staged=OUT/"volume-readback.gz"
    await asyncio.wait_for(download(vol,"/input/payload.zip.gz",staged,compressed.stat().st_size),180)
    verify_envelope(staged,plan)
    stamp("stage-verified",volume=vol.object_id,sha256=plan["payload_sha256"],size=plan["payload_bytes"])
    app=modal.App(APP,include_source=False)
    async with app.run.aio(environment_name=ENV):
        stamp("app",id=app.app_id)
        cpu=await box(app,vol,"cpu",CPU_LIFE)
        try:
            check((await command(cpu,"sha256sum","/deps/linux-wheels.txt",seconds=10)).split()[0]
                  ==plan["lock_sha256"],"staged wheel lock differs")
            await command(cpu,"python","-m","pip","--disable-pip-version-check","--quiet","download",
                "--no-deps","--only-binary=:all:","--require-hashes","--no-index","--dest","/deps/wheels",
                "-r","/deps/linux-wheels.txt",seconds=480)
            size=int(await command(cpu,"python","-c",WHEEL_CHECK,seconds=75))
            await command(cpu,"sync","/deps",seconds=40)
            stamp("wheels-verified",size=size)
        finally:
            await finish_box(cpu,"cpu")
        gpu=await box(app,vol,"gpu",GPU_LIFE,True)
        try:
            await command(gpu,"python","-m","pip","--disable-pip-version-check","--quiet","install","--no-index",
                          "--no-deps","--only-binary=:all:","--require-hashes","-r","/stage/deps/offline.txt",seconds=260)
            await command(gpu,"python","-c","import platform,numpy,torch; assert platform.python_version()=='3.13.18' and numpy.__version__=='2.5.4' and torch.__version__=='2.14.1+cu130' and torch.cuda.device_count()==1 and 'L4' in torch.cuda.get_device_name()",seconds=40)
            await command(gpu,"python","-c","import gzip,shutil; f=gzip.open('/stage/input/payload.zip.gz'); o=open('/tmp/payload.zip','xb'); shutil.copyfileobj(f,o); o.close()",seconds=30)
            check((await command(gpu,"sha256sum","/tmp/payload.zip",seconds=15)).split()[0]==plan["payload_sha256"],
                  "GPU input hash mismatch")
            await command(gpu,"python","-m","zipfile","-e","/tmp/payload.zip","/tmp/bundle",seconds=30)
            ready=time.monotonic()
            stamp("warm-ready")
            await command(gpu,"python","-B","/tmp/bundle/trial_worker.py","measure","/tmp/bundle","/tmp/result",seconds=840)
            stamp("worker-finished")
            size=int(await command(gpu,"stat","-c","%s","/tmp/result/return.zip",seconds=10))
            check(0<size<=MAX_OUTPUT,"result size exceeds quota")
            checksum=(await command(gpu,"sha256sum","/tmp/result/return.zip",seconds=10)).split()[0]
            await command(gpu,"cp","/tmp/result/return.zip","/stage/return.zip",seconds=35)
            await command(gpu,"sync","/stage",seconds=45)
            stamp("return-ready",size=size,sha256=checksum)
        finally:
            await finish_box(gpu,"gpu")
    stamp("download-start")
    await asyncio.wait_for(download(vol,"/return.zip",OUT/"return.zip",size),240)
    stamp("downloaded",size=size)
    report=await asyncio.to_thread(verify_return,OUT/"return.zip",checksum,OUT/"retrieved",PYTHON)
    done=time.monotonic()
    stamp("restored",work=report["work"],checkpoint_sha256=report["checkpoint_sha256"],
          same_work=report["work"]==WORK,cold_seconds=done-start,ready_to_verified_seconds=done-ready)


async def cleanup():
    w=await identity()
    ids=[]
    app_file=OUT/"app.json"
    if app_file.exists():
        app_id=read("app.json")["id"]
        ids.append(app_id)
        async for candidate in modal.Sandbox.list.aio(app_id=app_id):
            if await candidate.poll.aio() is None:
                await stop(candidate)
        for stage in ("cpu","gpu"):
            if (OUT/(stage+".json")).exists():
                sid=read(stage+".json")["sandbox_id"]
                ids.append(sid)
                sb=modal.Sandbox.from_id(sid)
                code=await sb.poll.aio()
                check(code is not None,f"{sid} still active")
                print("verified terminal",sid,code,flush=True)
        app=await modal.App.lookup.aio(app_id,environment_name=ENV)
        try:
            await app.stop.aio()
        except Exception as exc:
            if not any(s in str(exc).lower() for s in ("already stopped","is not running")):
                raise
        check(not [s.object_id async for s in modal.Sandbox.list.aio(app_id=app_id) if await s.poll.aio() is None],
              "live sandbox after stop")
    vfile=OUT/"volume.json"
    if vfile.exists():
        receipt=read("volume.json")
        ids.append(receipt["id"])
        volume=modal.Volume.from_name(receipt["name"],environment_name=ENV)
        try:
            await volume.hydrate.aio()
        except modal.exception.NotFoundError:
            pass
        else:
            check(volume.object_id==receipt["id"] and receipt["name"]==read("reservation.json")["volume"],
                  "refusing to delete a different Volume")
            # A returned artifact stays available until Windows verification succeeds.
            check(not (OUT/"return-ready.json").exists() or (OUT/"restored.json").exists(),
                  f"return awaits verified local recovery; retaining {receipt['id']}")
            await modal.Volume.objects.delete.aio(receipt["name"],environment_name=ENV)
        try:
            await modal.Volume.from_name(receipt["name"],environment_name=ENV).hydrate.aio()
        except modal.exception.NotFoundError:
            print("verified volume removed",receipt["id"],flush=True)
        else:
            raise RuntimeError("volume deletion unverified")
    stamp("cleanup-"+uuid4().hex[:8],object_ids=ids,billing_rows=await costs(w,set(ids)),
          prior_rows=await costs(w,{FIRST_APP}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","launch","_child","cleanup"))
    parser.add_argument("--start",type=float)
    args=parser.parse_args()
    if args.mode=="preflight":
        plan=local_checks()
        print(plan["payload_sha256"],"modelled USD",estimate({k:Decimal(v) for k,v in RATES.items()}))
        return
    check(not any(os.environ.get(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")),
          "unexpected credential/server override")
    if args.mode=="cleanup":
        asyncio.run(asyncio.wait_for(cleanup(),CLEANUP-5))
    elif args.mode=="_child":
        check(args.start is not None and 0<=time.monotonic()-args.start<WALL,"invalid deadline")
        asyncio.run(asyncio.wait_for(run(args.start),WALL-(time.monotonic()-args.start)))
    else:
        start=time.monotonic()
        local_checks()
        OUT.mkdir(exist_ok=False)
        stamp("reservation",gross_usd=str(RESERVATION),prior_gross_usd=str(FIRST_CHARGE),app=APP,
              volume=APP+"-"+uuid4().hex[:12],cpu_lifetime=CPU_LIFE,gpu_lifetime=GPU_LIFE,
              wall_seconds=WALL,cleanup_seconds=CLEANUP)
        env={**os.environ,"MODAL_PROFILE":WORKSPACE,"MODAL_ENVIRONMENT":ENV}
        base=[sys.executable,"-B",__file__]
        try:
            subprocess.run([*base,"_child","--start",str(start)],env=env,timeout=WALL-(time.monotonic()-start),check=True)
        finally:
            subprocess.run([*base,"cleanup"],env=env,timeout=CLEANUP,check=True)


if __name__=="__main__":
    main()
