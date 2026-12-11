"""Single follower for the second authorised arm, with a read-only view of the first job."""
import argparse
import msvcrt
import subprocess
import time
import traceback
from uuid import uuid4
from second_arm import *
from dashboard import entry

CACHE={}
def arm_status(path,sizes,stage,active):
    metrics=path/"metrics.json"
    if not metrics.exists():
        metrics=PARENT/"metrics.json"
    stamp=metrics.stat().st_mtime_ns
    if CACHE.get(path,{}).get("stamp")!=stamp:
        m=read(metrics)
        CACHE[path]=dict(stamp=stamp,completed_games=m["completed_games"],optimizer_steps=m["optimizer_steps"],
            latest=entry(m["evaluations"][-1]),history=[entry(r) for r in m["evaluations"] if r["game"]>START])
    arm=dict(CACHE[path])
    arm.pop("stamp")
    arm.update(demo_batch_size=sizes[0],non_demo_batch_size=sizes[1],stage=stage,
               latest_checkpoint=str(path/"latest.pt"),metrics=str(path/"metrics.json"),
               sampling_log=str(path/"sampling.jsonl"))
    sample=path/"sampling.jsonl"
    live=None
    if sample.exists() and sample.stat().st_size:
        with sample.open("rb") as f:
            f.seek(max(0,sample.stat().st_size-4096))
            for line in reversed(f.read().splitlines()):
                try:
                    live=json.loads(line)
                except ValueError:
                    continue
                live.pop("plan")
                break
        arm["sample_updated_utc"]=prior.datetime.fromtimestamp(sample.stat().st_mtime,prior.timezone.utc).isoformat()
    arm["last_attempt"]=live
    arm["live_settled"]=live["settled"] if live else arm["completed_games"]
    arm["state"]=("complete" if arm["latest"]["game"]==END else "active" if active else
                  "stopped" if stage=="stopped" else "queued" if arm["live_settled"]==START else "between stages")
    return arm

def refresh():
    first=read(BASE/"process.json")
    following=read(SECOND/"process.json")
    arms={"double_64_64":arm_status(RUN,(64,64),first["stage"],first.get("running") and first["stage"].startswith("train_")),
          "double_16_112":arm_status(D16,(16,112),following["stage"],following.get("running") and following["stage"].startswith("train_"))}
    current=first if following["stage"]=="queued" else following
    save(COMBINED,dict(schema_version=1,updated_utc=now(),start=START,midpoint=MID,end=END,
        stage=current["stage"],active_log=current.get("log"),first_process=first,second_process=following,
        arms=arms,queue_receipt=str(SECOND/"queue.json"),heldout_directory=str(OUT),
        primary="Double DQN 16/112 minus 64/64 on held-out soft minimum"))

def event(stage,**details):
    row=dict(stage=stage,supervisor_pid=os.getpid(),time_utc=now(),**details)
    save(SECOND/"process.json",row)
    with (SECOND/"events.jsonl").open("a",encoding="utf8") as stream:
        stream.write(json.dumps(row)+"\n")
    refresh()

def child(stage,cmd):
    if (SECOND/"STOP").exists() or (BASE/"STOP").exists():
        raise RuntimeError("Operator stop before "+stage)
    log=SECOND/"logs"/(stage+"_"+uuid4().hex[:8]+".log")
    log.parent.mkdir(exist_ok=True)
    with log.open("x",encoding="utf8") as f:
        proc=subprocess.Popen(cmd,cwd=RT16,stdout=f,stderr=subprocess.STDOUT)
        event(stage,child_pid=proc.pid,command=cmd,log=str(log),running=True)
        while proc.poll() is None:
            try:
                proc.wait(6)
            except subprocess.TimeoutExpired:
                refresh()
        if proc.returncode:
            raise RuntimeError(f"{stage} exited {proc.returncode}. See {log}")
    event(stage+"_finished",running=False,log=str(log))
    return log

def main(recover):
    check_inputs()
    p=read(SECOND/"protocol.json")
    assert p["first_protocol_sha256"]==fingerprint(read(BASE/"protocol.json"))
    assert p["heldout"]==read(BASE/"launch.json")["heldout"]
    for k,h in p["runtime"].items():
        assert digest(RT16/k)==h,k
    receipt=SECOND/"queue.json"
    assert recover==receipt.exists()
    if not recover:
        assert not (D16/"sampling.jsonl").exists() and digest(D16/"latest.pt")==p["initial_sha256"]
        with receipt.open("x",encoding="utf8") as f:
            json.dump(dict(queued_utc=now(),supervisor_pid=os.getpid(),first_launch=str(BASE/"launch.json"),
                training_commands=[command(MID),command(END)],start=START,mid=MID,end=END,
                first_arm="64 demo + 64 recent",second_arm="16 demo + 112 recent",algorithm=ARM,
                start_after="First supervisor reports complete",protocol_sha256=fingerprint(p),
                primary=p["primary"],schedule=p["heldout"],dashboard=str(COMBINED),output=str(OUT),
                scripts={x.name:digest(x) for x in HERE.glob("*.py")}),f,indent=2)
    else:
        assert read(receipt)["protocol_sha256"]==fingerprint(p)
    event("queued",running=False)
    while read(BASE/"process.json")["stage"]!="complete":
        if (SECOND/"STOP").exists():
            raise RuntimeError("Operator stop while waiting for first queue")
        time.sleep(6)
        refresh()
    assert read(milestone(END)/"receipt.json")["game"]==END
    assert (OUT/"comparison.json").exists()
    if not (SECOND/"launch.json").exists():
        log=child("readback_14400",command(START))
        save(SECOND/"readback_log.json",{"log":str(log)})
        child("test_update",[sys.executable,"-B","-u",str(HERE/"second_arm.py"),"check"])
        pre=read(SECOND/"preflight.json")
        assert pre["sha256"]==digest(D16/"latest.pt") and not (D16/"sampling.jsonl").exists()
        save(SECOND/"launch.json",dict(utc=now(),supervisor_pid=os.getpid(),input=str(SECOND/"protocol.json"),
             starting_sha256=pre["sha256"],commands=[command(MID),command(END)],output=str(D16),device=p["device"]))
    for stop in (MID,END):
        if (SECOND/"milestones"/str(stop)).exists():
            retained(stop)
            continue
        m=read(D16/"metrics.json")
        assert m["config"]==p["config"] and START<=m["completed_games"]<=stop
        if m["completed_games"]<stop or m["status"]!=("complete" if stop==END else "paused"):
            child(f"train_{stop}",command(stop))
        child(f"retain_{stop}",[sys.executable,"-B","-u",str(HERE/"second_arm.py"),str(stop)])
        retained(stop)
    dest=OUT/LABEL
    if not (dest/"report.md").exists():
        if dest.exists():
            dest.rename(dest.with_name(LABEL+"_incomplete_"+uuid4().hex[:8]))
        child("heldout_"+LABEL,[sys.executable,"-B","-u","-m","evaluate","heldout","--checkpoint",
              str(BOTH[LABEL]/"latest.pt"),"--output",str(dest),"--seed",str(p["heldout"]["seed"]),"--games","5000"])
    child("joint_comparison",[sys.executable,"-B","-u",str(HERE/"joint.py")])
    check_inputs()
    event("complete",running=False,report=str(OUT/"joint_report.md"))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover",action="store_true")
    args=parser.parse_args()
    with (SECOND/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            main(args.recover)
        except BaseException as e:
            claim=SECOND/"queue.json"
            if claim.exists() and (args.recover or read(claim)["supervisor_pid"]==os.getpid()):
                event("stopped",running=False,error=str(e),traceback=traceback.format_exc())
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
