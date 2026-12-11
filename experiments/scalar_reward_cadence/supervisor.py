"""One explicitly approved sequential queue. Restart with --recover after a clean stop."""
import argparse
import contextlib
import msvcrt
import os
import re
import subprocess
import time
import traceback
from uuid import uuid4
from paths import *
from boundary import apply_slow, copy_atomic, retain, verify_retained
from dashboard import refresh

def process_event(stage, **data):
    status = dict(stage=stage,supervisor_pid=os.getpid(),time_utc=now(),**data)
    save(BASE/"process.json",status)
    with (BASE/"events.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(status)+"\n")
    refresh()

def child(stage,command,arm=None):
    if (BASE/"STOP").exists():
        raise RuntimeError("Operator stop requested; queue paused before "+stage)
    logfile = BASE/"logs"/(stage+"_"+uuid4().hex[:8]+".log")
    logfile.parent.mkdir(exist_ok=True)
    with logfile.open("x",encoding="utf8") as log:
        proc = subprocess.Popen(command,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT)
        process_event(stage,child_pid=proc.pid,command=command,log=str(logfile),arm=arm,running=True)
        while proc.poll() is None:
            try:
                proc.wait(6)
            except subprocess.TimeoutExpired:
                refresh()
        if proc.returncode:
            raise RuntimeError(f"{stage} exited {proc.returncode}. See {logfile}")
        process_event(stage+"_finished",exit_code=proc.returncode,log=str(logfile),arm=arm,running=False)

def evaluate(label,path,checkpoint,cohort):
    from cadence_checks import checked_block
    if not (path/"report.md").exists():
        if path.exists():
            path.rename(path.with_name(path.name+"_incomplete_"+uuid4().hex[:8]))
        child(label,[sys.executable,"-B","-u","-m","evaluate","heldout","--checkpoint",str(checkpoint),
                     "--output",str(path),"--seed",str(SEEDS[cohort]),"--games","5000"])
    checked_block(path,cohort,checkpoint)

def check_active():
    query = (
        "$ErrorActionPreference='Stop'; "
        "$p=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" "
        "| Select-Object ProcessId,CommandLine); ConvertTo-Json -InputObject $p -Compress"
    )
    raw = subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive","-Command",query])
    for proc in json.loads(raw):
        cmd = (proc["CommandLine"] or "").lower()
        if not cmd:
            raise RuntimeError(f"Cannot identify Python process {proc['ProcessId']}")
        if (re.search(r'(?<!\S)"?training\.(?:train|continue_training)"?(?=\s|$)',cmd) or
                ("heldout" in cmd and any(str(path).lower() in cmd for path in (BASE,OUT)))):
            raise RuntimeError(f"Another trainer or experiment evaluation is active (PID {proc['ProcessId']})")

def main(recover):
    assert now()>="2026-12-10T23:55:01" and not (BASE/"STOP").exists()
    claim = BASE/"launch.json"
    if claim.exists()!=recover:
        raise RuntimeError("Use --recover only when an earlier queue claim exists")
    check_active()
    pre = read(BASE/"preflight.json")
    assert pre["all_three_zero_game_cli_readbacks"] and pre["protocol_sha256"]==fingerprint(read(BASE/"protocol.json"))
    assert read(BASE/"smoke.json")["passed"] and digest(PARENT/"latest.pt")==PARENT_HASH
    assert digest(REFERENCE/"latest.pt")==REFERENCE_HASH and digest(PARENT/"archive.sqlite3")==ARCHIVE_HASH
    for rel,h in read(BASE/"protocol.json")["runtime"].items():
        assert digest(RUNTIME/rel)==h,rel
    if not recover:
        for arm,h in pre["starting_checkpoints"].items():
            assert digest(BASE/arm/"latest.pt")==h
        with claim.open("x",encoding="utf8") as stream:
            json.dump(dict(supervisor_pid=os.getpid(),utc=now(),approval_gate_utc="2026-12-10T23:55:01Z",
                start=START,mid=MID,end=END,order=list(ARMS)*2,protocol_sha256=pre["protocol_sha256"]),stream)
    for game in (MID,END):
        for arm in ARMS:
            dst = milestone(arm,game)
            if dst.exists():
                verify_retained(dst)
                continue
            d = BASE/arm
            metrics = read(d/"metrics.json")
            if metrics["completed_games"]>game:
                raise RuntimeError("Retained checkpoint is missing from a past boundary")
            if metrics["completed_games"]<game or metrics["evaluations"][-1]["game"]!=game:
                child(f"train_{arm}_{game}",train_command(arm,game),arm)
            m = read(d/"metrics.json")
            if m["completed_games"]!=m["evaluations"][-1]["game"] or m["completed_games"]!=game:
                raise RuntimeError("Requested settled-game and evaluation boundary was not reached")
            if arm=="slow" and game==MID:
                frozen = BASE/"slow_19200_before_recalibration.pt"
                if not frozen.exists():
                    copy_atomic(d/"latest.pt",frozen)
                out = BASE/"recalibration_5000"
                evaluate("recalibrate_slow",out,frozen,"recalibration")
                apply_slow(frozen,out)
                child("readback_slow_recalibration",train_command(arm,MID),arm)
            retain(arm,game)
            process_event(f"retained_{arm}_{game}",arm=arm,running=False)
    outputs = {"reference_9600":REFERENCE/"latest.pt","parent_14400":PARENT/"latest.pt",
               **{arm:milestone(arm,END)/"latest.pt" for arm in ARMS}}
    for label,path in outputs.items():
        evaluate("heldout_"+label,OUT/label,path,"heldout")
    child("paired_report",[sys.executable,"-B","-u",str(HERE/"report.py")])
    process_event("complete",running=False,report=str(OUT/"report.md"))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover",action="store_true")
    args = parser.parse_args()
    with (BASE/"supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            main(args.recover)
        except BaseException as e:
            # An unsuccessful second launcher must not replace the active queue's status.
            claim = BASE/"launch.json"
            if claim.exists() and (args.recover or read(claim)["supervisor_pid"]==os.getpid()):
                process_event("stopped",running=False,error=str(e),traceback=traceback.format_exc())
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

