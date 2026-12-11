"""Run one bounded, resumable Double DQN job and four matched evaluations."""
import argparse
import msvcrt
import traceback
from paths import *
from retain import validate
from supervisor import child, evaluate, process_event

def run(recover):
    check_inputs()
    claim=BASE/"launch.json"
    pre=read(BASE/"preflight.json")
    p=read(BASE/"protocol.json")
    assert claim.exists()==recover and not (BASE/"STOP").exists()
    assert pre["protocol_sha256"]==fingerprint(p) and pre["cuda_update_probe"]["training_games"]==0
    assert p["config"]["algorithm"]==ARM and p["heldout"]["seed"]==SEEDS["heldout"]
    assert read(BASE/"comparator.json")["sha256"]==PLAIN_HASH
    for rel,h in p["runtime"].items():
        assert digest(RUNTIME/rel)==h,rel
    if not recover:
        assert not OUT.exists() and not (RUN/"sampling.jsonl").exists()
        assert digest(RUN/"latest.pt")==pre["starting_checkpoint"]
        with claim.open("x",encoding="utf8") as stream:
            json.dump(dict(utc=now(),supervisor_pid=os.getpid(),device=pre["device"],algorithm=ARM,
                start=START,mid=MID,end=END,training_commands=[train_command(g) for g in (MID,END)],
                inputs=str(BASE/"protocol.json"),protocol_sha256=pre["protocol_sha256"],heldout=p["heldout"],
                training_directory=str(RUN),output=str(OUT),policies=list(POLICIES),
                scripts={str(f.relative_to(ROOT)):digest(f) for f in [*HERE.glob("*.py"),REPLAY/"dashboard.py",
                    prior.HERE/"supervisor.py",prior.HERE/"prepare.py"]}),stream,indent=2)
    else:
        assert read(claim)["protocol_sha256"]==fingerprint(p)
    for game in (MID,END):
        if milestone(game).exists():
            validate(game)
            continue
        m=read(RUN/"metrics.json")
        assert m["config"]==p["config"] and START<=m["completed_games"]<=game
        if m["completed_games"]<game or m["status"]!=("paused" if game==MID else "complete"):
            child(f"train_{game}",train_command(game),ARM)
        child(f"retain_{game}",[sys.executable,"-B","-u",str(HERE/"retain.py"),str(game)])
        validate(game)
    for label,d in POLICIES.items():
        evaluate("heldout_"+label,OUT/label,d/"latest.pt","heldout")
    child("paired_report",[sys.executable,"-B","-u",str(HERE/"compare_double.py")])
    check_inputs()
    process_event("complete",running=False,report=str(OUT/"report.md"))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover",action="store_true")
    args=parser.parse_args()
    with (BASE/"supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.recover)
        except BaseException as exc:
            claim=BASE/"launch.json"
            if claim.exists() and (args.recover or read(claim)["supervisor_pid"]==os.getpid()):
                process_event("stopped",running=False,error=str(exc),traceback=traceback.format_exc())
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
