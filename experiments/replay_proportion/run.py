"""Single local queue, no implicit extensions or restarts."""
import argparse
import msvcrt
import traceback
from paths import *
from supervisor import child, evaluate, process_event

def run(recover):
    check_inputs()
    claim = BASE/"launch.json"
    pre = read(BASE/"preflight.json")
    protocol = read(BASE/"protocol.json")
    assert claim.exists()==recover and not (BASE/"STOP").exists()
    assert pre["zero_game_cli_readbacks"] and pre["protocol_sha256"]==fingerprint(protocol)
    assert protocol["arms"]=={a:list(v) for a,v in ARMS.items()} and protocol["end"]==END
    assert protocol["heldout"]["seed"]==SEEDS["heldout"]
    for rel,h in protocol["runtime"].items():
        assert digest(RUNTIME/rel)==h,rel
    if not recover:
        assert not OUT.exists()
        for arm,info in pre["starting_checkpoints"].items():
            assert digest(BASE/arm/"latest.pt")==info["sha256"] and info["sampler"]["all_fields_match"]
            assert not (BASE/arm/"sampling.jsonl").exists()
        with claim.open("x",encoding="utf8") as stream:
            json.dump(dict(utc=now(),supervisor_pid=os.getpid(),device=pre["device"],order=list(ARMS),
                start=START,end=END,training_commands=[train_command(a,END) for a in ARMS],
                inputs=str(BASE/"protocol.json"),protocol_sha256=pre["protocol_sha256"],heldout=protocol["heldout"],
                output=str(OUT),policies=list(POLICIES),scripts={p.name:digest(p) for p in HERE.glob("*.py")}),stream,indent=2)
    else:
        assert read(claim)["protocol_sha256"]==fingerprint(protocol)
    for arm in ARMS:
        d = BASE/arm
        m = read(d/"metrics.json")
        assert START<=m["completed_games"]<=END and m["config"]==dict(protocol["training_config"],training_games=END,**mix(arm))
        if m["completed_games"]<END or m["status"]!="complete":
            child("train_"+arm,train_command(arm,END),arm)
        child("verify_"+arm,[sys.executable,"-B","-u",str(HERE/"verify_run.py"),arm])
    for label,d in POLICIES.items():
        evaluate("heldout_"+label,OUT/label,d/"latest.pt","heldout")
    child("paired_report",[sys.executable,"-B","-u",str(HERE/"compare.py")])
    check_inputs()
    process_event("complete",running=False,report=str(OUT/"report.md"))

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover",action="store_true")
    args = parser.parse_args()
    with (BASE/"supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.recover)
        except BaseException as exc:
            claim = BASE/"launch.json"
            if claim.exists() and (args.recover or read(claim)["supervisor_pid"]==os.getpid()):
                process_event("stopped",running=False,error=str(exc),traceback=traceback.format_exc())
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
