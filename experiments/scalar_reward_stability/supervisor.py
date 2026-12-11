"""Run calibration, smoke, both matched arms and the paired review, once."""
from common import *

if __name__=="__main__":
    claim=BASE/"launch.json"
    with claim.open("x",encoding="utf8") as f:
        json.dump(dict(supervisor_pid=os.getpid(),start=START,stop_per_arm=END,arms=ARMS),f)
    protocol=load(BASE/"protocol.json")
    assert digest(SOURCE/"latest.pt")==protocol["source_hash"]
    run_command("calibration",heldout(SOURCE/"latest.pt",CAL,CAL_SEED,CAL_N))
    scripts=Path(__file__).resolve().parent
    run_command("prepare_and_smoke",[sys.executable,"-B","-u",str(scripts/"prepare.py")])
    for arm in ARMS:
        run_command("train_"+arm,[sys.executable,"-B","-u","-m","training.train","--resume",
                    str(BASE/arm/"latest.pt"),"--opponent-device","cuda","--until-games",str(END)])
        run_command("verify_"+arm,[sys.executable,"-B","-u",str(scripts/"verify.py"),arm])
    OUT.mkdir(exist_ok=False)
    for arm,checkpoint in (("source",SOURCE/"latest.pt"),*((arm,BASE/arm/"latest.pt") for arm in ARMS)):
        run_command("heldout_"+arm,heldout(checkpoint,OUT/arm,TEST_SEED,TEST_N))
    run_command("paired_report",[sys.executable,"-B","-u",str(scripts/"report.py")])
    save(BASE/"process.json",dict(stage="complete",supervisor_pid=os.getpid(),report=str(OUT/"report.md")))
