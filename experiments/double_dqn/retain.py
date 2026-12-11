"""Retain the exact recovery and record all midpoint or final audit evidence."""
import shutil
from tempfile import mkdtemp
from paths import *
from checks import audit

def validate(game):
    d=milestone(game)
    receipt=read(d/"receipt.json")
    assert receipt["game"]==game and receipt["algorithm"]==ARM
    for name,h in receipt["files"].items():
        assert digest(d/name)==h
    return receipt

def retain(game):
    from training.checkpoints import _read_weights_only as load
    import torch
    torch.set_num_threads(1)
    assert game in (MID,END)
    check_inputs()
    cp=load(RUN/"latest.pt")
    assert cp["run_state"]["status"]==("complete" if game==END else "paused")
    result=audit(cp,load(PARENT/"latest.pt"),RUN,game,ARM)
    assert not (RUN/"pending_evaluation.json").exists()
    dst=milestone(game)
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(mkdtemp(prefix="retain_",dir=dst.parent))
    names=["latest.pt","best.pt","metrics.json","archive.sqlite3","sampling.jsonl"]
    for name in names:
        shutil.copyfile(RUN/name,temp/name)
        assert digest(RUN/name)==digest(temp/name)
    save(temp/"receipt.json",dict(**result,saved_utc=now(),original_path=str(RUN),runtime=str(RUNTIME),
         demo_rows=result["updates"]*64,recent_rows=result["updates"]*64,
         files={name:digest(temp/name) for name in names}))
    temp.rename(dst)
    print(json.dumps(validate(game)))

if __name__=="__main__":
    retain(int(sys.argv[1]))
