"""Exercise the midpoint change, guards and recovery copy without playing a game."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import torch
from paths import *
from boundary import checkpoint, set_recalibration, materialize, verify_retained
from cadence_guard import check_segment
from dashboard import entry
from training.matchups import MatchupWeights
from training.reward_stability import select_weights
from prepare import same

def rejects(fn):
    try:
        fn()
    except (ValueError,AssertionError):
        return
    raise AssertionError("Unexpectedly accepted invalid fixture")

def main():
    torch.set_num_threads(1)
    if (BASE/"launch.json").exists(): raise RuntimeError("Pre-launch smoke only")
    payload = None
    for arm in ARMS:
        payload = checkpoint(BASE/arm/"latest.pt")
        s = payload["run_state"]
        protocol = s["reward_stability"]
        body = protocol["settings"]
        ids = body["pool"]
        fake = {k:(i-25)/26 for i,k in enumerate(ids)}
        before = select_weights(protocol,ids,fake,START,.2)
        after = select_weights(protocol,ids,fake,START+400,.2)
        assert before.by_id==body["initial_weights"]
        assert after.by_id==(MatchupWeights.from_scores(ids,fake,.2).by_id if arm=="fast" else before.by_id)
        if arm=="slow":
            original = deepcopy(protocol)
            fixture = {"run_state":{"reward_stability":deepcopy(protocol),"completed_games":MID,
                      "last_evaluation_game":MID,"evaluations":[{"game":MID}]}}
            new = set_recalibration(fixture,fake,"fixture_checkpoint","fixture_tables")
            altered = fixture["run_state"]["reward_stability"]
            assert altered!=original and new==MatchupWeights.from_scores(ids,fake,.2).by_id
            for n in (MID, MID+400, END):
                assert select_weights(altered,ids,dict.fromkeys(ids,0),n,.2).by_id==new
            rejects(lambda:set_recalibration(fixture,{}, "x","y"))
        del payload
    with TemporaryDirectory(dir=BASE) as tmp:
        directory = Path(tmp)/"slow"
        directory.mkdir()
        settings = {"cadence":"slow"}
        rejects(lambda:check_segment(settings,START,MID,directory))
        (directory.parent/"launch.json").write_text("{}")
        check_segment(settings,START,MID,directory)
        rejects(lambda:check_segment(settings,START,END,directory))
        rejects(lambda:check_segment(settings,MID,END,directory))
        save(directory.parent/"milestones/slow/19200/receipt.json",{"game":MID})
        rejects(lambda:check_segment(settings,MID,END,directory))
        check_segment({**settings,"recalibrated_game":MID},MID,END,directory)
        rejects(lambda:check_segment({**settings,"recalibrated_game":MID},MID,END+1,directory))
        # A byte-identical retained checkpoint and archive can be restored to a new private path.
        folder = Path(tmp)/"milestone_fixture"
        folder.mkdir()
        files = {}
        import shutil
        for name in ("latest.pt","archive.sqlite3","metrics.json","best.pt"):
            shutil.copyfile(BASE/"fixed"/name,folder/name)
            files[name] = digest(folder/name)
        save(folder/"receipt.json",dict(game=START,arm="fixed",files=files))
        restored = Path(tmp)/"restored"
        materialize(folder,restored)
        cmd = [sys.executable,"-B","-u","-m","training.train","--resume",str(restored/"latest.pt"),
               "--opponent-device","cuda","--until-games",str(START)]
        with (BASE/"restored_zero_game.log").open("w",encoding="utf8") as log:
            subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True)
        left,right = checkpoint(folder/"latest.pt"),checkpoint(restored/"latest.pt")
        assert all(same(left[k],right[k]) for k in ("online","target","optimizer","rngs","buffers","global_rng","optimizer_steps"))
        assert right["run_state"]["archive_path"]==str(restored/"archive.sqlite3")
        assert verify_retained(folder)["files"]==files
    row={"game":MID,"settled_mean_placement":.12,"attempted_games":1000,"capped_games":2,
         "matchups":{"scores":{"a":.1,"b":0,"c":-.2},"pool":["a","b","c","d"],"softmin":-.1}}
    checked = entry(row,"regular_1000")
    assert checked["positive_rivals"]==1 and checked["denominator"]==4 and checked["observed_rivals"]==3
    assert all(read(BASE/arm/"metrics.json")["completed_games"]==START for arm in ARMS)
    save(BASE/"smoke.json",dict(passed=True,utc=now(),real_games=0,real_evaluations=0,
         checks=["initial and first regular weights for each arm","one independent slow update and persistence through endpoint",
         "segment and milestone guards","relocated real checkpoint and archive through CUDA CLI with zero games",
         "positive-rival denominator includes ties and unseen rivals; numerator excludes both"]))
    print("Pre-launch smoke passed. Zero games or optimization steps.",flush=True)

if __name__=="__main__":
    main()

