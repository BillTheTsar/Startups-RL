"""Audit each segment, install the slow recalibration once, and preserve portable recoveries."""
from math import isclose
import shutil
from tempfile import mkdtemp
from paths import *

def checkpoint(path):
    from training.checkpoints import _read_weights_only
    return _read_weights_only(path)

def copy_atomic(src,dst):
    tmp = dst.with_suffix(".partial")
    shutil.copyfile(src,tmp)
    os.replace(tmp,dst)

def set_recalibration(payload,scores,source_hash,schedule_hash):
    from training.matchups import MatchupWeights
    s = payload["run_state"]
    protocol = s["reward_stability"]
    settings = protocol["settings"]
    assert settings["cadence"]=="slow" and settings["arm"]=="frozen" and fingerprint(settings)==protocol["sha256"]
    assert s["completed_games"]==s["last_evaluation_game"]==MID
    assert set(scores)==set(settings["pool"]) and all(-1<=v<=1 for v in scores.values())
    weights = MatchupWeights.from_scores(settings["pool"],scores,settings["temperature"])
    # Store the evaluated checkpoint identity separately: editing reward metadata changes the file hash.
    settings.update(initial_scores=scores,initial_weights=weights.by_id,unseen=weights.unseen,
                    recalibrated_game=MID,calibration_checkpoint=source_hash,calibration_tables=schedule_hash)
    protocol["sha256"] = fingerprint(settings)
    row = s["evaluations"][-1]
    assert row["game"]==MID
    row["next_training_weights"] = weights.by_id.copy()
    row["next_weights_cohort"] = "separate_5000"
    return weights.by_id

def apply_slow(frozen, out):
    import torch
    from cadence_checks import checked_block
    block,_,_,scores,_ = checked_block(out,"recalibration",frozen)
    proto = read(BASE/"protocol.json")
    armfile = BASE/"slow/latest.pt"
    cp = checkpoint(armfile)
    body = cp["run_state"]["reward_stability"]["settings"]
    source_hash = digest(frozen)
    if "recalibrated_game" not in body:
        assert digest(armfile)==source_hash
        weights = set_recalibration(cp,scores,source_hash,proto["recalibration"]["sha256"])
        tmp = armfile.with_suffix(".new")
        torch.save(cp,tmp)
        os.replace(tmp,armfile)
    else:
        assert body["initial_scores"]==scores and body["calibration_checkpoint"]==source_hash
        weights = body["initial_weights"]
    summary = read(out/"summary.json")
    save(BASE/"slow_recalibration.json", dict(game=MID, checkpoint_sha256=source_hash,
        schedule=proto["recalibration"],scores=scores,weights=weights,weights_hash=fingerprint(weights),
        dashboard=dict(game=MID,cohort="slow_recalibration_5000",mean_placement=summary["placement"],
            soft_minimum=summary["softmin"],positive_rivals=summary["positive"],denominator=len(scores),
            attempts=summary["attempted"],capped=summary["capped"])))

def audit(arm,game):
    from training.matchups import MatchupWeights
    path = BASE/arm
    s = checkpoint(path/"latest.pt")["run_state"]
    p = read(BASE/"protocol.json")
    assert s["completed_games"]==s["last_evaluation_game"]==game
    assert s["promoted_blocks"]==s["admissions"]==[] and s["last_refresh_game"]==7200
    assert [r["model_id"] for r in s["opponents"]]==p["pool"] and digest(path/"archive.sqlite3")==ARCHIVE_HASH
    assert not (path/"pending_evaluation.json").exists()
    parent = read(PREVIOUS/"initial_weights.json")
    weights = parent["initial_weights"]
    scores = {}
    blocks = {}
    for row in s["evaluations"]:
        if row["game"]<=START:
            scores.update(row.get("matchups",{}).get("scores",{}))
        else:
            blocks[row["game"]] = row
    assert sorted(blocks)==list(range(START+400,game+1,400))
    changes = []
    for g in s["games"][START:]:
        n = g["game"]
        outcomes = g["reward_outcomes"]
        assert len(outcomes)==3 and not g["capped"]
        assert isclose(sum(weights[k]*v for k,v in outcomes),g["reward"],abs_tol=1e-13)
        assert .5*sum(v for k,v in outcomes)==g["placement"]
        if n not in blocks: continue
        b = blocks[n]
        assert not b["promoted"] and not b["admission"]["added"] and b["attempted_games"]==1000
        assert fingerprint(read(path/"evaluation_plans"/f"{n}.json"))==p["training_blocks"][str(n)]
        scores.update(b["matchups"]["scores"])
        if arm=="fast":
            weights = MatchupWeights.from_scores(p["pool"],scores,.2).by_id
        elif arm=="slow" and n==MID:
            weights = read(BASE/"slow_recalibration.json")["weights"]
        assert weights==b["next_training_weights"]
        changes.append(dict(game=n,weights_sha256=fingerprint(weights),caps=b["capped_games"]))
    # All three policies and RNGs coincide until fast first updates; fixed and slow coincide through midpoint.
    if arm!="fixed":
        other = read(BASE/"fixed/metrics.json")
        until = MID if arm=="slow" else START+400
        assert s["games"][START:until]==other["games"][START:until]
    return dict(arm=arm,game=game,regular=changes,training_caps=len([r for r in s["discarded_attempts"]
                if r.get("after_settled",-1)>=START]),admissions=0,promotions=0,refreshes_after_start=0)

def retain(arm,game):
    dst = milestone(arm,game)
    if dst.exists():
        return verify_retained(dst)
    result = audit(arm,game)
    src = BASE/arm
    dst.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(mkdtemp(prefix="retain_",dir=dst.parent))
    names = ["latest.pt","best.pt","archive.sqlite3","metrics.json"]
    for name in names:
        shutil.copyfile(src/name,staging/name)
    save(staging/"receipt.json",dict(**result,files={name:digest(staging/name) for name in names},
                                   original_path=str(src),saved_utc=now(),runtime=str(RUNTIME)))
    staging.rename(dst)
    return verify_retained(dst)

def verify_retained(folder):
    receipt = read(folder/"receipt.json")
    assert all(digest(folder/name)==h for name,h in receipt["files"].items())
    assert receipt["files"]["archive.sqlite3"]==ARCHIVE_HASH
    return receipt

def materialize(folder,destination):
    """Restore an independent copy. All learned state stays bytewise equivalent in tensor contents."""
    import torch
    receipt = verify_retained(folder)
    destination.mkdir(parents=True,exist_ok=False)
    for name in ("best.pt","metrics.json","archive.sqlite3"):
        shutil.copyfile(folder/name,destination/name)
    cp = checkpoint(folder/"latest.pt")
    s = cp["run_state"]
    s["archive_path"] = str((destination/"archive.sqlite3").resolve())
    s["weights_root"] = str((destination/"weights").resolve())
    for row in s["refreshes"]:
        row["archive_snapshot"]["archive_path"] = s["archive_path"]
    torch.save(cp,destination/"latest.pt")
    return receipt

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Materialize a private copy of a retained milestone for inspection")
    parser.add_argument("milestone",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    materialize(args.milestone,args.destination)

