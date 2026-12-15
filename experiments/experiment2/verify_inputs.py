"""Verify the original files, 5000 recorded scores and all replay labels without any training."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from training import experiment2 as ex
from training.experiment2 import archive, protocol
from training.history import calibration as shared, runner
from training.history.calibration import require
from training.history.continuation import checksum


def verify_record(path, pool, weights):
    ids = [s.model_id for s in pool]
    record = json.loads(path.read_bytes())
    lineups = [json.loads(t) for t in (path.parent/"lineups.jsonl").read_bytes().splitlines()]
    games = [json.loads(t) for t in (path.parent/"games.jsonl").read_bytes().splitlines()]
    require(runner.digest(lineups) == shared.CAL["schedule_sha256"], "wrong recorded lineups")
    sums, counts = Counter(), Counter()
    plans = shared.plans_for(ids,"calibration")
    for p,r,scores in zip(plans,games,record["scores"],strict=True):
        require(r["game"] == p.game_number and r["final_scores"] == scores and not r["capped"],
                "missing, capped or different calibration table")
        own = scores[p.model_ids.index("FOCAL")]
        signs = [[k,int(own > v) - int(own < v)] for k,v in zip(p.model_ids,scores,strict=True) if k != "FOCAL"]
        require(signs == r["comparisons"], "wrong signed seat outcomes")
        for k,sign in signs:
            sums[k] += sign
            counts[k] += 1
    margins = {k:sums[k]/counts[k] for k in ids}
    expected = {k:.5*math.exp((min(margins.values())-v)/.2) for k,v in margins.items()}
    require(margins == record["margins"] and Counter(counts.values()) == {277:12,278:42}
            and all(math.isclose(weights[k],v,rel_tol=2e-14) for k,v in expected.items()),
            "calibration evidence disagrees with the base objective")
    return dict(tables=len(games),encounters=sum(counts.values()),caps=0,
                range=[min(weights.values()),max(weights.values())])


def verify_seed(path, old, weights):
    demo, fifo = archive.import_seed(path,old,weights,False)
    result = {}
    for name,part in (("demo",demo),("non_demo",fifo)):
        archive.check_partition(part,old,demo=part is demo)
        tapes = list(dict.fromkeys(t for t,_ in part.rows))
        changed = 0
        for t in tapes:
            require(t.reward == sum(weights[k]*v for k,v in t.outcomes), "relabeling failure")
            changed += t.reward != sum(old[k]*v for k,v in t.outcomes)
            for i,index in enumerate(t.indices):
                p = t.prefix(i)
                require(p.data_ptr() == t.frames.data_ptr() and len(p) == index+1 < len(t.frames),
                        "missing observations or future frames")
        result[name] = dict(tapes=len(tapes),decisions=len(part.rows),frames=sum(len(t.frames) for t in tapes),
                            capacity=part.capacity,cursor=part.cursor,changed_rewards=changed)
    return result


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    args = parser.parse_args()
    pool,old = ex.inputs("cpu")
    weights = ex.rewards(args.calibration,protocol.CALIBRATION_SHA,pool)
    record = verify_record(args.calibration,pool,weights)
    plan = ex.plan_manifest(pool)
    jobs = {j:ex.specification(j,weights,protocol.CALIBRATION_SHA) for j in ex.JOBS}
    require({s["weights_sha256"] for s in jobs.values()} == {protocol.BASE_SHA}, "different objectives")
    require(all((s["seed_archive"] == protocol.ARCHIVE_SHA) == plan["jobs"][j]["archive"]
                for j,s in jobs.items()), "incorrect replay routing")
    with TemporaryDirectory(prefix="experiment2-input-check-") as tmp:
        path = args.archive
        if path.suffix.lower() == ".zip":
            require(checksum(path) == archive.ZIP_SHA, "wrong study ZIP")
            path = Path(tmp)/"archive.pt"
            with ZipFile(args.archive) as z, z.open("archive.pt") as src, path.open("xb") as dst:
                copyfileobj(src,dst)
        replay = verify_seed(path,old,weights)
    print(json.dumps(dict(protocol_sha256=ex.PROTOCOL_SHA,calibration_sha256=protocol.CALIBRATION_SHA,
                          base_weights_sha256=protocol.BASE_SHA,archive_sha256=protocol.ARCHIVE_SHA,
                          calibration=record,replay=replay,jobs=plan["jobs"],updates=0),indent=2))


if __name__ == "__main__":
    main()
