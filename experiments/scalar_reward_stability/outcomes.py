"""Validate each attempted table and independently count settled rival results."""
from collections import Counter
from math import isclose
from common import *
from training.matchups import soft_minimum


def checked_block(directory, schedule_name, checkpoint):
    protocol=load(BASE/"protocol.json")
    schedule=protocol[schedule_name]
    ids=protocol["pool"]
    column={k:i for i,k in enumerate(ids)}
    meta=load(directory/"manifest.json")
    assert meta["checkpoint_sha256"]==digest(checkpoint) and [r["model_id"] for r in meta["source"]["opponents"]]==ids
    assert meta["seed"]==schedule["seed"] and meta["attempted_games"]==schedule["games"]
    assert meta["temperature"]==EVAL_TAU and meta["cap"]==1000 and "5080" in meta["device"]
    plans=[json.loads(line) for line in (directory/"lineups.jsonl").open(encoding="utf8")]
    rows={r["game"]:r for r in (json.loads(line) for line in (directory/"games.jsonl").open(encoding="utf8"))}
    assert len(rows)==len(plans)==schedule["games"]
    counts={k:[0,0,0] for k in ids}
    missing=Counter()
    indices=[]
    games=[]
    capped=[]
    placements=[]
    for i,plan in enumerate(plans,1):
        assert i==plan["game_number"]
        row=rows[i]
        lineup=plan["model_ids"]
        seat=lineup.index(meta["focal"])
        lineup[seat]="FOCAL"
        rivals=[k for k in lineup if k!="FOCAL"]
        indices.append({"opponent_indices":[column[k] for k in rivals]})
        assert 0<row["actions"]<=1000
        if row["capped"]:
            assert row["actions"]==1000 and row["winner_seats"]==[] and row["final_scores"] is None
            assert row["placement"] is None and row["comparisons"]==[]
            missing.update(rivals)
            games.append([])
        else:
            final=row["final_scores"]
            own=final[seat]
            signs=[[k,int(own>x)-int(own<x)] for k,x in zip(lineup,final,strict=True) if k!="FOCAL"]
            assert signs==row["comparisons"] and row["placement"]==.5*sum(v for k,v in signs)
            assert row["winner_seats"]==[j+1 for j,v in enumerate(final) if v==max(final)]
            placements.append(row["placement"])
            for k,v in signs:
                counts[k][v+1]+=1
            games.append([[column[k],v] for k,v in signs])
        capped.append(row["capped"])
    assert fingerprint(plans)==schedule["sha256"]
    summary=load(directory/"summary.json")
    scores={k:(above-below)/(below+tied+above) for k,(below,tied,above) in counts.items()}
    metric=soft_minimum(list(scores.values()),EVAL_TAU)
    placement=sum(placements)/len(placements)
    assert isclose(metric,summary["softmin"],abs_tol=1e-12) and placement==summary["placement"]
    assert summary["capped"]==sum(capped)
    block=dict(game=END,matchups=dict(pool=ids,games=games),capped_games=sum(capped),capped_mask=capped,
               reported_scores=dict(softmin=metric,placement=placement))
    return block,indices,counts,scores,missing
