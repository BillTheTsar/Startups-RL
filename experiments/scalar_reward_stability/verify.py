"""Prove which weights actually paid every settled game and validate paired schedules."""
from math import exp, isclose
from random import Random
import struct
from common import *
from training.checkpoints import _read_weights_only
from training.episodes import make_episode_plan


def weight_hash(weights, ids):
    return sha256(b"".join(struct.pack(">d",weights[k]) for k in ids)).hexdigest()


def check(arm, *, completed=True):
    path=BASE/arm
    for rel,expected in load(BASE/"runtime.json")["changed"].items():
        assert digest(RUNTIME/rel)==expected,rel
    metrics=load(path/"metrics.json")
    initial=load(BASE/"initial_weights.json")
    protocol=load(BASE/"protocol.json")
    ids=protocol["pool"]
    parent=load(SOURCE/"metrics.json")
    game=metrics["completed_games"]
    if completed:
        assert game==END and metrics["status"]=="complete"
    evaluated=metrics["evaluations"][-1]["game"]
    assert START<=evaluated<=game<=END
    assert metrics["config"]=={**parent["config"],"training_games":END,"training_softmin_temperature":TAU}
    assert metrics["opponents"]==parent["opponents"] and metrics["admissions"]==[]
    assert metrics["refresh_disabled"]==parent["refresh_disabled"]
    assert [r["game"] for r in metrics["refreshes"]]==[2400,4800,7200]
    assert metrics["games"][:START]==parent["games"] and metrics["evaluations"][:len(parent["evaluations"])]==parent["evaluations"]
    blocks={r["game"]:r for r in metrics["evaluations"] if r["game"]>START}
    assert sorted(blocks)==list(range(START+400,evaluated+1,400))
    latest={}
    for r in parent["evaluations"]:
        if "matchups" in r: latest.update(r["matchups"]["scores"])
    weights=initial["initial_weights"]
    log=[]
    all_games={g["attempt"]:g for g in metrics["games"][START:]}
    source=_read_weights_only(SOURCE/"latest.pt")
    rng=Random()
    rng.setstate(source["rngs"]["training"])
    attempts_at_start=source["run_state"]["attempted_games"]
    del source
    indices=list(range(51))
    for attempt in range(attempts_at_start+1,metrics["attempted_games"]+1):
        plan=make_episode_plan(rng,indices)
        if attempt not in all_games:
            cap=load(path/"cap_traces"/f"training_{attempt}.json")
            assert cap["deck_seed"]==plan.deck_seed and len(cap["moves"])==1000
            continue
        g=all_games[attempt]
        num=g["game"]
        outcomes=g["reward_outcomes"]
        assert [k for k,_ in outcomes]==[ids[j] for j in plan.opponent_indices]
        assert not g["capped"] and all(v in (-1,0,1) for _,v in outcomes)
        assert sum(.5*v for _,v in outcomes)==g["placement"]
        assert isclose(sum(weights[k]*v for k,v in outcomes),g["reward"],abs_tol=1e-14,rel_tol=0)
        expected_epsilon=metrics["config"]["epsilon_start"]+(metrics["config"]["epsilon_end"]-metrics["config"]["epsilon_start"])*((num-1)/metrics["config"]["epsilon_decay_games"])
        assert isclose(g["epsilon"],expected_epsilon,abs_tol=1e-12)
        if num not in blocks: continue
        b=blocks[num]
        assert not b["promoted"] and not b["admission"]["added"] and b["attempted_games"]==1000
        plans=load(path/"evaluation_plans"/f"{num}.json")
        assert fingerprint(plans)==protocol["training_blocks"][str(num)]
        totals=[0]*51
        counts=[0]*51
        for table, results in zip(plans,b["matchups"]["games"],strict=True):
            if results:
                assert [j for j,v in results]==table["opponent_indices"]
            for j,v in results:
                totals[j]+=v
                counts[j]+=1
        for j,n in enumerate(counts):
            if n: latest[ids[j]]=totals[j]/n
        if arm=="adaptive":
            low=min(latest.get(k,0.) for k in ids)
            weights={k:.5*exp(min(0.,low-latest.get(k,0.))/TAU) for k in ids}
        observed=b["next_training_weights"]
        h=weight_hash(observed,ids)
        assert h==weight_hash(weights,ids)
        log.append(dict(game=num,sha256=h,changed_since_calibration=h!=initial["weights_sha256"],
                        caps=b["capped_games"],settled_placement=b["settled_mean_placement"],
                        softmin=b["matchups"]["softmin"],minimum=min(weights.values()),maximum=max(weights.values()),
                        mean_seat_weight=sum(weights.values())/len(weights),m3_weight=weights["ThresholdPlayer2"]))
    if arm=="frozen":
        assert all(not r["changed_since_calibration"] for r in log)
    elif log:
        assert log[0]["changed_since_calibration"]
    if arm=="adaptive" and evaluated>=START+400:
        fixed=load(BASE/"frozen/metrics.json")
        assert metrics["games"][START:START+400]==fixed["games"][START:START+400]
        a=blocks[START+400]
        f=next(b for b in fixed["evaluations"] if b["game"]==START+400)
        assert a["matchups"]==f["matchups"] and a["q_monitor"]==f["q_monitor"]
    if completed:
        saved=_read_weights_only(path/"latest.pt")
        assert saved["run_state"]["completed_games"]==END and saved["rngs"]["training"]==rng.getstate()
    assert digest(path/"archive.sqlite3")==digest(SOURCE/"archive.sqlite3")==ARCHIVE_HASH
    assert digest(SOURCE/"latest.pt")==SOURCE_HASH
    record=dict(arm=arm,completed=game,settled_added=game-START,attempts_added=metrics["attempted_games"]-attempts_at_start,
                training_caps=metrics["attempted_games"]-attempts_at_start-game+START,optimizer_steps=metrics["optimizer_steps"],
                evaluation_caps=sum(r["caps"] for r in log),blocks=log,initial_hash=initial["weights_sha256"],reward_checks=len(all_games),
                admissions=0,promotions=0,new_refreshes=0,checkpoint_sha256=digest(path/"latest.pt") if completed else None)
    if arm=="adaptive" and evaluated>=START+400:
        record["first_400_game_records_and_first_evaluation_equal"]=True
    if completed:
        save(BASE/(arm+"_verification.json"),record)
    return record


if __name__=="__main__":
    if sys.argv[1] not in ARMS: raise ValueError("unknown arm")
    print(json.dumps(check(sys.argv[1],completed="--progress" not in sys.argv),indent=2))
