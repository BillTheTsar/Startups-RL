"""Reconstruct training RNG schedules and audit actual sampled rows and rewards."""
from math import isclose
from random import Random
from dataclasses import asdict
from paths import *
from prepare import same
from training.episodes import make_episode_plan
from training.checkpoints import _read_weights_only as load

def verify(arm):
    import torch
    torch.set_num_threads(1)
    d = BASE/arm
    protocol = read(BASE/"protocol.json")
    original = load(PARENT/"latest.pt")
    final = load(d/"latest.pt")
    s = final["run_state"]
    config = dict(original["config"],training_games=END,**mix(arm))
    assert final["config"]==config and s["completed_games"]==s["last_evaluation_game"]==END
    assert s["status"]=="complete" and s["promoted_blocks"]==s["admissions"]==[]
    assert s["last_refresh_game"]==7200 and digest(d/"archive.sqlite3")==ARCHIVE_HASH
    assert s["opponents"]==original["run_state"]["opponents"] and s["reward_stability"]==original["run_state"]["reward_stability"]
    assert s["games"][:START]==original["run_state"]["games"]
    assert s["evaluations"][:START//400]==original["run_state"]["evaluations"]
    assert final["buffers"]["demo"]["states"]==original["buffers"]["demo"]["states"]
    assert final["buffers"]["non_demo"]["size"]==config["non_demo_capacity"]
    for k,v in mix(arm).items():
        assert final["buffers"][k]==v
    blocks = [b for b in s["evaluations"] if b["game"]>START]
    assert [b["game"] for b in blocks]==list(range(START+400,END+1,400))
    for b in blocks:
        assert b["attempted_games"]==1000 and not b["promoted"] and not b["admission"]["added"]
        assert b["next_training_weights"]==protocol["initial_weights"]
        assert fingerprint(read(d/"evaluation_plans"/f'{b["game"]}.json'))==protocol["training_blocks"][str(b["game"])]
    # A recovery may repeat attempts since the last committed save. Last record wins.
    sampled = {r["attempt"]:r for r in map(json.loads,(d/"sampling.jsonl").read_bytes().splitlines())}
    rows = {g["attempt"]:g for g in s["games"][START:]}
    discarded = {g["attempt"]:g for g in s["discarded_attempts"] if g["attempt"]>protocol["initial_attempt"]}
    rng = Random()
    rng.setstate(original["rngs"]["training"])
    total = demo = recent = 0
    settled = START
    plans = []
    for attempt in range(protocol["initial_attempt"]+1,s["attempted_games"]+1):
        r = sampled[attempt]
        plan = asdict(make_episode_plan(rng,range(51)))
        assert fingerprint(plan)==fingerprint(r["plan"])
        plans.append(plan)
        assert r["capped"]==(attempt in discarded)
        g = discarded[attempt] if r["capped"] else rows[attempt]
        count = g["updates"]
        assert r["updates"]==count
        assert (r["demo_rows"],r["recent_rows"])==tuple(n*count for n in ARMS[arm])
        total += count
        demo += r["demo_rows"]
        recent += r["recent_rows"]
        assert r["optimizer_steps"]==total+original["optimizer_steps"]
        if not r["capped"]:
            settled += 1
            assert g["game"]==settled and g["transitions"]==count and not g["capped"]
            outcomes = g["reward_outcomes"]
            assert [k for k,v in outcomes]==[protocol["pool"][i] for i in plan["opponent_indices"]]
            assert g["placement"]==.5*sum(v for k,v in outcomes)
            assert isclose(g["reward"],sum(protocol["initial_weights"][k]*v for k,v in outcomes),abs_tol=1e-13)
            expected = config["epsilon_start"]+(config["epsilon_end"]-config["epsilon_start"])*(settled-1)/config["epsilon_decay_games"]
            assert isclose(g["epsilon"],expected,abs_tol=1e-12)
        assert r["settled"]==settled
    assert settled==END and total==final["optimizer_steps"]-protocol["initial_steps"]
    assert rng.getstate()==final["rngs"]["training"] and fingerprint(plans[:END-START])==protocol["first_4800_attempts_sha256"]
    result = dict(arm=arm,settled_added=settled-START,training_caps=len(discarded),updates=total,
        demo_rows=demo,recent_rows=recent,rows_per_update=ARMS[arm],regular_blocks=len(blocks),
        regular_caps=sum(b["capped_games"] for b in blocks),training_plans_sha256=fingerprint(plans),
        reward_checks=len(rows),admissions=0,promotions=0,refreshes=0,checkpoint_sha256=digest(d/"latest.pt"))
    if arm=="control":
        old = load(OLD_CONTROL/"latest.pt")
        parity = {k:same(final[k],old[k]) for k in ("online","target","optimizer","optimizer_steps","buffers","rngs","global_rng")}
        parity.update({k:same(s[k],old["run_state"][k]) for k in ("games","evaluations","training_summaries")})
        result["earlier_control_parity"] = parity
    save(d/"verification.json",result)
    print(json.dumps(result))

if __name__=="__main__":
    assert sys.argv[1] in ARMS
    check_inputs()
    verify(sys.argv[1])
