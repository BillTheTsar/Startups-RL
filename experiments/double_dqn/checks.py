"""Audit the existing comparison and each continuation boundary without updating a policy."""
from dataclasses import asdict
from random import Random
from math import isclose
from paths import *
from prepare import same

def audit(cp, parent, folder, stop, algorithm):
    from training.episodes import make_episode_plan
    p = read(BASE/"protocol.json")
    s,src = cp["run_state"],parent["run_state"]
    assert cp["config"]==dict(parent["config"],training_games=END,algorithm=algorithm)
    assert s["completed_games"]==s["last_evaluation_game"]==stop and s["last_refresh_game"]==7200
    assert s["opponents"]==src["opponents"] and s["admissions"]==s["promoted_blocks"]==[]
    assert s["games"][:START]==src["games"] and s["evaluations"][:START//400]==src["evaluations"]
    assert s["reward_stability"]["settings"]["arm"]=="frozen"
    assert s["reward_stability"]["settings"]["initial_weights"]==p["initial_weights"]
    assert cp["buffers"]["demo"]["states"]==parent["buffers"]["demo"]["states"]
    assert cp["buffers"]["demo_batch_size"]==cp["buffers"]["non_demo_batch_size"]==64
    assert digest(folder/"archive.sqlite3")==ARCHIVE_HASH
    blocks = s["evaluations"][START//400:]
    assert [r["game"] for r in blocks]==list(range(START+400,stop+1,400))
    for r in blocks:
        assert r["q_monitor"]["algorithm"]==algorithm and r["attempted_games"]==1000
        assert not r["promoted"] and not r["admission"]["added"] and r["next_training_weights"]==p["initial_weights"]
        assert fingerprint(read(folder/"evaluation_plans"/f'{r["game"]}.json'))==p["training_blocks"][str(r["game"])]
    rng = Random()
    rng.setstate(parent["rngs"]["training"])
    rows = {r["attempt"]:r for r in s["games"][START:]}
    discarded = {r["attempt"]:r for r in s["discarded_attempts"] if r["attempt"]>src["attempted_games"]}
    observed = {}
    if algorithm=="double_dqn":
        observed = {r["attempt"]:r for r in map(json.loads,(folder/"sampling.jsonl").read_bytes().splitlines())}
        assert s["reward_stability"]==src["reward_stability"]
    plans = []
    steps = parent["optimizer_steps"]
    for i in range(src["attempted_games"]+1,s["attempted_games"]+1):
        plan = asdict(make_episode_plan(rng,range(51)))
        plans.append(plan)
        g = rows[i] if i in rows else discarded[i]
        steps += g["updates"]
        if algorithm=="double_dqn":
            log = observed[i]
            assert fingerprint(log["plan"])==fingerprint(plan) and log["optimizer_steps"]==steps
            assert log["demo_rows"]==log["recent_rows"]==g["updates"]*64 and log["capped"]==(i in discarded)
        if i in discarded:
            assert read(folder/"cap_traces"/f"training_{i}.json")["deck_seed"]==plan["deck_seed"]
            continue
        assert g["optimizer_steps"]==steps and g["updates"]==g["transitions"]
        outcomes = g["reward_outcomes"]
        assert [k for k,v in outcomes]==[p["pool"][j] for j in plan["opponent_indices"]]
        assert isclose(g["reward"],sum(p["initial_weights"][k]*v for k,v in outcomes),abs_tol=1e-13)
        assert g["placement"]==.5*sum(v for k,v in outcomes)
        assert isclose(g["epsilon"],.5+(.01-.5)*(g["game"]-1)/50000,abs_tol=1e-12)
    assert steps==cp["optimizer_steps"] and cp["rngs"]["training"]==rng.getstate()
    assert len(rows)==stop-START and len(plans)==len(rows)+len(discarded)
    assert fingerprint(plans[:stop-START])==p["attempt_plan_hashes"][str(stop)]
    return dict(algorithm=algorithm,game=stop,new_games=len(rows),updates=steps-parent["optimizer_steps"],
                regular_evaluations=len(blocks),regular_caps=sum(r["capped_games"] for r in blocks),
                training_caps=len(discarded),plans_sha256=fingerprint(plans),reward_checks=len(rows),
                promotions=0,admissions=0,refreshes=0,rows_per_update=[64,64])

def verify_targets(checkpoint):
    """Exercise the production CUDA learner on a disposable, deliberately conflicting batch."""
    import torch
    from training.train import TrainingRun
    run = TrainingRun.resume(checkpoint,opponent_device="cuda")
    agent=run.learner
    assert agent.config.algorithm=="double_dqn" and agent.device.type=="cuda"
    batch=run.buffers.sample_array_batch(run._weights)
    assert len(batch)==128
    batch.next_masks[:]=False
    batch.done[:]=True
    batch.rewards[:]=0
    batch.done[:2]=False
    batch.next_masks[0,[1,2]]=True
    batch.next_masks[1,[2,3]]=True
    batch.rewards[2:5]=[.375,-.75,0]
    # Slot 0 would win without masking. The target favours 2 over 1, online favours 1.
    with torch.no_grad():
        for net,bias in [(agent.online,[12.,.75,.5,.625]),(agent.target,[15.,-.625,.875,2.])]:
            last=net.layers[-1]
            last.weight.zero_()
            last.bias.zero_()
            last.bias[:4]=torch.tensor(bias,device=agent.device)
    pending=[]
    hook=agent.target.register_forward_pre_hook(lambda _,args: pending.append(len(args[0])))
    raw=agent.compute_targets(batch,unclipped=True)
    hook.remove()
    expected=torch.zeros_like(raw)
    expected[:5]=torch.tensor([-.625,2.,.375,-.75,0],device=agent.device)
    assert torch.equal(raw,expected) and pending==[2]
    clipped=expected.clamp(-1.5,1.5)
    assert torch.equal(agent.compute_targets(batch),clipped)
    with torch.no_grad():
        x=torch.from_numpy(batch.states).to(agent.device)
        actions=torch.from_numpy(batch.actions).to(agent.device)
        pred=agent.online(x).gather(1,actions[:,None])[:,0]
        expected_loss=torch.nn.functional.mse_loss(pred,clipped).item()
    result=agent.update(batch)
    assert isclose(result.loss,expected_loss,rel_tol=1e-6)
    return dict(legal_online_choice=1,target_argmax=2,selected_target=raw[0].item(),unclipped=raw[1].item(),
                clipped=clipped[1].item(),terminal_targets=raw[2:5].tolist(),next_rows_scored=pending[0],
                disposable_update_loss=result.loss,expected_loss=expected_loss,training_games=0)
