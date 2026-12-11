"""Prepare both private recoveries and prove a real CUDA update and resume before launch."""
from copy import deepcopy
from math import exp, isclose
import shutil
import struct
from common import *
from outcomes import checked_block
import torch
from training.checkpoints import _read_weights_only
from training.matchups import MatchupWeights
from training.reward_stability import protocol_digest, select_weights
from training.train import TrainingRun


def equal(x,y):
    if type(x) is not type(y): return False
    if isinstance(x,torch.Tensor): return x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict): return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)): return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return x==y


def vector_hash(weights,pool):
    return sha256(b"".join(struct.pack(">d", weights[k]) for k in pool)).hexdigest()


def private_checkpoint(arm, directory, body):
    original=_read_weights_only(SOURCE/"latest.pt")
    assert original["architecture_version"]==1 and original["optimizer_steps"]==275132
    state=original["run_state"]
    c=original["config"]
    assert c["algorithm"]=="dqn" and c["gamma"]==1 and c["clip_targets"] and c["device"]=="cuda"
    assert state["completed_games"]==START and c["training_games"]==START and state["last_evaluation_game"]==START
    assert c["replay_refresh_interval_games"] is None and state["refresh_disabled"]["after_game"]==7200
    assert c["opponent_pool_mode"]=="fixed" and c["promotion_threshold"]==1.5 and c["evaluation_games"]==1000
    assert c["evaluation_interval_games"]==c["checkpoint_interval_games"]==400 and c["softmin_temperature"]==.1
    assert c["demo_batch_size"]==c["non_demo_batch_size"]==64 and state["promoted_blocks"]==state["admissions"]==[]
    expected=deepcopy(c)
    expected.update(training_games=END, training_softmin_temperature=TAU)
    original["config"]=expected
    directory.mkdir(exist_ok=False)
    for file in ("best.pt","archive.sqlite3"):
        shutil.copyfile(SOURCE/file,directory/file)
    shutil.copytree(SOURCE/"evaluation_plans",directory/"evaluation_plans")
    settings={**body,"arm":arm}
    state.update(reward_stability=dict(settings=settings,sha256=protocol_digest(settings)),status="paused",
                 archive_path=str(directory/"archive.sqlite3"),weights_root=str(directory/"weights"))
    for r in state["refreshes"]:
        r["archive_snapshot"]["archive_path"]=state["archive_path"]
    torch.save(original,directory/"latest.pt")
    assert digest(directory/"archive.sqlite3")==ARCHIVE_HASH


def cli(directory,until,label):
    cmd=[sys.executable,"-B","-u","-m","training.train","--resume",str(directory/"latest.pt"),
         "--opponent-device","cuda","--until-games",str(until)]
    with (BASE/(label+".log")).open("x",encoding="utf8") as log:
        subprocess.run(cmd,cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    torch.set_num_threads(1)
    assert torch.cuda.is_available() and "5080" in torch.cuda.get_device_name()
    pool=load(BASE/"protocol.json")["pool"]
    block,_,counts,scores,_=checked_block(CAL,"calibration",SOURCE/"latest.pt")
    weights=MatchupWeights.from_scores(pool,scores,TAU)
    expected={k:.5*exp((min(scores.values())-scores[k])/TAU) for k in pool}
    assert all(isclose(expected[k],weights.by_id[k],rel_tol=1e-14) for k in pool)
    body=dict(start_game=START,temperature=TAU,pool=pool,initial_scores=scores,initial_weights=weights.by_id,unseen=weights.unseen)
    save(BASE/"initial_weights.json",dict(**body,weights_sha256=vector_hash(weights.by_id,pool),
         settled=CAL_N-block["capped_games"],caps=block["capped_games"],counts_below_tied_above=counts,
         weak_rivals=sorted(scores,key=scores.get)[:5],source_sha256=SOURCE_HASH))
    for arm in ARMS:
        private_checkpoint(arm,BASE/arm,body)
        cli(BASE/arm,START,"readback_"+arm)
    frozen=_read_weights_only(BASE/"frozen/latest.pt")
    adaptive=_read_weights_only(BASE/"adaptive/latest.pt")
    original=_read_weights_only(SOURCE/"latest.pt")
    for k in ("online","target","optimizer","optimizer_steps","buffers","rngs","global_rng"):
        assert equal(original[k],frozen[k]) and equal(original[k],adaptive[k]),k
    assert frozen["config"]==adaptive["config"]=={**original["config"],"training_games":END,"training_softmin_temperature":TAU}
    for arm,payload in zip(ARMS,(frozen,adaptive)):
        state=payload["run_state"]
        old=original["run_state"]
        for k in old.keys()-{"archive_path","weights_root","refreshes","status"}:
            assert equal(state[k],old[k]),k
        assert [r["game"] for r in state["refreshes"]]==[2400,4800,7200]
        protocol=state["reward_stability"]
        assert select_weights(protocol,pool,{},START,TAU).by_id==weights.by_id
        synthetic={k:(-scores[k]+.1)/1.1 for k in pool}
        predicted=select_weights(protocol,pool,synthetic,START+400,TAU).by_id
        if arm=="frozen":
            assert vector_hash(predicted,pool)==vector_hash(weights.by_id,pool)
        else:
            assert predicted==MatchupWeights.from_scores(pool,synthetic,TAU).by_id and predicted!=weights.by_id
    del frozen,adaptive
    # Smoke both branches through the same public CLI. Reopen production copies only.
    for arm in ARMS:
        test=BASE/("smoke_"+arm)
        private_checkpoint(arm,test,body)
        cli(test,START+1,"first_game_"+arm)
    a,b=[_read_weights_only(BASE/("smoke_"+k)/"latest.pt") for k in ARMS]
    for k in ("online","target","optimizer","optimizer_steps","buffers","rngs","global_rng"):
        assert equal(a[k],b[k]),k
    for arm in ARMS:
        run=TrainingRun.resume(BASE/("smoke_"+arm)/"latest.pt",opponent_device="cuda")
        assert run._weights.by_id==weights.by_id and run.state["completed_games"]==START+1
        assert run.learner.optimizer_steps>original["optimizer_steps"]
        del run
    assert a["run_state"]["games"][-1]==b["run_state"]["games"][-1]
    # Check the very first update, independently of the identical first complete game.
    fa,ad=(TrainingRun.resume(BASE/k/"latest.pt",opponent_device="cuda") for k in ARMS)
    batches=[r.buffers.sample_array_batch(r._weights) for r in (fa,ad)]
    import numpy as np
    assert all(np.array_equal(getattr(batches[0],k),getattr(batches[1],k)) for k in batches[0].FIELD_NAMES)
    u,v=(r.learner.update(batch) for r,batch in zip((fa,ad),batches))
    assert u==v and u.step==275133 and equal(fa.learner.online.state_dict(),ad.learner.online.state_dict())
    assert equal(fa.learner.optimizer.state_dict(),ad.learner.optimizer.state_dict())
    assert all(load(BASE/arm/"metrics.json")["completed_games"]==START for arm in ARMS)
    assert digest(SOURCE/"latest.pt")==SOURCE_HASH
    save(BASE/"preflight.json",dict(first_update=u.step,first_update_loss=u.loss,first_smoke_game=a["run_state"]["games"][-1],
         starting_vector_hash=vector_hash(weights.by_id,pool),identical_starting_fields=["online","target","optimizer","buffers","rngs","global_rng"],
         config_changes={"training_games":[START,END],"training_softmin_temperature":[original["config"]["training_softmin_temperature"],TAU]},
         production_start=START,stop_per_arm=END,device=torch.cuda.get_device_name(),recovery_readbacks=2,real_smoke_games=2,
         prepared_checkpoint_sha256={arm:digest(BASE/arm/"latest.pt") for arm in ARMS}))
    print("Both real resumes, first update and first full game matched. Both production arms remain at 9,600.",flush=True)


if __name__=="__main__":
    main()
