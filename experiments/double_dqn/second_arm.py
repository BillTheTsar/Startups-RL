"""The 16/112 Double DQN fork. Never write to the running 64/64 arm."""
from paths import *
import shutil
import subprocess
from dataclasses import asdict
from random import Random
from math import isclose
from tempfile import mkdtemp

SECOND=BASE/"recent_112"
D16=SECOND/"challenger"
RT16=SECOND/"runtime"
LABEL="double_16_112_24000"
BOTH={**POLICIES,LABEL:SECOND/"milestones"/str(END)}
COMBINED=BASE/"combined_dashboard.json"
sys.path.insert(0,str(RT16))

def command(stop):
    assert stop in (START,MID,END)
    return [sys.executable,"-B","-u","-m","training.train","--resume",str(D16/"latest.pt"),
            "--opponent-device","cuda","--until-games",str(stop)]

def compare_start(new,src):
    from prepare import same
    assert new["config"]==dict(src["config"],algorithm=ARM,training_games=END,demo_batch_size=16,non_demo_batch_size=112)
    assert same(new["buffers"],dict(src["buffers"],demo_batch_size=16,non_demo_batch_size=112))
    for k in ("online","target","optimizer","optimizer_steps","rngs","global_rng"):
        assert same(new[k],src[k]),k
    for k in src["run_state"].keys()-{"status","archive_path","weights_root","refreshes"}:
        assert same(new["run_state"][k],src["run_state"][k]),k
    assert new["run_state"]["archive_path"]==str(D16/"archive.sqlite3")
    assert digest(D16/"archive.sqlite3")==ARCHIVE_HASH

def prepare_second():
    check_inputs()
    assert not (SECOND/"queue.json").exists() and not (D16/"sampling.jsonl").exists()
    assert not (SECOND/"protocol.json").exists() and not (OUT/LABEL).exists()
    first=read(BASE/"protocol.json")
    assert read(BASE/"launch.json")["protocol_sha256"]==fingerprint(first)
    assert first["heldout"]["seed"]==SEEDS["heldout"] and first["config"]["algorithm"]==ARM
    # The previous 16/112 observer checks its directory name. No model or gameplay code changes.
    previous=ROOT/"results/training/m3_replay_proportion_14400_19200"
    hashes=read(previous/"protocol.json")["runtime"]
    for rel,h in hashes.items():
        src=previous/"runtime"/rel
        assert digest(src)==h
        if Path(rel).name!="sampling.py":
            assert first["runtime"][rel]==h
        dest=RT16/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    import importlib
    importlib.invalidate_caches()
    import torch
    from training import train
    from training.checkpoints import _read_weights_only as load
    from training.replay import ReplayBuffers
    from training.reward_stability import select_weights
    from training.sampling import counts
    assert Path(train.__file__).resolve().is_relative_to(RT16)
    torch.set_num_threads(1)
    D16.mkdir(exist_ok=True)
    for f in ("best.pt","archive.sqlite3"):
        shutil.copyfile(PARENT/f,D16/f)
    shutil.copytree(PARENT/"evaluation_plans",D16/"evaluation_plans",dirs_exist_ok=True)
    parent=load(PARENT/"latest.pt")
    obj=load(PARENT/"latest.pt")
    obj["config"].update(algorithm=ARM,training_games=END,demo_batch_size=16,non_demo_batch_size=112)
    obj["buffers"].update(demo_batch_size=16,non_demo_batch_size=112)
    s=obj["run_state"]
    s.update(status="paused",archive_path=str(D16/"archive.sqlite3"),weights_root=str(D16/"weights"))
    for r in s["refreshes"]:
        r["archive_snapshot"]["archive_path"]=s["archive_path"]
    torch.save(obj,D16/"latest.pt")
    del obj
    got=load(D16/"latest.pt")
    compare_start(got,parent)
    assert got["config"]==dict(first["config"],demo_batch_size=16,non_demo_batch_size=112)
    rb=ReplayBuffers.from_state_dict(got["buffers"])
    weights=select_weights(got["run_state"]["reward_stability"],first["pool"],{},START,.2)
    assert weights.by_id==first["initial_weights"]
    for i in range(3):
        batch=rb.sample_array_batch(weights)
        batch.validate()
        assert len(batch)==128
    assert counts==[3,48,336]
    save(SECOND/"protocol.json",dict(first,config=got["config"],runtime=hashes,
         primary="Double DQN 16 demo and 112 recent minus Double DQN 64 and 64 at 24000, soft minimum",
         training_changes={"versus_64_64":{"demo_batch_size":[64,16],"non_demo_batch_size":[64,112]}},
         policies=list(BOTH),first_protocol_sha256=fingerprint(first),
         initial_sha256=digest(D16/"latest.pt"),cpu_readback_utc=now(),sampler_rows=counts))
    print("Verified independent 14,400 clone and 16/112 source counts",flush=True)

def cuda_check():
    from training.checkpoints import _read_weights_only as load
    from checks import verify_targets
    import torch
    torch.set_num_threads(1)
    assert "5080" in torch.cuda.get_device_name()
    obj=load(D16/"latest.pt")
    compare_start(obj,load(PARENT/"latest.pt"))
    h=digest(D16/"latest.pt")
    probe=verify_targets(D16/"latest.pt")
    assert h==digest(D16/"latest.pt") and not (D16/"sampling.jsonl").exists()
    assert "algorithm=double_dqn" in Path(read(SECOND/"readback_log.json")["log"]).read_text(encoding="utf8")
    save(SECOND/"preflight.json",dict(utc=now(),sha256=h,zero_game_command=command(START),
         probe=probe,optimizer_steps=obj["optimizer_steps"],demo_batch_size=16,non_demo_batch_size=112))
    print("CUDA entry point and disposable update verified",flush=True)

def retained(stop):
    folder=SECOND/"milestones"/str(stop)
    rec=read(folder/"receipt.json")
    assert rec["game"]==stop and rec["algorithm"]==ARM and rec["rows_per_update"]==[16,112]
    assert all(digest(folder/name)==h for name,h in rec["files"].items())
    return rec

def retain(stop):
    import torch
    from training.checkpoints import _read_weights_only as load
    from training.episodes import make_episode_plan
    torch.set_num_threads(1)
    check_inputs()
    src=load(PARENT/"latest.pt")
    cp=load(D16/"latest.pt")
    s=cp["run_state"]
    p=read(SECOND/"protocol.json")
    assert cp["config"]==p["config"] and s["completed_games"]==s["last_evaluation_game"]==stop
    assert s["status"]==("complete" if stop==END else "paused") and s["admissions"]==s["promoted_blocks"]==[]
    assert s["last_refresh_game"]==7200 and digest(D16/"archive.sqlite3")==ARCHIVE_HASH
    assert s["opponents"]==src["run_state"]["opponents"] and s["reward_stability"]==src["run_state"]["reward_stability"]
    assert s["games"][:START]==src["run_state"]["games"] and s["evaluations"][:START//400]==src["run_state"]["evaluations"]
    assert cp["buffers"]["demo"]["states"]==src["buffers"]["demo"]["states"]
    assert [cp["buffers"][k] for k in ("demo_batch_size","non_demo_batch_size")]==[16,112]
    blocks=s["evaluations"][START//400:]
    assert [b["game"] for b in blocks]==list(range(START+400,stop+1,400))
    for b in blocks:
        assert b["attempted_games"]==1000 and b["q_monitor"]["algorithm"]==ARM
        assert not b["promoted"] and not b["admission"]["added"] and b["next_training_weights"]==p["initial_weights"]
        assert fingerprint(read(D16/"evaluation_plans"/f'{b["game"]}.json'))==p["training_blocks"][str(b["game"])]
    def attempts(folder):
        return {r["attempt"]:r for r in map(json.loads,(folder/"sampling.jsonl").read_bytes().splitlines())}
    first,observed=attempts(RUN),attempts(D16)
    games={g["attempt"]:g for g in s["games"][START:]}
    caps={g["attempt"]:g for g in s["discarded_attempts"] if g["attempt"]>START}
    rng=Random()
    rng.setstate(src["rngs"]["training"])
    plans=[]
    steps=src["optimizer_steps"]
    for i in range(src["run_state"]["attempted_games"]+1,s["attempted_games"]+1):
        r=observed[i]
        plan=asdict(make_episode_plan(rng,range(51)))
        plans.append(plan)
        assert fingerprint(plan)==fingerprint(r["plan"]) and (i not in first or r["plan"]==first[i]["plan"])
        g=caps[i] if i in caps else games[i]
        n=g["updates"]
        steps+=n
        assert (r["demo_rows"],r["recent_rows"],r["updates"],r["optimizer_steps"])==(16*n,112*n,n,steps)
        assert r["capped"]==(i in caps)
        if i in caps:
            assert read(D16/"cap_traces"/f"training_{i}.json")["deck_seed"]==plan["deck_seed"]
            continue
        assert n==g["transitions"] and g["optimizer_steps"]==steps
        seats=g["reward_outcomes"]
        assert [k for k,v in seats]==[p["pool"][j] for j in plan["opponent_indices"]]
        assert isclose(g["reward"],sum(p["initial_weights"][k]*v for k,v in seats),abs_tol=1e-13)
        assert isclose(g["epsilon"],.5+(.01-.5)*(g["game"]-1)/50000,abs_tol=1e-12)
    assert len(games)==stop-START and cp["rngs"]["training"]==rng.getstate() and cp["optimizer_steps"]==steps
    assert fingerprint(plans[:stop-START])==p["attempt_plan_hashes"][str(stop)]
    updates=steps-src["optimizer_steps"]
    dst=SECOND/"milestones"/str(stop)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(mkdtemp(prefix="retain_",dir=dst.parent))
    names=["latest.pt","best.pt","metrics.json","archive.sqlite3","sampling.jsonl"]
    for name in names:
        shutil.copyfile(D16/name,tmp/name)
        assert digest(D16/name)==digest(tmp/name)
    save(tmp/"receipt.json",dict(algorithm=ARM,game=stop,new_games=len(games),updates=updates,rows_per_update=[16,112],
        demo_rows=16*updates,recent_rows=112*updates,regular_evaluations=len(blocks),regular_caps=sum(b["capped_games"] for b in blocks),
        training_caps=len(caps),plans_sha256=fingerprint(plans),reward_checks=len(games),admissions=0,promotions=0,refreshes=0,
        original_path=str(D16),runtime=str(RT16),saved_utc=now(),files={name:digest(tmp/name) for name in names}))
    tmp.rename(dst)
    print(json.dumps(retained(stop)))

if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare_second()
    elif sys.argv[1]=="check":
        cuda_check()
    elif sys.argv[1] in ("19200","24000"):
        retain(int(sys.argv[1]))
    else:
        raise SystemExit("Expected prepare, check, 19200 or 24000")
