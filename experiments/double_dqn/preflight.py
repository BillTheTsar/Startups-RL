"""Prepare one isolated recovery and prove its update, lineage and comparator."""
from paths import *
from checks import audit,verify_targets,same
from prepare import schedules
from dashboard import refresh
from dataclasses import asdict
from random import Random
import importlib
import shutil
import subprocess

def install():
    # Reuse the exact observer-enabled runtime that reproduced the earlier 19,200 control.
    previous=ROOT/"results/training/m3_replay_proportion_14400_19200"
    hashes=read(previous/"protocol.json")["runtime"]
    source=read(prior.BASE/"protocol.json")["runtime"]
    for rel,h in hashes.items():
        f=previous/"runtime"/rel
        assert digest(f)==h,rel
        dst=RUNTIME/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)
    observer=RUNTIME/"training/sampling.py"
    before=observer.read_text(encoding="utf8")
    marker='{"control":64, "challenger":16}[run.directory.name]'
    assert before.count(marker)==1
    observer.write_text(before.replace(marker,'{"double_dqn":64}[run.directory.name]'),encoding="utf8")
    for rel,h in source.items():
        if Path(rel).name not in ("train.py","replay.py"):
            assert digest(RUNTIME/rel)==h,rel
    importlib.invalidate_caches()
    return {str(f.relative_to(RUNTIME)):digest(f) for f in RUNTIME.rglob("*.py")}

def main():
    check_inputs()
    assert not (BASE/"launch.json").exists() and not (BASE/"preflight.json").exists()
    assert not (RUN/"sampling.jsonl").exists() and not OUT.exists() and shutil.disk_usage(ROOT).free>4*1024**3
    hashes=install()
    import torch
    from training import train
    from training.episodes import make_episode_plan
    from training.checkpoints import _read_weights_only as load
    assert Path(train.__file__).resolve().is_relative_to(RUNTIME)
    torch.set_num_threads(1)
    device=torch.cuda.get_device_name()
    assert "5080" in device
    parent=load(PARENT/"latest.pt")
    c=parent["config"]
    s=parent["run_state"]
    assert s["completed_games"]==s["last_evaluation_game"]==c["training_games"]==START and parent["optimizer_steps"]==408100
    assert c["algorithm"]=="dqn" and c["demo_batch_size"]==c["non_demo_batch_size"]==64
    assert c["promotion_threshold"]==1.5 and c["opponent_pool_mode"]=="fixed" and c["replay_refresh_interval_games"] is None
    assert c["max_actions_per_game"]==c["evaluation_games"]==1000 and c["checkpoint_interval_games"]==c["evaluation_interval_games"]==400
    assert c["training_softmin_temperature"]==.2 and c["softmin_temperature"]==.1
    weights=read(PREVIOUS/"initial_weights.json")["initial_weights"]
    assert s["reward_stability"]["settings"]["initial_weights"]==weights and s["reward_stability"]["settings"]["arm"]=="frozen"
    ids=[r["model_id"] for r in s["opponents"]]
    assert len(ids)==len(set(ids))==51
    schedules_new=schedules(parent,ids)
    old=read(prior.BASE/"protocol.json")
    assert old["training_blocks"]==schedules_new["training_blocks"] and old["source_sha256"]==PARENT_HASH
    assert old["pool"]==ids and read(prior.BASE/"preflight.json")["all_three_zero_game_cli_readbacks"]
    rng=Random()
    rng.setstate(parent["rngs"]["training"])
    plans=[asdict(make_episode_plan(rng,range(51))) for _ in range(END-START)]
    plan_hashes={str(g):fingerprint(plans[:g-START]) for g in (MID,END)}
    protocol=dict(start=START,mid=MID,end=END,source_sha256=PARENT_HASH,reference_sha256=REFERENCE_HASH,
       plain_sha256=PLAIN_HASH,archive_sha256=ARCHIVE_HASH,training_seed=c["seed"],initial_weights=weights,
       pool=ids,hard_rivals=HARD,attempt_plan_hashes=plan_hashes,config=dict(c,training_games=END,algorithm=ARM),
       training_changes={"algorithm":["dqn","double_dqn"]},runtime=hashes,device=device,torch_version=str(torch.__version__),
       primary="Double DQN minus plain DQN at 24000, held-out soft minimum",**schedules_new)
    save(BASE/"protocol.json",protocol)
    plain=load(PLAIN/"latest.pt")
    assert read(PLAIN/"receipt.json")["files"]["latest.pt"]==PLAIN_HASH
    assert digest(PLAIN/"archive.sqlite3")==ARCHIVE_HASH
    comparator=audit(plain,parent,prior.BASE/"fixed",END,"dqn")
    comparator.update(sha256=PLAIN_HASH,source_sha256=old["source_sha256"],same_regular_schedules=True,
        comparator_settings_difference=["algorithm"],metadata_only=["archive and weights paths","cadence experiment identifiers","frozen protocol start marker"],
        previous_midpoint_reproduction=read(ROOT/"results/training/m3_replay_proportion_14400_19200/control/verification.json")["earlier_control_parity"])
    assert all(comparator["previous_midpoint_reproduction"].values())
    save(BASE/"comparator.json",comparator)
    print("Saved plain-DQN endpoint verified",comparator,flush=True)
    del plain
    RUN.mkdir(exist_ok=True)
    for name in ("archive.sqlite3","best.pt"):
        shutil.copyfile(PARENT/name,RUN/name)
    shutil.copytree(PARENT/"evaluation_plans",RUN/"evaluation_plans",dirs_exist_ok=True)
    obj=load(PARENT/"latest.pt")
    obj["config"].update(training_games=END,algorithm=ARM)
    st=obj["run_state"]
    st.update(status="paused",archive_path=str(RUN/"archive.sqlite3"),weights_root=str(RUN/"weights"))
    for row in st["refreshes"]:
        row["archive_snapshot"]["archive_path"]=st["archive_path"]
    torch.save(obj,RUN/"latest.pt")
    del obj
    with (RUN/"zero_game_readback.log").open("w",encoding="utf8") as log:
        subprocess.run(train_command(START),cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert "algorithm=double_dqn" in (RUN/"zero_game_readback.log").read_text(encoding="utf8")
    got=load(RUN/"latest.pt")
    assert got["config"]==protocol["config"] and not (RUN/"sampling.jsonl").exists()
    for k in ("online","target","optimizer","optimizer_steps","buffers","rngs","global_rng"):
        assert same(got[k],parent[k]),k
    for k in s.keys()-{"status","weights_root","archive_path","refreshes"}:
        assert same(s[k],got["run_state"][k]),k
    assert digest(RUN/"archive.sqlite3")==ARCHIVE_HASH
    del got,parent
    h=digest(RUN/"latest.pt")
    probe=verify_targets(RUN/"latest.pt")
    assert h==digest(RUN/"latest.pt") and not (RUN/"sampling.jsonl").exists()
    check_inputs()
    save(BASE/"preflight.json",dict(prepared_utc=now(),device=device,protocol_sha256=fingerprint(protocol),
         starting_checkpoint=h,zero_game_command=train_command(START),starting_games=START,starting_steps=408100,
         parent_equal=["online","target","optimizer","optimizer_steps","buffers","rngs","global_rng","history","fixed rewards"],
         cuda_update_probe=probe))
    refresh()
    print("Double DQN CLI readback and CUDA test passed",probe,flush=True)

if __name__=="__main__":
    main()
