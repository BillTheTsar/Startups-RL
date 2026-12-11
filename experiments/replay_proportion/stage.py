"""Prepare two independent exact recoveries, then exercise their real CLI and samplers."""
import importlib
import shutil
import subprocess
from dataclasses import asdict
from random import Random
from paths import *
from dashboard import refresh
from prepare import schedules, same

def add_observer(path, anchor, text):
    original = path.read_text(encoding="utf8")
    assert original.count(anchor)==1
    path.write_text(original.replace(anchor,anchor+text),encoding="utf8")

def install():
    hashes = read(prior.BASE/"protocol.json")["runtime"]
    for rel, expected in hashes.items():
        src = prior.RUNTIME/rel
        assert digest(src)==expected, rel
        dst = RUNTIME/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst)
    shutil.copyfile(HERE/"sampling.py",RUNTIME/"training/sampling.py")
    add_observer(RUNTIME/"training/replay.py",
        "        non_demo = self.non_demo.sample_arrays(self.non_demo_batch_size, weights)\n",
        "        from .sampling import sampled\n        sampled(self, demo, non_demo)\n")
    add_observer(RUNTIME/"training/train.py",
        "                                       on_transition=update)\n",
        "        from .sampling import finish\n        finish(self, episode, result, len(losses))\n")
    importlib.invalidate_caches()
    return {str(f.relative_to(RUNTIME)):digest(f) for f in RUNTIME.rglob("*.py")}

def smoke(got, ids, arm):
    from training.replay import ReplayBuffers
    from training.reward_stability import select_weights
    from training.sampling import counts
    from training.batches import ArrayBatch
    import numpy as np
    # All sampling here uses disposable deserialisations, never the saved trainer RNG.
    replay = ReplayBuffers.from_state_dict(got["buffers"])
    twin = ReplayBuffers.from_state_dict(got["buffers"])
    weights = select_weights(got["run_state"]["reward_stability"],ids,{},START,.2)
    assert weights.by_id==read(PREVIOUS/"initial_weights.json")["initial_weights"]
    counts[:] = [0,0,0]
    for _ in range(3):
        batch = replay.sample_array_batch(weights)
        batch.validate()
        left = twin.demo.sample_arrays(ARMS[arm][0],weights)
        right = twin.non_demo.sample_arrays(ARMS[arm][1],weights)
        for field in ArrayBatch.FIELD_NAMES:
            assert np.array_equal(getattr(batch,field),np.concatenate([getattr(left,field),getattr(right,field)]))
    assert counts==[3,3*ARMS[arm][0],3*ARMS[arm][1]]
    return dict(batches=3,demo_rows=counts[1],recent_rows=counts[2],all_fields_match=True)

def main():
    check_inputs()
    assert not OUT.exists() and not (BASE/"launch.json").exists() and not (BASE/"preflight.json").exists()
    assert shutil.disk_usage(ROOT).free>3*1024**3
    hashes = install()
    import torch
    from training import train
    from training.checkpoints import _read_weights_only as load
    from training.episodes import make_episode_plan
    assert Path(train.__file__).resolve().is_relative_to(RUNTIME)
    torch.set_num_threads(1)
    device = torch.cuda.get_device_name()
    assert "5080" in device
    cp = load(PARENT/"latest.pt")
    c, s = cp["config"],cp["run_state"]
    assert cp["optimizer_steps"]==408100 and c["training_games"]==s["completed_games"]==s["last_evaluation_game"]==START
    assert c["algorithm"]=="dqn" and c["replay_refresh_interval_games"] is None and "comparison_id" in s
    assert c["promotion_threshold"]==1.5 and c["opponent_pool_mode"]=="fixed" and s["admissions"]==s["promoted_blocks"]==[]
    assert c["evaluation_games"]==c["max_actions_per_game"]==1000 and c["checkpoint_interval_games"]==c["evaluation_interval_games"]==400
    assert c["training_softmin_temperature"]==.2 and c["softmin_temperature"]==.1
    assert s["reward_stability"]["settings"]["arm"]=="frozen" and s["last_refresh_game"]==7200
    assert mix("control")=={k:c[k] for k in mix("control")}
    ids = [r["model_id"] for r in s["opponents"]]
    assert len(set(ids))==len(ids)==51 and set(HARD)<=set(ids)
    schedule = schedules(cp,ids)
    old = read(prior.BASE/"protocol.json")
    assert all(old["training_blocks"][k]==v for k,v in schedule["training_blocks"].items())
    rng = Random()
    rng.setstate(cp["rngs"]["training"])
    plans = [asdict(make_episode_plan(rng,range(len(ids)))) for _ in range(END-START)]
    protocol = dict(start=START,end=END,arms=ARMS,source_sha256=PARENT_HASH,reference_sha256=REFERENCE_HASH,
        archive_sha256=ARCHIVE_HASH,pool=ids,hard_rivals=HARD,runtime=hashes,training_seed=c["seed"],
        first_4800_attempts_sha256=fingerprint(plans),training_config=c,initial_attempt=s["attempted_games"],
        initial_steps=cp["optimizer_steps"],initial_weights=s["reward_stability"]["settings"]["initial_weights"],
        primary="challenger minus control held-out soft minimum",device=device,torch_version=str(torch.__version__),
        python=sys.version,git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),**schedule)
    save(BASE/"protocol.json",protocol)
    print("Pinned runtime and fresh held-out schedule",schedule["heldout"],flush=True)
    starts = {}
    for arm in ARMS:
        d = BASE/arm
        d.mkdir(exist_ok=True)
        assert not (d/"sampling.jsonl").exists()
        for name in ("archive.sqlite3","best.pt"):
            shutil.copyfile(PARENT/name,d/name)
        shutil.copytree(PARENT/"evaluation_plans",d/"evaluation_plans",dirs_exist_ok=True)
        obj = load(PARENT/"latest.pt")
        obj["config"].update(training_games=END,**mix(arm))
        obj["buffers"].update(mix(arm))
        st = obj["run_state"]
        st.update(status="paused", archive_path=str(d/"archive.sqlite3"), weights_root=str(d/"weights"))
        for row in st["refreshes"]:
            row["archive_snapshot"]["archive_path"]=st["archive_path"]
        torch.save(obj,d/"latest.pt")
        del obj
        with (d/"zero_game_readback.log").open("w",encoding="utf8") as log:
            subprocess.run(train_command(arm,START),cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True)
        got = load(d/"latest.pt")
        assert same(got["config"],dict(c,training_games=END,**mix(arm)))
        assert same(got["buffers"],dict(cp["buffers"],**mix(arm)))
        for key in ("online","target","optimizer","optimizer_steps","rngs","global_rng"):
            assert same(got[key],cp[key]),key
        for key in s.keys()-{"status","weights_root","archive_path","refreshes"}:
            assert same(got["run_state"][key],s[key]),key
        assert got["run_state"]["archive_path"]==str(d/"archive.sqlite3") and digest(d/"archive.sqlite3")==ARCHIVE_HASH
        assert not (d/"sampling.jsonl").exists()
        starts[arm] = dict(sha256=digest(d/"latest.pt"), sampler=smoke(got,ids,arm),mix=mix(arm))
        del got
        refresh()
        print(arm,starts[arm],flush=True)
    check_inputs()
    save(BASE/"preflight.json",dict(prepared_utc=now(),device=device,protocol_sha256=fingerprint(protocol),
        starting_checkpoints=starts,zero_game_cli_readbacks=True,parent_equality=["online","target","optimizer",
        "optimizer_steps","replay contents and RNGs","training/evaluation/global RNGs","history","frozen reward vector"],
        initial_games=START,training_started=False))
    print("Preflight passed",flush=True)

if __name__=="__main__":
    main()
