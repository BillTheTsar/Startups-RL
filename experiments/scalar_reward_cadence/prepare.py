"""Stage private recoveries, then open all three through the real CLI for zero games."""
import shutil
import subprocess
from collections import Counter
from dataclasses import asdict
from random import Random
import sqlite3
from paths import *
from dashboard import refresh

def install():
    old = PREVIOUS/"runtime"
    original = read(ROOT/"results/training/m3_control_9600_to_50000/inputs.json")["runtime_hashes"]
    hashes = {k.replace("\\","/"):v for k,v in original.items()}
    hashes.update(read(PREVIOUS/"runtime.json")["changed"])
    for rel, expected in hashes.items():
        assert digest(old/rel)==expected, rel
        dest = RUNTIME/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old/rel, dest)
    # Keep all gameplay, reward and RNG code from the source runtime. Bound the two training segments.
    p = RUNTIME/"training/train.py"
    s = p.read_text(encoding="utf8")
    anchor = '        if type(limit) is not int or not self.state["completed_games"] <= limit <= self.config.training_games:'
    assert s.count(anchor)==1
    s = s.replace(anchor, '''        protocol = self.state.get("reward_stability", {}).get("settings", {})
        if "cadence" in protocol and limit > self.state["completed_games"]:
            from .cadence_guard import check_segment
            check_segment(protocol, self.state["completed_games"], limit, self.directory)
''' + anchor)
    p.write_text(s, encoding="utf8")
    shutil.copyfile(HERE/"cadence_guard.py", RUNTIME/"training/cadence_guard.py")
    # Reuse the prior checked per-table accounting without modifying the old experiment.
    checks = (HERE.parent/"scalar_reward_stability/outcomes.py").read_text(encoding="utf8")
    assert checks.count("from common import *")==1
    (RUNTIME/"cadence_checks.py").write_text(checks.replace("from common import *",
        "from paths import BASE, END, read as load, digest, fingerprint\nimport json\nEVAL_TAU = .1"),encoding="utf8")
    return {str(p.relative_to(RUNTIME)):digest(p) for p in RUNTIME.rglob("*.py")}

def schedules(cp, ids):
    from heldout_evaluation import balanced_plans
    from training.episodes import make_episode_plan
    def deck(seed):
        cards = [c for c in range(5,11) for _ in range(c)]
        Random(seed).shuffle(cards)
        return bytes(cards)
    reserved = set()
    specials = {}
    for name,seed in SEEDS.items():
        plans = [asdict(p) for p in balanced_plans(ids,"FOCAL",5000,seed)]
        deals = {deck(p["deck_seed"]) for p in plans}
        assert len(deals)==5000 and not reserved.intersection(deals)
        reserved.update(deals)
        counts = Counter(k for p in plans for k in p["model_ids"] if k!="FOCAL")
        assert set(counts)==set(ids) and max(counts.values())-min(counts.values())==1
        assert set(Counter(p["model_ids"].index("FOCAL") for p in plans).values())=={1250}
        specials[name] = dict(seed=seed,games=5000,sha256=fingerprint(plans))
    historical = set()
    for folder in (ROOT/"results/training",ROOT/"results/evaluation"):
        for path in folder.rglob("lineups.jsonl"):
            with path.open(encoding="utf8") as stream:
                historical.update(json.loads(line)["deck_seed"] for line in stream if line.strip())
    with sqlite3.connect((PARENT/"archive.sqlite3").as_uri()+"?mode=ro",uri=True) as db:
        seed_games = json.loads(db.execute("select document from seed_provenance").fetchone()[0])["attempts"]
    assert all(deck(s) not in reserved for s in historical)
    assert all(deck(p["deck_seed"]) not in reserved for p in seed_games)
    rng = Random()
    rng.setstate(cp["rngs"]["evaluation"])
    regular = {}
    for n in range(START+400,END+1,400):
        plans = []
        for _ in range(1000):
            p = asdict(make_episode_plan(rng, range(len(ids))))
            p["deck_seed"] += 2**66
            assert deck(p["deck_seed"]) not in reserved
            plans.append(p)
        regular[str(n)] = fingerprint(plans)
        old = ROOT/"results/training/m3_control_9600_to_50000/run/evaluation_plans"/f"{n}.json"
        assert regular[str(n)]==fingerprint(read(old))
    return dict(**specials, training_blocks=regular, historical_heldout_seeds_checked=len(historical),
                archive_deals_checked=len(seed_games))

def same(x,y):
    import torch
    if type(x)!=type(y): return False
    if isinstance(x,torch.Tensor): return x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict): return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,(tuple,list)): return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return x==y

def main():
    if (BASE/"launch.json").exists() or (BASE/"preflight.json").exists():
        raise SystemExit("Preparation already sealed")
    assert digest(PARENT/"latest.pt")==PARENT_HASH and digest(REFERENCE/"latest.pt")==REFERENCE_HASH
    assert digest(PARENT/"archive.sqlite3")==ARCHIVE_HASH
    hashes = install()
    import importlib
    importlib.invalidate_caches()
    import torch
    from training.checkpoints import _read_weights_only
    from training.reward_stability import select_weights
    torch.set_num_threads(1)
    assert torch.cuda.is_available() and "5080" in torch.cuda.get_device_name()
    assert shutil.disk_usage(BASE).free>5*1024**3
    cp = _read_weights_only(PARENT/"latest.pt")
    s = cp["run_state"]
    settings = s["reward_stability"]["settings"]
    ids = [r["model_id"] for r in s["opponents"]]
    c = cp["config"]
    assert cp["optimizer_steps"]==408100 and s["completed_games"]==s["last_evaluation_game"]==c["training_games"]==START
    assert len(ids)==len(set(ids))==51 and c["training_softmin_temperature"]==.2 and c["softmin_temperature"]==.1
    assert c["algorithm"]=="dqn" and c["evaluation_games"]==c["max_actions_per_game"]==1000
    assert c["opponent_pool_mode"]=="fixed" and c["promotion_threshold"]==1.5 and s["promoted_blocks"]==s["admissions"]==[]
    assert c["checkpoint_interval_games"]==c["evaluation_interval_games"]==400 and c["replay_refresh_interval_games"] is None
    assert settings["arm"]=="frozen" and settings["initial_weights"]==s["evaluations"][-1]["next_training_weights"]
    assert s["refresh_disabled"]["after_game"]==7200
    protocol = dict(source_sha256=PARENT_HASH,reference_sha256=REFERENCE_HASH,archive_sha256=ARCHIVE_HASH,
                    pool=ids,arms=list(ARMS),start=START,mid=MID,end=END,runtime=hashes,
                    **schedules(cp,ids))
    save(BASE/"protocol.json",protocol)
    starting = {}
    for arm in ARMS:
        d = BASE/arm
        d.mkdir(exist_ok=True)
        for name in ("best.pt","archive.sqlite3"):
            shutil.copyfile(PARENT/name,d/name)
        shutil.copytree(PARENT/"evaluation_plans",d/"evaluation_plans",dirs_exist_ok=True)
        p = _read_weights_only(PARENT/"latest.pt")
        st = p["run_state"]
        body = {**settings, "arm":"adaptive" if arm=="fast" else "frozen","start_game":START,
                "cadence":arm,"parent_hash":PARENT_HASH,"protocol_hash":fingerprint(protocol)}
        st["reward_stability"] = dict(settings=body,sha256=fingerprint(body))
        st.update(status="paused", archive_path=str(d/"archive.sqlite3"), weights_root=str(d/"weights"))
        for row in st["refreshes"]:
            row["archive_snapshot"]["archive_path"] = st["archive_path"]
        p["config"]["training_games"] = END
        torch.save(p,d/"latest.pt")
        del p
        with (d/"zero_game_readback.log").open("w",encoding="utf8") as log:
            subprocess.run(train_command(arm,START),cwd=RUNTIME,stdout=log,stderr=subprocess.STDOUT,check=True)
        got = _read_weights_only(d/"latest.pt")
        assert same(got["config"],{**cp["config"],"training_games":END})
        for k in ("online","target","optimizer","optimizer_steps","buffers","rngs","global_rng"):
            assert same(cp[k],got[k]),k
        state = got["run_state"]
        for k in s.keys()-{"reward_stability","status","archive_path","weights_root","refreshes"}:
            assert same(s[k],state[k]),k
        assert digest(d/"archive.sqlite3")==ARCHIVE_HASH and state["completed_games"]==START
        assert select_weights(state["reward_stability"],ids,{},START,.2).by_id==settings["initial_weights"]
        starting[arm] = digest(d/"latest.pt")
        del got
        refresh()
    save(BASE/"preflight.json",dict(prepared_utc=now(), source_sha256=PARENT_HASH, source_steps=408100,
        device=torch.cuda.get_device_name(),all_three_zero_game_cli_readbacks=True,
        identical=["online","target","optimizer","optimizer_steps","buffers","rngs","global_rng","historical_metrics"],
        config_changes={"training_games":[START,END]},starting_checkpoints=starting,
        initial_weights_sha256=fingerprint(settings["initial_weights"]),protocol_sha256=fingerprint(protocol)))
    refresh()
    print("Three independent CUDA recoveries verified at 14,400. No games run.",flush=True)

if __name__=="__main__":
    main()

