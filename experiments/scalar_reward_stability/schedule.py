"""Commit fresh calibration and test deals before looking at their outcomes."""
from collections import Counter
from dataclasses import asdict
from random import Random
import sqlite3
from common import *
from heldout_evaluation import balanced_plans
from training.checkpoints import _read_weights_only
from training.episodes import make_episode_plan


def whole_deck(seed):
    cards=[c for c in range(5,11) for _ in range(c)]
    Random(seed).shuffle(cards)
    return bytes(cards)


def build():
    assert digest(SOURCE/"latest.pt")==SOURCE_HASH and digest(SOURCE/"archive.sqlite3")==ARCHIVE_HASH
    checkpoint=_read_weights_only(SOURCE/"latest.pt")
    state=checkpoint["run_state"]
    assert state["completed_games"]==START and checkpoint["optimizer_steps"]==275132
    ids=[s["model_id"] for s in state["opponents"]]
    assert len(set(ids))==51
    seen_seeds=set()
    seen_decks=set()
    schedules={}
    for label,seed,n in (("calibration",CAL_SEED,CAL_N),("heldout",TEST_SEED,TEST_N)):
        plans=[asdict(p) for p in balanced_plans(ids,"FOCAL",n,seed)]
        seeds={p["deck_seed"] for p in plans}
        decks={whole_deck(s) for s in seeds}
        assert len(seeds)==len(decks)==n and seen_seeds.isdisjoint(seeds) and seen_decks.isdisjoint(decks)
        assert all(2**65 <= s < 2**65+2**64 for s in seeds)
        seen_seeds.update(seeds)
        seen_decks.update(decks)
        counts=Counter(k for p in plans for k in p["model_ids"] if k!="FOCAL")
        assert set(counts)==set(ids) and max(counts.values())-min(counts.values())==1
        assert set(Counter(p["model_ids"].index("FOCAL") for p in plans).values())=={n//4}
        schedules[label]=dict(seed=seed,games=n,sha256=fingerprint(plans),min_seats=min(counts.values()),
                              max_seats=max(counts.values()),tables_per_focal_seat=n//4)
    previous=set()
    for root in (ROOT/"results/evaluation",ROOT/"results/training"):
        for path in root.glob("**/lineups.jsonl"):
            previous.update(json.loads(line)["deck_seed"] for line in path.open(encoding="utf8") if line.strip())
    assert seen_seeds.isdisjoint(previous) and all(whole_deck(s) not in seen_decks for s in previous)
    with sqlite3.connect((SOURCE/"archive.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db:
        seed_plans=json.loads(db.execute("select document from seed_provenance").fetchone()[0])["attempts"]
    assert all(p["deck_seed"] not in seen_seeds and whole_deck(p["deck_seed"]) not in seen_decks for p in seed_plans)
    rng=Random()
    rng.setstate(checkpoint["rngs"]["evaluation"])
    training_blocks={}
    for game in range(START+400,END+1,400):
        plans=load(SCALAR/"run/evaluation_plans"/f"{game}.json")
        for actual in plans:
            plan=asdict(make_episode_plan(rng,list(range(51))))
            plan["deck_seed"]+=2**66
            assert json.loads(json.dumps(plan))==actual and whole_deck(plan["deck_seed"]) not in seen_decks
        training_blocks[str(game)]=fingerprint(plans)
    save(BASE/"protocol.json",dict(source_checkpoint=str(SOURCE/"latest.pt"),source_hash=SOURCE_HASH,
         archive_sha256=ARCHIVE_HASH,pool=ids,training_tau=TAU,evaluation_tau=EVAL_TAU,max_weight=.5,
         calibration=schedules["calibration"],heldout=schedules["heldout"],training_blocks=training_blocks,
         checked_historical_holdout_deals=len(previous),checked_archive_deals=len(seed_plans),training_seeds="64-bit",
         rule="frozen holds one vector; adaptive recomputes at games 10000 through 14400, latest evaluation only"))


if __name__=="__main__":
    build()
