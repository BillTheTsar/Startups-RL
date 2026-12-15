"""Balanced held-out tables are independent of the reward weights used in training."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import file_digest
import json
import torch

from heldout_evaluation import balanced_plans, report
from players.neural.artifacts import neural_policy_id
from players.neural.base import NeuralPlayer
from players.neural.encoder import FlatObservationEncoder
from training.checkpoints import read_inference_checkpoint
from training.episodes import collect_episode, episode_from_plan, EpisodePlan

from .model import GRUValues
from .opponents import CURRENT, HISTORICAL, MANIFEST_SHA
from .runner import FORMAT, LIMIT, SOURCE_SHA, TEST_SEED, digest, load
from .traces import TracePlayer


def _seed(ids, smoke):
    return (2026121254 if len(ids) == 54 else TEST_SEED) + int(smoke)


def heldout_plans(ids, games, smoke=False):
    seed = _seed(ids, smoke)
    # Keep the archived 51 schedule and reserve separate final/smoke domains for 54.
    offset = 1 << ((75 if len(ids) == 54 else 68) + int(smoke))
    return [replace(p, deck_seed=offset + (p.deck_seed % (1 << 64)))
            for p in balanced_plans(ids, "FOCAL", games, seed)]


def schedule_check(ids):
    plans = heldout_plans(ids, 5000)
    seats = Counter(p.model_ids.index("FOCAL")+1 for p in plans)
    counts = Counter(k for p in plans for k in p.model_ids if k != "FOCAL")
    if (set(counts) != set(ids) or max(counts.values())-min(counts.values()) > 1
            or sorted(seats.values()) != [1250]*4 or len({p.deck_seed for p in plans}) != 5000):
        raise ValueError("Held-out schedule does not cover the selected roster evenly")
    return dict(planned_tables=len(plans), focal_seats=seats, rival_appearances=Counter(counts.values()),
                seed=_seed(ids, False), sha256=digest([asdict(p) for p in plans]))


def _registered_gru(pool, model):
    # A copied/re-serialized checkpoint can have a different file hash and still play itself.
    for spec in pool:
        if "checkpoint_sha256" in spec.config:
            rival = spec.create(1).model
            if rival.view == model.view and all(torch.equal(a, b) for a,b in
                    zip(rival.parameters(), model.parameters(), strict=True)):
                return spec.model_id
    return None


async def evaluate(path,folder,pool,weights,device,reference=False,smoke_games=None,
                   *, member=None, pool_name=HISTORICAL):
    ids = [p.model_id for p in pool]
    if len(ids) != {CURRENT: 54, HISTORICAL: 51}[pool_name]:
        raise ValueError("Evaluation pool size differs from the selected roster")
    checksum = None
    if path is not None:
        with path.open("rb") as f:
            checksum = file_digest(f,"sha256").hexdigest()
    sampling = None
    if member is not None:
        if member not in ids or reference or path is not None:
            raise ValueError("Choose one focal member of the selected roster")
        spec = pool[ids.index(member)]
        factory = spec.create
        label = member
        checksum = spec.config.get("checkpoint_sha256")
    elif reference:
        if checksum!=SOURCE_SHA:
            raise ValueError("reference must be the exact frozen game-14400 checkpoint")
        model = read_inference_checkpoint(path).online.to(device).eval()
        policy_id = neural_policy_id(model)
        member = policy_id if policy_id in ids else None
        def factory(pid,*,seed):
            return NeuralPlayer(pid,model.predict,FlatObservationEncoder(),seed=seed)
        label = "reference_14400"
    else:
        data = load(path,FORMAT)
        m = data["metrics"]
        if m["spec"]["weights_sha256"]!=digest(weights) or (smoke_games is None and m["settled"]!=LIMIT):
            raise ValueError("final evaluation requires a matching game-24000 endpoint")
        model = GRUValues(m["spec"]["view"]).to(device).requires_grad_(False).eval()
        model.load_state_dict(data["online"])
        member = _registered_gru(pool, model)
        del data
        def factory(pid,*,seed):
            return TracePlayer(pid,model=model,seed=seed)
        label = m["spec"]["algorithm"]+"_"+m["spec"]["view"]
        sampling = m["spec"]
    n = 5000 if smoke_games is None else smoke_games
    seed = _seed(ids, smoke_games is not None)
    if n<1: raise ValueError("evaluation requires at least one table")
    plans = heldout_plans(ids,n,smoke_games is not None)
    folder.mkdir(parents=True,exist_ok=False)
    extra = {}
    if pool_name == CURRENT or member is not None:
        extra.update(pool_name=pool_name, self_match_id=member, rival_denominator=len(ids)-int(member is not None))
    if pool_name == CURRENT:
        extra["roster_sha256"] = MANIFEST_SHA
    (folder/"manifest.json").write_text(json.dumps(dict(**extra,policy=label,checkpoint_sha256=checksum,
        schedule_sha256=digest([asdict(p) for p in plans]),seed=seed,attempts=n,pool=ids,
        smoke=smoke_games is not None,training_spec=sampling),indent=2),encoding="utf8")
    rows = await play_tables(folder, pool, factory, plans, member)
    if smoke_games is None:
        report(folder,plans,rows,"FOCAL",ids,ids,.1,seed,self_match=member,
               benchmark=pool_name if extra else None)
    return rows


async def play_tables(folder, pool, factory, plans, member=None):
    """Record exactly one result per preassigned table, including repeated seats and caps."""
    ids = [p.model_id for p in pool]
    rows = {}
    with (folder/"games.jsonl").open("x",encoding="utf8") as stream, (folder/"lineups.jsonl").open("x",encoding="utf8") as lineups:
        for p in plans:
            print(json.dumps(asdict(p)),file=lineups)
            seat = p.model_ids.index("FOCAL")+1
            rivals = tuple(ids.index(k) for k in p.model_ids if k!="FOCAL")
            plan = EpisodePlan(seat,p.starting_player_id,rivals,p.deck_seed,p.player_seeds)
            r = await collect_episode(episode_from_plan(factory,plan,pool),max_actions=1000)
            row = dict(game=p.game_number,capped=r.capped,actions=r.action_count,placement=r.outcome.reward,
                       comparisons=r.opponent_outcomes or [],final_scores=None if r.capped else
                       [v for _,v in sorted(r.game_result.scores)],winner_seats=[] if r.capped else list(r.game_result.winner_ids))
            rows[p.game_number] = row
            if member is not None:
                row["self_match_seats"] = [i for i,k in enumerate(p.model_ids,1) if k == member]
            if r.capped:
                row["moves"] = r.cap_trace["moves"]
            print(json.dumps(row),file=stream,flush=True)
    return rows

