"""Scratch training with a pinned roster, fixed rewards and episode-local prefix replay."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import mean

import torch

from players.catalogue import load_pool, snapshot_pool
from players.neural.encoder import FlatObservationEncoder
from action_codec import ActionCodec
from training.episodes import collect_episode, episode_from_plan, make_episode_plan
from training.matchups import summarize_matchups

from .model import Learner
from .traces import Replay, TracePlayer

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "startups.full_history_dqn.v1"
TRACE_FORMAT = "startups.focal_traces.v1"
LIMIT = 24000
CAP = 1000
SEED = 2026121101
TEST_SEED = 202612112400
SOURCE_SHA = "ec779763be37078b0e77ccfc0226db68ef63e9d0c6151e0c378606db9504479a"


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def inputs(device, *, pool_name, for_training=True):
    """Select the roster explicitly, including for workers that bypass the CLI.

    Inspection and evaluation can use the historical objective to verify the
    source of a checkpoint without inventing rewards for newer opponents.
    """
    from .opponents import select_roster
    spec = json.loads((ROOT/"configs/history_frozen_14400.json").read_text())
    pool = load_pool(ROOT/"configs/training_pool_1_21.json",device=device)
    portable_roster = [{**r, "config": {k:v for k,v in r["config"].items() if k!="artifact_path"}}
                       for r in snapshot_pool(pool)]
    if digest(portable_roster)!="1a053e5ed92e37d02b4afa70c979296a298bab833cbf31575269757539bb466a":
        raise ValueError("rival configurations or inference weights differ from the parent roster")
    weights = spec["weights"]
    if (spec["source_sha256"] != SOURCE_SHA or spec["temperature"]!=.2 or
            [p.model_id for p in pool]!=list(weights) or len(weights)!=51
            or digest(weights)!="58aba261db6fa9a73c5c36213066996836dd14797a2aa69d37cdc12f272d40cb"):
        raise ValueError("history experiment requires the exact game-14400 objective and roster")
    pool = select_roster(pool, pool_name, device)
    if for_training:
        require_rewards(pool, weights)
    return pool, weights


def require_rewards(pool, weights):
    """Reject mismatches before any replay update, sampling or output creation."""
    ids = [rival.model_id for rival in pool]
    if ids != list(weights):
        missing = [key for key in ids if key not in weights]
        raise ValueError(f"Training requires the exact ordered roster and approved frozen rewards. "
                         f"Missing reward weights: {missing}. No substitute weights or smaller pool will be used.")


def atomic_checkpoint(path, data):
    temp = path.with_suffix(".pending")
    torch.save(data,temp)
    os.replace(temp,path)


def load(path, kind):
    with path.open("rb") as source:
        if source.read(16)==b"SQLite format 3\x00":
            raise ValueError("a SQLite transition archive has no complete focal prefixes; use a trace archive")
    data = torch.load(path,map_location="cpu",weights_only=True)
    if data.get("format")!=kind or data.get("encoder")!=FlatObservationEncoder.metadata() or data.get("codec")!=ActionCodec.VERSION:
        raise ValueError("incompatible archive/checkpoint; full focal traces are required")
    return data


def header(kind):
    return dict(format=kind,encoder=FlatObservationEncoder.metadata(),codec=ActionCodec.VERSION)


def plan_for(rng,pool,namespace):
    plan = make_episode_plan(rng,pool)
    return replace(plan,deck_seed=namespace+plan.deck_seed)


async def play(plan,pool,*,model=None,teacher=None,epsilon=0.,update=None,cap=CAP):
    def factory(seat,*,seed):
        scripted = teacher.create(seat,seed=seed) if teacher else None
        return TracePlayer(seat,model=model,teacher=scripted,epsilon=epsilon,seed=seed)
    episode = episode_from_plan(factory,plan,pool)
    result = await collect_episode(episode,max_actions=cap,on_transition=update)
    player = next(p for p in episode.players if p.player_id==episode.focal_player_id)
    return player,result


def metrics(results,ids):
    column = {k:i for i,k in enumerate(ids)}
    games = [[] if r.capped else [[column[k],v] for k,v in r.opponent_outcomes] for r in results]
    m = summarize_matchups(ids,games,.1)
    placements = [r.outcome.reward for r in results if not r.capped]
    return dict(attempts=len(results),settled=len(placements),caps=len(results)-len(placements),
                placement=mean(placements) if placements else None,softmin=m["softmin"],
                margin=m["scores"],counts=m["counts"])


def save_cap(directory, name, result):
    directory.mkdir(exist_ok=True, parents=True)
    temp = directory/(name+".pending")
    temp.write_text(json.dumps(result.cap_trace,allow_nan=False),encoding="utf8")
    os.replace(temp,directory/(name+".json"))


async def regular_evaluation(model,pool,game,n=1000,cap_directory=None):
    # A boundary-specific schedule is independent of training length, model and replay.
    rng = Random(f"history-v1-regular-{game}")
    results = []
    for index in range(n):
        _,r = await play(plan_for(rng,pool,1<<66),pool,model=model)
        if r.capped and cap_directory is not None:
            save_cap(cap_directory,f"evaluation_{game}_{index+1}",r)
        # Release the encoded transitions as each game finishes.
        results.append(replace(r,transitions=(),cap_trace=None))
    return dict(game=game,**metrics(results,[p.model_id for p in pool]))


class Run:
    def __init__(self,view,algorithm,seed,device,weights,seed_archive=None):
        self.learner = Learner(view,algorithm,seed,device)
        self.spec = dict(view=view,algorithm=algorithm,seed=seed,weights_sha256=digest(weights),
                         seed_archive=seed_archive,training_games=LIMIT)
        self.weights = weights
        self.training_rng = Random(seed)
        self.replay_rng = Random(f"history-v1-replay-{seed}")
        self.demo, self.non_demo = Replay(), Replay()
        self.games = self.attempts = 0
        self.consecutive_caps = 0
        self.evaluations = []
        self.last_loss = None

    def initialize_archive(self,path):
        data = load(path,TRACE_FORMAT)
        if data["weights_sha256"]!=self.spec["weights_sha256"] or data["pool"]!=list(self.weights):
            raise ValueError("trace archive has a different roster or objective")
        self.demo = Replay.unpack(data["demo"],self.weights)
        self.non_demo = Replay.unpack(data["non_demo"],self.weights)
        if min(len(self.demo.rows),len(self.non_demo.rows))<64:
            raise ValueError("the shared seed needs 64 decisions in each partition")

    async def one_attempt(self,pool,cap=CAP):
        require_rewards(pool, self.weights)
        # No burst is possible before epsilon reaches its minimum at 50,000.
        epsilon = .5 + (.01-.5)*min(1,self.games/50000)
        async def update(_):
            if self.spec["seed_archive"] is None:
                if len(self.non_demo.rows)<128: return
                batch = self.replay_rng.sample(self.non_demo.rows,128)
            else:
                batch = self.replay_rng.sample(self.demo.rows,64)+self.replay_rng.sample(self.non_demo.rows,64)
            self.last_loss = self.learner.update(batch)
        player,result = await play(plan_for(self.training_rng,pool,self.spec.get("deck_namespace",0)),pool,model=self.learner.online,
                                   epsilon=epsilon,update=update,cap=cap)
        self.attempts += 1
        if result.capped:
            self.consecutive_caps += 1
            return result
        self.consecutive_caps = 0
        self.non_demo.add(player.settled_tape(result,self.weights))
        self.games += 1
        return result

    def summary(self):
        return dict(spec=self.spec,settled=self.games,attempts=self.attempts,caps=self.attempts-self.games,
                    consecutive_caps=self.consecutive_caps,
                    updates=self.learner.steps,last_loss=self.last_loss,demo=len(self.demo.rows),
                    non_demo=len(self.non_demo.rows),evaluations=self.evaluations)

    def save(self,folder):
        l = self.learner
        atomic_checkpoint(folder/"latest.pt",dict(**header(FORMAT),metrics=self.summary(),
                          online=l.online.state_dict(),target=l.target.state_dict(),optimizer=l.optimizer.state_dict(),
                          training_rng=self.training_rng.getstate(),replay_rng=self.replay_rng.getstate(),
                          demo=self.demo.pack(),non_demo=self.non_demo.pack()))
        temp = folder/"metrics.pending"
        temp.write_text(json.dumps(self.summary(),indent=2,allow_nan=False)+"\n",encoding="utf8")
        os.replace(temp,folder/"metrics.json")

    @classmethod
    def restore(cls,path,device,weights):
        data = load(path,FORMAT)
        spec = data["metrics"]["spec"]
        out = cls(spec["view"],spec["algorithm"],spec["seed"],device,weights,spec["seed_archive"])
        out.restore_state(data)
        return out

    def restore_state(self,data):
        """Restore only into a run built from the independently expected specification."""
        m = data["metrics"]
        if self.spec != m["spec"] or any(data.get(k) != v for k,v in header(FORMAT).items()):
            raise ValueError("checkpoint protocol differs")
        l = self.learner
        l.online.load_state_dict(data["online"])
        l.target.load_state_dict(data["target"])
        l.optimizer.load_state_dict(data["optimizer"])
        l.steps = m["updates"]
        self.demo = Replay.unpack(data["demo"],self.weights)
        self.non_demo = Replay.unpack(data["non_demo"],self.weights)
        self.training_rng.setstate(data["training_rng"])
        self.replay_rng.setstate(data["replay_rng"])
        self.games,self.attempts,self.evaluations,self.last_loss = m["settled"],m["attempts"],m["evaluations"],m["last_loss"]
        self.consecutive_caps = m.get("consecutive_caps",0)

async def build_seed(path,pool,weights,minimum,seed):
    require_rewards(pool, weights)
    if path.exists() or minimum<1:
        raise ValueError("provide a new output file and a positive decision count")
    teacher = next(p for p in pool if p.model_id=="ThresholdPlayer2")
    demo,other = Replay(),Replay()
    rng = Random(seed)
    attempts = settled = total = 0
    while total<minimum or min(len(demo.rows),len(other.rows))<64:
        player,r = await play(plan_for(rng,pool,1<<67),pool,teacher=teacher)
        attempts += 1
        if r.capped:
            save_cap(path.parent/(path.name+".caps"),f"attempt_{attempts}",r)
            continue
        settled += 1
        tape = player.settled_tape(r,weights)
        (demo if r.outcome.outright_win else other).add(tape)
        total += len(player.actions)
    path.parent.mkdir(exist_ok=True,parents=True)
    atomic_checkpoint(path,dict(**header(TRACE_FORMAT),teacher=teacher.name,pool=list(weights),seed=seed,
                 weights_sha256=digest(weights),attempts=attempts,settled=settled,caps=attempts-settled,
                 total_decisions=total,demo=demo.pack(),non_demo=other.pack()))

