"""Store each settled focal observation stream once and sample individual decisions."""
from dataclasses import dataclass
from random import Random

import torch
from action_codec import ActionCodec
from players.base import Player
from players.neural.encoder import FlatObservationEncoder
from training.rewards import checked_outcomes


class TracePlayer(Player):
    """Observe exactly once per notification. Decisions only read the accumulated prefix."""
    kind = "neural"

    def __init__(self, seat, *, model=None, teacher=None, epsilon=0., seed=None):
        super().__init__(seat, "history focal")
        if (model is None) == (teacher is None) or not 0 <= epsilon <= 1:
            raise ValueError("provide one controller and a valid epsilon")
        self.model, self.teacher, self.epsilon = model, teacher, epsilon
        self.rng = Random(seed)
        self.reset()

    def reset(self, seed=None):
        self.frames, self.indices, self.actions, self.masks = [], [], [], []
        self.last_view = None
        if seed is not None:
            self.rng.seed(seed)
        if self.teacher is not None:
            self.teacher.reset(seed)

    def on_observation(self, observation):
        super().on_observation(observation)
        self.frames.append(torch.frombuffer(FlatObservationEncoder.encode(observation), dtype=torch.float32))
        self.last_view = observation
        if self.teacher is not None:
            self.teacher.on_observation(observation)

    async def choose_action(self, observation, mask):
        self._validate_request(observation, mask)
        if self.last_view != observation or (self.indices and self.indices[-1] == len(self.frames)-1):
            raise ValueError("decision needs exactly one current, previously delivered observation")
        legal = [i for i, ok in enumerate(mask) if ok]
        if self.teacher is not None:
            action = await self.teacher.choose_action(observation, mask)
        elif self.epsilon and self.rng.random() < self.epsilon:
            action = self.rng.choice(legal)
        else:
            with torch.inference_mode():
                prefix = torch.stack(self.frames if self.model.view == "full" else self.frames[-1:])
                values = self.model([prefix])[0, legal]
                if not torch.isfinite(values).all():
                    raise ValueError("nonfinite legal Q-value")
                action = legal[values.argmax().item()]
        action = self._validate_action_id(action, mask)
        self.indices.append(len(self.frames)-1)
        self.actions.append(action)
        self.masks.append(mask)
        return action

    def settled_tape(self, result, weights):
        if result.capped or result.game_result is None:
            raise ValueError("unfinished games cannot enter replay")
        if len(self.frames) != result.action_count+1 or self.last_view.phase != "finished":
            raise ValueError("incomplete focal observation stream")
        if not self.actions:
            return None
        outcomes = checked_outcomes(result.opponent_outcomes)
        return Tape(torch.stack(self.frames), tuple(self.indices), tuple(self.actions),
                    torch.tensor(self.masks, dtype=torch.bool), outcomes,
                    sum(weights[key]*sign for key, sign in outcomes))


@dataclass(eq=False)
class Tape:
    frames: torch.Tensor
    indices: tuple
    actions: tuple
    masks: torch.Tensor
    outcomes: tuple
    reward: float

    def prefix(self, decision):
        return self.frames[:self.indices[decision]+1]

    def pack(self):
        return vars(self).copy()

    @classmethod
    def unpack(cls, data, weights):
        t = cls(**data)
        n = len(t.actions)
        if (t.frames.dtype != torch.float32 or t.frames.ndim != 2 or t.frames.shape[1] != FlatObservationEncoder.SIZE
                or not torch.isfinite(t.frames).all() or not n or len(t.indices)!=n
                or any(type(i) is not int for i in t.indices) or tuple(sorted(set(t.indices)))!=tuple(t.indices)
                or t.indices[0]<0 or t.indices[-1]>=len(t.frames)-1
                or t.masks.dtype!=torch.bool or t.masks.shape!=(n, ActionCodec.ACTION_COUNT)
                or any(type(a) is not int or not 0<=a<ActionCodec.ACTION_COUNT for a in t.actions)
                or not t.masks[range(n),list(t.actions)].all()):
            raise ValueError("invalid sequence replay tape")
        if sum(weights[k]*v for k,v in checked_outcomes(t.outcomes)) != t.reward:
            raise ValueError("terminal reward disagrees with the frozen rival weights")
        layout = FlatObservationEncoder.SLICES
        phases = t.frames[:, layout["phase"]].argmax(1)
        active = t.frames[:, layout["active_player"]].argmax(1)
        focal_indices = (active == 1).nonzero().flatten().tolist()
        if (t.frames[0,layout["deck_size"]].item()!=1.0 or phases[-1].item()!=2
                or not torch.equal(phases[:-1],torch.arange(len(phases)-1)%2)
                or active[-1].item()!=0 or focal_indices!=list(t.indices)):
            raise ValueError("frames must cover setup through settlement and every focal decision")
        return t


class Replay:
    """FIFO capacity and uniform sampling measured in decisions, independent of episode length."""
    def __init__(self, capacity=40000):
        self.capacity = capacity
        self.rows = []
        self.cursor = 0

    def add(self, tape):
        if tape is None:
            return
        for i in range(len(tape.actions)):
            if len(self.rows)<self.capacity:
                self.rows.append((tape,i))
            else:
                self.rows[self.cursor] = (tape,i)
            self.cursor = (self.cursor+1)%self.capacity

    def pack(self):
        tapes = list(dict.fromkeys(t for t,_ in self.rows))
        lookup = {t:i for i,t in enumerate(tapes)}
        return dict(capacity=self.capacity, cursor=self.cursor,tapes=[t.pack() for t in tapes],
                    rows=[(lookup[t],i) for t,i in self.rows])

    @classmethod
    def unpack(cls, data, weights):
        out = cls(data["capacity"])
        ts = [Tape.unpack(t,weights) for t in data["tapes"]]
        rows = data["rows"]
        if (out.capacity<=0 or len(rows)>out.capacity or not 0<=data["cursor"]<out.capacity
                or (len(rows)<out.capacity and data["cursor"]!=len(rows))
                or any(not 0<=j<len(ts) or not 0<=i<len(ts[j].actions) for j,i in rows)):
            raise ValueError("invalid replay references")
        out.rows = [(ts[j],i) for j,i in rows]
        out.cursor = data["cursor"]
        return out

