"""Synchronous on-policy collection and fixed-target policy updates."""
from dataclasses import dataclass

import torch
from torch.distributions import Categorical
from torch.nn.utils import clip_grad_norm_

from training.episodes import collect_episode, episode_from_plan
from training.history.traces import Tape, TracePlayer
from .models import JOBS, network

ROLLOUT = 16
PPO_GAMES = 4
PPO_EPOCHS = 4
CLIP = .2
LAMBDA = .95
LR = 1e-4
ENTROPY = .01
VALUE = .5
GRAD_NORM = .5


def distribution(logits, legal):
    if logits.shape != legal.shape or not legal.any(-1).all() or not torch.isfinite(logits[legal]).all():
        raise ValueError("invalid legal action distribution")
    return Categorical(logits=logits.masked_fill(~legal, -torch.inf))


class SamplingPlayer(TracePlayer):
    def reset(self, seed=None):
        super().reset(seed)
        self.logp, self.values = [], []

    async def choose_action(self, observation, mask):
        self._validate_request(observation, mask)
        index = len(self.frames) - 1
        if self.last_view != observation or (self.indices and self.indices[-1] == index):
            raise ValueError("missing or repeated focal observation")
        with torch.inference_mode():
            logits, value = self.model.act(torch.stack(self.frames))
            legal = torch.tensor([mask], device=logits.device, dtype=torch.bool)
            policy = distribution(logits, legal)
            ids = [i for i, allowed in enumerate(mask) if allowed]
            # The focal seat has its own stream, seeded by the episode plan.
            action = self.rng.choices(ids, weights=policy.probs[0, ids].tolist(), k=1)[0]
            self.logp.append(policy.logits[0, action].item())
            self.values.append(value.item())
        self.indices.append(index)
        self.masks.append(mask)
        self.actions.append(self._validate_action_id(action, mask))
        return action


@dataclass(frozen=True)
class Trajectory:
    tape: Tape
    logp: tuple
    values: tuple


async def sample(plan, pool, model, weights, cap):
    def factory(seat, *, seed):
        return SamplingPlayer(seat, model=model, seed=seed)
    episode = episode_from_plan(factory, plan, pool)
    result = await collect_episode(episode, max_actions=cap)
    if result.capped:
        return result, None
    player = episode.players[plan.focal_id - 1]
    tape = player.settled_tape(result, weights)
    if tape is None:
        return result, None
    return result, Trajectory(tape, tuple(player.logp), tuple(player.values))


def advantages(trajectory):
    """Undiscounted terminal reward. Bootstrap only within this focal trajectory."""
    values = trajectory.values
    adv = [0.] * len(values)
    following = trajectory.tape.reward
    running = 0.
    for i in reversed(range(len(values))):
        running = following - values[i] + LAMBDA * running
        adv[i] = running
        following = values[i]
    return adv


def policy_loss(rule, logp, old, advantage):
    if rule == "a2c":
        return -(logp * advantage).mean()
    if rule != "ppo":
        raise ValueError("unknown actor rule")
    ratio = (logp - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()


class PolicyLearner:
    def __init__(self, job, device):
        self.algorithm = JOBS[job][1]
        if self.algorithm not in ("a2c", "ppo"):
            raise ValueError("expected a policy-gradient job")
        self.device = torch.device(device)
        self.online = network(job, device)
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=LR, weight_decay=2e-5)
        self.steps = 0

    def update(self, trajectories, rng):
        if not trajectories:
            raise ValueError("an on-policy update needs settled focal decisions")
        # Compute targets and normalize ONCE. PPO reuses this rollout only.
        def vector(rows):
            return torch.tensor(rows, device=self.device, dtype=torch.float32)
        adv = [vector(advantages(t)) for t in trajectories]
        targets = [a + vector(t.values) for a, t in zip(adv, trajectories, strict=True)]
        all_adv = torch.cat(adv)
        mean, scale = all_adv.mean(), all_adv.std(unbiased=False).clamp_min(1e-8)
        ids = list(range(len(trajectories)))
        ppo = self.algorithm == "ppo"
        batch = PPO_GAMES if ppo else len(ids)
        losses = []
        for _ in range(PPO_EPOCHS if ppo else 1):
            if ppo:
                rng.shuffle(ids)
            for offset in range(0, len(ids), batch):
                idx = ids[offset:offset + batch]
                tapes = [trajectories[i].tape for i in idx]
                logits, value = self.online.decisions(tapes)
                legal = torch.cat([t.masks for t in tapes]).to(self.device)
                actions = torch.tensor([a for t in tapes for a in t.actions], device=self.device)
                if not legal.gather(1, actions[:, None]).all():
                    raise ValueError("recorded illegal policy action")
                policy = distribution(logits, legal)
                logp = policy.log_prob(actions)
                old = vector([x for i in idx for x in trajectories[i].logp])
                normalized = (torch.cat([adv[i] for i in idx]) - mean) / scale
                surrogate = policy_loss(self.algorithm, logp, old, normalized)
                critic = (value - torch.cat([targets[i] for i in idx])).square().mean()
                loss = surrogate + VALUE * critic - ENTROPY * policy.entropy().mean()
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite actor-critic loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm_(self.online.parameters(), GRAD_NORM, error_if_nonfinite=True)
                self.optimizer.step()
                self.steps += 1
                losses.append(loss.item())
        return sum(losses) / len(losses)
