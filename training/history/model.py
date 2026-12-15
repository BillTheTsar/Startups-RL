"""Sequence-to-action-value interface. Only the 332 state features enter the model."""
from copy import deepcopy
from math import isfinite

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from action_codec import ActionCodec
from players.neural.encoder import FlatObservationEncoder


class GRUValues(nn.Module):
    """One Q vector per causal prefix; snapshot control uses the same parameters."""
    def __init__(self, view):
        super().__init__()
        if view not in ("full", "snapshot"):
            raise ValueError("view must be full or snapshot")
        self.view = view
        self.gru = nn.GRU(FlatObservationEncoder.SIZE, 128, batch_first=True)
        self.head = nn.Linear(128, ActionCodec.ACTION_COUNT)

    def forward(self, prefixes):
        device = self.head.weight.device
        if self.view == "snapshot" or all(len(p) == 1 for p in prefixes):
            features = torch.stack([p[-1] for p in prefixes]).unsqueeze(1).to(device)
        else:
            lengths = [len(p) for p in prefixes]
            features = pack_padded_sequence(pad_sequence(prefixes, batch_first=True).to(device),
                                            lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(features)
        return self.head(hidden[-1])


@torch.no_grad()
def bootstrap(online, target, following, legal, algorithm):
    """All supplied rows are live; terminals never enter either next-prefix network."""
    if algorithm not in ("dqn", "double_dqn") or not legal.any(dim=1).all():
        raise ValueError("invalid algorithm or empty legal action set")
    values = target(following)
    selector = values if algorithm == "dqn" else online(following)
    ids = selector.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
    return values.gather(1, ids).flatten()


class Learner:
    def __init__(self, view, algorithm, seed, device):
        if algorithm not in ("dqn", "double_dqn"):
            raise ValueError("unknown target rule")
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.online = GRUValues(view).to(self.device)
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.target.gru.flatten_parameters()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=5e-5, weight_decay=2e-5)
        self.algorithm = algorithm
        self.steps = 0

    def update(self, rows):
        prefixes, actions, rewards, following, masks, live = [], [], [], [], [], []
        for tape, i in rows:
            prefixes.append(tape.prefix(i))
            actions.append(tape.actions[i])
            terminal = i+1 == len(tape.actions)
            rewards.append(tape.reward if terminal else 0.)
            if not terminal:
                live.append(len(actions)-1)
                following.append(tape.prefix(i+1))
                masks.append(tape.masks[i+1])
        labels = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        if live:
            legal = torch.stack(masks).to(self.device)
            labels[live] += bootstrap(self.online, self.target, following, legal, self.algorithm)
        if not torch.isfinite(labels).all():
            raise ValueError("nonfinite TD target")
        labels = labels.clamp(-1.5, 1.5)
        choices = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        q = self.online(prefixes).gather(1, choices).flatten()
        loss = nn.functional.mse_loss(q, labels)
        value = loss.item()
        if not isfinite(value):
            raise ValueError("nonfinite TD loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        if self.steps % 1000 == 0:
            with torch.no_grad():
                for dst, src in zip(self.target.parameters(), self.online.parameters(), strict=True):
                    dst.lerp_(src, .1)
        return value

