"""One continuous state vector per legally observed frame. No action tokens."""
from copy import deepcopy
from math import log

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from action_codec import ActionCodec
from players.neural.encoder import FlatObservationEncoder
from training.history.model import GRUValues, Learner
from training.history.runner import CAP

SEED = 2026121303
ARCHITECTURES = ("gru", "transformer")
Q_RULES = ("dqn", "double_dqn")
ALGORITHMS = (*Q_RULES, "a2c", "ppo")
JOBS = {f"{arch}_{rule}": (arch, rule) for arch in ARCHITECTURES for rule in ALGORITHMS}
WIDTH, HEADS, BLOCKS = 128, 4, 2


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH),
                                 nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.pre(x)).view(
            batch, length, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        x = x + self.output(attention.transpose(1, 2).reshape(batch, length, WIDTH))
        return x + self.ffn(x)


class Transformer(nn.Module):
    view = "full"

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(FlatObservationEncoder.SIZE, WIDTH)
        self.blocks = nn.Sequential(*(CausalBlock() for _ in range(BLOCKS)), nn.LayerNorm(WIDTH))
        self.head = nn.Linear(WIDTH, ActionCodec.ACTION_COUNT)
        angle = torch.arange(CAP + 1)[:, None] * torch.exp(
            torch.arange(0, WIDTH, 2) * (-log(10000.) / WIDTH))
        self.register_buffer("position", torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1))

    def sequence(self, states):
        if not 1 <= states.size(1) <= len(self.position):
            raise ValueError("history outside the full game bound")
        return self.blocks(self.input(states) + self.position[:states.size(1)])

    def forward(self, prefixes):
        return self.head(last_hidden(self, prefixes))


def sequence(model, states):
    return model.gru(states)[0] if isinstance(model, GRUValues) else model.sequence(states)


def last_hidden(model, prefixes):
    lengths = [len(p) for p in prefixes]
    if not lengths or min(lengths) < 1 or max(lengths) > CAP + 1:
        raise ValueError("empty or overlong prefix")
    # Padding is strictly to the right. Neither backbone can attend to a later position.
    device = model.head.weight.device
    states = (prefixes[0].unsqueeze(0) if len(prefixes) == 1
              else pad_sequence(prefixes, batch_first=True)).to(device)
    hidden = sequence(model, states)
    return hidden[torch.arange(len(lengths), device=device), torch.tensor(lengths, device=device) - 1]


class ActorCritic(nn.Module):
    view = "full"

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.value = nn.Linear(WIDTH, 1)

    def heads(self, hidden):
        return self.backbone.head(hidden), self.value(hidden).squeeze(-1)

    def forward(self, prefixes):
        # Greedy evaluation goes through the same TracePlayer as both Q rules.
        return self.backbone.head(last_hidden(self.backbone, prefixes))

    def act(self, prefix):
        return self.heads(last_hidden(self.backbone, [prefix]))

    def decisions(self, tapes):
        # One causal pass per tape. Exclude settlement and all frames past the last decision.
        states = pad_sequence([t.prefix(-1) for t in tapes], batch_first=True)
        hidden = sequence(self.backbone, states.to(self.value.weight.device))
        return self.heads(torch.cat([h[list(t.indices)] for h, t in zip(hidden, tapes, strict=True)]))


def network(job, device):
    arch, rule = JOBS[job]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        model = GRUValues("full") if arch == "gru" else Transformer()
        if rule not in Q_RULES:
            model = ActorCritic(model)
    return model.to(device)


class TransformerQ(Learner):
    """Use the original TD update, changing only the network and its frozen copy."""
    def __init__(self, job, device):
        arch, self.algorithm = JOBS[job]
        if arch != "transformer" or self.algorithm not in Q_RULES:
            raise ValueError("expected a Transformer Q job")
        self.device = torch.device(device)
        self.online = network(job, device)
        self.target = deepcopy(self.online).requires_grad_(False).eval()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=5e-5, weight_decay=2e-5)
        self.steps = 0


def q_learner(job, device):
    arch, rule = JOBS[job]
    return (Learner("full", rule, SEED, device) if arch == "gru" else TransformerQ(job, device))
