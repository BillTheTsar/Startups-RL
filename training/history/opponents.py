"""The shared training and benchmark roster. The 51 original rivals stay pinned."""
from functools import partial
from hashlib import sha256
from io import BytesIO
import json

import torch

from action_codec import ActionCodec
from players.catalogue import ModelSpec
from players.neural.encoder import FlatObservationEncoder
from .model import GRUValues
from .runner import ROOT, digest
from .traces import TracePlayer


HISTORICAL = "benchmark51"
CURRENT = "training54-v1"
MANIFEST = "configs/history_training_54_v1.json"
MANIFEST_SHA = "a3d7a1710d6d46cbea9638875f46bd47c1953b4a938ed7088df166ba5cd411b1"


def _controller(seat, *, seed, key, model):
    # Only the read-only network is shared. Each seat gets its own observation stream.
    player = TracePlayer(seat, model=model, seed=seed)
    player.name = key
    return player


def _frozen(key, record, device):
    path = ROOT / "players/neural/history_weights" / (key + ".pt")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Wrong inference weights for {key}")
    state = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
        raise ValueError(f"Invalid inference weights for {key}")
    view = record["arm"].rsplit("_", 1)[1]
    with torch.random.fork_rng(devices=[]):
        model = GRUValues(view)
    model.load_state_dict(state, strict=True)
    model.to(device).requires_grad_(False).eval()
    return ModelSpec(key, partial(_controller, key=key, model=model), "neural", record)


def select_roster(original, pool_name, device):
    """Extend only the verified base and preserve the exact registered order."""
    if pool_name == HISTORICAL:
        return original
    if pool_name != CURRENT:
        raise ValueError(f"Unknown history pool {pool_name}")
    spec = json.loads((ROOT / MANIFEST).read_bytes())
    if (digest(spec) != MANIFEST_SHA or spec["pool"] != CURRENT
            or spec["encoder"] != FlatObservationEncoder.metadata() or spec["codec"] != ActionCodec.VERSION
            or spec["model_ids"][:51] != [s.model_id for s in original]
            or set(spec["model_ids"][51:]) != set(spec["additions"]) or len(set(spec["model_ids"])) != 54):
        raise ValueError("History pool identity, encoder or action codec mismatch")
    extra = tuple(_frozen(key, spec["additions"][key], device) for key in spec["model_ids"][51:])
    return original + extra
