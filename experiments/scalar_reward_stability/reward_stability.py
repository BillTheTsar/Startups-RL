"""A self-contained, checkpointed scalar reward protocol for this comparison."""
from hashlib import sha256
import json
from math import isfinite

from .matchups import MatchupWeights


def protocol_digest(protocol):
    return sha256(json.dumps(protocol,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def select_weights(protocol, ids, latest, evaluation_game, temperature):
    body=protocol["settings"]
    if protocol_digest(body)!=protocol["sha256"] or body["arm"] not in ("frozen","adaptive"):
        raise ValueError("reward comparison settings failed their identity check")
    if (temperature!=body["temperature"] or tuple(ids)!=tuple(body["pool"]) or
            set(ids)!=set(body["initial_scores"]) or len(ids)!=len(set(ids)) or
            any(not isfinite(s) or not -1<=s<=1 for s in body["initial_scores"].values())):
        raise ValueError("reward comparison requires its calibrated pool, temperature and scores")
    initial=MatchupWeights.from_scores(ids,body["initial_scores"],temperature)
    if initial.by_id!=body["initial_weights"] or initial.unseen!=body["unseen"]:
        raise ValueError("saved initial vector disagrees with its matchup scores")
    if body["arm"]=="frozen" or evaluation_game<=body["start_game"]:
        return initial
    return MatchupWeights.from_scores(ids,latest,temperature)
