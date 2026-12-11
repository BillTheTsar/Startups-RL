"""Translate settled scores into learning rewards and mark unfinished attempts."""

from collections.abc import Mapping
from dataclasses import dataclass

from evaluation import TIMEOUT_POINTS as TIMEOUT_REWARD, score_placements
from simulator import PlayerId


REWARD_SCHEME = "placement_points_with_timeout_v2"
SOFTMIN_REWARD_SCHEME = "softmin_head_to_head_v1"
OpponentOutcomes = tuple[tuple[str, int], ...]


def checked_outcomes(values) -> OpponentOutcomes:
    """Return the three seat comparisons as immutable, validated pairs."""
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError("a settled result requires three opponent outcomes")
    for pair in values:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not isinstance(pair[0], str) or not pair[0].strip()
                or type(pair[1]) is not int or pair[1] not in (-1, 0, 1)):
            raise ValueError("invalid opponent ID or head-to-head result")
    return tuple((key, result) for key, result in values)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Placement reward after settlement. An unfinished game has no reward."""

    reward: float | None
    outright_win: bool


def get_timeout_outcome() -> EpisodeOutcome:
    """A cutoff has no placement or winner."""
    return EpisodeOutcome(None, False)


def get_episode_outcome(scores: Mapping[PlayerId, int], player_id: PlayerId) -> EpisodeOutcome:
    """Award 1.5, 0.5, -0.5, -1.5, averaging occupied places for any ties.

    Require all four final balances keyed by seat ID. Tied first is not an
    outright win. Collection code separately decides demonstration eligibility;
    this function does not select a partition. Reuse the evaluation module's
    placement rules rather than introducing a second rule.
    """
    if type(player_id) is not int or player_id not in (1, 2, 3, 4):
        raise ValueError("player_id must be an integer from 1 through 4")
    if not isinstance(scores, Mapping) or (
        any(type(pid) is not int for pid in scores) or set(scores) != {1, 2, 3, 4}
    ):
        raise ValueError("scores must map all four seat IDs to their final balances")
    placement = score_placements(tuple(scores[pid] for pid in (1, 2, 3, 4)))[player_id - 1]
    return EpisodeOutcome(placement.points, placement.outright_win)
