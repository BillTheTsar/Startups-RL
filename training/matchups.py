"""Head-to-head rewards and greedy evaluation statistics for four-player games."""

from dataclasses import dataclass
from math import exp, expm1, log1p

import numpy as np


@dataclass(frozen=True)
class MatchupWeights:
    by_id: dict[str, float]
    unseen: float

    @classmethod
    def from_scores(cls, pool, latest, temperature):
        scores = {key: latest.get(key, 0.0) for key in pool}
        lowest = min(scores.values())

        def weight(score):
            return 0.5 * exp(min(0.0, lowest - score) / temperature)

        return cls({key: weight(score) for key, score in scores.items()}, weight(0))

    def reward(self, outcomes):
        return sum(self.by_id.get(key, self.unseen) * value for key, value in outcomes)


def soft_minimum(scores, temperature):
    """Evaluate the log mean exponential relative to its largest exponent."""
    lowest = min(scores)
    offset = sum(expm1((lowest - s) / temperature) for s in scores) / len(scores)
    return lowest - temperature * log1p(offset)


def pooled_matchup_scores(newest_first, window):
    """Count each settled seat once across the newest valid evaluation blocks."""
    totals, counts = {}, {}
    used = 0
    for evaluation in newest_first:
        if not evaluation["valid"] or "matchups" not in evaluation:
            continue
        block = evaluation["matchups"]
        for table in block["games"]:
            for seat_index, outcome in table:
                rival = block["pool"][seat_index]
                totals[rival] = totals.get(rival, 0) + outcome
                counts[rival] = counts.get(rival, 0) + 1
        used += 1
        if used == window:
            break
    return {rival: total / counts[rival] for rival, total in totals.items()}


def evaluation_matchups(pool, episodes, temperature):
    """Store each settled game's three seats together for group resampling."""
    indices = {key: i for i, key in enumerate(pool)}
    games = []
    for episode in episodes:
        if episode.capped:
            games.append([])
        else:
            if episode.opponent_outcomes is None:
                raise ValueError("a settled evaluation requires three opponent outcomes")
            games.append([[indices[key], value] for key, value in episode.opponent_outcomes])
    return summarize_matchups(list(pool), games, temperature)


def summarize_matchups(pool, games, temperature):
    """Each duplicate seat counts as another encounter. Caps have no comparisons."""
    if not pool or len(set(pool)) != len(pool):
        raise ValueError("matchup pool must contain distinct opponents")
    totals = dict.fromkeys(pool, 0)
    counts = dict.fromkeys(pool, 0)
    for game in games:
        if not isinstance(game, list) or len(game) not in (0, 3):
            raise ValueError("invalid evaluation matchup seats")
        for index, value in game:
            if (type(index) is not int or not 0 <= index < len(pool)
                    or type(value) is not int or value not in (-1, 0, 1)):
                raise ValueError("invalid evaluation matchup outcome")
            key = pool[index]
            totals[key] += value
            counts[key] += 1
    scores = {key: totals[key] / n for key, n in counts.items() if n}
    metric = soft_minimum([scores.get(key, 0) for key in pool], temperature) if scores else None
    return {"pool": pool, "games": games, "counts": counts, "scores": scores, "softmin": metric}


def _group_estimates(group, temperature, rng, replicates):
    """Resample whole games within each frozen evaluation, preserving seat dependence."""
    ids = sorted({key for block in group for key in block["scores"]})
    if not ids:
        return None, None
    columns = {key: i for i, key in enumerate(ids)}
    counts = np.zeros((replicates + 1, len(ids)), dtype=np.int64)
    totals = np.zeros_like(counts)
    for block in group:
        games = block["games"]
        # One row per game, including a zero-count row for each timeout.
        n = len(games)
        indices = np.zeros((n, 3), dtype=np.intp)
        values = np.zeros((n, 3), dtype=np.int8)
        settled = np.array([bool(game) for game in games])
        for i, game in enumerate(games):
            for j, (seat, value) in enumerate(game):
                indices[i, j] = columns[block["pool"][seat]]
                values[i, j] = value
        for sample in range(replicates + 1):
            rows = np.arange(n) if sample == 0 else rng.integers(n, size=n)
            rows = rows[settled[rows]]
            seats = indices[rows].ravel()
            counts[sample] += np.bincount(seats, minlength=len(ids))
            totals[sample] += np.bincount(seats, weights=values[rows].ravel(),
                                          minlength=len(ids)).astype(np.int64)
    means = np.divide(totals, counts, out=np.zeros_like(totals, dtype=float), where=counts != 0)
    estimates = [soft_minimum(row.tolist(), temperature) for row in means]
    return estimates[0], np.asarray(estimates[1:])


def burst_decision(config, previous, current, *, seed):
    """One-sided percentile bootstrap bound on the newer minus older soft minimum."""
    rng = np.random.default_rng(seed)
    before, older = _group_estimates(previous, config.softmin_temperature, rng, 2000)
    after, newer = _group_estimates(current, config.softmin_temperature, rng, 2000)
    lower = None
    if older is not None and newer is not None:
        lower = float(np.quantile(newer - older, 1 - config.burst_confidence))
    return {"previous_softmin": before, "current_softmin": after, "lower_bound": lower,
            "confidence": config.burst_confidence, "triggered": lower is None or lower <= 0}


def training_epsilon(config, completed_games, burst_start):
    if config.epsilon_schedule == "burst_taper" and burst_start is not None:
        duration = config.evaluation_interval_games * config.burst_group_blocks
        remaining = max(0., 1 - (completed_games - burst_start) / duration)
        return config.epsilon_end + (config.burst_epsilon - config.epsilon_end) * remaining
    return config.epsilon_for_game(completed_games)
