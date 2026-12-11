"""Evaluate one frozen online checkpoint in fresh, non-training games.

Every attempt counts for cap reporting. The historical selection score includes
-1 for a cutoff. Only settled episodes supply experience for the caller to archive
or add to replay; it never writes files or performs optimizer updates.
"""

import asyncio
import pickle
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from random import Random

from players.neural.q_network import QNetwork
from players.catalogue import ModelSpec, opponent_id
from players.rule_based.registry import OpponentSpec, RULE_BASED_OPPONENTS

from .config import TrainingConfig
from .dataset import Partition
from .episodes import EpisodePlan, EpisodeResult, collect_episode, create_episode, episode_from_plan, make_episode_plan
from . import evaluation_worker
from .rewards import EpisodeOutcome, TIMEOUT_REWARD
from .matchups import evaluation_matchups
from .transitions import Transition


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Scores retained for admission recovery when trajectories are not archived.

    No episode data is needed to decide whether a frozen policy qualifies.
    The opponent manager validates these counts and recomputes the mean before
    using them. The runner also checks the saved model and opponent identities.
    """

    rewards: tuple[float, ...]
    attempted_games: int
    capped_games: int
    mean_reward: float | None
    capped_mask: tuple[bool, ...] | None = None
    softmin: float | None = None

    @property
    def valid(self) -> bool:
        # None denotes a legacy saved result where capped games had no reward.
        return self.attempted_games > 0 and len(self.rewards) == self.attempted_games and (
            self.capped_games == 0 if self.capped_mask is None else
            len(self.capped_mask) == self.attempted_games and sum(self.capped_mask) == self.capped_games
        )


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """One block's completed games and its eligibility for selection/promotion.

    episodes and rewards contain every game, including timeout endings, in
    attempted-game order. The rewards array holds historical evaluation points;
    a capped episode itself has no training reward or transitions.
    The threshold is captured from this block's
    configuration so partitioned_episodes uses the same qualification rule.
    """

    episodes: tuple[EpisodeResult, ...]
    rewards: tuple[float, ...]
    attempted_games: int
    capped_games: int
    mean_reward: float | None
    promotion_threshold: float
    matchups: dict | None = None
    promotion_softmin_threshold: float | None = None

    @property
    def softmin(self):
        return self.matchups["softmin"] if self.matchups else None

    @property
    def valid(self) -> bool:
        """Require one correctly classified result for every requested game."""
        return (
            self.attempted_games > 0
            and len(self.episodes) == len(self.rewards) == self.attempted_games
            and all(isinstance(episode, EpisodeResult) and isinstance(episode.outcome, EpisodeOutcome)
                    and type(episode.capped) is bool for episode in self.episodes)
            and sum(episode.capped for episode in self.episodes) == self.capped_games
            and all((episode.outcome.reward is None and reward == TIMEOUT_REWARD
                     and not episode.outcome.outright_win) if episode.capped
                    else type(episode.outcome.reward) in (int, float) and episode.outcome.reward == reward
                    for episode, reward in zip(self.episodes, self.rewards))
        )

    @property
    def qualifies(self) -> bool:
        """Require a valid block with mean strictly above its promotion threshold."""
        return self.valid and self.mean_reward is not None and self.mean_reward > self.promotion_threshold and (
            self.promotion_softmin_threshold is None or
            self.softmin is not None and self.softmin > self.promotion_softmin_threshold)

    def partitioned_episodes(self) -> tuple[tuple[Partition, tuple[Transition, ...]], ...]:
        """Return complete trajectories for a qualifying block, otherwise nothing.

        Only outright wins become demo. Tied first and every other outcome are
        non_demo. Keep both partitions' games in their original relative order;
        callers can append this sequence to live replay and the archive once.
        """
        if not self.qualifies:
            return ()
        return tuple(
            ("demo" if episode.outcome.outright_win else "non_demo", episode.transitions)
            for episode in self.episodes if not episode.capped and episode.transitions
        )


async def evaluate_checkpoint(
    online: QNetwork,
    config: TrainingConfig,
    *,
    rng: Random,
    opponents: Sequence[OpponentSpec | ModelSpec] = RULE_BASED_OPPONENTS,
    plans: Sequence[EpisodePlan] | None = None,
    games_per_worker: int = 1,
) -> EvaluationResult:
    """Freeze online once, then attempt exactly config.evaluation_games games.

    Validate arguments before cloning or consuming the supplied evaluation RNG.
    The independent copy retains the original dtype, enters evaluation
    mode and has gradients disabled/cleared. Original weights, modes, gradients
    and training RNGs are untouched. The original network may change while this
    coroutine awaits; all games still use the copy taken at the block's start.
    Serial evaluation retains the original devices. Parallel evaluation runs
    inference on evaluation_device and returns episodes in seed-draw order.

    Each fresh game uses a greedy NeuralPlayer (epsilon zero), independent
    uniform seat/starter choices and three opponent draws with replacement.
    Reuse create_episode and collect_episode without a training callback.
    Advance only the supplied evaluation RNG and fresh game/controller RNGs.

    Record focal trajectories for settled games and diagnostic moves for caps. Caps count
    toward the mean, not as replacement attempts or invalid blocks. Actual
    failures or cancellation propagate. No replay, optimizer, target network, checkpoint,
    archive, or training counter is owned or modified here.
    """
    if not isinstance(online, QNetwork):
        raise ValueError("online must be a QNetwork")
    if not isinstance(config, TrainingConfig):
        raise ValueError("config must be a TrainingConfig")
    if not isinstance(rng, Random):
        raise ValueError("rng must be an evaluation Random instance")
    try:
        opponents = tuple(opponents)
    except TypeError as error:
        raise ValueError("opponents must be a nonempty sequence of OpponentSpec or ModelSpec entries") from error
    if not opponents or any(not isinstance(opponent, (OpponentSpec, ModelSpec)) for opponent in opponents):
        raise ValueError("opponents must be a nonempty sequence of OpponentSpec or ModelSpec entries")
    if plans is not None and len(plans) != config.evaluation_games:
        raise ValueError("one evaluation plan is required for every requested game")

    if type(games_per_worker) is not int or games_per_worker not in (1, 2, 4):
        raise ValueError("games_per_worker must be 1, 2 or 4")
    if games_per_worker > 1 and config.evaluation_workers == 1:
        raise ValueError("concurrent games require parallel frozen evaluation")
    frozen = deepcopy(online).eval().requires_grad_(False)
    frozen.zero_grad(set_to_none=True)
    if config.evaluation_workers == 1:
        focal_factory = evaluation_worker.evaluation_player(frozen.predict)
        completed = []
        for i in range(config.evaluation_games):
            await asyncio.sleep(0)
            episode = (create_episode(focal_factory, rng=rng, opponents=opponents) if plans is None else
                       episode_from_plan(focal_factory, plans[i], opponents))
            completed.append(await collect_episode(episode, max_actions=config.max_actions_per_game))
    else:
        from evaluation_workers import pack_opponents, parallel_device, run_parallel

        completed = [None] * config.evaluation_games
        jobs = (enumerate(plans) if plans is not None else
                ((i, make_episode_plan(rng, opponents)) for i in range(config.evaluation_games)))

        def receive(job, future):
            completed[job[0]] = future.result()

        device = parallel_device(config.evaluation_device)
        networks = {}
        packed = pack_opponents(opponents, device, networks)
        if device == "cpu":
            network = pickle.dumps(frozen.cpu())
        else:
            networks[None] = frozen.to(device)
            network = None
        args = (packed, network, config.max_actions_per_game, config.cpu_threads)
        workers = min(config.evaluation_games, config.evaluation_workers)
        if games_per_worker == 1:
            await run_parallel(jobs, workers, evaluation_worker.initialize, args, receive, networks=networks)
        else:
            if not networks:
                raise ValueError("concurrent games require CUDA frozen evaluation")
            from evaluation_batching import run_groups
            await run_groups(jobs, workers, packed, config.max_actions_per_game,
                             completed, networks, games_per_worker)

    # Retain the historical selection metric. A cap contributes no learning reward.
    rewards = tuple(TIMEOUT_REWARD if ep.capped else ep.outcome.reward for ep in completed)
    capped = sum(episode.capped for episode in completed)
    return EvaluationResult(
        episodes=tuple(completed), rewards=rewards,
        attempted_games=config.evaluation_games, capped_games=capped,
        mean_reward=sum(rewards) / len(rewards) if rewards else None,
        promotion_threshold=config.promotion_threshold,
        matchups=evaluation_matchups(tuple(opponent_id(spec) for spec in opponents), completed,
                                     config.softmin_temperature) if config.tracks_matchups else None,
        promotion_softmin_threshold=config.promotion_softmin_threshold,
    )
