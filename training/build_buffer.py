"""Build a fresh seed archive from whole, settled teacher games."""

import argparse
import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import file_digest
import json
from pathlib import Path
from random import Random

from evaluation import DEFAULT_MAX_ACTIONS
from players.rule_based.ranking_configs import create_ranking_player

from .dataset import TransitionDataset, save_dataset
from .episodes import collect_episode, create_episode
from .m3_archive import OUTPUT as M3_OUTPUT, m3_episode, prepare_m3


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "buffer_data" / "ranking_player_15.sqlite3"
DEFAULT_TRANSITIONS = 20_000


@dataclass(frozen=True)
class BuildProgress:
    """Settled games stored and discarded attempts, including every cap."""

    completed_games: int
    discarded_games: int
    demo_transitions: int
    non_demo_transitions: int
    capped_games: int = 0

    @property
    def cap_rate(self) -> float:
        attempts = self.completed_games + self.discarded_games
        return self.capped_games / attempts if attempts else 0.0

    @property
    def total_transitions(self) -> int:
        return self.demo_transitions + self.non_demo_transitions


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


async def build_dataset(
    output: str | Path | None = None, *, target_transitions: int = DEFAULT_TRANSITIONS,
    seed: int | None = None, max_actions: int | None = None,
    max_discarded_games: int = 100,
    on_progress: Callable[[BuildProgress], None] | None = None,
    m3_v1: bool = False,
) -> BuildProgress:
    """Collect whole games until at least the target, then save the two partitions.

    Store outright wins in demo and all other settled games in non_demo.
    Preserve capped moves separately, including if the discard limit is reached.
    The M3 preset pins its pool, seed namespace and provenance.
    """
    if max_actions is None:
        max_actions = 1000 if m3_v1 else DEFAULT_MAX_ACTIONS
    if m3_v1 and seed is None:
        seed = 42
    _positive(target_transitions, "target_transitions")
    _positive(max_actions, "max_actions")
    _positive(max_discarded_games, "max_discarded_games")
    if on_progress is not None and not callable(on_progress):
        raise ValueError("on_progress must be callable or None")
    output = Path(output) if output is not None else (M3_OUTPUT if m3_v1 else DEFAULT_OUTPUT)
    traces = output.with_name(output.name + ".caps")
    checksum = output.with_name(output.name + ".sha256")
    for path in (output, traces, checksum) if m3_v1 else (output, traces):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    if m3_v1 and max_actions != 1000:
        raise ValueError("M3 v1 requires a 1,000-action limit")
    provenance = None
    if m3_v1:
        teacher, opponents, provenance = prepare_m3(seed)
        provenance.update(max_actions=max_actions, minimum_transitions=target_transitions,
                          max_discarded_games=max_discarded_games, cap_policy="discard_unsettled_v1")
    dataset = TransitionDataset()
    rng = Random(seed)
    completed = discarded = capped = 0

    def focal_factory(player_id, *, seed):
        return create_ranking_player(player_id, "RankingPlayer15", seed=seed)

    while len(dataset) < target_transitions:
        episode = m3_episode(rng, teacher, opponents) if m3_v1 else create_episode(focal_factory, rng=rng)
        result = await collect_episode(episode, max_actions=max_actions)
        capped += int(result.capped)
        partition = None
        if result.capped or not result.transitions:
            discarded += 1
            if result.cap_trace is not None:
                traces.mkdir(parents=True, exist_ok=capped > 1)
                with (traces / f"attempt_{completed + discarded}.json").open("x", encoding="utf-8") as stream:
                    json.dump(result.cap_trace, stream)
        else:
            partition = "demo" if result.outcome.outright_win else "non_demo"
            dataset.add_episode(result.transitions, partition=partition)
            completed += 1
        progress = BuildProgress(completed, discarded, len(dataset.demo), len(dataset.non_demo), capped)
        if provenance is not None:
            provenance["attempts"].append({**asdict(episode.plan), "capped": result.capped,
                                           "partition": partition,
                                           "transitions": len(result.transitions), "actions": result.action_count})
        if on_progress is not None:
            on_progress(progress)
        if discarded >= max_discarded_games:
            raise RuntimeError(f"Discarded {discarded} unfinished or empty games; no dataset was written")

    if provenance is not None:
        provenance.update(counts=asdict(progress), cap_rate=progress.cap_rate)
    save_dataset(output, dataset, provenance=provenance)
    if m3_v1:
        with output.open("rb") as db:
            digest = file_digest(db, "sha256").hexdigest()
        with checksum.open("x", encoding="utf-8") as stream:
            stream.write(f"{digest}  {output.name}\n")
    return progress


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options, print occasional progress, and report the saved totals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("ranking15", "m3-v1"), default="ranking15")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transitions", type=int, default=DEFAULT_TRANSITIONS,
                        help="minimum transitions; keep the final game in full (default: 20000)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("--max-discarded-games", type=int, default=100,
                        help="abort after this many unfinished or empty games (default: 100)")
    args = parser.parse_args(argv)
    m3 = args.preset == "m3-v1"
    args.output = args.output or (M3_OUTPUT if m3 else DEFAULT_OUTPUT)
    if args.max_actions is None:
        args.max_actions = 1000 if m3 else DEFAULT_MAX_ACTIONS
    if m3 and args.seed is None:
        args.seed = 42
    last_discarded = 0

    def report(progress: BuildProgress) -> None:
        nonlocal last_discarded
        if progress.completed_games % 25 == 0 or progress.discarded_games != last_discarded:
            print(f"{progress.completed_games} games, {progress.total_transitions} transitions "
                  f"({progress.demo_transitions} demo / {progress.non_demo_transitions} non_demo), "
                  f"{progress.capped_games} capped ({progress.cap_rate:.2%}), {progress.discarded_games} discarded", flush=True)
        last_discarded = progress.discarded_games

    try:
        progress = asyncio.run(build_dataset(
            args.output, target_transitions=args.transitions, seed=args.seed,
            max_actions=args.max_actions, max_discarded_games=args.max_discarded_games,
            on_progress=report, m3_v1=m3,
        ))
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Saved {progress.total_transitions} transitions from {progress.completed_games} games "
          f"to {args.output.resolve()}\n"
          f"demo: {progress.demo_transitions}; non_demo: {progress.non_demo_transitions}; "
          f"capped games: {progress.capped_games} ({progress.cap_rate:.2%}); "
          f"discarded games: {progress.discarded_games}", flush=True)


if __name__ == "__main__":
    main()
