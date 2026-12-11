"""Run a seeded frozen-checkpoint evaluation and print its results as JSON."""

import argparse
import asyncio
from dataclasses import replace
from hashlib import sha256
import json
from random import Random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="recovery checkpoint with saved opponents")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games-per-worker", type=int, choices=(1, 2, 4), default=1,
                        help="concurrent frozen games per worker (default: 1; 2 and 4 require parallel CUDA)")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")

    import torch
    from evaluation_workers import parallel_device
    from training.checkpoints import read_inference_checkpoint
    from training.evaluation import evaluate_checkpoint
    from training.train import _restore_opponents

    ckpt = read_inference_checkpoint(args.checkpoint)
    if ckpt.kind != "recovery":
        parser.error("a recovery checkpoint with its saved opponent pool is required")
    config = replace(ckpt.config, evaluation_games=args.games)
    torch.set_num_threads(config.cpu_threads)
    device = parallel_device(config.evaluation_device)
    if args.games_per_worker > 1 and (device == "cpu" or config.evaluation_workers < 2):
        parser.error("multiple games per worker require a checkpoint configured for parallel CUDA evaluation")
    opponents = _restore_opponents(ckpt.metadata["opponents"], device=device)
    result = asyncio.run(evaluate_checkpoint(
        ckpt.online.to(device), config, rng=Random(args.seed), opponents=opponents,
        games_per_worker=args.games_per_worker,
    ))
    digest = sha256()
    for episode in result.episodes:
        digest.update(repr(episode).encode())
        digest.update(b"\n")
    print(json.dumps({
        "checkpoint_sha256": ckpt.source_sha256, "seed": args.seed, "device": device,
        "games_per_worker": args.games_per_worker, "workers_requested": config.evaluation_workers,
        "attempted": result.attempted_games, "capped": result.capped_games,
        "settled": result.attempted_games - result.capped_games,
        "actions": sum(e.action_count for e in result.episodes),
        "retained_transitions": sum(len(e.transitions) for e in result.episodes),
        "mean_reward": result.mean_reward, "softmin": result.softmin,
        "ordered_episodes_sha256": digest.hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
