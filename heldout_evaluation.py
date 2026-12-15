"""Evaluate one frozen recovery checkpoint against its own saved opponent pool."""

import argparse
import asyncio
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np
import torch

from evaluation import GamePlan, TIMEOUT_POINTS, _initialize_games, score_placements
from evaluation_workers import pack_opponents, run_parallel
from players.catalogue import restore_pool
from training.checkpoints import read_inference_checkpoint
from training.matchups import soft_minimum


def balanced_plans(ids, focal, games, seed):
    """Shuffle balanced seat totals together. The same rival may occupy two seats."""
    rng = Random(seed)
    def balanced(items, slots):
        repeats, extra = divmod(slots, len(items))
        bag = list(items) * repeats + rng.sample(items, extra)
        rng.shuffle(bag)
        return iter(bag)

    opponents = balanced(ids, games * 3)
    seats = balanced([1, 2, 3, 4], games)
    plans = []
    used = set()
    for number, seat in enumerate(seats, 1):
        lineup = tuple(focal if pos == seat else next(opponents) for pos in range(1, 5))
        game_seed = rng.getrandbits(128)
        setup = Random(game_seed)
        deck_seed = (1 << 65) + setup.getrandbits(64)
        if deck_seed in used:
            raise ValueError("repeated held-out deck seed")
        used.add(deck_seed)
        plans.append(GamePlan(number, game_seed, lineup, setup.randint(1, 4), deck_seed,
                              tuple(setup.getrandbits(64) for _ in range(4))))
    return plans


def json_file(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def game_row(record, focal):
    plan = record.plan
    seat = plan.model_ids.index(focal)
    row = {"game": plan.game_number, "actions": record.action_count, "capped": record.capped,
           "final_scores": None, "winner_seats": [], "placement": None, "comparisons": []}
    if record.capped:
        row.update(moves=record.moves, unsettled_balances=record.scores)
    else:
        own = record.scores[seat]
        row.update(final_scores=record.scores, placement=score_placements(record.scores)[seat].points,
                   winner_seats=[i for i, score in enumerate(record.scores, 1) if score == max(record.scores)],
                   comparisons=[(key, int(own > score) - int(own < score))
                                for key, score in zip(plan.model_ids, record.scores) if key != focal])
    return row


def report(directory, plans, rows, focal, ids, names, tau, seed, *, self_match=None, benchmark=None):
    """Keep all three seat outcomes together when quantifying uncertainty."""
    column = {key: i for i, key in enumerate(ids)}
    if self_match is not None and self_match not in column:
        raise ValueError("Self-match must identify a scheduled member")
    external = np.array([key != self_match for key in ids])
    rival_count = int(external.sum())
    n, k = len(plans), len(ids)
    scheduled = np.zeros((n, k), dtype=int)
    wins = np.zeros_like(scheduled)
    losses = np.zeros_like(scheduled)
    placement = np.zeros(n)
    capped = np.zeros(n, dtype=bool)
    seats = np.empty(n, dtype=int)
    for i, plan in enumerate(plans):
        row = rows[plan.game_number]
        seats[i] = plan.model_ids.index(focal) + 1
        for key in plan.model_ids:
            if key != focal:
                scheduled[i, column[key]] += 1
        capped[i] = row["capped"]
        if not capped[i]:
            placement[i] = row["placement"]
            for key, value in row["comparisons"]:
                wins[i, column[key]] += value == 1
                losses[i, column[key]] += value == -1
    observed = scheduled * (~capped[:, None])
    signed = wins - losses
    count = observed.sum(axis=0)
    total = scheduled.sum(axis=0)
    missing = total - count
    diff = signed.sum(axis=0)
    if np.any(count == 0):
        raise ValueError("insufficient settled coverage to estimate all rival margins")
    margins = diff / count
    worst, best = (diff - missing) / total, (diff + missing) / total
    # Independent deals conditional on scheduled tables. A game with m seats
    # of this rival can change the sum by up to 2*m, even with perfect dependence.
    lower = np.maximum(-1, worst - np.sqrt(2 * log(k / .05) * (scheduled**2).sum(axis=0)) / total)
    rng = np.random.default_rng(seed)
    groups = [np.where(seats == seat)[0] for seat in range(1, 5)]
    samples = []
    for _ in range(5000):
        idx = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        denom = observed[idx].sum(axis=0)
        if np.all(denom):
            samples.append((soft_minimum(signed[idx].sum(axis=0) / denom, tau),
                            placement[idx][~capped[idx]].mean()))
    intervals = np.quantile(samples, [.025, .975], axis=0).T.tolist()
    rivals = []
    for j, key in enumerate(ids):
        above, below = int(wins[:, j].sum()), int(losses[:, j].sum())
        rivals.append(dict(model_id=key, name=names[j], attempted_seats=int(total[j]),
                           capped_seats=int(missing[j]), above=above, tied=int(count[j])-above-below,
                           below=below, margin=margins[j], caps_all_losses=worst[j],
                           caps_all_wins=best[j], simultaneous_lower_95=lower[j]))
    if self_match is not None:
        for row in rivals:
            row["self_match"] = row["model_id"] == self_match
    rivals.sort(key=lambda row: row["margin"])
    with (directory / "rivals.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rivals[0]))
        writer.writeheader()
        writer.writerows(rivals)
    summary = dict(attempted=n, settled=int((~capped).sum()), capped=int(capped.sum()),
                   cap_rate=float(capped.mean()), temperature=tau,
                   softmin=soft_minimum(margins, tau), softmin_interval_95=intervals[0],
                   placement=float(placement[~capped].mean()), placement_interval_95=intervals[1],
                   historical_timeout_adjusted_placement=float(np.where(capped, TIMEOUT_POINTS, placement).mean()),
                   cap_sensitivity_softmin=[soft_minimum(worst, tau), soft_minimum(best, tau)],
                   bootstrap_seed=seed, bootstrap_replicates=len(samples),
                   positive=int((margins[external] > 0).sum()), neutral=int((margins[external] == 0).sum()),
                   negative=int((margins[external] < 0).sum()),
                   positive_simultaneous_lower=int((lower[external] > 0).sum()),
                   all_rivals_milestone=bool(np.all(lower[external] > 0)))
    if benchmark is not None:
        summary.update(benchmark=benchmark, rival_denominator=rival_count, self_match_id=self_match)
    if self_match is not None:
        summary["self_match"] = next(r for r in rivals if r["self_match"])
    json_file(directory / "summary.json", summary)
    text = [
        f"# Held-out benchmark {benchmark}" if benchmark else "# Held-out laptop baseline", "",
        f"{n:,} attempts, {summary['settled']:,} settled, {summary['capped']} capped ({capped.mean():.1%}).",
        f"Settled soft minimum {summary['softmin']:+.4f} (95% bootstrap interval {intervals[0][0]:+.4f} to {intervals[0][1]:+.4f}, temperature {tau}).",
        f"Settled mean placement {summary['placement']:+.4f} (95% interval {intervals[1][0]:+.4f} to {intervals[1][1]:+.4f}).",
        f"Mean placement under the historical −1 timeout convention {summary['historical_timeout_adjusted_placement']:+.4f}.",
        f"Counting every unresolved matchup as a loss or a win gives soft minima {soft_minimum(worst,tau):+.4f} to {soft_minimum(best,tau):+.4f}.",
        "", f"Positive margins against {summary['positive']} of {rival_count} opponents, ties against {summary['neutral']}, negative margins against {summary['negative']}.",
        f"Simultaneous 95% lower bounds exceed zero for {summary['positive_simultaneous_lower']} of {rival_count}. All-rivals milestone: {summary['all_rivals_milestone']}.",
        *([f"Self-match with {self_match} is included in the common schedule, placement and soft minimum. Rival counts and the milestone exclude it."] if self_match else []),
        "", "## How to interpret the numbers", "",
        ("The focal policy faced the selected frozen roster. " if benchmark else "The learner played greedily against the checkpoint's saved pool. ") +
        "Each game's deck, starter and controller seeds were drawn independently of its outcome. The lineup schedule balances exposure across opponents and focal seats. Duplicate opponents are allowed. These scores describe this balanced mix of four-player tables.",
        "The approximate intervals resample whole attempts within focal seat 5,000 times. Each resample keeps the other three seats together, including duplicate rivals, but can change rival frequencies. The intervals describe sampling uncertainty and do not correct the soft minimum's sensitivity to noisy matchup estimates.",
        "The milestone uses a separate conservative test. Conditional on the scheduled lineups and independent game draws, we subtract a one-sided Hoeffding allowance for each rival, allowing all appearances of that rival in one game to move together. A Bonferroni correction covers all rivals simultaneously at 95%. Caps are treated as losses only for this lower bound. A recorded cap has no winner or placement.",
        "", "## Per-opponent results", "",
        "Above, tied and below compare the checkpoint's settled final balance with each rival seat. Margin is (above − below) divided by settled encounters. The cap range assigns every unresolved encounter a loss or a win.",
        "", "| Rival | Above | Tied | Below | Capped | Margin | Cap range | 95% simultaneous lower |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rivals:
        if r.get("self_match"):
            r = dict(r, name=r["name"] + " (self-match)")
        text.append(f"| {r['name']} | {r['above']} | {r['tied']} | {r['below']} | {r['capped_seats']} | {r['margin']:+.3f} | {r['caps_all_losses']:+.3f} to {r['caps_all_wins']:+.3f} | {r['simultaneous_lower_95']:+.3f} |")
    (directory / "report.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--games", type=int, default=1000, help="Number of attempted tables (default 1000)")
    args = parser.parse_args(argv)
    if args.games < 4:
        parser.error("--games must cover all four focal seats")
    directory = args.output
    if directory.exists():
        parser.error("output already exists; refusing to repeat or overwrite this baseline")
    torch.set_num_threads(1)
    checkpoint = read_inference_checkpoint(args.checkpoint)
    config = checkpoint.config
    if checkpoint.kind != "recovery" or config.evaluation_workers < 2:
        parser.error("a recovery checkpoint with parallel evaluation settings is required")
    opponents = restore_pool(checkpoint.metadata["opponents"], device="cuda:0")
    ids = [s.model_id for s in opponents]
    focal = "checkpoint_" + checkpoint.source_sha256
    plans = balanced_plans(ids, focal, args.games, args.seed)
    assert len({p.deck_seed for p in plans}) == args.games
    seat_counts = Counter(p.model_ids.index(focal) for p in plans)
    assert len(seat_counts) == 4 and max(seat_counts.values()) - min(seat_counts.values()) <= 1
    networks = {focal: checkpoint.online.to("cuda:0")}
    packed = pack_opponents(opponents, "cuda:0", networks)
    packed.append(("remote", (focal, "Held-out checkpoint")))
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(seed=args.seed, attempted_games=len(plans), focal=focal,
                    checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint.source_sha256,
                    source=checkpoint.metadata, config=config.to_dict(), workers=config.evaluation_workers,
                    device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
                    python_version=platform.python_version(), cap=config.max_actions_per_game, cpu_threads=1,
                    selection="frozen online; greedy legal action", temperature=config.softmin_temperature,
                    sampling="uniformly shuffled balanced rival-seat multiset and balanced focal seats; random starter",
                    deck_seeds="2**65 + unsigned random 64-bit values",
                    source_sha256={p: sha256(Path(p).read_bytes()).hexdigest() for p in
                                   ("heldout_evaluation.py", "evaluate.py", "evaluation.py", "evaluation_workers.py",
                                    "evaluation_inference.py", "simulator.py", "game_loop.py", "training/matchups.py")})
    json_file(directory / "manifest.json", manifest)
    with (directory / "lineups.jsonl").open("x", encoding="utf-8") as stream:
        for plan in plans:
            print(json.dumps(asdict(plan)), file=stream)
    rows = {}
    with (directory / "games.jsonl").open("x", encoding="utf-8") as stream:
        def receive(plan, future):
            record = future.result()
            if record.plan != plan or plan.game_number in rows:
                raise ValueError("mismatched or duplicate game result")
            row = game_row(record, focal)
            rows[plan.game_number] = row
            print(json.dumps(row), file=stream, flush=True)
            if len(rows) % 100 == 0:
                print(f"{len(rows)} / {len(plans)} attempts", flush=True)
        asyncio.run(run_parallel(plans, config.evaluation_workers, _initialize_games,
                                 (packed, config.max_actions_per_game), receive, networks=networks))
    if len(rows) != len(plans):
        raise ValueError("incomplete held-out evaluation")
    print(report(directory, plans, rows, focal, ids, [s.name for s in opponents],
                 config.softmin_temperature, args.seed), flush=True)
    return 0
