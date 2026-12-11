"""Analyze matched four-player games from the laptop reward comparison."""

import csv
from math import isclose
from pathlib import Path
import json
import numpy as np

from .matchups import soft_minimum
from .reward_comparison import ARCHIVE_HASH, CHECKPOINT_HASH, PILOT, digest
from .train import _atomic_json


def _game_values(block, plans):
    """One row per game, so duplicate seats and jointly observed rivals stay together."""
    pool = block["matchups"]["pool"]
    signed = np.zeros((len(plans), len(pool)))
    seen = np.zeros_like(signed)
    assigned = np.zeros_like(signed)
    settled = np.zeros(len(plans))
    for i, (plan, seats, capped) in enumerate(zip(plans, block["matchups"]["games"], block["capped_mask"], strict=True)):
        for j in plan["opponent_indices"]:
            assigned[i, j] += 1
        if capped:
            if seats:
                raise ValueError("a cap cannot have settled comparisons")
            continue
        if [j for j, _ in seats] != plan["opponent_indices"]:
            raise ValueError("recorded opponents differ from the evaluation plan")
        settled[i] = 1
        for j, value in seats:
            seen[i, j] += 1
            signed[i, j] += value
    if not np.all(seen.sum(0) > 0):
        raise ValueError("insufficient settled rival coverage")
    margins = signed.sum(0) / seen.sum(0)
    sm = soft_minimum(margins, .1)
    placement = .5 * signed.sum() / settled.sum()
    if not (isclose(sm, block["reported_scores"]["softmin"], abs_tol=1e-12)
            and isclose(placement, block["reported_scores"]["placement"], abs_tol=1e-12)):
        raise ValueError("recomputed scores disagree with evaluation metrics")
    unresolved = (assigned - seen).sum(0)
    extremes = [soft_minimum((signed.sum(0) + sign * unresolved) / assigned.sum(0), .1)
                for sign in (-1, 1)]
    return signed, seen, settled, extremes


def paired_block(control, treatment, plans, *, replicates=4000):
    """Draw the same whole-game bootstrap indices for both arms, including timeouts."""
    if control["matchups"]["pool"] != treatment["matchups"]["pool"]:
        raise ValueError("different evaluation pools")
    a = _game_values(control, plans)
    b = _game_values(treatment, plans)
    columns = len(control["matchups"]["pool"])
    values = np.column_stack((a[0], a[1], a[2], b[0], b[1], b[2]))
    def scores(totals):
        signed, counts = totals[:, :columns], totals[:, columns:2*columns]
        if np.any(counts == 0) or np.any(totals[:, -1] == 0):
            raise ValueError("bootstrap replicate lacks settled coverage")
        margins = signed / counts
        soft = -.1 * np.log(np.mean(np.exp(-margins / .1), axis=1))
        place = .5 * signed.sum(axis=1) / totals[:, -1]
        return np.column_stack((soft, place, margins))
    n = len(plans)
    split = 2 * columns + 1
    sums = values.sum(axis=0, keepdims=True)
    estimates = [scores(part)[0] for part in (sums[:, :split], sums[:, split:])]
    rng = np.random.default_rng(20261209 + control["game"])
    diffs = []
    for start in range(0, replicates, 64):
        weights = rng.multinomial(n, np.full(n, 1/n), size=min(64, replicates-start))
        # Use NumPy's own loop; loading a second threaded BLAS runtime alongside
        # PyTorch on the laptop can abort the report process on Windows.
        totals = np.einsum("bn,nm->bm", weights.astype(float), values, optimize=False)
        diffs.append(scores(totals[:, split:]) - scores(totals[:, :split]))
    low, high = np.quantile(np.concatenate(diffs), [.025, .975], axis=0)
    def metric(index):
        return {"control": float(estimates[0][index]), "treatment": float(estimates[1][index]),
                "difference": float(estimates[1][index]-estimates[0][index]),
                "paired_interval_95": [float(low[index]), float(high[index])]}
    return {"game": control["game"], "softmin": metric(0), "placement": metric(1),
            "evaluation_caps": [control["capped_games"], treatment["capped_games"]],
            "cap_sensitivity_delta": [b[3][0]-a[3][1], b[3][1]-a[3][0]],
            "rivals": {key: metric(i+2) for i,key in enumerate(control["matchups"]["pool"])}}


def write_report(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    names = ("control", "treatment")
    metrics = [json.loads((directory / n / "metrics.json").read_bytes()) for n in names]
    expected = list(range(2800, 4801, 400))
    pilot = json.loads(PILOT.with_name("metrics.json").read_bytes())
    if digest(PILOT) != CHECKPOINT_HASH:
        raise ValueError("pilot checkpoint changed")
    for name, m in zip(names, metrics):
        if (m["completed_games"] != 4800 or m["settled_games"] != 4800 or m["status"] != "complete"
                or m["opponents"] != pilot["opponents"] or m["admissions"]
                or any(e["promoted"] for e in m["evaluations"][6:])
                or m["run_id"] != manifest["arms"][name]["run_id"] or m["evaluations"][:6] != pilot["evaluations"]
                or digest(directory / name / "archive.sqlite3") != ARCHIVE_HASH):
            raise ValueError(f"incomplete or inconsistent {name} run")
        if [e["game"] for e in m["evaluations"][6:]] != expected:
            raise ValueError("unexpected evaluation schedule")
    if [g["epsilon"] for g in metrics[0]["games"]] != [g["epsilon"] for g in metrics[1]["games"]]:
        raise ValueError("epsilon schedules diverged")
    blocks, seeds = [], set()
    for index, game in enumerate(expected, 6):
        files = [directory / n / "evaluation_plans" / f"{game}.json" for n in names]
        if files[0].read_bytes() != files[1].read_bytes():
            raise ValueError("arms used different evaluation plans")
        plans = json.loads(files[0].read_bytes())
        if len(plans) != 1000:
            raise ValueError("expected 1,000 evaluation attempts")
        for p in plans:
            deal = p["deck_seed"]
            if deal in seeds or not 2**66 <= deal < 2**66+2**64:
                raise ValueError("reused or unexpected evaluation deal")
            seeds.add(deal)
        a, b = (m["evaluations"][index] for m in metrics)
        if a["q_monitor"]["sampling_seed"] != b["q_monitor"]["sampling_seed"]:
            raise ValueError("unpaired monitoring seed")
        blocks.append(paired_block(a, b, plans))
    baseline = Path("results/evaluation/m3_v1_pilot_2400_heldout_1000/rivals.csv")
    with baseline.open(encoding="utf-8", newline="") as f:
        prior = sorted(csv.DictReader(f), key=lambda r: float(r["margin"]))
    labels = {r["model_id"]: r["name"] for r in prior}
    difficult = list(dict.fromkeys(["ThresholdPlayer2"]+[r["model_id"] for r in prior[:3]]))
    last = blocks[-1]
    stats = {"comparison_id": manifest["comparison_id"], "primary_endpoint": 4800,
             "bootstrap_replicates": 4000, "training_caps": [m["capped_games"] for m in metrics],
             "optimizer_updates_added": [m["optimizer_steps"] - pilot["optimizer_steps"] for m in metrics],
             "difficult_rivals": difficult, "blocks": blocks}
    _atomic_json(directory / "comparison.json", stats)
    def ci(m):
        return f"{m['difference']:+.4f} [{m['paired_interval_95'][0]:+.4f}, {m['paired_interval_95'][1]:+.4f}]"
    lines = ["# Laptop reward-temperature comparison", "",
             f"At game 4,800 the treatment-minus-control soft-minimum difference was {ci(last['softmin'])}.",
             f"The mean placement difference was {ci(last['placement'])}. Both scores use settled outcomes.",
             "", "| Settled training game | Control soft min | Treatment soft min | Paired difference [95%] | Placement difference [95%] | Caps control / treatment |",
             "|---:|---:|---:|---|---|---|"]
    for block in blocks:
        sm = block["softmin"]
        lines.append(f"| {block['game']} | {sm['control']:+.4f} | {sm['treatment']:+.4f} | {ci(sm)} | {ci(block['placement'])} | {block['evaluation_caps'][0]} / {block['evaluation_caps'][1]} |")
    lines += ["", "## Difficult opponents at game 4,800", "",
              "M3 and the three lowest rival margins in the earlier held-out baseline were selected before these results.",
              "", "| Rival | Control margin | Treatment margin | Paired difference [95%] |",
              "|---|---:|---:|---|"]
    for key in difficult:
        r = last["rivals"][key]
        lines.append(f"| {labels[key]} | {r['control']:+.4f} | {r['treatment']:+.4f} | {ci(r)} |")
    ordered = sorted(last["rivals"], key=lambda key:last["rivals"][key]["difference"])
    lines += ["", f"Across the full pool, {sum(last['rivals'][k]['difference'] < 0 for k in ordered)} of 51 observed margins fell. The three largest observed decreases are listed below. These are exploratory comparisons.",
              ""]
    lines += [f"- {labels[k]}: {ci(last['rivals'][k])}" for k in ordered[:3]]
    lines += ["", f"Training caps (control, treatment): {stats['training_caps']}. Both arms added exactly 2,400 settled training games. New optimizer updates: {stats['optimizer_updates_added']}.",
              ("Every game in the final evaluation settled, so the cap convention has no effect on its scores."
               if not any(last["evaluation_caps"]) else
               f"Assigning every capped rival seat a loss or a win in each arm bounds the final soft-minimum difference between {last['cap_sensitivity_delta'][0]:+.4f} and {last['cap_sensitivity_delta'][1]:+.4f}."),
              "", "The primary endpoint was game 4,800. At each boundary the arms played the same 1,000 fresh deals, opponent lineups, seats, starters and controller seeds. A paired percentile bootstrap resampled whole game pairs 4,000 times, preserving all three rival seats together; each arm estimates margins from its own settled encounters. Intervals are approximate and pointwise. They quantify evaluation uncertainty for these checkpoints; one shared training seed cannot establish an average effect across independent training runs.",
              "", "Training tau was 0.10 for control and 0.20 for treatment. Evaluation tau was 0.10 for both. The maximum rival weight stayed 0.5. The larger training temperature can increase total reward magnitude as well as change relative emphasis. The experiment tests both effects together.",
              "", "[All per-rival results and intervals, at all six boundaries](comparison.json) · [Starting inputs and run IDs](manifest.json)"]
    (directory / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
