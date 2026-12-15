"""Offline audit of the one 5,000-table calibration. Does not play or train."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import exp, fsum, isclose
from pathlib import Path

from training.history import experiment1 as ex
from training.history.calibration import CAL, require


def check(folder, reference, pin):
    pool, _ = ex.inputs("cpu")
    ids = [p.model_id for p in pool]
    file = folder / "calibration.json"
    vectors = ex.read_calibration(file, pin, ids)
    record = json.loads(file.read_bytes())
    games = [json.loads(s) for s in (folder / "games.jsonl").read_bytes().splitlines()]
    lineups = [json.loads(s) for s in (folder / "lineups.jsonl").read_bytes().splitlines()]
    require(ex.checksum(reference) == CAL["reference_sha256"], "reference changed")
    require(ex.runner.digest(lineups) == CAL["schedule_sha256"], "recorded lineups changed")
    plans = ex.plan_manifest(pool)
    require(len(lineups) == len({p["deck_seed"] for p in lineups}) == 5000, "unexpected deal count")
    seats, slots, n, total = Counter(), Counter(), Counter(), Counter()
    for p, row, scores in zip(lineups, games, record["scores"], strict=True):
        order = p["model_ids"]
        focal = order.index("FOCAL")
        seats[focal] += 1
        slots.update(x for x in order if x != "FOCAL")
        require(row["game"] == p["game_number"] and scores == row["final_scores"]
                and row["capped"] is (scores is None) and 0 < row["actions"] <= 1000, "wrong table")
        if scores is None:
            require(not row["comparisons"] and not row["winner_seats"] and row["placement"] is None
                    and len(row["moves"]) == row["actions"] == 1000, "invalid truncation")
            continue
        outcomes = []
        for key, balance in zip(order, scores, strict=True):
            if key != "FOCAL":
                sign = (scores[focal] > balance) - (scores[focal] < balance)
                outcomes.append([key, sign])
                n[key] += 1
                total[key] += sign
        require(outcomes == row["comparisons"] and row["placement"] == sum(v for _,v in outcomes)/2
                and row["winner_seats"] == [i+1 for i,v in enumerate(scores) if v == max(scores)],
                "recorded outcome disagrees with an absolute seat balance")
    require(seats == {i:1250 for i in range(4)} and Counter(slots.values()) == {277:12,278:42},
            "unexpected schedule balance")
    margins = {k:total[k]/n[k] for k in ids}
    require(n == record["counts"] and margins == record["margins"], "encounter totals changed")
    weakest = min(margins.values())
    base = {k:.5*exp((weakest-v)/.2) for k,v in margins.items()}
    mean = fsum(base.values())/54
    for key, w in base.items():
        require(isclose(w, vectors["base"][key], rel_tol=2e-14) and
                isclose(.75*w+.25*mean, vectors["blend"][key], rel_tol=2e-14), "wrong weight")
    return dict(sha256=pin, reference_sha256=ex.checksum(reference),
                games_file_sha256=ex.checksum(folder/"games.jsonl"),
                lineups_file_sha256=ex.checksum(folder/"lineups.jsonl"),
                schedule_sha256=ex.runner.digest(lineups), planned_unique_decks=plans["planned_unique_deck_seeds"],
                attempts=len(games), capped=record["capped"], settled=record["settled"], seats=dict(seats),
                scheduled_encounters=dict(Counter(slots.values())), settled_encounters=sum(n.values()),
                rivals=len(n), lowest_margin=weakest, highest_margin=max(margins.values()),
                weights={tag:dict(minimum=min(w.values()), maximum=max(w.values()), mean=fsum(w.values())/54,
                                  sha256=ex.runner.digest(w)) for tag,w in vectors.items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--calibration-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.reference, args.calibration_sha256),indent=2))
