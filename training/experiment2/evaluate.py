"""Greedy, scalar, common-table evaluation and paired architecture by recipe contrasts."""
from collections import Counter
from dataclasses import asdict
import json
from math import log, sqrt

from heldout_evaluation import json_file
from training.history import blend_report as report, calibration as shared, runner
from training.history.calibration import require
from training.history.continuation import checksum
from training.history.evaluate import _registered_gru, play_tables
from training.history.opponents import MANIFEST_SHA
from training.history.traces import TracePlayer
from .models import ALGORITHMS, ARCHITECTURES, JOBS
from .protocol import PROTOCOL_SHA, specification
from .trainer import recover


def summarize(plans, rows, ids, smoke):
    result = report.summarize(plans, rows, ids, smoke=smoke)
    if not smoke:
        # The shared scorer's selection family is Experiment 1. Here it contains eight jobs.
        squares = Counter()
        for p in plans:
            squares.update({k: n*n for k,n in Counter(p.model_ids).items() if k != "FOCAL"})
        for k, rival in result["rivals"].items():
            slots = sum(rival[key] for key in ("above","tied","below","capped"))
            penalty = sqrt(2*squares[k]*log(len(ids)*len(JOBS)/.05))/slots
            rival["across_jobs_lower_95"] = max(-1., rival["cap_range"][0] - penalty)
        result["all_54_after_selection"] = all(r["across_jobs_lower_95"] > 0 for r in result["rivals"].values())
    return result


def manifest(job, spec, ids, plans, checkpoint_sha):
    smoke = spec["smoke"]
    return dict(policy=job, checkpoint_sha256=checkpoint_sha, training_spec=spec,
                smoke=smoke, roster_sha256=MANIFEST_SHA, pool=ids, protocol_sha256=PROTOCOL_SHA,
                attempts=len(plans), schedule_sha256=runner.digest([asdict(p) for p in plans]),
                seed=shared.FINAL["seed"] + int(smoke), self_match_id=None, rival_denominator=len(ids))


async def final(folder, pool, device, job, checkpoint, old, weights, calibration_sha, *, smoke=False):
    runner.require_rewards(pool, weights)
    run = recover(checkpoint, job, old, weights, calibration_sha, device, smoke=smoke)
    require(run.games == run.spec["training_games"], "only the fixed endpoint can enter final evaluation")
    spec = run.spec
    model = run.learner.online.requires_grad_(False).eval()
    del run
    if spec["architecture"] == "gru":
        require(_registered_gru(pool, getattr(model, "backbone", model)) is None, "unexpected frozen self-match")
    ids = [p.model_id for p in pool]
    plans = shared.plans_for(ids, "final", smoke)
    meta = manifest(job, spec, ids, plans, checksum(checkpoint))

    def factory(pid, *, seed):
        return TracePlayer(pid, model=model, seed=seed)

    folder.mkdir(parents=True, exist_ok=False)
    json_file(folder/"manifest.json", meta)
    rows = await play_tables(folder, pool, factory, plans)
    summary = summarize(plans, list(rows.values()), ids, smoke)
    json_file(folder/"summary.json", summary)
    return {k:v for k,v in summary.items() if k != "rivals"}


def contrasts(samples):
    """Every column uses the same table multiplicities for every job and metric."""
    def difference(left, right):
        return {k:right[k] - left[k] for k in left}

    def estimate(series):
        return {k:report._estimate(v) for k,v in series.items()}

    by_recipe = {rule:difference(samples["gru_"+rule], samples["transformer_"+rule])
                 for rule in ALGORITHMS}
    comparisons = [(a,b) for i,a in enumerate(ALGORITHMS) for b in ALGORITHMS[i+1:]]
    return dict(transformer_minus_gru={r:estimate(d) for r,d in by_recipe.items()},
                recipe_differences={arch:{f"{b}_minus_{a}":estimate(difference(
                    samples[arch+"_"+a], samples[arch+"_"+b])) for a,b in comparisons}
                    for arch in ARCHITECTURES},
                architecture_gap_differences={f"{b}_minus_{a}":estimate(
                    difference(by_recipe[a], by_recipe[b])) for a,b in comparisons})


def compare(folder, ids, weights, calibration_sha, *, smoke=False):
    plans = shared.plans_for(ids, "final", smoke)
    summaries, samples = {}, {}
    for job in JOBS:
        root = folder/job
        meta = json.loads((root/"manifest.json").read_bytes())
        sha = meta["checkpoint_sha256"]
        spec = specification(job, weights, calibration_sha, smoke)
        require(len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
                and meta == manifest(job, spec, ids, plans, sha)
                and runner.digest(report._lines(root/"lineups.jsonl")) == meta["schedule_sha256"],
                f"wrong policy or paired schedule for {job}")
        rows = report._lines(root/"games.jsonl")
        result = summarize(plans, rows, ids, smoke)
        saved = json.loads((root/"summary.json").read_bytes())
        require(all(result[k] == saved[k] for k in ("settled","capped","nonpositive","worst_rivals","placement"))
                and all(result["rivals"][k]["margin"] == saved["rivals"][k]["margin"] for k in ids),
                f"reported outcomes disagree with game scores for {job}")
        summaries[job] = {k:v for k,v in result.items() if k != "rivals"}
        if not smoke:
            # The shared sampler resets to the common final seed and resamples whole games
            # within focal seat. Repeated rival seats, caps and all eight policies stay paired.
            draws = report._resample(plans, rows, ids, None, report.REPLICATES)
            samples[job] = report._metrics(draws, ids, set())
            summaries[job]["uncertainty"] = {k:report._estimate(v) for k,v in samples[job].items()}

    def rank(job):
        return summaries[job]["nonpositive"], -summaries[job]["worst_margin"]

    ranking = sorted(JOBS, key=rank) if not smoke else []
    for job in ranking:
        summaries[job]["rank"] = 1 + sum(rank(other) < rank(job) for other in ranking)
    return dict(protocol_sha256=PROTOCOL_SHA, calibration_sha256=calibration_sha,
                schedule_sha256=meta["schedule_sha256"], smoke=smoke,
                replicates=report.REPLICATES if not smoke else 0, ranking=ranking, estimates=summaries,
                paired=contrasts(samples) if not smoke else {},
                interpretation=[
                    "Pairs compare policies on the same held-out games. Intervals describe table uncertainty only.",
                    "An interaction subtracts one recipe's Transformer minus GRU difference from another's.",
                    "Q versus actor comparisons include replay access, demonstrations and update frequency.",
                    "One training seed per cell cannot establish generalization across training runs.",
                    "Nonpositive counts and the worst rival are descriptive selection statistics.",
                ])
