"""Offline comparison of the 12 children and their three frozen parents on common tables."""
from dataclasses import asdict
import json
from math import log

import numpy as np

from training.matchups import soft_minimum
from .calibration import (FINAL, JOBS, MANIFEST_SHA, PARENTS, PROTOCOL, PROTOCOL_SHA, TRAIN,
                          plans_for, require, signed_seats)
from .continuation import PINS, specification
from .runner import digest

REPLICATES = 2000


def _tables(plans, rows, ids, member):
    """Recompute comparisons from settled balances and check the same ordered seat labels."""
    index = {k:j for j,k in enumerate(ids)}
    slots, signs, settled = [], [], []
    for p,r in zip(plans,rows,strict=True):
        expected = signed_seats(p,r["final_scores"])
        self_seats = [i for i,k in enumerate(p.model_ids,1) if k == member]
        require(r["game"] == p.game_number and r["capped"] is (not expected)
                and r.get("self_match_seats",[]) == self_seats and 0 < r["actions"] <= TRAIN["cap"]
                and list(map(tuple,r["comparisons"])) == expected, "incorrect table, cap or seat outcomes")
        if expected:
            scores = r["final_scores"]
            require(r["placement"] == .5 * sum(v for _,v in expected)
                    and r["winner_seats"] == [i for i,v in enumerate(scores,1) if v == max(scores)],
                    "incorrect placement or winner")
        else:
            require(r["placement"] is None and r["winner_seats"] == [] and
                    len(r["moves"]) == r["actions"] == TRAIN["cap"], "invalid capped game")
        slots.extend(index[k] for k in p.model_ids if k != "FOCAL")
        signs.extend([v for _,v in expected] if expected else [0,0,0])
        settled.append(bool(expected))
    return np.asarray(slots), np.asarray(signs), np.asarray(settled)


def summarize(plans, rows, ids, member=None, *, smoke=False):
    slots, signs, settled = _tables(plans,rows,ids,member)
    n, k = len(rows), len(ids)
    scheduled = np.zeros((n,k),dtype=int)
    np.add.at(scheduled,(np.arange(n).repeat(3),slots),1)
    total = scheduled.sum(0)
    seen = scheduled[settled].sum(0)
    require(np.all(seen > 0), "not enough settled encounters for every rival")
    wins = np.bincount(slots[signs>0],minlength=k)
    losses = np.bincount(slots[signs<0],minlength=k)
    missing = total - seen
    margins = (wins-losses)/seen
    worst, best = (wins-losses-missing)/total, (wins-losses+missing)/total
    # Every duplicate of a rival in a game can move together. Count caps as losses for the bound.
    variance = 2*(scheduled**2).sum(0)
    lower = np.maximum(-1, worst - np.sqrt(log(k/.05)*variance)/total)
    selected_lower = np.maximum(-1, worst - np.sqrt(log(k*len(JOBS)/.05)*variance)/total)
    rivals = {}
    for j,key in enumerate(ids):
        rivals[key] = dict(self_match=key==member, above=int(wins[j]), tied=int(seen[j]-wins[j]-losses[j]),
                           below=int(losses[j]), capped=int(missing[j]), margin=float(margins[j]),
                           cap_range=[float(worst[j]),float(best[j])],
                           simultaneous_lower_95=None if smoke else float(lower[j]),
                           across_jobs_lower_95=None if smoke else float(selected_lower[j]))
    active = np.array([k!=member for k in ids])
    minimum = float(min(margins[active]))
    tau = FINAL["temperature"]
    return dict(attempts=n, settled=int(settled.sum()), capped=int(n-settled.sum()),
                placement=float(.5*signs.sum()/settled.sum()), softmin=soft_minimum(margins,tau),
                softmin_cap_range=[soft_minimum(worst,tau),soft_minimum(best,tau)],
                self_match_id=member, rival_denominator=int(active.sum()),
                positive=int((margins[active]>0).sum()), nonpositive=int((margins[active]<=0).sum()),
                worst_margin=minimum, worst_rivals=[k for k in ids if k!=member and rivals[k]["margin"]==minimum],
                all_rivals_milestone=None if smoke else bool(np.all(lower[active]>0)),
                all_54_after_selection=None if smoke or member else bool(np.all(selected_lower>0)),
                rivals=rivals)


def _resample(plans,rows,ids,member,replicates):
    """Use the same draws per policy. Row zero is the actual estimate."""
    slots, signs, settled = _tables(plans,rows,ids,member)
    rng = np.random.default_rng(FINAL["seed"])
    seats = np.array([p.model_ids.index("FOCAL") for p in plans])
    draws = np.zeros((replicates+1,len(rows)),dtype=np.int32)
    draws[0] = 1
    for seat in range(4):
        ix = np.flatnonzero(seats == seat)
        draws[1:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=replicates)
    estimates = np.empty((len(draws),len(ids)+2))
    for i, freq in enumerate(draws):
        per_seat = (freq*settled).repeat(3)
        counts = np.bincount(slots,per_seat,minlength=len(ids))
        require(np.all(counts>0), "resample with no settled observations for a rival")
        signed = np.bincount(slots,per_seat*signs,minlength=len(ids))
        estimates[i,2:] = signed/counts
        estimates[i,0] = .5*signed.sum()/(per_seat.sum()/3)
    tau = FINAL["temperature"]
    estimates[:,1] = -tau*np.log(np.exp(-estimates[:,2:]/tau).mean(axis=1))
    return estimates


def _metrics(samples,ids,exclude):
    active = samples[:,2:][:,[key not in exclude for key in ids]]
    return dict(placement=samples[:,0],softmin=samples[:,1],nonpositive=(active<=0).sum(1),
                worst_margin=active.min(1))


def _estimate(series):
    return dict(value=float(series[0]),interval_95=np.quantile(series[1:],[.025,.975]).tolist())


def _paired(a,b,ids,exclude):
    left,right = (_metrics(s,ids,exclude) for s in (a,b))
    return dict(common_rivals=len(ids)-len(exclude),
                differences={k:_estimate(right[k]-left[k]) for k in left},
                margins={k:_estimate(b[:,j+2]-a[:,j+2]) for j,k in enumerate(ids) if k not in exclude})


def _lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def compare(folder,ids,vectors,calibration_sha,*,smoke=False):
    """Read all 15 complete results. Parent comparisons use the 53 shared external rivals."""
    plans = plans_for(ids,"final",smoke)
    canonical = [asdict(p) for p in plans]
    schedule = digest(canonical)
    summaries, samples, pairs = {}, {}, {}
    for label in [*PARENTS,*JOBS]:
        root = folder/label
        meta = json.loads((root/"manifest.json").read_bytes())
        member = PINS[label]["model_id"] if label in PARENTS else None
        require(meta["smoke"] is smoke and meta["policy"] == label and meta["pool"] == ids
                and meta["protocol_sha256"] == PROTOCOL_SHA and meta["roster_sha256"] == MANIFEST_SHA
                and meta["self_match_id"] == member and meta["rival_denominator"] == len(ids)-int(member is not None)
                and meta["attempts"] == len(plans) and meta["seed"] == FINAL["seed"]+int(smoke)
                and meta["schedule_sha256"] == schedule == digest(_lines(root/"lineups.jsonl")),
                f"{label}: incorrect roster, policy, self or deal schedule")
        if member:
            require(meta["checkpoint_sha256"] == PINS[label]["checkpoint_sha256"] and meta["training_spec"] is None,
                    "wrong frozen parent")
        else:
            expected = specification(label,vectors[JOBS[label][2]],calibration_sha,smoke)
            require(meta["training_spec"] == expected and len(meta["checkpoint_sha256"]) == 64,
                    f"{label}: training specification differs")
        rows = _lines(root/"games.jsonl")
        result = summarize(plans,rows,ids,member,smoke=smoke)
        saved = json.loads((root/"summary.json").read_bytes())
        # Compare the exact integer counts and labels across runtimes; recompute scores locally.
        require(all(saved[k] == result[k] for k in ("settled","capped","self_match_id","nonpositive","worst_rivals"))
                and all(saved["rivals"][k]["margin"] == result["rivals"][k]["margin"] for k in ids),
                f"{label}: reported results disagree with balances")
        summaries[label] = {k:v for k,v in result.items() if k!="rivals"}
        if not smoke:
            samples[label] = _resample(plans,rows,ids,member,REPLICATES)
            estimates = _metrics(samples[label],ids,{member} if member else set())
            summaries[label]["uncertainty"] = {k:_estimate(v) for k,v in estimates.items()}

    def rank(label):
        s = summaries[label]
        return (s["nonpositive"],-s["worst_margin"])

    ranking = sorted(JOBS,key=rank)
    for label in ranking:
        summaries[label]["rank"] = 1+sum(rank(x)<rank(label) for x in ranking)
    if not smoke:
        for arm in PARENTS:
            for tag in PROTOCOL["seeds"]:
                base,blend = (f"{arm}_{tag}_{mode}" for mode in ("base","blend"))
                pairs[f"{blend}_minus_base"] = _paired(samples[base],samples[blend],ids,set())
                for job in (base,blend):
                    pairs[f"{job}_minus_parent"] = _paired(samples[arm],samples[job],ids,{PINS[arm]["model_id"]})
    output = dict(protocol_sha256=PROTOCOL_SHA,calibration_sha256=calibration_sha,schedule_sha256=schedule,
                  smoke=smoke,replicates=0 if smoke else REPLICATES,ranking=ranking if not smoke else [],
                  estimates=summaries,paired=pairs)
    target = folder/"comparison.json"
    with target.open("x",encoding="utf8") as f:
        json.dump(output,f,indent=2,allow_nan=False)
    return dict(output=str(target),ranking=output["ranking"],smoke=smoke)
