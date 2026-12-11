"""Compare both scalar endpoints and the unchanged source using paired whole games."""
import csv
import numpy as np
from common import *
from outcomes import checked_block
from training.reward_comparison_report import paired_block


def main():
    initial=load(BASE/"initial_weights.json")
    endpoints={"source":SOURCE/"latest.pt",**{a:BASE/a/"latest.pt" for a in ARMS}}
    blocks={}
    summaries={}
    counts={}
    lower={}
    for arm,path in endpoints.items():
        if arm in ARMS:
            audit=load(BASE/(arm+"_verification.json"))
            assert audit["completed"]==END and audit["checkpoint_sha256"]==digest(path)
        block,plans,counts[arm],_,_=checked_block(OUT/arm,"heldout",path)
        blocks[arm]=block
        summaries[arm]=load(OUT/arm/"summary.json")
        with (OUT/arm/"rivals.csv").open(encoding="utf8",newline="") as stream:
            lower[arm]={r["model_id"]:float(r["simultaneous_lower_95"]) for r in csv.DictReader(stream)}
    contrasts={}
    for old,new in (("adaptive","frozen"),("source","frozen"),("source","adaptive")):
        contrasts[f"{new}_minus_{old}"]=paired_block(blocks[old],blocks[new],plans,replicates=5000)
    ids=initial["pool"]
    fields=[]
    for key in ids:
        row=dict(rival=key,calibration_margin=initial["initial_scores"][key],calibration_weight=initial["initial_weights"][key])
        for arm in endpoints:
            below,tied,above=counts[arm][key]
            row.update({f"{arm}_above":above,f"{arm}_tied":tied,f"{arm}_below":below,
                        f"{arm}_margin":(above-below)/(above+tied+below),f"{arm}_simultaneous_lower95":lower[arm][key]})
        for pair,r in contrasts.items():
            v=r["rivals"][key]
            row.update({f"{pair}_delta":v["difference"],f"{pair}_lo":v["paired_interval_95"][0],f"{pair}_hi":v["paired_interval_95"][1]})
        fields.append(row)
    with (OUT/"paired_rivals.csv").open("x",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(fields[0]))
        writer.writeheader()
        writer.writerows(fields)
    audits={arm:load(BASE/(arm+"_verification.json")) for arm in ARMS}
    history=[]
    for f,a in zip(audits["frozen"]["blocks"],audits["adaptive"]["blocks"],strict=True):
        assert f["game"]==a["game"]
        row={"game":f["game"]}
        for arm,b in (("frozen",f),("adaptive",a)):
            for field in ("softmin","settled_placement","caps","mean_seat_weight","m3_weight","sha256"):
                row[f"{arm}_{field}"]=b[field]
        history.append(row)
    with Path(__file__).with_name("weight_history.csv").open("x",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    result=dict(summary=summaries,contrasts=contrasts,preselected_weak_rivals=initial["weak_rivals"],
                training={a:{k:r[k] for k in ("settled_added","attempts_added","training_caps","evaluation_caps",
                          "optimizer_steps","reward_checks","admissions","promotions","new_refreshes","checkpoint_sha256")}
                          for a,r in audits.items()},
                one_training_seed=True,bootstrap_unit="whole matched table",replicates=5000)
    save(OUT/"comparison.json",result)
    def ci(metric):
        a,b=metric["paired_interval_95"]
        return f"{metric['difference']:+.4f} [{a:+.4f}, {b:+.4f}]"
    primary=contrasts["frozen_minus_adaptive"]["softmin"]
    l,u=primary["paired_interval_95"]
    verdict=("The frozen vector led on the soft minimum." if l>0 else
             "Recomputing the weights led on the soft minimum." if u<0 else
             "The paired interval includes zero. These tables do not distinguish the two reward rules on the soft minimum.")
    lines=["# Fixed versus adaptive scalar training rewards","",verdict,"",
           "Each arm added 4,800 settled training games from the same game-9,600 scalar recovery. "
           "Both used the same 10,000-game calibration and training temperature 0.20. "
           "Evaluation used temperature 0.10. Each policy played the same 5,000 fresh tables.","",
           "| Frozen policy | Soft minimum | Mean placement | Settled | Capped | Positive rivals | Simultaneous positive lower bounds |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,s in summaries.items():
        lines.append(f"| {arm} | {s['softmin']:+.4f} | {s['placement']:+.4f} | {s['settled']} | {s['capped']} | {s['positive']}/51 | {s['positive_simultaneous_lower']}/51 |")
    lines+=["","| Change | Soft-minimum difference [95%] | Placement difference [95%] |",
            "|---|---:|---:|"]
    for k,r in contrasts.items():lines.append(f"| {k.replace('_',' ')} | {ci(r['softmin'])} | {ci(r['placement'])} |")
    weights=load(BASE/"adaptive_verification.json")["blocks"]
    average=sum(initial["initial_weights"].values())/len(ids)
    lines+=["",f"The frozen average seat weight was {average:.4f}. Across the adaptive updates it ranged from "
               f"{min(w['mean_seat_weight'] for w in weights):.4f} to {max(w['mean_seat_weight'] for w in weights):.4f}. "
               "The maximum stayed at 0.5. The final comparison uses a common evaluation score."]
    lines+=["","## Training checks","",
            "| Arm | Settled training games added | Training caps | Updates added | Caps in 12,000 in-training evaluation attempts |",
            "|---|---:|---:|---:|---:|"]
    for arm,r in audits.items():
        lines.append(f"| {arm} | {r['settled_added']} | {r['training_caps']} | {r['optimizer_steps']-275132:,} | {r['evaluation_caps']} |")
    lines+=["","Each arm used the same game budget. The number of optimizer updates depends on how many focal decisions its games contain.",
            "","## Difficult rivals","","These rivals were selected from calibration before either arm trained. M3 is also shown.","",
            "| Rival | Source | Frozen | Adaptive | Frozen minus adaptive [95%] |","|---|---:|---:|---:|---:|"]
    for key in dict.fromkeys([*initial["weak_rivals"],"ThresholdPlayer2"]):
        r=next(r for r in fields if r["rival"]==key)
        lines.append(f"| {key} | {r['source_margin']:+.3f} | {r['frozen_margin']:+.3f} | {r['adaptive_margin']:+.3f} | {ci(contrasts['frozen_minus_adaptive']['rivals'][key])} |")
    lines+=["","## Interpretation","",
            "The primary contrast is frozen minus adaptive on settled soft minimum. For each contrast, 5,000 bootstrap draws resample matched games together with all three opposing seats. The intervals describe table uncertainty for one training seed. Rival difference intervals are pointwise. "
            "The separate all-rivals check uses simultaneous one-sided 95% lower bounds and counts unresolved seats as losses for the lower bound. The JSON records cap sensitivity for each contrast.",
            "","All signed rival counts and margins are in [paired_rivals.csv](paired_rivals.csv). The [full comparison](comparison.json) includes differences against the source and caps. The experiment does not promote a model automatically."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    # Keep a compact result in the versionable experiment directory as well.
    relative="../../results/evaluation/"+OUT.name+"/"
    tracked="\n".join(lines).replace("](paired_rivals.csv)","]("+relative+"paired_rivals.csv)").replace(
        "](comparison.json)","]("+relative+"comparison.json)")
    tracked+="\n\n[All 12 training evaluations and reward-vector checksums](weight_history.csv) · [Full per-game outputs]("+relative+"report.md)\n"
    with Path(__file__).with_name("RESULTS.md").open("x",encoding="utf8") as stream:
        stream.write(tracked)
    print(verdict,ci(primary),flush=True)


if __name__=="__main__":
    main()
