"""Compare all frozen policies on paired tables and retain rival-level uncertainty."""
from itertools import combinations
from paths import *
from cadence_checks import checked_block
from training.reward_comparison_report import paired_block

def interval(metric):
    lo,hi = metric["paired_interval_95"]
    return f"{metric['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

def main():
    checkpoints = {"reference_9600":REFERENCE/"latest.pt","parent_14400":PARENT/"latest.pt",
                   **{arm:milestone(arm,END)/"latest.pt" for arm in ARMS}}
    blocks,summaries,contrasts = {},{},{}
    plans = None
    for label,path in checkpoints.items():
        block,tables,_,_,_ = checked_block(OUT/label,"heldout",path)
        assert plans is None or plans==tables
        plans = tables
        blocks[label] = block
        summaries[label] = read(OUT/label/"summary.json")
    lines = ["# Reward update frequency at 24,000 games","",
        "Each policy played the same 5,000 fresh tables. Placement and soft minimum use settled results.","",
        "| Policy | Soft minimum | Placement | Caps | Positive rivals | Simultaneous positive lower bounds |",
        "|---|---:|---:|---:|---:|---:|"]
    for label,s in summaries.items():
        lines.append(f"| {label} | {s['softmin']:+.4f} | {s['placement']:+.4f} | {s['capped']} | {s['positive']}/51 | {s['positive_simultaneous_lower']}/51 |")
    lines.extend(["","| Comparison | Soft-minimum difference [95%] | Placement difference [95%] |",
                  "|---|---:|---:|"])
    for old,new in combinations(checkpoints,2):
        name = new+"_minus_"+old
        contrast = paired_block(blocks[old],blocks[new],plans,replicates=5000)
        contrasts[name] = contrast
        lines.append(f"| {new} minus {old} | {interval(contrast['softmin'])} | {interval(contrast['placement'])} |")
    lines.extend(["","The intervals resample whole matched tables. They measure evaluation uncertainty for one training seed. Each policy folder contains the 51 rival margins, cap bounds and simultaneous lower bounds. The paired JSON includes every rival contrast and its pointwise interval."])
    save(OUT/"comparison.json",dict(summaries=summaries,contrasts=contrasts,training_seeds=1,replicates=5000))
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")

if __name__=="__main__":
    main()

