"""Five matched policies, ten whole-table contrasts, and the preselected rival subset."""
from itertools import combinations
from second_arm import *
from cadence_checks import checked_block
from training.reward_comparison_report import paired_block

def interval(m):
    lo,hi = m["paired_interval_95"]
    return f"{m['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

def main():
    check_inputs()
    plans = None
    blocks, summaries, margins, contrasts = {}, {}, {}, {}
    for label,d in BOTH.items():
        block,tables,_,scores,_ = checked_block(OUT/label,"heldout",d/"latest.pt")
        assert plans is None or tables==plans
        plans = tables
        blocks[label],margins[label] = block,scores
        summaries[label] = read(OUT/label/"summary.json")
    for a,b in combinations(BOTH,2):
        contrasts[f"{b}_minus_{a}"] = paired_block(blocks[a],blocks[b],plans,replicates=5000)
    primary = contrasts[LABEL+"_minus_double_24000"]
    lines = ["# Double DQN at 24,000 games","",
        "Two Double DQN continuations each added 9,600 settled games from the frozen 14,400 parent. The double_24000 arm used 64 demonstration and 64 recent rows. The double_16_112_24000 arm used 16 and 112. The saved plain DQN comparison used 64 and 64. All inherited the same fixed rewards.",
        "", "Each policy played the same 5,000 fresh tables. Higher scores are better. A margin is the fraction of rival seats beaten minus the fraction lost. M3 is ThresholdPlayer2.",
        "", "| Policy | Placement | Soft minimum | Positive rivals | Simultaneous positive lower bounds | M3 margin | Caps |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for k,s in summaries.items():
        lines.append(f"| {k} | {s['placement']:+.4f} | {s['softmin']:+.4f} | {s['positive']}/51 | {s['positive_simultaneous_lower']}/51 | {margins[k]['ThresholdPlayer2']:+.4f} | {s['capped']} |")
    lines += ["","## Matched changes with 95% intervals","",
              "The primary comparison is Double DQN 16/112 minus Double DQN 64/64 at 24,000 on the soft minimum. The 1,000-game progress evaluations are excluded.",
              "", "| Change | Soft minimum | Placement | M3 margin |","|---|---:|---:|---:|"]
    for k,c in contrasts.items():
        lines.append(f"| {k.replace('_minus_',' minus ')} | {interval(c['softmin'])} | {interval(c['placement'])} | {interval(c['rivals']['ThresholdPlayer2'])} |")
    lines += ["","## Twelve previously negative rivals","",
              "| Rival | 9,600 | 14,400 | Plain DQN | Double 64/64 | Double 16/112 | 16/112 minus 64/64 [95%] |","|---|---:|---:|---:|---:|---:|---:|"]
    for k in HARD:
        lines.append("| "+k+" | "+" | ".join(f"{margins[a][k]:+.4f}" for a in BOTH)+" | "+interval(primary["rivals"][k])+" |")
    lines += ["","Intervals use 5,000 paired whole-table resamples, preserving all seats at a table. They describe evaluation uncertainty for one training seed. Per-rival changes are pointwise. The separate all-rivals test requires simultaneous positive lower bounds for all 51 opponents.",
              "", "Each policy folder includes all rival estimates and cap sensitivity. The comparison JSON contains all ten paired contrasts across 51 rivals."]
    save(OUT/"joint_comparison.json",dict(primary_contrast=LABEL+"_minus_double_24000",summaries=summaries,contrasts=contrasts,training_seeds=1,replicates=5000,
         hard_rivals=HARD,hard_margins={k:{r:margins[k][r] for r in HARD} for k in BOTH},
         training={"plain_24000":read(BASE/"comparator.json"),"double_24000":read(milestone(END)/"receipt.json"),LABEL:retained(END)}))
    (OUT/"joint_report.md").write_text("\n".join(lines)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
