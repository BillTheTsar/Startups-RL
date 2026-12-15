"""Report paired history effects from five finished evaluations on identical tables."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from training.reward_comparison_report import paired_block
from .evaluate import heldout_plans
from .runner import LIMIT, TEST_SEED, digest

ARMS = ("dqn_snapshot","dqn_full","double_dqn_snapshot","double_dqn_full","reference_14400")


def compare(folder):
    blocks = {}
    controls = None
    expected = None
    for label in ARMS:
        directory = folder/label
        meta = json.loads((directory/"manifest.json").read_bytes())
        ids = meta["pool"]
        if meta["policy"]!=label or meta["smoke"] or meta["seed"]!=TEST_SEED or meta["attempts"]!=5000:
            raise ValueError("requires all five final evaluations")
        if label!="reference_14400":
            spec = dict(meta["training_spec"])
            if f"{spec.pop('algorithm')}_{spec.pop('view')}"!=label:
                raise ValueError("incorrect arm configuration")
            if controls is not None and spec!=controls:
                raise ValueError("unmatched scratch arms")
            controls = spec
        lineups = [json.loads(line) for line in (directory/"lineups.jsonl").read_text().splitlines()]
        if expected is None:
            expected = digest([asdict(p) for p in heldout_plans(ids,5000)])
        if expected!=digest(lineups) or meta["schedule_sha256"]!=expected:
            raise ValueError("unmatched evaluation schedule")
        rows = [json.loads(line) for line in (directory/"games.jsonl").read_text().splitlines()]
        if [r["game"] for r in rows]!=list(range(1,5001)):
            raise ValueError("incomplete evaluation")
        plans = [dict(opponent_indices=[ids.index(k) for k in p["model_ids"] if k!="FOCAL"]) for p in lineups]
        summary = json.loads((directory/"summary.json").read_bytes())
        blocks[label] = dict(game=LIMIT,matchups=dict(pool=ids,games=[
            [[ids.index(k),v] for k,v in r["comparisons"]] for r in rows]),
            capped_mask=[r["capped"] for r in rows],capped_games=summary["capped"],
            reported_scores={"placement":summary["placement"],"softmin":summary["softmin"]})
    pairs = [(a+"_snapshot",a+"_full") for a in ("dqn","double_dqn")]
    pairs.extend(("reference_14400",label) for label in ARMS[:-1])
    results = {b+"_minus_"+a:paired_block(blocks[a],blocks[b],plans,replicates=5000) for a,b in pairs}
    out = folder/"paired.json"
    out.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return out

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(compare(parser.parse_args().folder))

