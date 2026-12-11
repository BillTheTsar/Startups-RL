"""Separate live sampled counts, durable regular evaluations and final held-out scores."""
from paths import ARMS, BASE, OUT, START, END, now, read, save, json

def entry(r):
    m = r["matchups"]
    return dict(game=r["game"], cohort="regular_1000" if r["game"]>START else "inherited_parent_1000",
                mean_placement=r["settled_mean_placement"], soft_minimum=m["softmin"],
                positive_rivals=sum(x>0 for x in m["scores"].values()), denominator=len(m["pool"]),
                m3_margin=m["scores"].get("ThresholdPlayer2"), attempts=r["attempted_games"], capped=r["capped_games"])

def refresh():
    process = BASE/"process.json"
    status = read(process) if process.exists() else {"stage":"preparing"}
    arms = {}
    for arm, sizes in ARMS.items():
        d = BASE/arm
        m, cache = d/"metrics.json", d/"dashboard_arm.json"
        if not m.exists():
            continue
        stamp = m.stat().st_mtime_ns
        c = read(cache) if cache.exists() else {}
        if c.get("stamp")!=stamp:
            metrics = read(m)
            rows = [entry(r) for r in metrics["evaluations"] if r["game"]>START]
            c = dict(stamp=stamp, completed_games=metrics["completed_games"], checkpoint_state=metrics["status"],
                     history=rows, latest=entry(metrics["evaluations"][-1]), optimizer_steps=metrics["optimizer_steps"])
            save(cache,c)
        c.pop("stamp")
        c.update(demo_batch_size=sizes[0], non_demo_batch_size=sizes[1], latest_checkpoint=str(d/"latest.pt"))
        c["state"] = "active" if status.get("arm")==arm and status.get("running") else c["checkpoint_state"]
        sample = d/"sampling.jsonl"
        if sample.exists() and sample.stat().st_size:
            with sample.open("rb") as f:
                f.seek(max(0,sample.stat().st_size-4096))
                lines = f.read().splitlines()
            for line in reversed(lines):
                try:
                    live = json.loads(line)
                except ValueError:
                    continue
                live.pop("plan")
                c["last_attempt"] = live
                break
        arms[arm] = c
    save(BASE/"dashboard.json",dict(schema_version=1, updated_utc=now(), start=START, end=END,
         stage=status["stage"], process=status, arms=arms, heldout_directory=str(OUT)))

if __name__=="__main__":
    refresh()
