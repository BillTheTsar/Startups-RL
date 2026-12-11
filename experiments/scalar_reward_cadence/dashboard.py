"""Small local dashboard built from checkpointed evaluations; no sockets or uploads."""
from paths import ARMS, BASE, START, read, save, now

def entry(row, cohort):
    mu = row["matchups"]
    return dict(game=row["game"], cohort=cohort, mean_placement=row["settled_mean_placement"],
                soft_minimum=mu["softmin"], positive_rivals=sum(mu["scores"].get(k, 0)>0 for k in mu["pool"]),
                denominator=len(mu["pool"]), observed_rivals=len(mu["scores"]), attempts=row["attempted_games"],
                capped=row["capped_games"])

def refresh():
    process = BASE/"process.json"
    status = read(process) if process.exists() else {"stage":"preparing"}
    arms = {}
    for arm in ARMS:
        path = BASE/arm
        # The coordinator refreshes the full JSON only when the atomic metrics file changes.
        metrics = path/"metrics.json"
        side = path/"dashboard_arm.json"
        stamp = metrics.stat().st_mtime_ns if metrics.exists() else None
        cached = read(side) if side.exists() else {}
        if stamp is not None and cached.get("mtime_ns") != stamp:
            m = read(metrics)
            rows = [entry(b, "regular_1000") for b in m["evaluations"] if b["game"]>START]
            parent = next(b for b in m["evaluations"] if b["game"]==START)
            cached = dict(mtime_ns=stamp, checkpoint_state=m["status"], completed_games=m["completed_games"],
                          history=rows, latest=rows[-1] if rows else entry(parent, "inherited_parent_1000"))
            save(side, cached)
        arms[arm] = {k:v for k,v in cached.items() if k!="mtime_ns"}
        arms[arm]["state"] = ("active" if status.get("arm")==arm and status.get("running") else
                              arms[arm].get("checkpoint_state","preparing"))
    slow = BASE/"slow_recalibration.json"
    save(BASE/"dashboard.json",dict(schema_version=1,updated_utc=now(),stage=status["stage"],
            process=status, arms=arms, slow_recalibration=read(slow)["dashboard"] if slow.exists() else None))

if __name__=="__main__":
    refresh()

