"""Only the private trainer calls these observers. Never draw additional samples."""
from dataclasses import asdict
import json

counts = [0, 0, 0]

def sampled(buffers, demo, recent):
    sizes = len(demo), len(recent)
    if sizes != (buffers.demo_batch_size, buffers.non_demo_batch_size) or sizes not in ((64,64),(16,112)):
        raise RuntimeError(f"Unexpected sampled partition sizes {sizes}")
    counts[0] += 1
    counts[1] += sizes[0]
    counts[2] += sizes[1]

def finish(run, episode, result, updates):
    steps, demo, recent = counts
    expected = {"control":64, "challenger":16}[run.directory.name]
    if updates != steps or (demo, recent) != (expected*steps, (128-expected)*steps):
        raise RuntimeError("Sampled source counts disagree with completed optimizer updates")
    row = dict(attempt=run.state["attempted_games"], settled=run.state["completed_games"]+int(not result.capped),
               capped=result.capped, plan=asdict(episode.plan), updates=steps, demo_rows=demo,
               recent_rows=recent, optimizer_steps=run.learner.optimizer_steps)
    with (run.directory/"sampling.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row, separators=(",",":"))+"\n")
    counts[:] = [0, 0, 0]
