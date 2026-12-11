"""Reproduce the November M3 teacher and reserve a separate stream of archive deals."""

from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from players.catalogue import load_pool
from .episodes import episode_from_plan, make_episode_plan


ROOT = Path(__file__).resolve().parents[1]
RUN = "20261108T000252Z_2448acb15f95"
POOL = ROOT / "configs/training_pool_1_21.json"
OUTPUT = ROOT / "buffer_data/threshold_player_2_v1.sqlite3"
TEACHER = "ThresholdPlayer2"


def prepare_m3(seed):
    """Check the saved identities and policies before generating any episodes."""
    manifest_path = ROOT / "results/evaluations" / RUN / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    opponents = load_pool(POOL, device="cpu")
    expected = manifest["models"]
    if len(expected) != 51 or [p.model_id for p in opponents] != [p["model_id"] for p in expected]:
        raise ValueError("M3 v1 requires the original ordered 51-player pool")
    for spec, saved in zip(opponents, expected):
        # The library may be installed on another drive. Identity and weight hashes still match.
        current = dict(spec.config)
        historical = dict(saved["config"])
        if spec.kind == "neural":
            current.pop("artifact_path")
            historical.pop("artifact_path")
        if current != historical or spec.kind != saved["kind"]:
            raise ValueError(f"policy differs from the saved evaluation: {spec.model_id}")
    sources = {name: digest for name, digest in manifest["source_sha256"].items()
               if name.startswith("players/rule_based/") or name in
               ("action_codec.py", "simulator.py", "game_loop.py", "players/base.py")}
    for name, digest in sources.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"M3 v1 policy source differs from the saved evaluation: {name}")
    for name in ("m3_archive", "build_buffer", "episodes", "rewards", "transitions", "dataset"):
        path = ROOT / "training" / f"{name}.py"
        sources[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    provenance = {
        "version": 1, "teacher": TEACHER, "evaluation_run": RUN,
        "selection": "highest mean placement points", "pool": expected,
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "pool_file_sha256": sha256(POOL.read_bytes()).hexdigest(), "source_sha256": sources,
        "seed": seed, "deck_seed_namespace": "2**64 + random 64 bits",
        "sampling": "three uniform independent seats with replacement", "opponent_device": "cpu",
        "python": platform.python_version(), "torch": version("torch"), "attempts": [],
    }
    teacher = next(spec for spec in opponents if spec.model_id == TEACHER)
    return teacher, opponents, provenance


def m3_episode(rng, teacher, opponents):
    """The normal training and evaluation deal generators use unsigned 64-bit seeds."""
    plan = make_episode_plan(rng, opponents)
    plan = replace(plan, deck_seed=(1 << 64) + plan.deck_seed)
    return episode_from_plan(teacher.create, plan, opponents)
