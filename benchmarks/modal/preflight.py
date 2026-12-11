"""Offline benchmark planning and result audit. No training/Modal imports or calls."""

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


GPUS = ("A100-40GB", "L4")
BLOCKERS = (
    "Wren: public continuation API must relocate archive and opponent paths to a private working copy.",
    "Wren: pair Q-monitor randomness independently of the newly generated training run ID.",
    "Wire and verify bounded execution, process-tree cancellation, telemetry and private artifact retrieval.",
)
TOP_KEYS = {
    "version", "run_id", "pair_id", "repeat", "gpu", "seed", "opponent_device",
    "source_revision", "files", "checkpoint", "archive", "config", "limits",
    "resources", "pricing", "dependencies",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, low=1, high=2**63 - 1):
    require(type(value) is int and low <= value <= high, f"invalid {name}")
    return value


def number(value, name, low=0, strictly_positive=False):
    require(type(value) in (int, float) and math.isfinite(value)
            and (value > low if strictly_positive else value >= low), f"invalid {name}")
    return value


def keys(value, expected, name):
    require(type(value) is dict and set(value) == set(expected), f"invalid {name} fields")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    def bad_constant(value):
        raise ValueError(f"non-finite JSON value: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=_pairs, parse_constant=bad_constant)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_name(value):
    require(type(value) is str and bool(value), "file name must be a nonempty string")
    path = PurePosixPath(value)
    require(bool(path.parts) and not path.is_absolute() and path.as_posix() == value
            and all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part)
                    and part not in (".", "..") and not part.endswith(".")
                    for part in path.parts), f"unsafe relative path: {value}")
    return path


def inspect_bundle(root, inventory, byte_limit):
    """Hash only explicitly inventoried files; reject links and undeclared data."""
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "bundle must be a real directory")
    root = root.resolve()
    require(type(inventory) is dict and bool(inventory), "files inventory is required")
    require(len({name.casefold() for name in inventory}) == len(inventory), "case-colliding paths")
    for name, expected in inventory.items():
        relative = relative_name(name)
        require(relative.parts[0] in ("source", "inputs"), "only source/ and inputs/ are allowed")
        require(type(expected) is str and re.fullmatch(r"[a-f0-9]{64}", expected), "invalid SHA-256")
        if relative.parts[0] == "source":
            require(relative.suffix == ".py" or name == "source/environment.yml",
                    "source may contain Python and environment.yml only")
        else:
            require(relative.suffix in (".pt", ".json", ".sqlite", ".db"), "unexpected input file type")
    actual, total = set(), 0
    for path in root.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), "links/junctions are not allowed")
        require(path.resolve().is_relative_to(root), "file escaped bundle")
        if path.is_dir():
            continue
        require(path.is_file(), "bundle contains a special file")
        name = path.relative_to(root).as_posix()
        require(name in inventory, f"undeclared file: {name}")
        total += path.stat().st_size
        require(total <= byte_limit, "input byte limit exceeded")
        require(digest(path) == inventory[name], f"SHA-256 mismatch: {name}")
        actual.add(name)
    require(actual == set(inventory), "missing inventoried file")
    require("source/training/continue_training.py" in actual, "missing public continuation entry point")
    return total


def prepare(manifest, bundle, output, *, today=None):
    """Return a reviewable plan, never launch, stage, deserialize or alter inputs."""
    keys(manifest, TOP_KEYS, "manifest")
    require(type(manifest["version"]) is int and manifest["version"] == 1, "unsupported manifest version")
    for name in ("run_id", "pair_id"):
        require(type(manifest[name]) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", manifest[name]),
                f"invalid {name}")
    integer(manifest["repeat"], "repeat", high=100)
    integer(manifest["seed"], "seed", low=0, high=2**32 - 1)
    require(manifest["gpu"] in GPUS, "choose exactly A100-40GB or L4; no implicit fallback")
    require(manifest["opponent_device"] in ("cpu", "cuda"), "opponent device must be explicit")
    require(type(manifest["source_revision"]) is str and re.fullmatch(r"[a-f0-9]{40}", manifest["source_revision"]),
            "source_revision must be a full Git commit; file hashes also cover uncommitted changes")
    limits = manifest["limits"]
    keys(limits, {"games", "work_seconds", "startup_seconds", "retrieval_seconds",
                  "max_input_bytes", "max_output_bytes", "budget_usd"}, "limits")
    integer(limits["games"], "games", high=100_000)
    for name in ("work_seconds", "startup_seconds", "retrieval_seconds"):
        integer(limits[name], name, high=3600)
    for name in ("max_input_bytes", "max_output_bytes"):
        integer(limits[name], name, high=100 * 1024**3)
    number(limits["budget_usd"], "budget_usd", strictly_positive=True)
    resources = manifest["resources"]
    keys(resources, {"cpu", "memory_mib"}, "resources")
    integer(resources["cpu"], "cpu", high=32)
    integer(resources["memory_mib"], "memory_mib", low=1024, high=262144)
    deps = manifest["dependencies"]
    keys(deps, {"python", "torch", "numpy", "modal", "torch_index"}, "dependencies")
    require(deps["python"] == "3.13", "draft currently follows repository Python 3.13")
    for name in ("torch", "numpy", "modal"):
        require(type(deps[name]) is str and re.fullmatch(r"\d+\.\d+\.\d+(?:\+cu\d+)?", deps[name]),
                f"pin {name} to an exact version")
    require(type(deps["torch_index"]) is str
            and re.fullmatch(r"https://download\.pytorch\.org/whl/cu\d+", deps["torch_index"]),
            "use the official pinned CUDA wheel index")
    pricing = manifest["pricing"]
    keys(pricing, {"checked_on", "gpu_usd_per_second", "cpu_usd_per_core_second",
                   "memory_usd_per_gib_second", "egress_usd_per_gib", "overhead_reserve_usd"}, "pricing")
    checked = date.fromisoformat(pricing["checked_on"])
    require(0 <= ((today or date.today()) - checked).days <= 7, "refresh the price check (at most 7 days old)")
    for name in set(pricing) - {"checked_on"}:
        number(pricing[name], name, strictly_positive=name != "egress_usd_per_gib")
    seconds = limits["work_seconds"] + limits["startup_seconds"] + limits["retrieval_seconds"]
    rate = (pricing["gpu_usd_per_second"] + resources["cpu"] * pricing["cpu_usd_per_core_second"]
            + resources["memory_mib"] / 1024 * pricing["memory_usd_per_gib_second"])
    estimate = seconds * rate + pricing["overhead_reserve_usd"]
    estimate += limits["max_output_bytes"] / 1024**3 * pricing["egress_usd_per_gib"]
    require(estimate <= limits["budget_usd"], "estimated envelope exceeds budget")
    require(not Path(bundle).is_symlink() and not Path(bundle).is_junction(), "bundle cannot be a link/junction")
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    require(not output.exists(), "output already exists; select a new run directory")
    require(not output.is_relative_to(bundle) and not bundle.is_relative_to(output),
            "input bundle and output must be disjoint")
    for role in ("checkpoint", "archive", "config"):
        path = relative_name(manifest[role])
        require(path.parts[0] == "inputs" and manifest[role] in manifest["files"], f"missing {role} input")
    require(len({manifest[role] for role in ("checkpoint", "archive", "config")}) == 3,
            "checkpoint, archive and config must be distinct files")
    input_bytes = inspect_bundle(bundle, manifest["files"], limits["max_input_bytes"])
    config = read_json(bundle / manifest["config"])
    require(type(config) is dict, "configuration must be an object")
    for name in ("training_games", "evaluation_games", "evaluation_interval_games", "checkpoint_interval_games",
                 "max_actions_per_game", "cpu_threads", "evaluation_workers"):
        integer(config.get(name), f"config.{name}")
    require(config.get("seed") == manifest["seed"] and type(config.get("seed")) is int, "seed differs from config")
    require(config["training_games"] == limits["games"], "games must match the unchanged paired config")
    require(config.get("device") == "cuda" and config.get("evaluation_device") in ("cpu", "cuda"),
            "set learner/evaluation devices explicitly in the paired config")
    require(limits["games"] >= config["evaluation_interval_games"], "benchmark must include an evaluation boundary")
    # These are proposed worker paths; continuation cannot yet redirect its archive.
    argv = ["python", "-m", "training.continue_training", "--from-checkpoint", f"/input/{manifest['checkpoint']}",
            "--config", f"/input/{manifest['config']}", "--output", "/output/training",
            "--games", str(limits["games"]), "--until-games", str(limits["games"]),
            "--seed", str(manifest["seed"]), "--device", "cuda", "--cpu-threads", str(config["cpu_threads"]),
            "--opponent-device", manifest["opponent_device"], "--weights-root", "/output/admitted"]
    common = {key: manifest[key] for key in ("pair_id", "repeat", "seed", "opponent_device", "source_revision",
                                            "files", "checkpoint", "archive", "config")}
    common["dependencies"] = {key: deps[key] for key in ("python", "torch", "numpy", "torch_index")}
    common["games"] = limits["games"]
    identity = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()
    return {"launch_ready": False, "blockers": list(BLOCKERS), "run_id": manifest["run_id"],
            "comparison_sha256": identity, "input_bytes": input_bytes, "output": str(output),
            "gpu": manifest["gpu"], "estimated_envelope_usd": round(estimate, 6),
            "limits": limits, "expected_config": config,
            "expected_training_games": limits["games"],
            "expected_evaluation_games": limits["games"] // config["evaluation_interval_games"] * config["evaluation_games"],
            "command_argv": argv, "cwd": "/input/source",
            "function_options": {"gpu": manifest["gpu"], "cpu": (resources["cpu"], resources["cpu"]),
                "memory": (resources["memory_mib"], resources["memory_mib"]),
                "timeout": limits["work_seconds"], "startup_timeout": limits["startup_seconds"],
                "min_containers": 0, "max_containers": 1, "buffer_containers": 0,
                "retries": 0, "single_use_containers": True, "block_network": True},
            "dependencies": deps}


def gpu_summary(samples):
    """Summarize sampled *device* memory and busy time, never equate the two."""
    require(type(samples) is list and len(samples) >= 2, "need at least two GPU samples")
    for row in samples:
        keys(row, {"seconds", "used_mib", "total_mib", "busy_percent"}, "GPU sample")
        for name in row:
            number(row[name], name)
        require(row["total_mib"] > 0 and row["used_mib"] <= row["total_mib"]
                and row["busy_percent"] <= 100, "invalid GPU sample")
    require(len({row["total_mib"] for row in samples}) == 1, "GPU total changed during run")
    busy = 0
    for left, right in zip(samples, samples[1:]):
        duration = right["seconds"] - left["seconds"]
        require(duration > 0, "GPU sample times must increase")
        busy += duration * (left["busy_percent"] + right["busy_percent"]) / 200
    return {"sampled_seconds": samples[-1]["seconds"] - samples[0]["seconds"],
            "peak_used_mib": max(row["used_mib"] for row in samples), "total_mib": samples[0]["total_mib"],
            "peak_vram_fraction": max(row["used_mib"] / row["total_mib"] for row in samples),
            "estimated_gpu_busy_seconds": busy}


def audit_result(plan, metrics, observation):
    """Check retrieved results offline; reject partial or unmeasured runs."""
    require(metrics.get("status") == "complete", "incomplete training run")
    require(metrics.get("config") == plan["expected_config"], "effective configuration differs")
    completed = integer(metrics.get("completed_games"), "completed_games")
    require(completed == plan["expected_training_games"], "training game count differs")
    parent = metrics.get("parent", {})
    start = integer(parent.get("optimizer_steps"), "initial optimizer steps", low=0)
    end = integer(metrics.get("optimizer_steps"), "final optimizer steps", low=0)
    updates = end - start
    integer(updates, "optimizer update delta")
    games = metrics.get("games")
    require(type(games) is list and len(games) == completed, "missing game records")
    require(sum(integer(row.get("updates"), "game updates", low=0) for row in games) == updates,
            "optimizer counters disagree")
    evaluations = metrics.get("evaluations")
    require(type(evaluations) is list, "missing evaluation records")
    evaluated = sum(integer(row.get("completed_games"), "evaluation games", low=0) for row in evaluations)
    require(evaluated == plan["expected_evaluation_games"], "evaluation game count differs")
    expected_boundaries = list(range(plan["expected_config"]["evaluation_interval_games"], completed + 1,
                                    plan["expected_config"]["evaluation_interval_games"]))
    require([row.get("game") for row in evaluations] == expected_boundaries, "evaluation boundaries differ")
    require([row.get("game") for row in games] == list(range(1, completed + 1)), "training boundaries differ")
    keys(observation, {"run_id", "comparison_sha256", "platform", "hardware", "end_to_end_seconds",
                       "work_seconds", "retrieval_seconds", "output_bytes", "retrieval_verified",
                       "cpu_seconds", "gpu_samples"}, "observation")
    for name in ("run_id", "comparison_sha256"):
        require(observation[name] == plan[name], f"observation {name} differs")
    require(observation["platform"] in ("windows-rtx5080", "modal"), "unknown platform")
    require(type(observation["hardware"]) is dict and bool(observation["hardware"]), "record hardware/runtime versions")
    for name in ("end_to_end_seconds", "work_seconds", "retrieval_seconds"):
        number(observation[name], name, strictly_positive=True)
    require(observation["end_to_end_seconds"] >= observation["work_seconds"] + observation["retrieval_seconds"],
            "end-to-end time must include work and retrieval")
    for name in ("work_seconds", "retrieval_seconds"):
        require(observation[name] <= plan["limits"][name], f"{name} exceeded its limit")
    integer(observation["output_bytes"], "output_bytes")
    require(observation["output_bytes"] <= plan["limits"]["max_output_bytes"], "output byte limit exceeded")
    require(observation["retrieval_verified"] is True, "retrieved output hashes not verified")
    if observation["cpu_seconds"] is not None:
        number(observation["cpu_seconds"], "cpu_seconds")
    samples = observation["gpu_samples"]
    gpu = gpu_summary(samples)
    require(samples[0]["seconds"] <= 2 and samples[-1]["seconds"] >= observation["work_seconds"] - 2,
            "GPU samples do not cover the work interval")
    require(samples[-1]["seconds"] <= observation["work_seconds"] + 2
            and all(right["seconds"] - left["seconds"] <= 5 for left, right in zip(samples, samples[1:])),
            "GPU sampling has gaps or extends outside the work interval")
    return {"run_id": plan["run_id"], "comparison_sha256": plan["comparison_sha256"],
            "platform": observation["platform"], "hardware": observation["hardware"],
            "end_to_end_seconds": observation["end_to_end_seconds"],
            "work_seconds": observation["work_seconds"], "retrieval_seconds": observation["retrieval_seconds"],
            "completed_games": completed, "optimizer_updates": updates, "evaluation_games": evaluated,
            "training_capped_games": sum(row.get("capped", False) for row in games),
            "evaluation_capped_games": sum(integer(row.get("capped_games"), "evaluation capped games", low=0)
                                           for row in evaluations),
            "cpu_seconds": observation["cpu_seconds"], "gpu": gpu,
            "games_per_end_to_end_second": completed / observation["end_to_end_seconds"],
            "updates_per_end_to_end_second": updates / observation["end_to_end_seconds"],
            "phase_training_throughput": None, "phase_evaluation_throughput": None}


def compare(left, right):
    for result in (left, right):
        number(result["end_to_end_seconds"], "end_to_end_seconds", strictly_positive=True)
    for key in ("comparison_sha256", "completed_games", "optimizer_updates", "evaluation_games",
                "training_capped_games", "evaluation_capped_games"):
        require(left[key] == right[key], f"unmatched workload: {key}")
    require(left["platform"] == "windows-rtx5080" and right["platform"] == "modal", "compare Windows then Modal")
    return {"windows_seconds_over_modal_seconds": left["end_to_end_seconds"] / right["end_to_end_seconds"],
            "modal_gpu": right["gpu"], "decision": "not evaluated; criteria require Bill's confirmation and repeated pairs"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    for name in ("manifest", "bundle", "output"):
        plan.add_argument(f"--{name}", required=True, type=Path)
    audit = sub.add_parser("audit")
    for name in ("plan", "metrics", "observation"):
        audit.add_argument(f"--{name}", required=True, type=Path)
    pair = sub.add_parser("compare")
    pair.add_argument("--windows", required=True, type=Path)
    pair.add_argument("--modal", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            result = prepare(read_json(args.manifest), args.bundle, args.output)
        elif args.action == "audit":
            result = audit_result(read_json(args.plan), read_json(args.metrics), read_json(args.observation))
        else:
            result = compare(read_json(args.windows), read_json(args.modal))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"Rejected: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
