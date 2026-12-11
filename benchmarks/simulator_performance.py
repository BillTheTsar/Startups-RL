"""CPU-only simulator benchmark and full-trace recorder; never starts a trainer.

Run this same script against --root baseline or candidate. Timings exclude imports,
warmup, trace hashing and profiling. The two trees must contain identical inputs.
"""

import argparse
import asyncio
import cProfile
import ctypes
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
from random import Random
import sys
import time


def constrain_cpu():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if sys.platform != "win32":
        raise RuntimeError("This measurement harness requires Windows resource controls")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    process = kernel.GetCurrentProcess()
    affinity = 1 << (os.cpu_count() - 1)
    if not kernel.SetPriorityClass(process, 0x40):  # IDLE_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.SetProcessAffinityMask(process, affinity):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"priority": "idle", "affinity": affinity, "threads": 1, "gpu": "disabled"}


def system_times():
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        raise ctypes.WinError()
    return idle.value, kernel.value + user.value


def load_between(before, after):
    return 1 - (after[0] - before[0]) / max(1, after[1] - before[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("benchmark", "trace", "profile"), required=True)
    parser.add_argument("--workload", choices=("simulator", "loop", "episode", "fixture"), required=True)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.games <= 256:
        parser.error("games must be between 1 and 256")
    controls = constrain_cpu()
    faulthandler.dump_traceback_later(60, exit=True)
    sys.path.insert(0, str(args.root.resolve()))
    from action_codec import ActionCodec
    from game_loop import run_game
    from players.rule_based.registry import RULE_BASED_OPPONENTS
    from simulator import Simulator
    from training.episodes import Episode, collect_episode, create_episode
    from players.rule_based.base import RuleBasedPlayer

    digest = hashlib.sha256()
    tracing = args.mode == "trace"

    def record(value):
        if tracing:
            digest.update(repr(value).encode("utf-8"))
            digest.update(b"\n")

    def state(sim):
        if tracing:
            record(sim._snapshot_state())
            for pid in sim.PLAYER_IDS:
                record(sim.get_observation(pid))
                legal = sim.get_legal_actions(pid)
                record(legal)
                record(ActionCodec.make_mask(legal))

    class TracedSimulator(Simulator):
        def step(self, pid, action):
            record((pid, action))
            super().step(pid, action)
            state(self)

    class GameCapReached(Exception):
        pass

    async def workload(games):
        actions = capped = transitions = 0
        results = []
        for seed in range(games):
            rng = Random(10000 + seed)
            if args.workload in ("episode", "fixture"):
                if args.workload == "fixture":
                    fixture = json.loads((Path(__file__).resolve().parents[1] / "tests" /
                                          "fixtures/simulator-game-428.json").read_text(encoding="utf-8-sig"))
                    lineup, game = fixture["lineup"], fixture["game"]
                    moves = iter(game["moves"])

                    class ForcedPlayer(RuleBasedPlayer):
                        def policy(self, observation, mask):
                            pid, action = next(moves)
                            assert pid == self.player_id and mask[action]
                            return action

                    episode = Episode(Simulator(seed=lineup["deck_seed"],
                                                starting_player_id=lineup["starting_player_id"]),
                                      tuple(ForcedPlayer(pid, lineup["model_ids"][pid - 1])
                                            for pid in Simulator.PLAYER_IDS), 1)
                    record(lineup)
                else:
                    focal = RULE_BASED_OPPONENTS[seed % len(RULE_BASED_OPPONENTS)]
                    episode = create_episode(focal.create, rng=rng)
                sim, players = episode.simulator, episode.players
                if tracing:
                    sim.__class__ = TracedSimulator
                record(episode.plan)
                record(tuple((p.player_id, type(p).__name__, p.name) for p in players))
                state(sim)
                # Include both cap phases, exact normal completion, and normal games.
                cap = (1, 2, 55, 56, 1000)[seed % 5] if tracing and args.workload == "episode" else 1000
                result = await collect_episode(episode, max_actions=cap)
                if args.workload == "fixture":
                    assert result.capped and result.action_count == 1000
                    assert list(sim._coins.values()) == game["unsettled_balances"]
                    assert [list(move) for move in result.cap_trace["moves"]] == game["moves"]
                    assert not sim.is_terminal and not result.transitions and result.outcome.reward is None
                actions += result.action_count
                capped += result.capped
                transitions += len(result.transitions)
                record(result)
                results.append((result.action_count, result.capped, result.outcome,
                                result.game_result.scores if result.game_result else None))
            else:
                cls = TracedSimulator if tracing else Simulator
                sim = cls(seed=seed, starting_player_id=seed % 4 + 1)
                state(sim)
                if args.workload == "loop":
                    players = tuple(
                        RULE_BASED_OPPONENTS[(seed * 4 + pid) % len(RULE_BASED_OPPONENTS)].create(
                            pid, seed=rng.getrandbits(64)) for pid in sim.PLAYER_IDS
                    )
                    record(tuple((p.player_id, type(p).__name__, p.name) for p in players))
                    count = 0

                    async def on_step(step):
                        nonlocal count
                        count += 1
                        if count >= 1000 and step.after.phase != "finished":
                            raise GameCapReached()

                    try:
                        result = await run_game(sim, players, viewer_id=seed % 4 + 1,
                                                on_step=on_step)
                        record(result)
                    except GameCapReached:
                        capped += 1
                        record(("capped", count))
                    actions += len(sim.get_history_state()) - 1
                else:
                    players = ()
                    while not sim.is_terminal:
                        pid = sim.current_player_id
                        views = tuple(sim.get_observation(p) for p in sim.PLAYER_IDS)
                        legal = sim.get_legal_actions(pid)
                        mask = ActionCodec.make_mask(legal)
                        action = legal[rng.randrange(len(legal))]
                        sim.step(pid, action)
                        actions += 1
                        if actions > games * 1000:
                            raise RuntimeError("unexpected unbounded game")
                    # Match the loop's terminal notification workload.
                    views = tuple(sim.get_observation(p) for p in sim.PLAYER_IDS)
                results.append(tuple(sim.get_scores().items()) if sim.is_terminal
                               else ("capped", tuple(sim._coins.items())))
            if tracing:
                record(sim.get_history_state())
                for pid in sim.PLAYER_IDS:
                    record(sim.get_history_observation(None, pid))
                for player in players:
                    if hasattr(player, "_rng"):
                        record(player._rng.getstate())
                record(rng.getstate())
        return {"actions": actions, "capped": capped, "transitions": transitions,
                "result_digest": hashlib.sha256(repr(results).encode()).hexdigest()}

    if args.mode == "benchmark":
        asyncio.run(workload(min(4, args.games)))
    before = system_times()
    time.sleep(0.25)
    idle_load = load_between(before, system_times())
    if idle_load > 0.30:
        raise RuntimeError(f"CPU busy ({idle_load:.1%}); retry in an idle window")
    before = system_times()
    wall, cpu = time.perf_counter(), time.process_time()
    if args.mode == "profile":
        profiler = cProfile.Profile()
        result = profiler.runcall(asyncio.run, workload(args.games))
        with args.output.with_suffix(".profile.txt").open("w") as stream:
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(45)
    else:
        result = asyncio.run(workload(args.games))
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    report = {"root": str(args.root.resolve()), "mode": args.mode,
              "workload": args.workload, "games": args.games, "python": sys.version,
              "platform": platform.platform(), "controls": controls,
              "idle_load": idle_load, "run_load": load_between(before, system_times()),
              "wall_seconds": wall, "cpu_seconds": cpu, **result}
    if tracing:
        report["trace_sha256"] = digest.hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
