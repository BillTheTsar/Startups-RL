"""Bounded process scheduling shared by standalone and training evaluations."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
import multiprocessing
import pickle
import signal
import sys


def pack_opponents(opponents, device, networks):
    """Send CPU policies once per worker. Resolve exported models by their saved identity."""
    from players.catalogue import snapshot_pool

    packed = []
    for spec in opponents:
        if getattr(spec, "kind", None) == "neural" and device != "cpu":
            from players.neural.artifacts import NeuralArtifact
            artifact = getattr(spec.factory, "__self__", None)
            if not isinstance(artifact, NeuralArtifact):
                raise ValueError("Shared CUDA evaluation requires exported neural opponents. "
                                 "Use serial evaluation for custom neural factories.")
            model = artifact.online
            if str(next(model.parameters()).device) != device:
                model = deepcopy(model).to(device)
            networks[spec.model_id] = model
            packed.append(("remote", (spec.model_id, spec.name)))
        elif getattr(spec, "kind", None) == "neural" and "artifact_path" in spec.config:
            packed.append(("artifact", snapshot_pool([spec])[0]))
        else:
            try:
                packed.append(("factory", pickle.dumps(spec)))
            except (pickle.PickleError, TypeError, AttributeError) as error:
                raise ValueError("Parallel evaluation needs an importable player factory. "
                                 "Use one worker for a local function or lambda.") from error
    return packed


def unpack_opponents(packed, remote_factory=None):
    from players.catalogue import ModelSpec, restore_pool
    from players.neural import FlatObservationEncoder, NeuralPlayer

    models = []
    for kind, value in packed:
        if kind == "remote":
            key, name = value
            player = remote_factory(key, name) if remote_factory else partial(NeuralPlayer, model=partial(remote_predict, key),
                             observation_encoder=FlatObservationEncoder(), name=name,
                             checkpoint_id=key, selection_mode="greedy")
            models.append(ModelSpec(key, player, kind="neural"))
        elif kind == "artifact":
            models.append(restore_pool([value], device="cpu")[0])
        else:
            models.append(pickle.loads(value))
    return tuple(models)


def parallel_device(requested):
    from players.neural.artifacts import _device
    return str(_device(requested))


_stop = None
_play = None
_connection = None
_runner = None


def _start_worker(stop, clients, initialize, args):
    global _stop, _play, _connection, _runner
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The coordinator handles Ctrl+C.
    _stop = stop
    if clients is not None:
        connections, counter = clients
        with counter.get_lock():
            index = counter.value
            counter.value += 1
        _connection = connections[index]
        for i, conn in enumerate(connections):
            if i != index:
                conn.close()
    _play = initialize(*args)
    _runner = asyncio.Runner()


def remote_predict(key, observation):
    _connection.send((key, observation))
    ok, result = _connection.recv()
    if not ok:
        raise RuntimeError(f"GPU inference failed: {result}")
    return result


def check_worker_stop():
    if _stop.is_set():
        raise RuntimeError("Evaluation stopped")


def _run(plan):
    return _runner.run(_play(plan))


async def run_parallel(plans, workers, initialize, args, receive, *, networks=None, check_status=None,
                       service_class=None):
    """Deliver (plan, future) as games finish. Keep at most workers games in flight."""
    if sys.platform == "win32" and workers > 61:
        raise ValueError("Windows supports up to 61 evaluation worker processes")
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    from evaluation_inference import InferenceService
    service = (service_class or InferenceService)(context, workers, networks) if networks else nullcontext(None)
    iterator = iter(plans)
    loop = asyncio.get_running_loop()
    pending = {}

    def submit():
        plan = next(iterator, None)
        if plan is not None:
            pending[loop.run_in_executor(pool, _run, plan)] = plan

    with service as clients, ProcessPoolExecutor(
        workers, mp_context=context, initializer=_start_worker, initargs=(stop, clients, initialize, args)
    ) as pool:
        try:
            for _ in range(workers):
                submit()
            while pending:
                done, _ = await asyncio.wait(pending, timeout=0.25 if check_status else None,
                                             return_when=asyncio.FIRST_COMPLETED)
                if check_status:
                    check_status()
                for future in done:
                    receive(pending.pop(future), future)
                    submit()
        finally:
            stop.set()
            for future in pending:
                if future.done() and not future.cancelled():
                    future.exception()
                else:
                    future.cancel()
