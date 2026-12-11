"""Coalesce independent frozen decisions over one request/reply pipe per worker."""
import asyncio
from collections import defaultdict
from functools import partial
from itertools import batched
from multiprocessing.connection import wait

import evaluation_workers as workers
from evaluation_inference import InferenceService
from players.neural import FlatObservationEncoder, NeuralPlayer
from training.episodes import collect_episode, episode_from_plan


def near_tie(values, legal):
    if len(legal) < 2:
        return False
    first, second = sorted((values[i] for i in legal), reverse=True)[:2]
    return first - second <= 1e-4 * max(1.0, abs(first), abs(second))


def predict(model, rows):
    import torch
    parameter = next(model.parameters())
    # FlatObservationEncoder owns each 332-float array. Copy directly into one host buffer.
    data = bytearray().join(encoded for encoded, _ in rows)
    batch = torch.frombuffer(data, dtype=torch.float32).reshape(len(rows), 332)
    batch = batch.to(device=parameter.device, dtype=parameter.dtype)
    values = model(batch).cpu().tolist()
    if len(rows) > 1:
        for i, (_, legal) in enumerate(rows):
            if near_tie(values[i], legal):
                # CUDA reductions can round differently at different batch widths.
                values[i] = model(batch[i:i+1]).cpu().tolist()[0]
    return values


class GroupService(InferenceService):
    def _serve(self):
        import torch
        try:
            with torch.inference_mode():
                while not self.stopping.is_set():
                    grouped = defaultdict(list)
                    responses = {}
                    for conn in wait(self.servers, timeout=0.05):
                        requests = conn.recv()
                        responses[conn] = [None] * len(requests)
                        for i, (key, encoded, legal) in enumerate(requests):
                            grouped[key].append((conn, i, (encoded, legal)))
                    try:
                        for key, requests in grouped.items():
                            values = predict(self.networks[key], [r[2] for r in requests])
                            for (conn, i, _), row in zip(requests, values, strict=True):
                                responses[conn][i] = row
                    except Exception as error:
                        for conn in responses:
                            conn.send((False, f"{type(error).__name__}: {error}"))
                    else:
                        for conn, rows in responses.items():
                            conn.send((True, rows))
        finally:
            for conn in self.servers:
                conn.close()


class DecisionQueue:
    def __init__(self, connection):
        self.connection = connection
        self.requests = []

    def request(self, key, encoded, legal):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self.requests:
            loop.call_soon(self.flush)
        self.requests.append((future, (key, encoded, legal)))
        return future

    def flush(self):
        pending, self.requests = self.requests, []
        try:
            self.connection.send([request for _, request in pending])
            ok, answers = self.connection.recv()
            if not ok or len(answers) != len(pending):
                raise RuntimeError(f"Frozen inference failed: {answers}")
        except Exception as error:
            for future, _ in pending:
                if not future.done():
                    future.set_exception(error)
        else:
            for (future, _), row in zip(pending, answers):
                if not future.done():
                    future.set_result(row)


class QueuedGreedyPlayer(NeuralPlayer):
    async def choose_action(self, observation, mask):
        self._validate_request(observation, mask)
        legal = tuple(i for i, allowed in enumerate(mask) if allowed)
        values = await self.model(self.observation_encoder(observation), legal)
        return self._validate_action_id(self._greedy_id(legal, values), mask)


def initialize(packed, max_actions):
    queue = DecisionQueue(workers._connection)

    def factory(key, name):
        return partial(QueuedGreedyPlayer, model=partial(queue.request, key),
                       observation_encoder=FlatObservationEncoder(), name=name,
                       checkpoint_id=key, selection_mode="greedy")

    focal = factory(None, "Evaluation checkpoint")
    opponents = workers.unpack_opponents(packed, factory)

    async def play(group):
        return await asyncio.gather(*(
            collect_episode(episode_from_plan(focal, plan, opponents), max_actions=max_actions,
                            check_status=workers.check_worker_stop) for _, plan in group))
    return play


async def run_groups(jobs, worker_count, packed, cap, completed, networks, width):
    def receive(group, future):
        for (index, _), result in zip(group, future.result(), strict=True):
            completed[index] = result

    await workers.run_parallel(batched(jobs, width), worker_count, initialize, (packed, cap),
                               receive, networks=networks, service_class=GroupService)
