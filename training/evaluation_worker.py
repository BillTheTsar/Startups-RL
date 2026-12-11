"""Run one training evaluation episode in a worker with a frozen policy."""

from functools import partial
import pickle

from evaluation_workers import check_worker_stop, unpack_opponents
from players.neural import FlatObservationEncoder, NeuralPlayer
from .episodes import collect_episode, episode_from_plan


def evaluation_player(predict):
    return partial(NeuralPlayer, model=predict, observation_encoder=FlatObservationEncoder(),
                   name="Evaluation checkpoint", selection_mode="greedy", epsilon=0.0)


def initialize(packed, network, max_actions, cpu_threads):
    if network is None:
        from evaluation_workers import remote_predict
        predict = partial(remote_predict, None)
    else:
        import torch
        torch.set_num_threads(cpu_threads)
        predict = pickle.loads(network).predict
    opponents = unpack_opponents(packed)
    focal = evaluation_player(predict)

    async def play(job):
        _, plan = job
        return await collect_episode(episode_from_plan(focal, plan, opponents),
                                     max_actions=max_actions, check_status=check_worker_stop)

    return play
