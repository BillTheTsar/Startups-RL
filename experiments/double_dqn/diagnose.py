"""Read-only analysis of observed openings and labelled replay rows. No training or rollouts."""
import json
from statistics import fmean

from second_arm import BASE, BOTH, HARD, LABEL, OUT, PARENT, check_inputs, read, save
from cadence_checks import checked_block
from training.reward_comparison_report import _game_values
import numpy as np
import torch
from action_codec import ActionCodec
from players.neural.encoder import FlatObservationEncoder
from players.neural.q_network import QNetwork
from simulator import Action, Simulator


def openings():
    directory = OUT / "parent_14400"
    focal = read(directory / "manifest.json")["focal"]
    numbers, states, masks = [], [], []
    for line in (directory / "lineups.jsonl").read_bytes().splitlines():
        plan = json.loads(line)
        seat = plan["starting_player_id"]
        if plan["model_ids"][seat - 1] != focal:
            continue
        game = Simulator(seed=plan["deck_seed"], starting_player_id=seat)
        draw = Action("draw_deck")
        assert game.get_legal_actions(seat) == (draw,)
        game.step(seat, draw)
        numbers.append(plan["game_number"] - 1)
        states.append(FlatObservationEncoder.encode(game.get_observation(seat)))
        masks.append(ActionCodec.make_mask(game.get_legal_actions(seat)))
    return numbers, torch.tensor(np.array(states)), torch.tensor(masks, dtype=torch.bool)


def terminals(cp, weights):
    buf = cp["buffers"]["non_demo"]
    idx = np.flatnonzero(np.frombuffer(buf["done"], bool))
    states = np.frombuffer(buf["states"], np.float32).reshape(-1, FlatObservationEncoder.SIZE)
    actions = np.frombuffer(buf["actions"], np.uint8)
    rewards = [sum(weights[k] * v for k, v in buf["terminal_outcomes"][int(i)]) for i in idx]
    return torch.tensor(states[idx]), torch.tensor(actions[idx], dtype=torch.long), torch.tensor(rewards)


def rmse(net, examples):
    states, actions, rewards = examples
    values = net(states).gather(1, actions[:, None]).squeeze(1)
    return (values - rewards).square().mean().sqrt().item()


def load(folder):
    return torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)


@torch.inference_mode()
def diagnose(policies):
    check_inputs()
    torch.set_num_threads(2)
    weights = read(BASE / "protocol.json")["initial_weights"]
    historical = terminals(load(PARENT), weights)
    first, states, masks = openings()
    results, moves, realized, hard_scores = {}, {}, {}, {}
    tables = None
    for label, folder in policies.items():
        # checked_block joins by game number and verifies the complete masked schedule hash.
        block, opponents, _, margins, _ = checked_block(OUT / label, "heldout", folder / "latest.pt")
        assert not block["capped_games"] and (tables is None or tables == opponents)
        tables = opponents
        pool = block["matchups"]["pool"]
        indices = [pool.index(k) for k in HARD]
        signed, seen, _, _ = _game_values(block, tables)
        hard_scores[label] = signed[:, indices]
        hard_seats = seen[:, indices]  # Same tables and zero caps for every policy.
        returns = np.array([sum(weights[pool[j]] * v for j, v in row)
                            for row in block["matchups"]["games"]])
        realized[label] = returns
        # The derivative of the reported soft minimum with respect to each rival margin.
        slope = np.exp(-np.array([margins[r] for r in pool]) / .1)
        results[label] = dict(fixed_reward=float(returns.mean()), opening_return=float(returns[first].mean()),
                              hard_mean=fmean(margins[k] for k in HARD),
                              softmin_sensitivity=dict(zip(pool, (slope / slope.sum()).tolist())))
        if label == "reference_9600":
            continue  # This reference predates the frozen reward.
        cp = load(folder)
        assert cp["config"]["gamma"] == 1
        net = QNetwork(cp["architecture_version"])
        net.load_state_dict(cp["online"])
        net.eval()
        best, moves[label] = net(states).masked_fill(~masks, -torch.inf).max(1)
        results[label].update(opening_prediction=best.mean().item(),
                              opening_bias=best.mean().item() - results[label]["opening_return"],
                              parent_terminal_rmse=rmse(net, historical),
                              own_terminal_rmse=rmse(net, terminals(cp, weights)))
        del cp
    ceiling = fmean(sum(weights[pool[j]] for j in tables[i]["opponent_indices"]) for i in first)
    changes = {}
    for a, b in [("double_24000", "plain_24000"), (LABEL, "double_24000")]:
        if a not in moves or b not in moves:
            continue
        diff = realized[a] - realized[b]
        rng = np.random.default_rng(20261209 + block["game"])
        n = len(diff)
        draws, hard_draws = [], []
        hard_delta = hard_scores[a] - hard_scores[b]
        for i in range(0, 5000, 64):
            w = rng.multinomial(n, np.full(n, 1 / n), size=min(64, 5000 - i)).astype(float)
            draws.extend(np.einsum("ij,j->i", w, diff, optimize=False) / n)
            total = np.einsum("ij,jk->ik", w, hard_delta, optimize=False)
            count = np.einsum("ij,jk->ik", w, hard_seats, optimize=False)
            hard_draws.extend((total / count).mean(axis=1))
        changes[a + "_minus_" + b] = dict(
            opening_move_changes=int((moves[a] != moves[b]).sum()),
            hard_mean=results[a]["hard_mean"] - results[b]["hard_mean"],
            hard_paired_interval_95=np.quantile(hard_draws, [.025, .975]).tolist(),
            fixed_reward=float(diff.mean()), paired_interval_95=np.quantile(draws, [.025, .975]).tolist())
    return dict(opening_tables=len(first), perfect_opening_return=ceiling,
                normalized_fixed_weights={k: v / sum(weights.values()) for k, v in weights.items()},
                parent_terminal_rows=len(historical[0]), policies=results, changes=changes)


if __name__ == "__main__":
    assert (OUT / "joint_comparison.json").is_file()
    save(OUT / "diagnostics.json", diagnose(BOTH))
