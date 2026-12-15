# GRU and Transformer actors

The [completed comparison](../history_comparison/README.md) covers GRU PPO (#9), GRU A2C (#16), Transformer A2C (#19) and Transformer PPO (#20). The original [protocol](../../training/experiment2/protocol.py) also defines four fresh Q-learning jobs. Those jobs were retired. The twelve Q-learning continuations in the report belong to [Experiment 1](../full_history/experiment1.md).

## Reproducing the settings

Use the project environment from the repository root. The plan command verifies the schedule and roster without playing a game.

```powershell
python -B -m training.experiment2 plan
```

The actors started from scratch with seed 2026121303, three independent draws from the 54 rivals, random seats and the [base calibration](../../configs/history_calibration_v1.json). The calibration SHA-256 is `cf3c509c5d3cf0b93995ac30096de285366ac56c6a9e0376c96a253ffef6fd87`. No actor needs the private demonstrations or Q-learning checkpoints. The frozen inference weights in the roster are opponents.

Each actor receives the focal player's observations at setup and after each move. It sees no hidden hands. The GRU has one 128-unit layer. The Transformer uses two causal blocks of width 128, four heads, sinusoidal positions and zero dropout. Each policy has 41 action logits and a value head. Both use the same 16-game rollout with unit discount, GAE 0.95 and AdamW. A2C takes one update per rollout. PPO takes four epochs of four-game minibatches.

Each model trained for 24,000 settled games. It saved every 400, played 1,000 progress tables every 1,200 and faced the same 5,000 final tables as the continuations. The [original comparison command](../../training/experiment2/evaluate.py) expects all eight planned cells. Use the published aggregates for the four completed actors.

## Numerical settings on the original L4 workers

- GRU A2C used IEEE FP32 for the actor's recurrent operations. The three frozen GRU rivals retained TF32. GRU PPO retained the original backend defaults.
- Transformer A2C used strict deterministic algorithms throughout the new run and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization. Two independent first-block replays and the next update matched exactly. The previously stopped attempt contributes no scores. Transformer PPO retained its defaults.

These settings belonged to the isolated worker processes. The [trainer](../../training/experiment2/trainer.py) implements the learning rules. Its CLI alone does not select those worker-specific backend settings. The [source inventory](runtime.json) identifies the eight trainer files. The original cloud launcher, private receipts and result checkpoints remain local.
