# Fixed versus adaptive scalar training rewards

The paired interval includes zero. These tables do not distinguish the two reward rules on the soft minimum.

Each arm added 4,800 settled training games from the same game-9,600 scalar recovery. Both used the same 10,000-game calibration and training temperature 0.20. Evaluation used temperature 0.10. Each policy played the same 5,000 fresh tables.

| Frozen policy | Soft minimum | Mean placement | Settled | Capped | Positive rivals | Simultaneous positive lower bounds |
|---|---:|---:|---:|---:|---:|---:|
| source | -0.0337 | +0.2149 | 5000 | 0 | 34/51 | 20/51 |
| frozen | -0.0192 | +0.2864 | 5000 | 0 | 38/51 | 26/51 |
| adaptive | -0.0190 | +0.2459 | 5000 | 0 | 34/51 | 21/51 |

| Change | Soft-minimum difference [95%] | Placement difference [95%] |
|---|---:|---:|
| frozen minus adaptive | -0.0002 [-0.0562, +0.0565] | +0.0405 [+0.0029, +0.0800] |
| frozen minus source | +0.0145 [-0.0421, +0.0723] | +0.0715 [+0.0327, +0.1104] |
| adaptive minus source | +0.0147 [-0.0375, +0.0677] | +0.0310 [-0.0086, +0.0713] |

The frozen average seat weight was 0.1054. Across the adaptive updates it ranged from 0.0306 to 0.1511. The maximum stayed at 0.5. The final comparison uses a common evaluation score.

## Training checks

| Arm | Settled training games added | Training caps | Updates added | Caps in 12,000 in-training evaluation attempts |
|---|---:|---:|---:|---:|
| frozen | 4800 | 0 | 132,968 | 1 |
| adaptive | 4800 | 0 | 132,736 | 0 |

Each arm used the same game budget. The number of optimizer updates depends on how many focal decisions its games contain.

## Difficult rivals

These rivals were selected from calibration before either arm trained. M3 is also shown.

| Rival | Source | Frozen | Adaptive | Frozen minus adaptive [95%] |
|---|---:|---:|---:|---:|
| ThresholdPlayer2 | -0.293 | -0.262 | -0.259 | -0.0034 [-0.1429, +0.1409] |
| RankingPlayer12 | -0.180 | -0.282 | -0.153 | -0.1293 [-0.2796, +0.0211] |
| RankingPlayer15 | -0.085 | -0.037 | -0.214 | +0.1769 [+0.0391, +0.3189] |
| RankingPlayer4 | -0.095 | -0.088 | -0.139 | +0.0510 [-0.0918, +0.1961] |
| RankingPlayer9 | -0.122 | -0.177 | -0.068 | -0.1088 [-0.2622, +0.0455] |

## Interpretation

The primary contrast is frozen minus adaptive on settled soft minimum. For each contrast, 5,000 bootstrap draws resample matched games together with all three opposing seats. The intervals describe table uncertainty for one training seed. Rival difference intervals are pointwise. The separate all-rivals check uses simultaneous one-sided 95% lower bounds and counts unresolved seats as losses for the lower bound. The JSON records cap sensitivity for each contrast.

All signed rival counts and margins are in [paired_rivals.csv](../../results/evaluation/m3_scalar_frozen_adaptive_14400_heldout_5000/paired_rivals.csv). The [full comparison](../../results/evaluation/m3_scalar_frozen_adaptive_14400_heldout_5000/comparison.json) includes differences against the source and caps. The experiment does not promote a model automatically.

[All 12 training evaluations and reward-vector checksums](weight_history.csv) · [Full per-game outputs](../../results/evaluation/m3_scalar_frozen_adaptive_14400_heldout_5000/report.md)
