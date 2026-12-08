# LoRA Feature-Conditioned Blend: Development Result

Date: 2026-11-30

## Purpose

The rank-2 harm penalty reduced useful LoRA adaptation without fixing
`tum_fr1/desk`.

This experiment tested a feature-conditioned blend:

```text
D_final = D_base + lambda(x) * (D_lora - D_base)
```

The gate observes base-depth distribution, layout, gradient, RGB appearance,
and LoRA correction statistics. It predicts one of:

```text
lambda ∈ {0, 0.25, 0.50, 0.75, 1.0}
```

The candidate LoRA adapter is the rank-4 epoch-3 model because it produced the
best average AbsRel/RMSE.

## Gate training

- model: `HistGradientBoostingRegressor`;
- target: per-frame conservative oracle blend;
- groups: five NYU folds plus six TUM recordings;
- validation: leave-one-group-out;
- feature count: 27;
- GPU inference: RTX 3050 Laptop.

Oracle target counts across 1,515 frames:

| Blend | Frames |
| ---: | ---: |
| 0.00 | 252 |
| 0.25 | 59 |
| 0.50 | 101 |
| 0.75 | 166 |
| 1.00 | 937 |

The oracle result shows that a perfect gate would be much better than always
using LoRA:

| Method | Group-mean AbsRel | Group-mean RMSE | Group-mean delta1 |
| --- | ---: | ---: | ---: |
| Base | 18.665% | 0.4494 | 70.97% |
| Always LoRA | **10.922%** | **0.3121** | **85.87%** |
| Learned gate | 13.433% | 0.3455 | 78.62% |
| Oracle blend | **9.939%** | **0.3034** | **87.79%** |

However, this global learned-gate number is invalid as an end-to-end OOF
result: for training groups, the LoRA adapter itself was trained on those
frames. The important result is the three validation groups.

## Validation groups

| Group | Base AbsRel | LoRA AbsRel | Gate AbsRel | Gate mean blend |
| --- | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 12.550% | **9.401%** | 9.443% | 0.873 |
| `tum_fr1/desk` | **9.514%** | 12.473% | 12.303% | 0.727 |
| weak texture | 54.179% | **44.574%** | 44.992% | 0.935 |

The gate does not solve the target problem:

- `fr1/desk` remains about 2.79 percentage points worse than base;
- `fr1/desk` still uses 72.7% of the harmful LoRA correction;
- weak-texture performance is slightly worse than always using LoRA.

## Root cause

The gate was trained mostly on frames where LoRA was evaluated in-sample.
Those frames contain few examples of genuine LoRA harm. As a result, the gate
cannot learn the failure behavior that appears on a held-out recording.

This is an end-to-end validation design issue, not just a model-capacity issue.

## Decision

The feature-conditioned gate is rejected for deployment and Bonn testing.

Do not train a final gate on in-sample LoRA predictions.

## Required next design

The next gate needs real OOF LoRA predictions:

1. select 3–4 grouped folds over NYU scene folds and TUM recordings;
2. train one LoRA adapter per fold, excluding the validation groups;
3. collect base and LoRA predictions for every held-out group;
4. train the gate only on these genuinely OOF predictions;
5. evaluate the gate with another group-level split before freezing;
6. keep Bonn fully untouched.

This requires several LoRA training runs, but it is the only way to teach the
gate the actual distribution of harmful adaptation.

## Files

- `fit_lora_gate.py`: gate data generation and grouped evaluation;
- `runs/gate_rank4_20261130/gate_model.joblib`;
- `runs/gate_rank4_20261130/gate_data.npz`;
- `runs/gate_rank4_20261130/metrics.json`.
