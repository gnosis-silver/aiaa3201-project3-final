# LoRA benefit gate v2

Date: 2026-12-02

## Result

The first regression gate could blend Base and LoRA continuously, but it still
used too much LoRA on TUM `fr2/desk`.

The working candidate is now a **benefit classifier with causal video
smoothing**:

```text
p_t = P(raw LoRA is better than Base on frame t)
p_bar_t = mean(p[max(0, t-20) ... t])

alpha_t = 1.0 if p_bar_t >= 0.8
alpha_t = 0.0 otherwise

D_final = Base * exp(alpha_t * (log(LoRA) - log(Base)))
```

This gate requires no GT at inference. It outputs Base unless the recent video
window provides strong evidence that LoRA is beneficial.

## Development data

The gate was developed with complete-sequence leave-one-group-out validation on
1,050 frames from seven groups:

| Domain | Group | Frames |
| --- | --- | ---: |
| TUM | `fr2/desk` | 150 |
| TUM | `fr3/nostructure_notexture_far` | 150 |
| Bonn | `balloon` | 150 |
| Bonn | `crowd` | 150 |
| Bonn | `kidnapping_box` | 150 |
| Bonn | `removing_obstructing_box` | 150 |
| Bonn | `static` | 150 |

The four previously consumed fresh Bonn test sequences and the earlier Bonn
final sets were excluded.

The TUM groups are OOF with respect to the LoRA adapter. They were used only as
gate development data and are not claimed as new final evidence.

## Runtime features

The gate uses 45 features derived only from:

- Base depth distribution and spatial layout;
- Base depth gradients and edge density;
- LoRA/Base log-depth ratio distribution;
- near/middle/far disagreement;
- RGB brightness, texture, gradient and saturation;
- Base and LoRA confidence statistics;
- Base/LoRA confidence ratio.

No feature uses GT, sequence name, dataset identity, camera calibration or
future frames.

## Why a classifier

Direct regression to the per-frame oracle alpha overcorrected on TUM:

| Method | Sequence-equal AbsRel |
| --- | ---: |
| Base | 16.942% |
| Raw LoRA | **14.081%** |
| Best first-pass regression gate | 13.299% |
| Oracle per-frame blend | **11.927%** |

Although the regression gate had low average AbsRel, it selected mean
`alpha=0.522` on `fr2/desk` and increased that group's AbsRel by 0.304 pp and
RMSE by 0.047 m. It failed the safety constraints.

The classifier instead learns:

```text
is raw LoRA better than Base by a reliable margin?
```

Only a strong, temporally stable positive probability enables LoRA.

## Frozen causal OOF result

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 16.942% | 0.43910 m | 0.35434 m | 66.675% |
| Raw LoRA | 14.081% | 0.35432 m | 0.28397 m | 75.321% |
| **Frozen gate** | **14.873%** | **0.38745 m** | **0.30323 m** | **74.469%** |
| Per-frame oracle | **11.927%** | **0.32009 m** | **0.24153 m** | **80.145%** |

The gate improves over Base:

- AbsRel: `-2.069` percentage points;
- RMSE: `-0.05165 m`;
- MAE: `-0.05111 m`;
- delta1: `+7.794` percentage points.

The gate is more conservative than always using LoRA, but its purpose is to
avoid domain failure rather than maximize the Bonn average.

## Per-group OOF

| Group | Base AbsRel | Raw LoRA AbsRel | Gate AbsRel | Oracle AbsRel | Mean alpha |
| --- | ---: | ---: | ---: | ---: | ---: |
| TUM `fr2/desk` | **9.576%** | 13.652% | 9.774% | 6.589% | 0.027 |
| TUM weak/far | 30.643% | 34.030% | 30.657% | **30.017%** | 0.007 |
| Bonn balloon | 18.742% | **11.793%** | 13.095% | 11.482% | 0.607 |
| Bonn crowd | 12.337% | **5.269%** | 9.558% | 5.038% | 0.307 |
| Bonn kidnapping | 16.901% | **9.106%** | 11.784% | 8.732% | 0.493 |
| Bonn removing obstructing | 16.102% | **13.344%** | 15.045% | 12.270% | 0.293 |
| Bonn static | 14.295% | **11.369%** | 14.199% | 9.359% | 0.047 |

The gate improves all five Bonn development groups over Base. It is close to
Base on both TUM groups.

## Safety constraints versus Base

| Group | AbsRel change | RMSE change | delta1 change |
| --- | ---: | ---: | ---: |
| TUM `fr2/desk` | +0.198 pp | +0.00385 m | -0.205 pp |
| TUM weak/far | +0.014 pp | +0.00020 m | 0.000 pp |
| Bonn balloon | -5.647 pp | -0.16553 m | +27.654 pp |
| Bonn crowd | -2.778 pp | -0.06241 m | +4.650 pp |
| Bonn kidnapping | -5.117 pp | -0.11761 m | +19.528 pp |
| Bonn removing obstructing | -1.057 pp | -0.01880 m | +2.326 pp |
| Bonn static | -0.096 pp | -0.00128 m | +0.609 pp |

All frozen thresholds pass:

- no sequence AbsRel degradation above 0.25 pp;
- no sequence RMSE degradation above 0.005 m;
- no sequence delta1 degradation above 1 pp.

## Runtime artifact

Frozen configuration:

```text
classifier: HistGradientBoostingClassifier
window: 21 frames
probability threshold: 0.8
LoRA alpha when enabled: 1.0
fallback alpha: 0.0
```

Artifacts:

- `gate_features.py`;
- `build_gate_data_v2.py`;
- `train_gate_v2.py`;
- `train_benefit_gate_v2.py`;
- `apply_lora_gate.py`;
- `configs/gate_oof_v1.json`;
- `runs/gate_oof_v2_20261202_r2/gate_data.npz`;
- `runs/gate_oof_v2_benefit_model_20261202/gate_model.joblib`;
- `runs/gate_oof_v2_benefit_model_20261202/metrics.json`;
- `runs/gate_apply_smoke_20261202/`.

Runtime usage:

```python
from gate_features import TemporalLoRABenefitGate

gate = TemporalLoRABenefitGate.load("gate_model.joblib")
gate.reset(sequence_id)
prediction, alpha, probability = gate.update(
    sequence_id,
    base_depth,
    lora_depth,
    rgb_uint8,
    base_confidence,
    lora_confidence,
)
```

## Limitations

- This is a development result, not a new blind test.
- Window and threshold were selected on the grouped OOF development result.
- `fr2/desk` still has a small `0.198 pp` AbsRel increase, under the predeclared
  `0.25 pp` limit but not zero.
- The gate is intentionally conservative and gives up part of the raw-LoRA Bonn
  gain.
- The current threshold only supports two states: Base or full LoRA. A later
  version may use calibrated probability bands for 0, 0.5 and 1.
- The model must be frozen and tested on a new, unused sequence before it is
  called deployable.

## Follow-up blind test

The frozen model was subsequently evaluated on four new, unused Bonn sequences
without changing any parameter. It passed every predeclared criterion and
improved AbsRel from 13.435% to 10.335% over Base. See
`LORA_BENEFIT_GATE_BLIND_REPORT.md`.

