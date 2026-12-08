# Visual/OOD risk gate v4

Date: 2026-12-02

## Purpose

The binary gate passed Bonn and TUM-oriented development checks but failed the
DIODE blind test through a small number of false-positive LoRA activations.

This first-stage revision adds:

- UniDepth encoder visual embeddings;
- PCA-based visual representation;
- kNN OOD distance;
- conservative center/raw improvement lower bounds;
- causal score smoothing;
- Base fallback.

No LoRA retraining was performed.

## Development data

The v4 gate used five independently collected development sequences:

| Group | Frames |
| --- | ---: |
| TUM `fr1/plant` | 200 |
| TUM `fr2/large_no_loop` | 200 |
| Bonn `balloon2` | 200 |
| Bonn `placing_nonobstructing_box` | 200 |
| Bonn `removing_nonobstructing_box` | 200 |

Total: 1,000 frames.

Validation uses leave-one-whole-sequence-out.

DIODE was not used for training, feature fitting, PCA, OOD calibration,
threshold selection, or model selection. It was already consumed by the
previous blind test.

## Features

### Existing statistics

The existing 45 runtime features include:

- Base depth distribution and layout;
- Base/LoRA log-depth discrepancy;
- near/middle/far scale differences;
- RGB texture and saturation;
- Base/LoRA confidence statistics.

### UniDepth visual embedding

The final DINOv2 encoder layer provides:

```text
CLS token:          384 dimensions
spatial mean:       384 dimensions
combined:           768 dimensions
```

Each 384-dimensional half is independently L2-normalized before PCA.

For each leave-one-sequence-out fold:

```text
fit StandardScaler on training sequences
fit whitened PCA to 32 dimensions
fit feature regressors on 45 statistics + 32 visual dimensions
```

## Conservative improvement model

For each frame:

```text
raw_gain    = AbsRel(Base) - AbsRel(Raw LoRA)
center_gain = AbsRel(Base) - AbsRel(Center-aligned LoRA)
```

Two quantile regressors predict the lower bounds:

```text
q10
q25
```

The selected model uses the q10 lower bound.

## OOD guard

A five-neighbour distance is computed in PCA embedding space:

```text
OOD ratio = validation distance / training 99th-percentile distance
```

The selected OOD rule is:

```text
if OOD ratio > 1.0:
    use Base
```

This guard did not trigger on the five development groups, but is retained as
a safety mechanism for genuinely unseen features.

## Selection rule

```text
smooth q10 center/raw gain over an 11-frame causal window

if OOD ratio > 1.0:
    Base
elif raw_gain > 0.001 and raw_gain >= center_gain:
    Raw LoRA
elif center_gain > 0.001:
    Center-aligned LoRA
else:
    Base
```

All gains and OOD statistics use runtime inputs only.

## OOF result

Sequence-equal development metrics:

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 13.099% | **0.47305 m** | 0.34444 m | 80.504% |
| Center-aligned | 12.700% | **0.45402 m** | 0.33275 m | 80.902% |
| Raw LoRA | **12.228%** | 0.44703 m | 0.34591 m | **81.988%** |
| Visual risk gate | 12.961% | 0.46870 m | 0.34118 m | 80.732% |
| Per-frame expert oracle | **9.793%\*** | — | — | — |

`*` The oracle value is a frame-mean diagnostic and is not directly comparable
to the sequence-equal table.

The visual risk gate improves Base AbsRel by `0.139 pp`, RMSE by `0.00434 m`,
MAE by `0.00326 m`, and delta1 by `0.228 pp`.

## Per-group behavior

| Group | Base | Center | Raw | Gate | Base/Center/Raw selections |
| --- | ---: | ---: | ---: | ---: | --- |
| `fr1/plant` | 16.109% | 15.931% | 14.659% | 16.109% | 200/0/0 |
| `fr2/large_no_loop` | 18.283% | 17.098% | 25.550% | 18.283% | 200/0/0 |
| `balloon2` | 18.156% | 17.614% | 11.347% | 18.156% | 200/0/0 |
| `placing_nonobstructing_box` | 5.394% | 5.304% | 4.623% | 4.784% | 181/0/19 |
| `removing_nonobstructing_box` | 7.555% | 7.553% | 4.963% | 7.471% | 194/4/2 |

The gate is intentionally conservative:

- all TUM frames use Base;
- most Bonn frames use Base;
- Raw LoRA is used on 21 Bonn frames;
- Center-aligned LoRA is used on 4 Bonn frames.

## Safety checks versus Base

| Group | AbsRel change | RMSE change | delta1 change |
| --- | ---: | ---: | ---: |
| `tum_fr1_plant` | 0.000 pp | 0.00000 m | 0.000 pp |
| `tum_fr2_large_no_loop` | 0.000 pp | 0.00000 m | 0.000 pp |
| `bonn_balloon2` | 0.000 pp | 0.00000 m | 0.000 pp |
| `bonn_placing_nonobstructing_box` | -0.610 pp | -0.02056 m | +1.136 pp |
| `bonn_removing_nonobstructing_box` | -0.084 pp | -0.00116 m | -0.001 pp |

All group-level safety thresholds pass.

## Interpretation

The v4 gate is safer but currently underpowered. It recognizes the large-room
failure and avoids Raw LoRA there, but it also misses large potential gains,
especially on `balloon2`.

This is preferable to the failed DIODE binary gate as a first-stage candidate,
but it has no external blind evidence yet. DIODE cannot be reused, so a new
third-source test is required.

## Next development steps

1. Add center-aligned metrics to the seven older development groups and retrain
   v4 on the complete 12-group pool.
2. Replace hand-tuned q10/margin selection with calibrated conformal risk.
3. Add cross-scene visual embeddings from a second encoder if available.
4. Validate on a completely new TUM/Bonn split and a new third-party source.

## Artifacts

- `extract_gate_visual_embeddings.py`;
- `train_visual_risk_gate_v4.py`;
- `apply_visual_risk_gate.py`;
- `runs/gate_oof_v3_visual_embeddings_20261202/`;
- `runs/gate_oof_v3_visual_risk_model_20261202_r2/gate_model.joblib`;
- `runs/gate_oof_v3_visual_risk_model_20261202_r2/metrics.json`;
- `runs/visual_risk_gate_smoke_20261202/`.
