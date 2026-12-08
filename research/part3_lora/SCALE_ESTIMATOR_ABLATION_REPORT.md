# LoRA scale-estimator ablation

Date: 2026-11-30

## Purpose

The direct rank-4 LoRA has useful corrections but introduces a per-frame global
scale shift. This ablation compares runtime-only ways to estimate that shift.
No retraining was performed.

All methods use:

```text
D_aligned = D_lora * exp(-estimated_scale)
D_final = D_base * exp(0.5 * log(D_aligned / D_base))
```

Only the scale estimator changes. No GT is used to estimate scale.

## Scale estimators

- `median_all`: median log-depth ratio over all runtime-valid pixels;
- `trimmed_mean`: mean after removing the lower and upper 10%;
- `center_median`: median over the central 50% × 50% image region;
- `low_gradient_median`: median over the smoothest 60% of base-depth pixels;
- `high_confidence_median`: median over pixels whose base confidence is above
  its median;
- `high_confidence_low_gradient_median`: intersection of the two masks;
- `confidence_weighted_mean`: base-confidence-weighted mean.

## Group-equal validation

The three validation groups contain:

- `nyu_fold_0`;
- `tum_fr1/desk`;
- `tum_fr3/structure_notexture_near`.

| Method | AbsRel | RMSE | delta1 |
| --- | ---: | ---: | ---: |
| Base | 25.309% | 0.4499 | 64.08% |
| Direct LoRA | 21.993% | 0.3822 | 60.05% |
| Median all | 25.037% | 0.4366 | 64.56% |
| Trimmed mean | 25.044% | 0.4371 | 64.50% |
| **Center median** | 24.925% | 0.4366 | **64.91%** |
| Low-gradient median | 25.031% | 0.4361 | 64.65% |
| High-confidence median | 25.146% | 0.4395 | 64.24% |
| High-confidence + low-gradient | 24.972% | 0.4375 | 64.03% |
| Confidence-weighted mean | **24.892%** | 0.4366 | 64.44% |

`confidence_weighted_mean` has a slightly better group-mean AbsRel, but it
degrades `fr1/desk`. `center_median` is the best balanced estimator.

## Per-group AbsRel

| Group | Base | Center median | Confidence weighted |
| --- | ---: | ---: | ---: |
| `nyu_fold_0` | 12.372% | **11.927%** | 12.100% |
| `tum_fr1/desk` | 9.501% | **9.330%** | 9.679% |
| weak texture | 54.055% | **53.517%** | 52.897% |

Center median improves all three groups.

## Per-group delta1

| Group | Base | Center median |
| --- | ---: | ---: |
| `nyu_fold_0` | 88.59% | **89.50%** |
| `tum_fr1/desk` | 93.68% | **93.83%** |
| weak texture | 9.98% | **11.41%** |

Center median improves delta1 in all three groups.

## Full-resolution fr1/desk

Original 480 × 640 frames with the official crop:

| Method | AbsRel | RMSE | MAE | delta1 | signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 9.641% | 0.16609 | 0.10563 | 94.26% | +2.44% |
| Center-median scale-half | **9.466%** | **0.16493** | **0.10397** | **94.29%** | **+2.25%** |

All five metrics improve at full resolution.

## Decision

The first-layer winner is:

```text
raw rank-4 LoRA
+ central-region median log-scale alignment
+ 0.5 correction blend
```

This estimator should be frozen for the next layer.

The confidence-weighted estimator is not selected because it worsens
`fr1/desk`, despite a slightly lower overall AbsRel.

## Files

- `run_scale_estimator_ablation.py`;
- `runs/scale_estimator_ablation_20261130/metrics.json`;
- `runs/scale_estimator_ablation_20261130/per_frame.csv`;
- `runs/scale_estimator_ablation_20261130/fr1_desk_fullres_center/metrics.json`;
- `runs/scale_estimator_ablation_20261130/fr1_desk_fullres_center/per_frame_fullres.csv`.
