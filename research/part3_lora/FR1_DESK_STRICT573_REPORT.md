# `fr1/desk` strict one-to-one evaluation

Date: 2026-11-30

## Purpose

The earlier full-resolution diagnostic used 596 close-time RGB-depth rows,
including 42 rows that reused a depth map. This run freezes a strict one-to-one
manifest before inference and reruns all methods on the same frames.

## Protocol

- sequence: TUM `fr1/desk`;
- association: TUM-style greedy one-to-one matching within 20 ms;
- RGB/depth pairs: 573;
- unique RGB files: 573;
- unique depth files: 573;
- resolution: original 640 x 480;
- evaluation crop: `[45:471, 41:601]`;
- depth conversion: `uint16 / 5000 = metres`;
- valid GT: finite, `0.001 <= depth <= 10 m`;
- hardware: local RTX 3050 Laptop, 4 GB.

No frame, GT pixel, crop, or mask is changed between methods.

## Main result

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base UniDepth | 9.595% | 0.16655 m | 0.10517 m | 94.145% | +2.635% |
| Direct rank-4 LoRA | 12.515% | 0.19000 m | 0.12521 m | 82.052% | +6.417% |
| Median-all scale alignment | 9.404% | 0.16696 m | 0.10396 m | 93.971% | +2.202% |
| **Center-median half blend** | **9.411%** | **0.16532 m** | **0.10340 m** | **94.187%** | **+2.434%** |

The selected center-median half blend improves all five reported metrics over
base:

- AbsRel: 9.595% to 9.411%;
- RMSE: 0.16655 m to 0.16532 m;
- MAE: 0.10517 m to 0.10340 m;
- delta1: 94.145% to 94.187%;
- absolute signed bias: 2.635% to 2.434%.

The scale transform uses no GT:

```text
runtime_valid = finite(D_base), finite(D_lora), both > 0.001

delta = clip(log(D_lora / D_base), -0.3, 0.3)
center = central 50% x 50% of the image, intersected with runtime_valid
s = median(delta[center])

D_aligned = D_lora * exp(-s)
D_final = D_base * exp(0.5 * log(D_aligned / D_base))
```

## Interpretation

The strict protocol reproduces the same failure and correction as the earlier
diagnostic:

1. direct LoRA raises AbsRel by 2.92 percentage points;
2. direct LoRA raises signed bias from +2.64% to +6.42%;
3. only 209 / 573 frames improve under direct rank-4 LoRA;
4. runtime-only scale anchoring recovers base performance;
5. the center-median half blend then improves all tested aggregate metrics.

Therefore:

- `fr1/desk` is not corrupted;
- the reuse of 42 depth maps was an indexing issue, not the failure mechanism;
- the direct adapter has a systematic metric-scale drift;
- the no-training scale-anchor correction is a valid first-layer deployment
  safeguard.

## Decision

Use this 573-pair manifest for formal `fr1/desk` comparisons. Keep the original
596-row diagnostic only as a historical exploratory result. Freeze the
center-median scale estimator and 0.5 blend before the next ablation.

## Artifacts

- `runs/fr1_desk_strict_pairs_20261130.csv`: frozen 573-pair manifest;
- `runs/fr1_desk_strict573_diagnostic_20261130/metrics.json`: aggregate result;
- `runs/fr1_desk_strict573_diagnostic_20261130/per_frame_fullres.csv`:
  per-frame result and scale estimates;
- `diagnose_fr1_desk_fullres.py`: reproducible evaluation entry point;
- `audit_fr1_desk_data.py`: independent dataset and timestamp audit.
