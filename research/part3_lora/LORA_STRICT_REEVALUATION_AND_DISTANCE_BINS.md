# LoRA strict re-evaluation and distance-bin ablation

Date: 2026-11-30

## Purpose

Re-evaluate all archived LoRA adapters under one frozen protocol and determine
whether the LoRA correction should be applied uniformly or separately to near,
middle, and far depth regions.

## Protocol

- sequence: TUM `fr1/desk`;
- frozen one-to-one manifest: 573 RGB-depth pairs;
- 573 unique RGB files and 573 unique depth files;
- original resolution: 640 x 480;
- evaluation crop: `[45:471, 41:601]`;
- GT conversion: `uint16 / 5000 = metres`;
- runtime scale estimator: central 50% x 50% median;
- scale clip: `log-ratio in [-0.3, 0.3]`;
- uniform center blend: 0.5;
- distance bins are selected from base-predicted depth, never GT;
- hardware: local RTX 3050 Laptop.

The base prediction was cached once and reused by every adapter.

## Previous adapters re-evaluated

Direct adapter output:

| Adapter | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | **9.595%** | 0.16655 m | **0.10517 m** | 94.145% | +2.635% |
| Rank-4 | 12.515% | 0.19000 m | 0.12521 m | 82.052% | +6.417% |
| Rank-2 | 12.659% | 0.19095 m | 0.12799 m | 82.071% | +5.712% |
| Rank-2 harm | 12.229% | 0.17841 m | 0.11915 m | 82.930% | +6.968% |
| Trained scale-anchor | 13.761% | 0.18309 m | 0.13391 m | 84.264% | +11.559% |
| Trained scale-regularized | 12.751% | 0.19028 m | 0.12634 m | 81.665% | +7.090% |

After runtime center-median alignment and the frozen 0.5 blend:

| Adapter | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 9.595% | 0.16655 m | 0.10517 m | 94.145% | +2.635% |
| **Rank-4** | **9.411%** | 0.16532 m | **0.10340 m** | 94.187% | +2.434% |
| Rank-2 | 9.437% | 0.16647 m | 0.10431 m | 94.261% | **+2.278%** |
| Rank-2 harm | 9.465% | **0.16489 m** | 0.10374 m | **94.296%** | +2.417% |
| Trained scale-anchor | 9.476% | 0.16617 m | 0.10430 m | 93.950% | +2.541% |
| Trained scale-regularized | 9.462% | 0.16621 m | 0.10438 m | 94.229% | +2.356% |

### Interpretation

- All five adapters need runtime scale correction on this sequence.
- The trained scale-anchor removes catastrophic failure only after the
  deployment transform is applied; its raw output has the largest positive
  scale shift.
- Rank-4 remains the best all-round source adapter on the strict split:
  lowest AbsRel and MAE, and the best RMSE among the non-harm models.
- Rank-2 harm has the best RMSE and delta1 by a small margin, but previously
  sacrificed much more performance on NYU and weak texture. The desk-only
  result is not sufficient to replace rank-4 overall.
- The old 596-row ordering is broadly reproduced, but the exact values change.
  Strict 573-pair numbers should now be treated as canonical for this sequence.

## Distance-bin ablation

The runtime transform after scale alignment is:

```text
aligned_log = log(D_lora) - center_median_scale

D_final = exp(
    log(D_base)
    + lambda(depth_bin) * (aligned_log - log(D_base))
)
```

`lambda = 0` preserves base output. `lambda = 1` applies the complete aligned
LoRA correction. Bins use base-predicted depth:

- near: `< 2 m`;
- middle: `2-4 m`;
- far: `>= 4 m`.

Rank-4 per-bin result:

| Predicted-depth bin | Pixels | Base AbsRel | Raw AbsRel | Scale-aligned AbsRel | Center-half AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near `< 2 m` | 111,425,294 | 9.582% | 12.632% | **9.283%** | 9.368% |
| Middle `2-4 m` | 9,177,903 | **9.760%** | 11.089% | 10.275% | 9.937% |
| Far `>= 4 m` | 852 | **17.242%** | 17.541% | 17.689% | 17.432% |

Best in-sample lambda by AbsRel:

| Bin | Best lambda | AbsRel |
| --- | ---: | ---: |
| Near | 1.00 | 9.283% |
| Middle | 0.00 | 9.760% |
| Far | 0.00 | 17.242% |

Combining those per-bin choices gives a no-training diagnostic result:

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 9.595% | 0.16655 m | 0.10517 m | 94.145% | +2.635% |
| Uniform center-0.5 | 9.411% | 0.16532 m | 0.10340 m | 94.187% | +2.434% |
| Distance-adaptive oracle | **9.319%** | **0.16401 m** | **0.10218 m** | **94.213%** | **+2.363%** |

The LoRA correction is beneficial in the near field, neutral-to-harmful in the
middle field, and should remain disabled in the far field. The far bin contains
only 852 pixels across the entire sequence, so its result is not statistically
meaningful and must not be used to tune a production rule by itself.

## Scientific boundary

The distance-adaptive lambda values above are selected on the same 573 frames
used for evaluation. They are therefore an **oracle diagnostic**, not a final
held-out result.

The deployable rule must use base-predicted depth only. Its thresholds and
lambda values must be selected on separate development recordings and frozen
before evaluation on a newly declared unseen sequence.

## Decision

- Keep rank-4 as the current source adapter for the next development iteration.
- Freeze center-median scale alignment.
- Treat uniform 0.5 as the conservative baseline.
- Treat near/middle/far `(1.0, 0.0, 0.0)` as a promising candidate, not yet a
  final method.
- Select the deployable lambda schedule on independent development data before
  using any fresh blind test.

## Artifacts

- `evaluate_all_lora_strict.py`: reproducible multi-adapter and distance-bin
  evaluation;
- `runs/fr1_desk_strict573_all_adapters_20261130/all_adapters_metrics.json`;
- `runs/fr1_desk_strict573_all_adapters_20261130/per_frame.csv`;
- `runs/fr1_desk_strict573_all_adapters_20261130/*_summary.json`;
- `runs/fr1_desk_strict573_all_adapters_20261130/*_predictions.npy`.
