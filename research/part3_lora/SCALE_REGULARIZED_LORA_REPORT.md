# Scale-regularized raw-LoRA result

Date: 2026-11-30

## Purpose

The scale-anchored training run over-constrained the correction because the
depth loss was applied to the heavily damped final output.

This run instead trained raw LoRA depth with a scale regularizer:

```text
L = L_depth(D_lora, GT)
    + 2.0 * mean(
        clipped_mean(log(D_lora / D_base), -0.3, 0.3)^2
      )
```

The scale offset was computed without GT. Validation used the deployment
operation:

```text
D_aligned = D_lora * exp(-scale)
D_final = D_base * exp(0.5 * log(D_aligned / D_base))
```

## Training

- GPU: RTX 4090;
- rank: 4;
- blocks: 6–11;
- trainable parameters: 55,296;
- best epoch: 8;
- completed all 8 epochs;
- peak VRAM: 6.206 GB;
- run time: 248.19 seconds.

Training validation AbsRel:

| Epoch | AbsRel | RMSE | delta1 |
| ---: | ---: | ---: | ---: |
| 1 | 23.803% | 0.5014 | 67.09% |
| 2 | 23.754% | 0.5021 | 67.15% |
| 3 | 23.690% | 0.5000 | 67.23% |
| 4 | 24.237% | 0.5026 | 64.72% |
| 5 | 24.593% | 0.5006 | 64.21% |
| 6 | 23.827% | 0.5080 | 66.29% |
| 7 | 23.488% | 0.5130 | 66.55% |
| 8 | **23.517%** | 0.5128 | 66.74% |

## Complete 399-frame development evaluation

### Overall

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 24.235% | 0.5084 | 0.3361 | 66.46% |
| Direct rank-4 LoRA | **20.749%** | **0.4233** | **0.2795** | 63.74% |
| Post-hoc scale-half | 25.014%* | 0.4325 | 0.3164 | **64.94%** |
| Trained scale-anchor | 24.080% | 0.4983 | 0.3338 | **66.63%** |
| Scale-regularized raw LoRA | 24.117% | 0.5079 | 0.3354 | 66.46% |

`*` The post-hoc result is a three-group equal mean from the ablation runner.

### Per-group AbsRel

| Group | Base | Scale-regularized |
| --- | ---: | ---: |
| `nyu_fold_0` | 12.495% | **12.370%** |
| `tum_fr1/desk` | **9.498%** | 9.603% |
| weak texture | 54.673% | **54.376%** |

### Per-group delta1

| Group | Base | Scale-regularized |
| --- | ---: | ---: |
| `nyu_fold_0` | 87.97% | **88.83%** |
| `tum_fr1/desk` | **93.46%** | 92.83% |
| weak texture | 9.87% | **9.93%** |

## Original-resolution fr1/desk

Original 480 × 640 with official crop:

| Method | AbsRel | RMSE | MAE | delta1 | signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | **9.641%** | **0.16609** | **0.10563** | **94.26%** | **+2.44%** |
| Scale-regularized | 9.752% | 0.16658 | 0.10621 | 93.25% | +2.67% |

## Interpretation

The scale regularizer prevents the severe `fr1/desk` failure, but it still
does not retain enough LoRA capability:

- overall AbsRel improves only by about 0.12 percentage points;
- `fr1/desk` AbsRel is about 0.10 percentage points worse than base;
- full-resolution `fr1/desk` is about 0.11 percentage points worse in AbsRel
  and 1.01 percentage points worse in delta1;
- the weak-texture gain is small;
- post-hoc scale-half remains better balanced.

Increasing the global scale regularizer again would likely collapse the model
further toward base.

## Decision

The scale-regularized raw-LoRA model is retained as a completed ablation, but
it is not the preferred deployment candidate.

The best current development candidate remains:

```text
raw rank-4 LoRA
+ per-sequence smoothed scale alignment
+ 0.5 correction blend
```

## Recommended next step

1. Freeze the post-hoc scale-half candidate as a **rule**, not a trained model.
2. Evaluate this rule on a genuinely independent internal split.
3. Compare against the scale-regularized adapter.
4. If it remains stable, freeze it and predeclare fresh Bonn sequences.
5. Do not tune any parameter after those Bonn metrics are opened.

## Files

- `runs/remote_lora_scale_regularized_4090/best_adapter.pt`;
- `runs/remote_lora_scale_regularized_4090/metrics.json`;
- `runs/remote_lora_scale_regularized_4090/lora_validation_grouped.json`;
- `runs/remote_lora_scale_regularized_4090/fr1_desk_fullres/metrics.json`;
- `runs/remote_lora_scale_regularized_4090/fr1_desk_fullres/per_frame_fullres.csv`.
