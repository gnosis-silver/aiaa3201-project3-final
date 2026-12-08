# Scale-anchored LoRA training result

Date: 2026-11-30

## Purpose

The previous post-hoc ablation showed that removing a per-frame global scale
offset makes LoRA much safer on `tum_fr1/desk`.

This experiment trained a rank-4 LoRA through the scale-anchored, 50% blended
output:

```text
s = mean(clip(log(D_lora / D_base), -0.3, 0.3))
D_aligned = D_lora * exp(-s)
D_final = D_base * exp(0.5 * log(D_aligned / D_base))
```

Training additionally used:

- group-balanced batches;
- one sample from each of eight training groups;
- mean raw-harm weight 0.5;
- worst-group harm weight 0.25;
- scale penalty 0.01;
- maximum 8 epochs;
- early-stopping patience 2.

## Training

- GPU: RTX 4090;
- trainable parameters: 55,296;
- best epoch: 3;
- early stopped after epoch 5;
- peak VRAM: 6.211 GB;
- run time: 157.76 seconds.

Training validation:

| Epoch | AbsRel | RMSE | delta1 |
| ---: | ---: | ---: | ---: |
| 1 | 23.803% | 0.5014 | 67.09% |
| 2 | 23.754% | 0.5021 | 67.15% |
| 3 | **23.690%** | **0.5000** | **67.23%** |
| 4 | 24.237% | 0.5026 | 64.72% |
| 5 | 24.593% | 0.5006 | 64.21% |

## Complete 399-frame development comparison

### Overall

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 24.235% | 0.5084 | 0.3361 | 66.46% |
| Direct rank 4 | **20.749%** | **0.4233** | **0.2795** | 63.74% |
| Post-hoc scale-half | 25.014%* | 0.4325 | 0.3164 | **64.94%** |
| Trained scale-anchor | 24.080% | 0.4983 | 0.3338 | **66.63%** |

`*` Post-hoc scale-half is a three-group equal mean from the ablation runner.
Base and trained scale-anchor rows above are pixel-weighted. The direct
comparison below uses the same per-group outputs.

### Per-group AbsRel

| Group | Base | Trained scale-anchor |
| --- | ---: | ---: |
| `nyu_fold_0` | 12.495% | **12.255%** |
| `tum_fr1/desk` | 9.498% | **9.462%** |
| weak texture | 54.673% | **54.545%** |

The trained model improves all three groups, but only very slightly.

### Per-group delta1

| Group | Base | Trained scale-anchor |
| --- | ---: | ---: |
| `nyu_fold_0` | 88.52% | **89.11%** |
| `tum_fr1/desk` | 93.49% | 93.29% |
| weak texture | 9.84% | 9.66% |

The two TUM groups lose less than one delta1 percentage point. NYU improves.

## Full-resolution fr1/desk check

Original 480 × 640 images with the official crop:

| Method | AbsRel | RMSE | MAE | delta1 | signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | **9.641%** | 0.16609 | 0.10563 | **94.26%** | **+2.44%** |
| Trained scale-anchor | 9.645% | **0.16605** | **0.10538** | 93.58% | +2.69% |

The catastrophic degradation has disappeared, but the model no longer gains on
this sequence.

## Comparison with post-hoc scale-half

On full-resolution `fr1/desk`, applying the post-hoc scale-half transform to the
original rank-4 adapter gave:

```text
AbsRel: 9.463%
RMSE:   0.16660 m
delta1: 94.08%
```

The trained scale-anchor model gives:

```text
AbsRel: 9.645%
RMSE:   0.16605 m
delta1: 93.58%
```

Thus training through the final blended output over-constrained the local
correction and removed most of its useful signal.

## Decision

The trained scale-anchor is stable but underpowered. It is not the final model.

The key lesson is:

```text
Do not train depth loss directly through the aggressively damped deployment
output. It suppresses both harmful and useful corrections.
```

The preferable next design is:

1. train LoRA on raw LoRA depth with a scale regularizer;
2. keep the local correction capability;
3. apply scale-half or a calibrated blend only at inference;
4. use truly OOF LoRA outputs to fit any blend gate.

Proposed scale-regularized objective:

```text
L = L_depth(D_lora, GT)
    + lambda_scale * mean(log(D_lora / D_base))^2
```

with no backpropagation through the final 0.5 blend.

## Files

- `runs/remote_lora_scale_anchored_4090/best_adapter.pt`;
- `runs/remote_lora_scale_anchored_4090/metrics.json`;
- `runs/remote_lora_scale_anchored_4090/lora_validation_grouped.json`;
- `runs/remote_lora_scale_anchored_4090/fr1_desk_fullres/metrics.json`;
- `runs/remote_lora_scale_anchored_4090/fr1_desk_fullres/per_frame_fullres.csv`.
