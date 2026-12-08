# fr1/desk Step 1: Full-resolution diagnostic

Date: 2026-11-30

## Scope

The previous LoRA development evaluation used the packaged 462 × 616 images.
This step re-ran inference at the original 480 × 640 resolution and applied
the official evaluation crop `[45:471, 41:601]`.

Frames: 596.

Evaluated:

- Base UniDepthV2-Small;
- LoRA rank 4, training epoch 3;
- LoRA rank 2, training epoch 4.

All methods used the same RGB, GT, crop and valid mask.

## Overall result

Pixel-weighted full-resolution metrics:

| Method | AbsRel | RMSE | MAE | delta1 | signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | **9.641%** | **0.1661 m** | **0.1056 m** | **94.25%** | **+2.44%** |
| rank 4 | 12.366% | 0.1884 m | 0.1240 m | 82.58% | +6.26% |
| rank 2 | 12.408%* | - | - | - | +5.40%* |

`*` The frame-mean table is 12.408%; the pixel-weighted rank-2 blend sweep was
not saved separately.

The full-resolution result confirms that the degradation is real. It is not
caused only by resizing to 462 × 616.

## Scale drift

For each frame:

```text
scale_offset = median(log(D_rank4 / D_base))
```

Across 596 frames:

| Statistic | log scale offset |
| --- | ---: |
| minimum | -0.1009 |
| p10 | -0.0140 |
| median | +0.0133 |
| p90 | +0.1351 |
| maximum | +0.2386 |

LoRA increases the median depth in **68.5%** of frames.

Correlation:

```text
scale offset vs rank-4 AbsRel degradation = +0.591
```

This is a moderate-to-strong relationship: frames where LoRA pushes depth
farther are substantially more likely to degrade.

## Blend behavior

Direct linear blending at full resolution gets worse monotonically:

| Blend λ | AbsRel | RMSE | delta1 |
| ---: | ---: | ---: | ---: |
| 0.00 | **9.641%** | **0.1661** | **94.25%** |
| 0.05 | 9.744% | 0.1666 | 93.74% |
| 0.25 | 10.184% | 0.1693 | 91.50% |
| 0.50 | 10.788% | 0.1742 | 89.08% |
| 0.75 | 11.503% | 0.1806 | 85.72% |
| 1.00 | 12.366% | 0.1884 | 82.58% |

Even a small 5% direct fusion already weakens the excellent base result.

## Scale-aligned LoRA

For each frame, align LoRA to the base median scale:

```text
D_aligned = D_rank4 / exp(median(log(D_rank4 / D_base)))
```

Result:

| Method | AbsRel | RMSE | MAE | delta1 | signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 9.641% | 0.1661 | 0.1056 | 94.25% | +2.44% |
| rank 4, scale aligned | **9.463%** | 0.1666 | **0.1046** | 94.08% | **+2.01%** |

Scale alignment:

- improves AbsRel by 0.178 percentage points over base;
- lowers signed bias from +2.44% to +2.01%;
- keeps RMSE nearly unchanged;
- keeps delta1 nearly unchanged;
- improves 350/596 frames, compared with 223/596 for direct LoRA.

## Interpretation

The main problem on `fr1/desk` is not that TUM GT is invalid.

Base UniDepth predicts this sequence well at full resolution. The LoRA adapter
then introduces a systematic positive depth/scale shift. Once that scale shift
is removed per frame using base depth as the metric anchor, LoRA no longer
degrades this sequence and gives a small additional improvement.

This points to a concrete next model:

```text
D_lora_aligned = D_lora / exp(median(log(D_lora / D_base)))
D_final = D_base * exp(lambda(x) * log(D_lora_aligned / D_base))
```

with `lambda(x)` bounded and trained only after genuine grouped LoRA OOF
predictions are available.

## Decision

- Dataset corruption is unlikely to be the main cause.
- Resize alone does not explain the degradation.
- The dominant failure mechanism observed here is LoRA metric-scale drift.
- The next experiment should train a scale-anchored LoRA and evaluate it on all
  validation groups before revisiting a gate.

## Files

- `runs/fr1_desk_fullres_diagnostic_20261130_r2/metrics.json`;
- `runs/fr1_desk_fullres_diagnostic_20261130_r2/per_frame_fullres.csv`;
- `diagnose_fr1_desk_fullres.py`.
