# LoRA Worst-Group Harm Penalty Result

Date: 2026-11-30

## Purpose

The previous LoRA runs improved overall AbsRel but degraded `tum_fr1/desk`.
This run added a direct penalty whenever LoRA was worse than the frozen base
model on a training batch.

Training used:

- group-balanced batches with one sample from each of eight training groups;
- rank 2;
- blocks 8–11;
- learning rate `5e-5`;
- harm margin 0.001;
- mean harm weight 2.0;
- worst-group harm weight 1.0;
- maximum 8 epochs;
- early stopping patience 2.

Loss:

```text
harm = relu(LoRA_loss - base_loss - 0.001)
loss = LoRA_loss + 2.0 * mean(harm) + 1.0 * max(harm)
```

## Training result

- best epoch: 3;
- early stopped after epoch 5;
- trainable parameters: 18,432;
- peak VRAM: 5.976 GB;
- training time: 130.05 seconds.

Training validation AbsRel:

| Epoch | AbsRel | RMSE | delta1 |
| ---: | ---: | ---: | ---: |
| 1 | 23.936% | 0.5035 | 64.31% |
| 2 | 23.497% | 0.4959 | 64.08% |
| 3 | **22.151%** | **0.4771** | 64.81% |
| 4 | 22.535% | 0.4801 | 65.00% |
| 5 | 22.879% | 0.4809 | 64.48% |

## Complete 399-frame evaluation

| Method | AbsRel | RMSE | delta1 |
| --- | ---: | ---: | ---: |
| Base UniDepth | **24.235%** | 0.5084 m | **66.46%** |
| rank 4, epoch 3 | **20.749%** | **0.4233 m** | 63.74% |
| rank 2, epoch 4 | 21.656% | 0.4459 m | 65.63% |
| rank 2 + harm, epoch 3 | 22.595% | 0.4741 m | 64.77% |

Per-group AbsRel:

| Group | Base | Rank 4 | Rank 2 | Rank 2 + harm |
| --- | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 12.495% | **9.395%** | 9.555% | 10.821% |
| `tum_fr1/desk` | **9.498%** | 12.480% | 12.534% | 12.115% |
| `tum_fr3/structure_notexture_near` | 54.673% | **45.067%** | 47.838% | 49.442% |

Per-group delta1:

| Group | Base | Rank 4 | Rank 2 | Rank 2 + harm |
| --- | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 88.52% | **92.44%** | 91.83% | 90.32% |
| `tum_fr1/desk` | **93.49%** | 82.20% | 82.25% | 83.08% |
| `tum_fr3/structure_notexture_near` | 9.84% | 4.38% | **11.61%** | 10.29% |

## Interpretation

The harm penalty partially reduces the worst `fr1/desk` harm:

```text
12.534% -> 12.115%
```

But it does not recover raw performance:

```text
raw 9.498% vs harm-penalized 12.115%
```

It also sacrifices substantial useful adaptation:

- NYU improves only from 12.495% to 10.821% instead of 9.395–9.555%;
- weak texture improves only to 49.442% instead of 45.067–47.838%;
- overall AbsRel is worse than both previous LoRA variants;
- overall delta1 remains below raw.

The global harm penalty is therefore too blunt: it reduces useful adaptation
on good groups without correcting the wrong direction on the bad group.

## Decision

The LoRA branch remains not ready for Bonn final testing.

The next LoRA experiment should not add another global penalty. It should use a
feature-conditioned blend:

```text
D_final = D_base + λ(x) * (D_lora - D_base)
```

where `λ(x)` can approach zero for `fr1/desk`-like scenes while retaining the
gains on NYU and weak-texture scenes. The gate must be selected using only
NYU+TUM development groups and frozen before any Bonn test.

## Files

- `runs/remote_lora_rank2_harm_4090/best_adapter.pt`;
- `runs/remote_lora_rank2_harm_4090/metrics.json`;
- `runs/remote_lora_rank2_harm_4090/lora_validation_grouped.json`;
- `runs/remote_lora_rank2_harm_4090/source_archive.tar.gz`.
