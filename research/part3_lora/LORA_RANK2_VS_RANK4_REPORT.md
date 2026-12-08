# LoRA rank-2 versus rank-4 comparison

Date: 2026-11-30

## Purpose

The rank-4 LoRA improved overall AbsRel and RMSE but degraded
`tum_fr1/desk` and lowered delta1.

The rank-2 experiment tested whether the degradation was caused by excessive
adapter capacity:

- rank: 2 instead of 4;
- trainable blocks: 4 instead of 6;
- learning rate: 5e-5 instead of 1e-4;
- epochs: maximum 6;
- patience: 2.

All other data and evaluation settings were unchanged.

## Training

Rank-2 training:

- GPU: RTX 4090;
- trainable parameters: 18,432;
- best epoch: 4;
- run time: 221.18 seconds;
- peak VRAM: 1.696 GB;
- no validation improvement after epoch 4 at the sixth-epoch limit.

Rank-4 training:

- trainable parameters: 55,296;
- best epoch: 3;
- run time: 232.60 seconds;
- peak VRAM: 1.757 GB;
- early stopped after epoch 6.

## Complete 399-frame comparison

The evaluation contains:

- `nyu_fold_0`: 159 frames;
- `tum_fr1/desk`: 120 frames;
- `tum_fr3/structure_notexture_near`: 120 frames.

### Overall

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base UniDepth | 24.235% | 0.5084 m | 0.3361 m | **66.46%** |
| LoRA rank 4, epoch 3 | **20.749%** | **0.4233 m** | **0.2795 m** | 63.74% |
| LoRA rank 2, epoch 4 | 21.656% | 0.4459 m | 0.2916 m | 65.63% |

Relative to base:

| Method | AbsRel change | RMSE change | delta1 change |
| --- | ---: | ---: | ---: |
| rank 4 | **-3.485 pp** | **-0.0852 m** | -2.72 pp |
| rank 2 | -2.579 pp | -0.0625 m | **-0.84 pp** |

### Per group

| Group | Base AbsRel | Rank 4 | Rank 2 |
| --- | ---: | ---: | ---: |
| `nyu_fold_0` | 12.495% | **9.395%** | 9.555% |
| `tum_fr1/desk` | **9.498%** | 12.480% | 12.534% |
| `tum_fr3/structure_notexture_near` | 54.673% | **45.067%** | 47.838% |

| Group | Base delta1 | Rank 4 | Rank 2 |
| --- | ---: | ---: | ---: |
| `nyu_fold_0` | 88.52% | **92.44%** | 91.83% |
| `tum_fr1/desk` | **93.49%** | 82.20% | 82.25% |
| `tum_fr3/structure_notexture_near` | 9.84% | 4.38% | **11.61%** |

## Conclusion

Rank 2 partially improves reliability:

- overall delta1 is much closer to base than rank 4;
- weak-texture delta1 exceeds base;
- NYU still improves strongly.

However, reducing capacity does not solve the main domain problem:

- `fr1/desk` AbsRel still rises by about 3.0 percentage points;
- `fr1/desk` delta1 still falls by about 11.2 percentage points;
- rank 2 gives up substantial overall AbsRel and RMSE improvement.

The root cause is therefore not simply excessive LoRA capacity. Even a small
global adapter learns a correction direction that harms one validation domain.

## Decision

Current status: **not ready for Bonn final testing.**

The next model should not just reduce rank further. It needs one of:

1. domain-balanced group loss with an explicit worst-group harm penalty;
2. a continuous raw/LoRA blend selected by image features;
3. a confidence head trained to abstain on `fr1/desk`-like scenes;
4. a leave-one-recording-out training and selection protocol.

Bonn remains untouched for this model-development stage.

## Archived files

- `runs/remote_lora_rank4_4090/`;
- `runs/remote_lora_rank2_stable_4090/`;
- `runs/remote_lora_rank4_4090/base_validation_grouped.json`;
- `runs/remote_lora_rank4_4090/lora_validation_grouped.json`;
- `runs/remote_lora_rank2_stable_4090/lora_validation_grouped.json`.
