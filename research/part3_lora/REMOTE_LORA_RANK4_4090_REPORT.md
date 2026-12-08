# Remote LoRA Rank-4 Training Result

Date: 2026-11-30

## Configuration

- GPU: NVIDIA RTX 4090 24 GB;
- base model: UniDepthV2-Small `unidepth-v2-vits14`;
- LoRA targets: `attn.qkv` and `attn.proj` in DINOv2 blocks 6–11;
- rank: 4;
- alpha: 8;
- dropout: 0.05;
- trainable parameters: 55,296 / 34,239,619;
- batch size: 2;
- gradient accumulation: 2;
- AdamW learning rate: 1e-4;
- training size: 462 × 616;
- maximum epochs: 12;
- early-stopping patience: 3.

## Training

The run stopped early after epoch 6.

Best epoch: **3**

| Epoch | Train loss | Validation AbsRel | Validation RMSE | Validation delta1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.146795 | 24.020% | 0.4718 | 62.21% |
| 2 | 0.115108 | 21.402% | 0.4412 | 62.61% |
| 3 | 0.103463 | **20.473%** | **0.4250** | **63.93%** |
| 4 | 0.095963 | 21.280% | 0.4373 | 63.20% |
| 5 | 0.095556 | 21.085% | 0.4284 | 63.19% |
| 6 | 0.091586 | 21.820% | 0.4367 | 63.00% |

The validation sample used during training contains 180 frames. Training took
232.6 seconds and peak VRAM was 1.757 GB.

## Complete validation comparison

The downloaded adapter was evaluated locally on all 399 frames from the three
validation groups:

- `nyu_fold_0`;
- `tum_fr1/desk`;
- `tum_fr3/structure_notexture_near`.

This validation uses the 462 × 616 packaged training resolution and is a
development comparison, not the official final 480 × 640 crop evaluation.

### Overall

| Metric | Base UniDepth | LoRA epoch 3 | Change |
| --- | ---: | ---: | ---: |
| AbsRel | 24.235% | **20.749%** | **-3.485 pp** |
| RMSE | 0.5084 m | **0.4233 m** | **-0.0852 m** |
| MAE | 0.3361 m | **0.2795 m** | **-0.0566 m** |
| delta1 | **66.46%** | 63.74% | -2.72 pp |

Relative AbsRel improvement: approximately **14.38%**.

### Per group

| Group | Frames | Base AbsRel | LoRA AbsRel | AbsRel change | Base RMSE | LoRA RMSE | Base delta1 | LoRA delta1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 159 | 12.495% | **9.395%** | **-3.100 pp** | 0.5805 | **0.4809** | 88.52% | **92.44%** |
| `tum_fr1/desk` | 120 | **9.498%** | 12.480% | **+2.982 pp** | **0.1665** | 0.1886 | **93.49%** | 82.20% |
| `tum_fr3/structure_notexture_near` | 120 | 54.673% | **45.067%** | **-9.606 pp** | 0.5804 | **0.4722** | **9.84%** | 4.38% |

Group-equal AbsRel:

- base: 25.555%;
- LoRA: 22.314%;
- change: -3.241 pp.

## Conclusion

LoRA is clearly learning useful adaptation:

- NYU validation improves strongly;
- the difficult weak-texture sequence improves strongly in AbsRel and RMSE;
- overall AbsRel and RMSE improve substantially.

However, the model is not ready for final Bonn testing:

- `tum_fr1/desk` AbsRel worsens by about 2.98 percentage points;
- `tum_fr1/desk` delta1 drops by about 11.3 percentage points;
- weak-texture delta1 also drops despite lower AbsRel;
- therefore the current LoRA trades better average error for worse per-pixel
  tolerance on some domains.

The current adapter should be treated as a successful technical smoke/first
development run, not a deployable model.

## Next development step

Before testing on a fresh Bonn blind set:

1. perform leave-one-group-out LoRA validation, or at least rotate the
   validation groups;
2. test rank 2 and rank 4 with the same split;
3. add a group-harm penalty to the LoRA loss;
4. evaluate whether `fr1/desk` recovers with a lower learning rate or fewer
   trainable blocks;
5. keep all Bonn sequences out of these development decisions;
6. freeze the winning adapter and preprocessing before the next blind test.

## Files

- `runs/remote_lora_rank4_4090/best_adapter.pt`;
- `runs/remote_lora_rank4_4090/last_adapter.pt`;
- `runs/remote_lora_rank4_4090/metrics.json`;
- `runs/remote_lora_rank4_4090/run_config.json`;
- `runs/remote_lora_rank4_4090/lora_rank4_4090.log`;
- `runs/remote_lora_rank4_4090/base_validation_grouped.json`;
- `runs/remote_lora_rank4_4090/lora_validation_grouped.json`.
