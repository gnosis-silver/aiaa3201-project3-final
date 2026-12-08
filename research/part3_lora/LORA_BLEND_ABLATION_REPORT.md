# LoRA scale and drift ablation

Date: 2026-11-30

## Scope

This ablation uses no additional training. It evaluates base UniDepth and the
frozen rank-4 LoRA on the same 399 development frames:

- `nyu_fold_0`: 159 frames;
- `tum_fr1/desk`: 120 frames;
- `tum_fr3/structure_notexture_near`: 120 frames.

The packaged 462 × 616 development tensors are used for this ablation. The
separate full-resolution `fr1/desk` diagnostic is reported in
`FR1_DESK_STEP1_REPORT.md`.

## Methods

| ID | Method | Description |
| --- | --- | --- |
| A0 | Base | Raw UniDepth |
| A1 | Direct LoRA | `D_lora` |
| A2 | Scale raw | Align each frame by median log-depth ratio |
| A3 | Scale smooth | Use a five-frame median-filtered scale ratio |
| A4 | Clipped correction | Scale-smooth plus log correction clipped to ±0.05 |
| A5 | Scale half | 50% of the scale-smoothed local correction |
| A6 | Middle/far | Keep base below 2 m; use scale-smoothed LoRA farther away |
| A7 | Drift fallback | Use base when smoothed scale drift exceeds test thresholds |

For A2–A5, LoRA is first aligned to base metric scale:

```text
s = median(log(D_lora / D_base))
D_aligned = D_lora * exp(-s)
D_final = D_base * exp(lambda * log(D_aligned / D_base))
```

The alignment uses only base and LoRA predictions. It does not use GT.

## Group-equal results

| Method | AbsRel | RMSE | delta1 |
| --- | ---: | ---: | ---: |
| Base | 25.443% | 0.4420 | 63.77% |
| Direct LoRA | **22.199%** | **0.3793** | 59.73% |
| Scale raw | 25.188% | 0.4401 | 64.51% |
| Scale smooth | 25.005% | 0.4332 | 64.90% |
| Clipped correction | 25.133% | 0.4360 | 64.44% |
| **Scale half** | **25.014%** | **0.4325** | **64.94%** |
| Middle/far | 25.460% | 0.4361 | 64.02% |
| Drift fallback | 25.315% | 0.4361 | 63.82% |

## Per-group AbsRel

| Group | Base | Direct LoRA | Scale raw | Scale smooth | Scale half |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 12.550% | **9.401%** | 12.137% | 11.260% | 11.656% |
| `tum_fr1/desk` | 9.564% | 12.598% | 9.434% | 9.527% | 9.459% |
| weak texture | 54.216% | **44.597%** | 53.993% | 54.226% | 53.928% |

## Per-group delta1

| Group | Base | Direct LoRA | Scale raw | Scale smooth | Scale half |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nyu_fold_0` | 87.97% | **92.39%** | 89.15% | 90.42% | 89.94% |
| `tum_fr1/desk` | 93.46% | 81.86% | 93.36% | 93.49% | **93.89%** |
| weak texture | 9.87% | 4.94% | 11.01% | 10.79% | **11.00%** |

## Findings

1. Direct LoRA has the best group-mean AbsRel/RMSE, but it strongly degrades
   `fr1/desk` and lowers delta1.
2. Raw per-frame scale alignment improves all three groups in AbsRel and
   removes most of the desk degradation. Its average gain is small.
3. Temporal smoothing plus a 0.5 correction strength (`scale_half`) gives the
   best balanced result:
   - AbsRel improves in all three groups;
   - delta1 improves in all three groups;
   - group-mean AbsRel improves by 0.429 percentage points;
   - group-mean delta1 improves by 1.18 percentage points;
   - weak-texture RMSE rises by only about 0.0024 m.
4. Drift fallback is worse than always applying the scale-half correction. The
   threshold detector discards useful corrections without a compensating
   benefit.
5. Keeping near depth at base and applying LoRA only farther away is not
   sufficient; it still slightly degrades weak texture.

## Decision

The current best low-risk candidate is the no-training **scale-half** blend:

```text
s_t = median(log(D_lora_t / D_base_t))
s_smooth = median_filter(s, window=5)
D_aligned = D_lora * exp(-s_smooth)
D_final = D_base * exp(0.5 * log(D_aligned / D_base))
```

This is still a development candidate, not an independent final-test result.
It must be frozen before another held-out dataset is opened.

## Recommended next step

1. Validate `scale_half` on a different internal group split.
2. Train a scale-anchored LoRA so the scale correction is learned rather than
   applied post hoc.
3. Keep direct LoRA as an ablation baseline.
4. Do not use the failed drift detector as the main method.
5. Leave Bonn untouched until a new config is frozen.

## Files

- `run_lora_ablation.py`;
- `runs/lora_blend_ablation_20261130/metrics.json`;
- `runs/lora_blend_ablation_20261130/per_frame.csv`.
