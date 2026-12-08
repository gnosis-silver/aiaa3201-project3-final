# ETH3D external blind test: v4 visual/OOD risk gate

Date: 2026-12-03

## Outcome

**Protocol result: FAIL.**

The frozen v4 gate did not meet its predeclared safety criteria on an independent
ETH3D test set. Raw rank-4 LoRA was substantially better than Base when
averaged across the three scenes, but the gate failed to recognize most of those
improvements and made one false-positive Raw LoRA selection that degraded
performance.

This result must be reported. ETH3D is now consumed test data and must not be
used to tune the gate.

## Blind protocol

The protocol was written and hashed before any model prediction was compared
with ETH3D depth values.

```text
Protocol SHA-256:
03F11F8376872FBA1C91B400FAA7D0089D90175DA939939A6E23F3C06865C8C2
```

The protocol and dry-run artifacts are in:

```text
runs/eth3d_gate_blind_20261203/
```

The test has 30 independent images:

| Scene | Views | Valid laser pixels after model-range filtering |
| --- | ---: | ---: |
| `office` | 10 | 3,262,229 |
| `pipes` | 10 | 3,037,660 |
| `meadow` | 10 | 1,380,549 |

The three scenes and ten evenly spaced views per scene were fixed before model
evaluation. No frame was removed or replaced after seeing a metric.

## Data construction

ETH3D supplies calibrated RGB images and laser scans rather than rendered dense
depth maps.

The preparation pipeline:

1. applies `scan_alignment.mlp` to each laser scan;
2. projects world-space scan points through COLMAP world-to-camera poses;
3. rasterizes the occlusion proxy;
4. rejects scan points behind the occluder;
5. resizes RGB and projected depth to `768 x 512`;
6. stores sparse depth in metres and its validity mask.

The initial triangle-by-triangle rasterizer required several minutes per
`meadow` view. It was replaced before model evaluation by projection of the
8,623,988 splat vertices into a minimum-depth buffer. The geometric validity
rule was unchanged: a laser point is rejected when the occlusion proxy is more
than 2 cm in front of it.

Visual quality control reviewed all three complete scene sheets. Two individual
frames were initially flagged for sparse coverage; direct RGB-plus-depth
overlays showed no systematic spatial shift. Sparse gaps are expected and were
not treated as misalignment.

## Frozen evaluation rules

| Item | Rule |
| --- | --- |
| Test type | Independent external images |
| Scene weighting | Equal weight for `office`, `pipes`, and `meadow` |
| Temporal smoothing | None |
| Gate state | Reset for every image; evaluation window 1 |
| Ground-truth validity | Mask 1, finite, `0.05 m <= depth <= 10 m` |
| Prediction validity | Finite Base and LoRA predictions above 0.001 m |
| Model output range | Clip to `[0.001, 10] m` |
| Methods | Base, Raw LoRA, Center-half, v4 gate |

The predeclared success rule required:

1. at least `0.10 pp` scene-equal AbsRel improvement over Base;
2. no scene AbsRel degradation above `0.25 pp`;
3. no scene RMSE degradation above `0.005 m`;
4. no scene delta1 degradation above `1 pp`.

## Results

Scene-equal metrics:

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 25.025% | 1.10653 m | 0.96857 m | 63.694% |
| Raw LoRA | **21.865%** | **0.98541 m** | **0.81166 m** | **72.751%** |
| Center-half | 23.821% | 1.06034 m | 0.92508 m | 64.181% |
| v4 gate | 25.212% | 1.11181 m | 0.97287 m | 63.516% |

Per-scene AbsRel:

| Scene | Base | Raw LoRA | Center-half | v4 gate |
| --- | ---: | ---: | ---: | ---: |
| `office` | **10.888%** | 12.494% | **9.352%** | 11.448% |
| `pipes` | 18.296% | **16.418%** | 18.892% | 18.296% |
| `meadow` | 45.890% | **36.683%** | 43.218% | 45.890% |

The gate changed AbsRel by:

| Scene | Gate minus Base |
| --- | ---: |
| `office` | **+0.561 pp** |
| `pipes` | 0.000 pp |
| `meadow` | 0.000 pp |

It also increased `office` RMSE by `0.01585 m` and reduced delta1 by
`0.533 pp`.

## Why the gate failed

The gate selected:

| Scene | Base | Center | Raw |
| --- | ---: | ---: | ---: |
| `office` | 9 | 0 | 1 |
| `pipes` | 10 | 0 | 0 |
| `meadow` | 10 | 0 | 0 |

The single Raw selection was `office/DSC_0242`:

| Quantity | Value |
| --- | ---: |
| Base AbsRel | 8.241% |
| Raw LoRA AbsRel | 14.233% |
| Center-half AbsRel | 7.068% |
| Predicted Raw gain score | +1.332 pp |
| Actual Raw gain | **-5.992 pp** |
| OOD ratio | 0.894 |

The learned improvement scores did not transfer to this source:

- predicted Raw gain was positive on 2/30 frames, while Raw actually improved
  23/30 frames;
- predicted Raw gain was positive on only one of the 23 genuinely improved
  frames;
- Pearson correlation between predicted and actual Raw gain was `-0.534`;
- OOD rejected 23/30 frames by falling back to Base.

The failure is therefore not “LoRA is ineffective.” It is that the v4
risk surrogate, calibrated on TUM/Bonn development data, does not identify when
LoRA transfers to ETH3D. It is simultaneously too conservative on most frames
and insufficiently safe on one office frame.

## Scientific interpretation

This experiment supports the following claims:

- Raw rank-4 LoRA has strong transfer potential on some third-source scenes.
- Its effect is not uniformly positive: it improves `pipes` and `meadow` but
  degrades `office`.
- The current visual/OOD gate does not solve the selection problem on ETH3D.
- A Base fallback avoids LoRA risk but loses large possible gains.
- Scene appearance alone, as represented by the current 768-D embedding and
  kNN guard, is not sufficient for reliable benefit prediction.

It does not support a claim of universal LoRA generalization or a reliable
external gate.

## Next development direction

ETH3D cannot be used for the next tuning round. A new development source must
be selected before trying a revised selector.

The most defensible next experiments are:

1. predict a centered/log-scale correction magnitude instead of a binary
   Base-versus-Raw decision;
2. evaluate risk on Base/LoRA agreement, local structure, and confidence
   stability rather than appearance alone;
3. require a lower-confidence improvement bound from at least two independent
   risk signals before enabling LoRA;
4. keep Base as the default and measure coverage-versus-risk tradeoffs on
   untouched development sequences;
5. lock a fresh third-source blind test only after the revised gate is frozen.

## Artifacts

```text
prepare_eth3d_gate_test.py
run_eth3d_gate_blind_test.py
runs/eth3d_sparse_gate_cache_20261202_r4/
runs/eth3d_visual_qa/
runs/eth3d_gate_blind_20261203/ETH3D_BLIND_PROTOCOL.json
runs/eth3d_gate_blind_20261203/ETH3D_BLIND_PROTOCOL.sha256
runs/eth3d_gate_blind_20261203/DRY_RUN_PASS.json
runs/eth3d_gate_blind_20261203/FINAL_RUN_20261203/SUMMARY.json
runs/eth3d_gate_blind_20261203/FINAL_RUN_20261203/per_frame.csv
```
