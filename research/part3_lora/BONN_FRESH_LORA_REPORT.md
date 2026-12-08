# Fresh Bonn evaluation of the frozen LoRA rule

Date: 2026-11-30

## Result

**No single fixed LoRA transform is best across TUM and Bonn.**

- On fresh Bonn sequences, direct rank-4 LoRA is substantially better than
  Base.
- Runtime center-scale alignment preserves the Base scale and therefore removes
  most of the beneficial correction on Bonn.
- The frozen distance-adaptive rule is stable and improves all four sequences,
  but it is much weaker than direct LoRA.
- On TUM `fr1/desk`, direct LoRA is harmful while scale alignment is required.

The cross-domain conflict is therefore real. A no-GT gate or a stronger
domain-adaptive training objective is needed before claiming one universal
deployment model.

## Frozen blind-test protocol

The protocol was frozen before decoding any depth GT from the selected
sequences or computing any metric.

- protocol hash:
  `96A141FAEB44DDB96C9E466515FF904A63F3B25FAC6326EAB428C61F7DCFA729`;
- four sequences previously unused by LoRA:
  - `rgbd_bonn_moving_obstructing_box2`;
  - `rgbd_bonn_moving_nonobstructing_box2`;
  - `rgbd_bonn_person_tracking2`;
  - `rgbd_bonn_synchronous`;
- 150 evenly spaced frames per sequence, selected without GT;
- total: 600 frames;
- association: greedy unique nearest timestamps within 20 ms;
- maximum timestamp offset: 16.64 ms;
- RGB/depth: original 640 x 480;
- crop: `[45:471, 41:601]`;
- depth conversion: `uint16 / 5000 = metres`;
- valid GT: `0.001-10 m`;
- same valid mask and crop for every method;
- RTX 3050 Laptop;
- runtime: 194.27 seconds;
- peak allocated VRAM: 0.410 GB.

Methods:

```text
base:
    UniDepthV2-Small

raw_lora:
    direct rank-4 LoRA

center_half:
    center-median scale alignment + 0.5 blend

distance_adaptive:
    center-median scale alignment
    + near lambda=1
    + middle lambda=0
    + far lambda=0
```

Distance bins use base-predicted depth, not GT.

## Sequence-equal result

Every sequence has equal weight.

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 14.096% | 0.38726 m | 0.31003 m | 76.396% | -5.067% |
| **Raw LoRA** | **8.411%** | **0.24089 m** | **0.18437 m** | **94.161%** | **-4.037%** |
| Center-half | 14.021% | 0.38984 m | 0.31112 m | 76.458% | -4.553% |
| Distance-adaptive | 13.597% | 0.37711 m | 0.30124 m | 78.324% | -4.591% |

Direct LoRA improves sequence-equal AbsRel by `5.685` percentage points and
delta1 by `17.76` percentage points.

## Per-sequence AbsRel

| Sequence | Base | Raw LoRA | Center-half | Distance-adaptive |
| --- | ---: | ---: | ---: | ---: |
| moving_obstructing_box2 | 10.648% | **7.358%** | 10.441% | 10.183% |
| moving_nonobstructing_box2 | 12.454% | **6.966%** | 12.085% | 11.686% |
| person_tracking2 | 16.366% | **13.318%** | 15.993% | 15.749% |
| synchronous | 16.915% | **6.003%** | 17.564% | 16.771% |

Raw LoRA improves AbsRel, RMSE, MAE, and delta1 on every sequence. It improves
429 / 600 frames; the large aggregate gain comes from correcting severe Base
errors rather than from a small improvement on every frame.

## Per-sequence delta1

| Sequence | Base | Raw LoRA | Center-half | Distance-adaptive |
| --- | ---: | ---: | ---: | ---: |
| moving_obstructing_box2 | 86.91% | **92.38%** | 87.64% | 88.20% |
| moving_nonobstructing_box2 | 75.13% | **99.05%** | 76.72% | 78.23% |
| person_tracking2 | 64.37% | **86.81%** | 65.77% | 67.11% |
| synchronous | 79.17% | **98.40%** | 75.70% | 79.75% |

## Success criteria

Center-half:

- sequence mean improves by only `0.075` percentage points;
- fails the 0.25 pp per-sequence regression limit;
- fails the 0.005 m RMSE regression limit;
- fails the 1 pp delta1 regression limit;
- `synchronous` degrades in all three.

Distance-adaptive:

- sequence mean improves by `0.499` percentage points;
- improves AbsRel on all four sequences;
- improves RMSE on all four sequences;
- improves delta1 on all four sequences;
- passes all frozen non-degradation thresholds.

Raw LoRA:

- gives the best result on every fresh Bonn sequence;
- is not globally deployable because it catastrophically degrades TUM
  `fr1/desk`.

## Interpretation

On `fr1/desk`, Base is already well scaled. LoRA introduces a scale shift and
therefore needs alignment.

On these Bonn sequences, Base often has substantial scale bias. Raw LoRA moves
depth toward the GT scale, so forcing the LoRA output back to Base scale
removes a large part of the improvement.

Per-frame correlation between center scale and LoRA AbsRel change differs in
sign across domains:

- `fr1/desk`: approximately `+0.59`;
- Bonn moving-nonobstructing-box2: approximately `-0.98`;
- Bonn person-tracking2: approximately `-0.99`;
- Bonn synchronous: approximately `-0.03`.

A fixed rule based only on "always preserve Base scale" or
"always use distance bins" is therefore not sufficient.

## Decision

- Report raw LoRA as the best result on this fresh Bonn set.
- Keep center-half and distance-adaptive as TUM-safety controls, not universal
  winners.
- Do not use these four Bonn sequences to tune the next gate. They are now
  consumed external-test evidence.
- Next model work should build a no-GT domain gate that selects between raw
  LoRA and scale-anchored LoRA using image/runtime features only.
- Gate training and selection must use separate development sequences.
- Any final gate must be frozen before a new, unused Bonn or other RGB-D test.

## Artifacts

- `evaluate_bonn_fresh_lora.py`: protocol freeze, dry run, and final evaluator;
- `runs/bonn_fresh_lora_20261130/BONN_LORA_FRESH_PROTOCOL.json`;
- `runs/bonn_fresh_lora_20261130/BONN_LORA_FRESH_PROTOCOL.sha256`;
- `runs/bonn_fresh_lora_20261130/DRY_RUN_PASS.json`;
- `runs/bonn_fresh_lora_20261130/frame_manifest.csv`;
- `runs/bonn_fresh_lora_20261130/FINAL_RUN_20261130/SUMMARY.json`;
- `runs/bonn_fresh_lora_20261130/FINAL_RUN_20261130/per_frame_metrics.csv`.
