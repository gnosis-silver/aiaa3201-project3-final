# `fr1/desk` data audit

Date: 2026-11-30

## Question

Several LoRA variants degrade on `fr1/desk`. Is the TUM RGB-D sequence
corrupted, incorrectly paired, or unsuitable for evaluation?

## Short answer

The image and depth files are not obviously corrupted. The same RGB images,
depth maps, crop, unit conversion (`uint16 / 5000`), and valid mask produce an
excellent base-UniDepth result. Multiple LoRAs degrade on this sequence because
they introduce a model-side correction and global scale drift, not because the
ground truth is broken.

There is, however, a real evaluation-index issue that should be fixed:

- the current full-resolution diagnostic has 596 rows;
- those rows use 596 RGB images but only 554 unique depth maps;
- 42 rows reuse a depth map already used by an earlier RGB frame;
- all pairings are within 20 ms, so this is not a gross temporal mismatch;
- stricter one-to-one TUM association produces 573 unique pairs, not 596.

Fixing the pairing does not remove the LoRA failure. On the stricter 573-pair
subset, direct rank-4 LoRA still degrades clearly.

The strict full-resolution rerun is documented in
`FR1_DESK_STRICT573_REPORT.md`.

## Dataset integrity

Source:

```text
project3_research_20261128/research/post-pre-20261128/sources/datasets/
tum-rgbd-motion-2026-11-20/rgbd_dataset_freiburg1_desk
```

Checks:

| Check | Result |
| --- | --- |
| `rgb.txt` entries | 613 |
| `depth.txt` entries | 595 |
| Current diagnostic rows | 596 |
| Missing RGB/depth files among checked pairs | 0 |
| RGB dimensions | 640 x 480 |
| Depth dimensions | 640 x 480 |
| Depth type | `uint16` |
| Depth convention | raw / 5000 = metres |
| Median per-frame valid depth coverage | 74.8% |
| Median per-frame zero/invalid fraction | 25.2% |
| Fraction of depth values above 10 m | 0% |
| Pooled valid depth range | approximately 0.43-4.16 m |
| Pooled valid depth median | approximately 1.02 m |

The valid coverage, metre range, and missing-data pattern are plausible for an
Asus Xtion/Kinect-style TUM RGB-D sequence. There is no evidence of a wrong
depth multiplier, byte-order error, decoding failure, or globally shifted unit.

An RGB/depth contact sheet covering frames 0, 100, 200, 300, 400, 500, 550,
and 595 showed the same desk scene throughout, with no visible file corruption,
scene cut, severe blur, exposure failure, or obvious RGB-depth edge
misalignment.

## Timestamp association

The current project evaluator chooses the nearest depth frame for each RGB
frame within 20 ms. That rule allows many RGB frames to reuse one depth frame.

| Statistic | Value |
| --- | ---: |
| Current CSV RGB rows | 596 |
| Unique RGB files | 596 |
| Unique depth files | 554 |
| Rows reusing an earlier depth file | 42 |
| Nearest offset, median | -7.43 ms |
| Nearest offset, p95 absolute | 17.59 ms |
| Nearest offset, maximum absolute | 18.82 ms |
| Strict one-to-one TUM-style matches at 20 ms | 573 |

This makes the existing 596-frame report a valid close-time diagnostic, but not
the cleanest standard TUM association protocol. Future formal reports should
use one-to-one association and label the frame count explicitly.

## LoRA failure survives strict pairing

Frame-mean AbsRel on the stricter one-to-one subset:

| Method | 573-pair frame-mean AbsRel |
| --- | ---: |
| Base UniDepth | 9.557% |
| Direct rank-4 LoRA | 12.397% |
| Direct rank-2 LoRA | 12.550% |
| Rank-4 LoRA with per-frame scale alignment | **9.374%** |

Only 36.5% of the strict-subset frames improve under direct rank-4 LoRA.
Therefore, the degradation is not created solely by the 42 reused depth maps.

On the existing 596-row full-resolution diagnostic:

| Method | AbsRel | RMSE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: |
| Base | **9.641%** | **0.1661 m** | **94.25%** | **+2.44%** |
| Direct rank-4 LoRA | 12.366% | 0.1884 m | 82.58% | +6.26% |
| Rank-4, scale aligned | **9.463%** | 0.1666 m | 94.08% | +2.01% |

The failure is systematic rather than caused by a few isolated corrupt files:

- 373 / 596 rows worsen under direct rank-4 LoRA;
- 41.6% worsen by more than 1 percentage point;
- 28.4% worsen by more than 3 percentage points;
- the correlation between the per-frame log-scale offset and AbsRel
  degradation is `r = 0.591`;
- aligning the LoRA scale to the frozen base prediction restores and slightly
  improves the sequence.

The last 96 frames are especially affected. Direct LoRA has a positive scale
offset there and worsens every sampled frame, while the base prediction remains
accurate. This is characteristic of an adapter producing confidently shifted
depth on a domain where the base model is already well calibrated.

## Why several LoRAs show the same symptom

The tested adapters share the same base model, injected attention modules,
training objective, data mixture, and metric-depth scale representation.
Reducing rank from 4 to 2 or adding a harm penalty reduces capacity but does not
remove the shared correction direction.

Agreement across several adapters is therefore evidence of a shared adaptation
problem:

1. `fr1/desk` contains mostly close-range, indoor, textured geometry;
2. base UniDepth is already very accurate on it;
3. LoRA is trained primarily to reduce aggregate loss on other development
   groups, including difficult weak-texture regions;
4. the adapter alters global metric scale while trying to improve local depth;
5. that scale change overwhelms the small local benefit on `fr1/desk`.

It is not evidence that the `fr1/desk` ground truth is corrupted.

## Decision

- Do not delete or discard `fr1/desk`; it is a useful regression domain.
- Do not claim that the dataset is broken.
- Fix the formal evaluation manifest to use unique one-to-one RGB-depth pairs.
- Keep the 596 close-time rows only as an exploratory diagnostic, with the
  many-to-one pairing documented.
- Treat raw-LoRA scale drift as the current primary failure mechanism.
- Continue using the frozen center-median scale alignment plus 0.5 correction
  blend for the next no-training ablation.

## Artifacts

- `audit_fr1_desk_data.py`: reproducible timestamp, file, depth, edge-alignment,
  and per-frame error audit;
- `runs/fr1_desk_data_audit_20261130.json`: full machine-readable audit result;
- `runs/fr1_desk_data_audit_20261130/contact_sheet.png`: sampled RGB/depth
  contact sheet;
- `runs/fr1_desk_fullres_diagnostic_20261130_r2/per_frame_fullres.csv`:
  source per-frame model results.
