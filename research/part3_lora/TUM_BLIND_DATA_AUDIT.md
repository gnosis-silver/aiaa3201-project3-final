# Fresh TUM data audit

Date: 2026-12-02

## Question

Did the two new TUM sequences contain a data problem that caused the frozen
gate to abstain from LoRA?

## Short answer

No obvious data corruption was found.

The two new sequences are standard, internally consistent TUM RGB-D data. Their
image dimensions, depth encoding, valid coverage, timestamp association and
RGB-depth edge alignment are comparable to the known-good `fr1/desk` reference.

The low gate probability is better explained by model behavior:

- Base UniDepth is already very accurate on these TUM sequences;
- direct LoRA introduces a large global scale shift and degrades both sequences;
- the gate correctly learns to reject LoRA on these scenes.

## Archives and extraction

| Sequence | Archive integrity | RGB files | Depth files |
| --- | --- | ---: | ---: |
| `fr1/room` | `tar -tzf` pass | 1,362 | 1,360 |
| `fr2/xyz` | `tar -tzf` pass | 3,669 | 3,666 |

The archives were moved into the project's TUM `archives/` directory and
extracted under the standard sequence layout.

## Strict association

The corrected one-to-one association was used. No depth image is reused for
multiple selected RGB frames.

| Sequence | Indexed unique pairs | Present pairs | Missing files | Selected unique pairs | Median offset | Max offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fr1/room` | 1,352 | 1,352 | 0 | 150 | 9.62 ms | 19.39 ms |
| `fr2/xyz` | 3,615 | 3,615 | 0 | 150 | 8.41 ms | 19.43 ms |

The final manifest has 150 unique RGB files and 150 unique depth files for each
sequence.

## Image and depth checks

| Check | `fr1/room` | `fr2/xyz` | `fr1/desk` reference |
| --- | ---: | ---: | ---: |
| RGB shape | 640 x 480 x 3 | 640 x 480 x 3 | 640 x 480 x 3 |
| Depth shape | 640 x 480 | 640 x 480 | 640 x 480 |
| Depth dtype | `uint16` | `uint16` | `uint16` |
| Median valid coverage | 76.77% | 71.80% | 74.75% |
| Mean valid coverage | 75.95% | 69.79% | 74.55% |
| Fraction above 10 m | 0% | 0.0106% | 0% |
| Median of per-frame depth medians | 1.37 m | 1.25 m | 1.04 m |
| Median per-frame depth p99 | 2.65 m | 4.57 m | 2.46 m |

These values are plausible for the respective indoor scenes. `fr2/xyz` has a
larger far-depth tail, which is expected from its room layout.

## RGB-depth alignment

The RGB and depth images are not blended into one image by TUM; they are
registered but stored as separate 640 x 480 arrays. To avoid relying on a
subjective side-by-side visual impression, edge alignment was measured
quantitatively:

- Canny edges from RGB;
- Canny edges from normalized sensor depth;
- overlap search over translations from `-5` to `+5` pixels.

| Sequence | Best edge shift | Samples |
| --- | --- | ---: |
| `fr1/room` | `(0, -1)` pixels | 22 |
| `fr2/xyz` | `(-2, -1)` pixels | 22 |
| `fr1/desk` reference | `(1, -1)` pixels | 21 |

The small 0-2 pixel offsets are consistent with the known-good reference and
are not evidence of a one-frame or large spatial misalignment.

## Why Base beats raw LoRA

Per-frame analysis:

| Sequence | Frames where raw LoRA improves | Frames where it worsens | Base bias median | LoRA bias median | LoRA center-scale median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fr1/room` | 67 / 150 | 83 / 150 | +1.70% | -1.18% | -0.0246 |
| `fr2/xyz` | 29 / 150 | 121 / 150 | +4.07% | -8.02% | -0.1356 |

In `fr2/xyz`, LoRA changes a moderate positive Base bias into a much larger
negative bias. The degradation is model-side scale drift, not a change in GT
units or sensor alignment.

## Gate behavior

The frozen probability threshold was 0.8. Neither sequence reached it after
causal smoothing:

| Sequence | Probability median | Probability maximum | LoRA activation |
| --- | ---: | ---: | ---: |
| `fr1/room` | 0.366 | 0.664 | 0% |
| `fr2/xyz` | 0.030 | 0.448 | 0% |

The gate therefore returned Base exactly. This is correct safety behavior when
direct LoRA is worse, but it means the gate has no positive TUM gain to report.

## Decision

- Do not label the new TUM data as corrupted.
- Do not tune the gate on these sequences; they are now consumed test data.
- Keep the current gate as a safe Bonn improvement with TUM fallback.
- If positive TUM improvement is required, develop a separate TUM calibration
  or revised gate on new development recordings and then declare another blind
  set.

## Artifacts

- `audit_tum_blind_data.py`;
- `runs/tum_blind_data_audit_20261202/audit.json`;
- `runs/tum_blind_data_audit_20261202/contact_sheet.png`;
- `runs/gate_tum_blind_20261202/`.
