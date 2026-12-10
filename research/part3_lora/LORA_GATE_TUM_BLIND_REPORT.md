# LoRA benefit gate: fresh TUM blind test

Date: 2026-12-02

## Result

**Safety status: PASS.**

**Improvement status: FAIL.**

The frozen gate selected Base for every evaluated frame on both new TUM
sequences. It therefore avoided the harmful direct-LoRA regression but did not
improve over Base by the predeclared minimum of 0.1 percentage points.

This is a useful result: it demonstrates that the gate's fallback behavior
transfers to new TUM cameras, but it does not demonstrate positive TUM
improvement.

## Data

Two previously unused TUM RGB-D sequences:

- `rgbd_dataset_freiburg1_room`;
- `rgbd_dataset_freiburg2_xyz`.

Both archives passed a complete `tar -tzf` integrity scan. They were extracted
under the existing TUM RGB-D dataset root.

The independent data audit found no obvious data corruption or RGB-depth
misalignment. Its alignment checks are recorded below; the audit can be
reproduced with `audit_tum_blind_data.py`. The standalone development audit
narrative is excluded from this cleaned release.

## Strict alignment

The protocol reuses the corrected one-to-one association logic from the
`fr1/desk` audit. It does not reuse one depth image for multiple RGB frames.

| Sequence | Indexed associations | Present pairs | Selected frames | Unique RGB | Unique depth | Median offset | Max offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fr1/room` | 1,352 | 1,352 | 150 | 150 | 150 | 9.62 ms | 19.39 ms |
| `fr2/xyz` | 3,615 | 3,615 | 150 | 150 | 150 | 8.41 ms | 19.43 ms |

All selected pairs are unique and within 20 ms. There are no missing files
among the selected pairs.

Protocol settings:

- protocol SHA-256:
  `56D246520E4C4C92115A845258BB7D0398CF7A09239E1D82E710ABD0125200DE`;
- 150 evenly spaced frames per sequence;
- crop `[45:471, 41:601]`;
- depth divisor 5000;
- valid GT range `0.001-10 m`;
- same valid mask for every method;
- no GT was decoded during protocol creation or dry run;
- no parameter was changed after the first metric.

## Sequence-equal result

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 8.647% | 0.27623 m | 0.13652 m | 94.705% | +3.200% |
| Direct LoRA | 11.001% | 0.35168 m | 0.19825 m | 87.027% | -4.671% |
| **Gate** | **8.647%** | **0.27623 m** | **0.13652 m** | **94.705%** | **+3.200%** |
| Center-half reference | 8.553% | 0.27203 m | 0.13681 m | 94.759% | +2.750% |

The gate output is numerically identical to Base because alpha remained zero on
all 300 frames.

## Per-sequence AbsRel

| Sequence | Base | Direct LoRA | Gate | Center-half |
| --- | ---: | ---: | ---: | ---: |
| `fr1/room` | **9.655%** | 9.928% | **9.655%** | 9.583% |
| `fr2/xyz` | **7.640%** | 12.074% | **7.640%** | 7.522% |

Direct LoRA degrades both sequences. The gate correctly falls back to Base.

## Gate probabilities

| Sequence | Minimum | Median | Maximum | LoRA enabled |
| --- | ---: | ---: | ---: | ---: |
| `fr1/room` | 0.047 | 0.366 | 0.664 | 0% |
| `fr2/xyz` | 0.007 | 0.030 | 0.448 | 0% |

The maximum causal probability never reaches the frozen threshold of 0.8.

## Criteria

| Criterion | Result |
| --- | --- |
| Gate AbsRel improvement at least 0.1 pp over Base | **FAIL** |
| No sequence AbsRel degradation above 0.25 pp | PASS |
| No sequence RMSE degradation above 0.005 m | PASS |
| No sequence delta1 degradation above 1 pp | PASS |

Measured gate-vs-Base changes were effectively zero because every frame used
Base.

## Interpretation

The gate now has two complementary external results:

- fresh Bonn: it enables LoRA selectively and improves AbsRel substantially;
- fresh TUM: direct LoRA is harmful, and the gate rejects LoRA completely.

This solves the previous cross-domain safety failure. It does not produce a
positive TUM improvement, so the gate should be described as a **safe adaptive
fallback**, not as a universal TUM calibrator.

The next model iteration must treat these TUM sequences as consumed test data.
Any attempt to lower the threshold or tune features must use separate
development sequences and a new final blind set.

## Runtime

- GPU: RTX 3050 Laptop;
- frames: 300;
- runtime: 127.20 seconds;
- peak allocated VRAM: 0.410 GB.

## Artifacts

- `runs/gate_tum_blind_20261202/GATE_BLIND_PROTOCOL.json`;
- `runs/gate_tum_blind_20261202/GATE_BLIND_PROTOCOL.sha256`;
- `runs/gate_tum_blind_20261202/DRY_RUN_PASS.json`;
- `runs/gate_tum_blind_20261202/frame_manifest.csv`;
- `runs/gate_tum_blind_20261202/FINAL_RUN_20261202/SUMMARY.json`;
- `runs/gate_tum_blind_20261202/FINAL_RUN_20261202/per_frame.csv`.
