# LoRA benefit gate: frozen blind test

Date: 2026-12-02

## Result

**Blind-test status: PASS.**

The frozen benefit gate improved all four unseen Bonn sequences over Base on
AbsRel, RMSE, MAE and delta1. All predeclared safety and improvement criteria
passed.

The gate is more conservative than direct LoRA. Direct LoRA has the lowest
aggregate error on this all-Bonn test, while the gate retains a substantial
portion of that gain and is designed to avoid the known TUM failure.

## Frozen protocol

The protocol was frozen before decoding depth GT for any selected sequence:

- protocol SHA-256:
  `05DADDF770C4806C9A6B8F5F9FFA92F206C6397DAD5088CDCE14BC308FAD348C`;
- four previously unused sequences:
  - `rgbd_bonn_balloon_tracking`;
  - `rgbd_bonn_crowd2`;
  - `rgbd_bonn_kidnapping_box2`;
  - `rgbd_bonn_placing_nonobstructing_box3`;
- 150 evenly spaced unique RGB-depth pairs per sequence;
- total: 600 frames;
- greedy one-to-one timestamp association within 20 ms;
- crop `[45:471, 41:601]`;
- depth divisor 5000;
- valid GT range `0.001-10 m`;
- same valid mask for all methods;
- no parameter was changed after the first metric was opened.

Frozen gate:

```text
feature_count = 45
causal window = 21 frames
probability threshold = 0.8
alpha when enabled = 1.0
fallback alpha = 0.0
```

The dry run passed without decoding depth GT.

## Sequence-equal result

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 13.435% | 0.41106 m | 0.33009 m | 78.522% | -7.891% |
| Direct LoRA | **8.084%** | **0.26396 m** | **0.19772 m** | **96.930%** | -4.328% |
| Center-half | 13.114% | 0.40399 m | 0.32358 m | 79.647% | -7.480% |
| **Frozen gate** | **10.335%** | **0.32261 m** | **0.24765 m** | **90.214%** | -5.096% |

Gate improvement over Base:

- AbsRel: **-3.100 percentage points**;
- RMSE: **-0.08845 m**;
- MAE: **-0.08244 m**;
- delta1: **+11.692 percentage points**;
- absolute signed bias: 7.891% to 5.096%.

The gate retains about half of the gap between Base and direct LoRA.

## Per-sequence AbsRel

| Sequence | Base | Direct LoRA | Center-half | Gate |
| --- | ---: | ---: | ---: | ---: |
| balloon_tracking | 15.312% | **8.606%** | 15.048% | 13.195% |
| crowd2 | 11.451% | **5.969%** | 11.108% | 6.672% |
| kidnapping_box2 | 10.002% | **5.479%** | 9.790% | 8.176% |
| placing_nonobstructing_box3 | 16.976% | **12.282%** | 16.508% | 13.299% |

Every gate result is better than Base.

## Per-sequence safety checks

| Sequence | Gate AbsRel change | RMSE change | delta1 change |
| --- | ---: | ---: | ---: |
| balloon_tracking | -2.117 pp | -0.06516 m | +10.131 pp |
| crowd2 | -4.779 pp | -0.12645 m | +8.826 pp |
| kidnapping_box2 | -1.826 pp | -0.04734 m | +5.278 pp |
| placing_nonobstructing_box3 | -3.678 pp | -0.11487 m | +22.535 pp |

All checks passed:

- sequence-equal AbsRel improvement at least 0.1 pp: **pass**;
- no sequence AbsRel degradation above 0.25 pp: **pass**;
- no sequence RMSE degradation above 0.005 m: **pass**;
- no sequence delta1 degradation above 1 pp: **pass**.

## Gate behavior

| Sequence | Mean alpha | Fraction LoRA enabled |
| --- | ---: | ---: |
| balloon_tracking | 0.333 | 33.3% |
| crowd2 | 0.907 | 90.7% |
| kidnapping_box2 | 0.253 | 25.3% |
| placing_nonobstructing_box3 | 0.547 | 54.7% |

The gate does not blindly enable LoRA for every frame. Its per-sequence use of
LoRA varies substantially with runtime evidence.

## Interpretation

This result supports three conclusions:

1. The runtime features generalize to four completely unseen Bonn sequences.
2. Causal temporal probability smoothing avoids the earlier per-frame
   overcorrection failure.
3. A conservative gate can recover a meaningful portion of LoRA's benefit
   without forcing the full correction everywhere.

The direct LoRA remains the accuracy winner on this Bonn-only test. The gate is
not intended to beat direct LoRA on every Bonn sequence; its purpose is to
preserve Bonn gains while protecting the TUM-type domain where direct LoRA was
known to fail.

A fresh TUM sequence is still required to test that protection claim on a new
camera.

## Follow-up TUM blind test

Two new TUM sequences were later tested. The gate safely fell back to Base and
avoided direct-LoRA degradation, but it produced no positive TUM improvement.
See `LORA_GATE_TUM_BLIND_REPORT.md` for the separate result and its scientific
boundary.

## Runtime

- GPU: NVIDIA RTX 3050 Laptop;
- runtime: 254.23 seconds;
- peak allocated VRAM: 0.410 GB;
- frames: 600.

## Artifacts

- `run_gate_blind_test.py`: protocol freeze, dry run and final evaluator;
- `runs/gate_blind_bonn_20261202/GATE_BLIND_PROTOCOL.json`;
- `runs/gate_blind_bonn_20261202/GATE_BLIND_PROTOCOL.sha256`;
- `runs/gate_blind_bonn_20261202/DRY_RUN_PASS.json`;
- `runs/gate_blind_bonn_20261202/frame_manifest.csv`;
- `runs/gate_blind_bonn_20261202/FINAL_RUN_20261202/SUMMARY.json`;
- `runs/gate_blind_bonn_20261202/FINAL_RUN_20261202/per_frame.csv`.
