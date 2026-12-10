# LoRA benefit gate: consolidated status

Date: 2026-12-02

## Deliverable

The frozen two-expert runtime gate is implemented and executable:

```text
E0 = Base UniDepth
E1 = direct rank-4 LoRA

p_t = P(LoRA better than Base)
p_bar_t = causal mean over the most recent 21 samples

alpha_t = 1.0 if p_bar_t >= 0.8
alpha_t = 0.0 otherwise

D_t = Base_t * exp(alpha_t * (log LoRA_t - log Base_t))
```

It uses 45 runtime-only features covering depth distribution, LoRA/Base scale
disagreement, RGB texture, and model confidence. It does not use GT, dataset
identity, camera identity, future frames, or the current sequence name for
prediction.

## External validation

The gate was tested separately on two complete external groups after freezing.

### Fresh Bonn

Four unseen sequences, 150 frames each:

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | 13.435% | 0.41106 m | 0.33009 m | 78.522% |
| Raw LoRA | **8.084%** | **0.26396 m** | **0.19772 m** | **96.930%** |
| Gate | **10.335%** | **0.32261 m** | **0.24765 m** | **90.214%** |

Result:

- every Bonn sequence improved over Base;
- every predeclared non-degradation criterion passed;
- the gate retained a substantial part of the raw-LoRA gain.

### Fresh TUM

Two unseen sequences, 150 frames each:

| Method | AbsRel | RMSE | MAE | delta1 |
| --- | ---: | ---: | ---: | ---: |
| Base | **8.647%** | **0.27623 m** | **0.13652 m** | **94.705%** |
| Raw LoRA | 11.001% | 0.35168 m | 0.19825 m | 87.027% |
| Gate | **8.647%** | **0.27623 m** | **0.13652 m** | **94.705%** |

Result:

- both TUM sequences were verified to have normal structure, units, coverage,
  timestamps and RGB-depth alignment;
- direct LoRA degraded both;
- the gate rejected LoRA on all 300 frames and returned Base;
- safety checks passed;
- the predeclared positive-improvement threshold did not pass.

## Six-sequence summary

Sequence-equal aggregation over four Bonn and two TUM blind sequences:

| Method | AbsRel | RMSE | MAE | delta1 | Absolute bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 11.839% | 0.36612 m | 0.26557 m | 83.916% | 4.194% |
| Raw LoRA | **9.056%** | **0.29320 m** | **0.19790 m** | **93.629%** | 4.442% |
| Center-half | 11.593% | 0.36001 m | 0.26132 m | 84.684% | 4.070% |
| **Gate** | **9.773%** | **0.30715 m** | **0.21061 m** | **91.711%** | **2.331%** |

The gate has:

- 2.066 pp lower AbsRel than Base;
- 0.05897 m lower RMSE than Base;
- 7.795 pp higher delta1 than Base;
- lower absolute scale bias than both Base and raw LoRA.

Raw LoRA has lower average error, but it is not safe because it severely
degrades both TUM blind sequences. The gate is the best tested method that both
improves Bonn and avoids TUM degradation.

## Scientific status

The current gate is ready as a **safe adaptive fallback**.

It is **not** a positive TUM calibrator. On TUM it recognizes that LoRA is not
reliable and returns Base.

Do not use these six external sequences to tune a new gate. They are consumed
test data. Any three-expert or positive-TUM calibration experiment must use
separate development sequences and a new final blind set.

## Runtime

The gate adds negligible GPU cost after Base and LoRA inference:

- one 45-feature vector per frame;
- one small classifier prediction;
- one bounding box of frames for causal smoothing;
- no second depth network;
- no GT access.

## Tests

The runtime code has unit coverage for:

- finite feature extraction and schema;
- exact Base/LoRA interpolation endpoints;
- causal history behavior;
- low-probability Base fallback.

Run:

```powershell
python -m unittest discover -s tests -v
```

Latest result: **4 tests passed**.

## DIODE third-source blind test

A newly downloaded DIODE indoor validation set was later evaluated with the
retrained gate. The binary gate improved development OOF but failed the DIODE
blind test:

- Base AbsRel: 23.520%;
- gate AbsRel: 23.607%;
- gate enabled LoRA on 38 / 325 images;
- all per-scan safety thresholds failed.

The current two-expert gate is therefore not validated across a third data
source. DIODE is now consumed test data. See `GATE_DIODE_BLIND_REPORT.md`.

## Expanded development retraining

The binary gate was retrained on 2,050 frames from 12 complete development
groups, adding:

- TUM `fr1/plant`;
- TUM `fr2/large_no_loop`;
- three additional Bonn sequences.

The selected OOF configuration was a 51-frame causal window, probability
threshold 0.8 and full LoRA when enabled:

| Method | Six-way sequence-equal AbsRel |
| --- | ---: |
| Base | 15.341% |
| Raw LoRA | **13.309%** |
| Retrained gate | 13.373% |
| Per-frame oracle alpha | 10.869% |

The retrained binary gate passed all group constraints during development, but
still failed DIODE. This is the version used in the DIODE blind test.

## Three-expert attempt

A three-expert classifier over Base, center-aligned LoRA and raw LoRA was also
trained on 1,000 new-development frames. It failed the OOF safety constraints:

- `tum_fr2_large_no_loop`: raw LoRA selected on 133 / 200 frames;
- AbsRel degraded by 3.203 pp;
- RMSE degraded by 0.03035 m;
- delta1 dropped by 22.624 pp.

The three-expert model was therefore rejected and not used for blind testing.
This supports the decision to keep the simpler two-expert gate until stronger
OOD and sequence-aware training data are available.

## Canonical files

- `gate_features.py`;
- `build_gate_data_v2.py`;
- `train_benefit_gate_v2.py`;
- `run_gate_blind_test.py`;
- `apply_lora_gate.py`;
- `runs/gate_oof_v2_benefit_model_20261202/gate_model.joblib`;
- `LORA_BENEFIT_GATE_BLIND_REPORT.md`;
- `LORA_GATE_TUM_BLIND_REPORT.md`;
- `audit_tum_blind_data.py` (audit reproduction).

The superseded v2 development report and standalone TUM audit narrative are
excluded from this cleaned release; the final results and alignment checks
remain in this summary and `LORA_GATE_TUM_BLIND_REPORT.md`.
The model path above is an external experiment artifact, not a bundled file.
