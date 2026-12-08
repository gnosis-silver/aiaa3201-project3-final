# LoRA benefit gate: DIODE indoor blind test

Date: 2026-12-02

## Result

**Blind-test status: FAIL.**

The gate remained close to Base on most DIODE images but slightly degraded the
overall result and failed every per-scan safety threshold.

- Base sequence-equal AbsRel: **23.520%**;
- gate: **23.607%**;
- change: **+0.0876 pp**;
- gate enabled LoRA on 38 / 325 frames.

This is a useful negative result: the gate has not established generalization
to DIODE. DIODE is now consumed test data and must not be used to tune this
version of the gate.

## Data

Official DIODE validation archive:

```text
val.tar.gz
```

Verified official MD5:

```text
5C895D09201B88973C8FE4552A67DD85
```

Protocol:

- DIODE Validation / `indoors`;
- 325 RGB-depth-mask triplets;
- 3 scenes;
- 10 scene/scan groups;
- native resolution 1024 x 768;
- no NYU/TUM crop;
- official DIODE validity mask required;
- predicted depth clipped to 0.001-10 m;
- GT restricted to the same valid mask and 0.001-10 m;
- no DIODE image was used for gate training;
- no metric was computed before protocol freeze.

Protocol hash:

```text
C875D095B3841CF1F7286E58EC8C2CD66AD2CD3FDB66B51EA0946F5BA030D42A
```

DIODE is an independent-image benchmark, not a continuous video. Temporal
smoothing across unrelated images would be invalid, so the frozen classifier
was evaluated per-image with window 1. This tests decision-feature
generalization, not video temporal smoothing.

## Sequence-equal result

| Method | AbsRel | RMSE | MAE | delta1 | Signed bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | **23.520%** | **0.81682 m** | **0.58685 m** | **56.552%** | -5.737% |
| Raw LoRA | 29.762% | 1.02219 m | 0.82624 m | 28.349% | -24.175% |
| Center-half | **23.321%** | **0.80709 m** | 0.58667 m | 55.677% | -6.949% |
| Gate | 23.607% | 0.82183 m | 0.59262 m | 55.814% | -6.054% |

Raw LoRA is strongly harmful on DIODE. The gate correctly stayed on Base for
most frames, but not all.

## Gate activation

The gate used LoRA on 38 / 325 images.

| Group | Frames | LoRA enabled | Enabled fraction |
| --- | ---: | ---: | ---: |
| `scene_00019/scan_00183` | 73 | 28 | 38.4% |
| `scene_00020/scan_00184` | 27 | 0 | 0% |
| `scene_00020/scan_00185` | 29 | 1 | 3.4% |
| `scene_00020/scan_00186` | 48 | 6 | 12.5% |
| `scene_00020/scan_00187` | 33 | 0 | 0% |
| `scene_00021/scan_00188` | 25 | 0 | 0% |
| `scene_00021/scan_00189` | 22 | 1 | 4.5% |
| `scene_00021/scan_00190` | 25 | 2 | 8.0% |
| `scene_00021/scan_00191` | 18 | 0 | 0% |
| `scene_00021/scan_00192` | 25 | 0 | 0% |

The main failures are false-positive LoRA activations, especially in
`scan_00183`.

## Safety constraints

| Criterion | Result |
| --- | --- |
| Gate AbsRel below Base | **FAIL** |
| No scan AbsRel degradation above 0.25 pp | **FAIL** |
| No scan RMSE degradation above 0.005 m | **FAIL** |
| No scan delta1 degradation above 1 pp | **FAIL** |

Worst scan changes:

- `scan_00183`: AbsRel +0.428 pp, RMSE +0.02868 m, delta1 -2.278 pp;
- `scan_00185`: AbsRel +0.600 pp, RMSE +0.00785 m, delta1 -2.154 pp;
- `scan_00190`: delta1 -3.150 pp despite small AbsRel improvement.

## Interpretation

The development-time gate does not generalize to DIODE indoor scenes. The
likely failure is not a broken dataset:

- Base predictions are finite and plausible;
- all RGB-depth-mask triplets are present;
- raw LoRA is consistently worse;
- the classifier is too permissive on a small subset of frames.

The next iteration needs a stricter OOD/abstention layer and must use separate
development data, not DIODE. It may also need image-embedding features; the
current 45 handcrafted features are not sufficient.

## Runtime

- GPU: RTX 3050 Laptop;
- frames: 325;
- runtime: 366.24 seconds;
- peak allocated VRAM: 0.657 GB.

## Artifacts

- `run_diode_gate_blind_test.py`;
- `runs/gate_diode_indoor_blind_20261202/DIODE_BLIND_PROTOCOL.json`;
- `runs/gate_diode_indoor_blind_20261202/DRY_RUN_PASS.json`;
- `runs/gate_diode_indoor_blind_20261202/FINAL_RUN_20261202/SUMMARY.json`;
- `runs/gate_diode_indoor_blind_20261202/FINAL_RUN_20261202/per_frame.csv`.
