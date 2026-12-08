# ETH3D evidence package

This directory contains the lightweight evidence for the frozen ETH3D blind
test described in [`ETH3D_GATE_BLIND_REPORT.md`](../../ETH3D_GATE_BLIND_REPORT.md).

## Result

| Method | Scene-equal AbsRel | RMSE | delta1 |
| --- | ---: | ---: | ---: |
| Base | 25.025% | 1.10653 m | 63.694% |
| Raw LoRA | **21.865%** | **0.98541 m** | **72.751%** |
| Center-half | 23.821% | 1.06034 m | 64.181% |
| v4 gate | 25.212% | 1.11181 m | 63.516% |

Protocol status: **FAIL**.

The gate selected Raw LoRA on `office/DSC_0242`, where AbsRel changed from
8.241% to 14.233%. ETH3D is consumed test data and must not be used to tune the
gate.

## Contents

- `results/ETH3D_BLIND_PROTOCOL.json`: predeclared scenes, rules and hashes;
- `results/ETH3D_BLIND_PROTOCOL.sha256`: protocol digest;
- `results/DRY_RUN_PASS.json`: no-GT preflight;
- `results/SUMMARY.json`: final per-scene and scene-equal metrics;
- `results/per_frame.csv`: all 30 image-level decisions and metrics;
- `results/frame_manifest.csv`: 30 selected view records and file hashes;
- `prepare_eth3d_gate_test.py`: sparse laser-depth cache builder;
- `run_eth3d_gate_blind_test.py`: freeze, dry-run and final evaluator;
- `visual/`: complete scene contact sheets and two alignment overlays.

The full RGB/depth cache, source archives, base checkpoint and LoRA adapter are
not duplicated here. Their hashes are frozen in the protocol and the download
index points to the external artifacts.
