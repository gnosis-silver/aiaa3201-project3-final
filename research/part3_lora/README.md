# Cross-domain LoRA and Center-half

This directory contains the final cross-domain depth experiments for
UniDepthV2-Small.

## Final status

| Method | Role |
| --- | --- |
| Base | Safe baseline |
| Raw rank-4 LoRA | High-upside upper bound; not uniformly safe |
| Center-half | Current fixed candidate |
| v4 visual/OOD gate | Rejected after failing the frozen ETH3D blind test |

Raw LoRA substantially improves Bonn but drifts in global metric scale on TUM
and DIODE. Center-half estimates and removes a centre-region median log-scale
offset before applying a 50% geometric blend. The v4 gate is retained as a
negative result and should not be used for deployment.

## Core files

| File | Purpose |
| --- | --- |
| `lora_utils.py` | LoRA injection and state loading |
| `train_lora.py` | Rank-4 LoRA training |
| `evaluate_lora.py` | Base and LoRA evaluation |
| `run_lora_ablation.py` | Scale/blend ablations |
| `run_scale_estimator_ablation.py` | Scale-estimator comparison |
| `gate_features.py` | Runtime gate features and Center-half implementation |
| `apply_visual_risk_gate.py` | v4 visual/OOD gate inference |
| `prepare_eth3d_gate_test.py` | ETH3D laser-depth cache builder |
| `run_eth3d_gate_blind_test.py` | Frozen ETH3D protocol and evaluator |

The evidence directory contains the frozen protocol, per-image ETH3D results,
summary metrics, source hashes, and qualitative cards.

## Environment

```powershell
python -m pip install -r requirements.txt
```

The scripts require a local checkout of the official UniDepth repository and
UniDepthV2-Small checkpoint. Large adapters, checkpoints, datasets, and raw
prediction caches are intentionally excluded from Git.

## Evidence boundary

The ETH3D LoRA test is consumed blind-test data. Do not use it for threshold,
feature, PCA, OOD, or adapter selection. See `ETH3D_GATE_BLIND_REPORT.md` and
`evidence/eth3d/` for the frozen protocol and per-frame results.

Earlier development notes are preserved in `DEVELOPMENT_HISTORY.md`.
