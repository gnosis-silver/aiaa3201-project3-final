# LoRA Branch for UniDepthV2-Small

Status: rank-4 and rank-2 development runs completed. Neither is ready for Bonn
blind testing because `tum_fr1/desk` still degrades.

This branch modifies UniDepthV2-Small directly and has no runtime dependency on
strict003, Stage 1, or strict004.

## Current result

Complete 399-frame development validation:

| Method | AbsRel | RMSE | delta1 |
| --- | ---: | ---: | ---: |
| Base UniDepth | 24.235% | 0.5084 m | **66.46%** |
| LoRA rank 4, epoch 3 | **20.749%** | **0.4233 m** | 63.74% |
| LoRA rank 2, epoch 4 | 21.656% | 0.4459 m | 65.63% |
| LoRA rank 2 + harm, epoch 3 | 22.595% | 0.4741 m | 64.77% |

Both adapters improve average AbsRel and RMSE, but `tum_fr1/desk` AbsRel
degrades by about 3 percentage points. See
`LORA_RANK2_VS_RANK4_REPORT.md` for the full per-group comparison.
The worst-group harm penalty is documented in
`LORA_HARM_PENALTY_REPORT.md`; it did not solve the domain conflict.
The first feature-conditioned gate is documented in
`LORA_GATE_FAILURE_REPORT.md`; it was rejected because it did not abstain on
`tum_fr1/desk`.

The no-training scale/drift ablation is documented in
`LORA_BLEND_ABLATION_REPORT.md`. Its best balanced development candidate is a
50% blend after temporal scale alignment: group-mean AbsRel improves from
25.443% to 25.014%, and no validation group degrades in AbsRel.

The scale-anchored training entry point is:

```bash
bash scripts/run_training_scale.sh
```

It trains the LoRA through the same `scale-anchor + 0.5 blend` operation that
will be evaluated, rather than training a raw LoRA and aligning it afterward.
The completed result is in `SCALE_ANCHORED_LORA_REPORT.md`: it removed the
catastrophic desk degradation, but over-constrained the useful signal and was
not selected.

The next scale-regularized raw-LoRA training path is:

```bash
bash scripts/run_training_scale_reg.sh
```

It trains the raw LoRA for depth accuracy while penalizing global scale drift,
and evaluates using the scale-half deployment transform for model selection.
The completed result is in `SCALE_REGULARIZED_LORA_REPORT.md`: it also remained
close to base and did not beat the post-hoc scale-half candidate.

The scale-estimator ablation is in `SCALE_ESTIMATOR_ABLATION_REPORT.md`.
`center_median` is the selected estimator: it improves AbsRel and delta1 in all
three validation groups and improves all five metrics on full-resolution
`fr1/desk`.

The formal full-resolution `fr1/desk` result was rerun on a frozen strict
one-to-one manifest with 573 unique RGB-depth pairs. The direct rank-4 adapter
still degrades, while center-median scale alignment plus the 0.5 blend improves
all five metrics over base. See `FR1_DESK_STRICT573_REPORT.md` and
`FR1_DESK_DATA_AUDIT.md`.

All archived adapters were then re-evaluated under that exact protocol.
Rank-4 remains the best all-round source adapter, and a base-depth-only
near/middle/far ablation shows that the correction is beneficial in the near
field and unnecessary in the middle field. The distance-adaptive result is
currently an in-sample diagnostic and still requires an independent
development split. See `LORA_STRICT_REEVALUATION_AND_DISTANCE_BINS.md`.

A predeclared fresh Bonn test then exposed the opposite scale behavior: direct
rank-4 LoRA is clearly best on four unused Bonn sequences, while TUM requires
scale anchoring. The fixed center-half and distance-adaptive rules do not match
the raw-LoRA gain on Bonn. The four Bonn sequences are now consumed test data.
See `BONN_FRESH_LORA_REPORT.md`.

The first causal Base/LoRA benefit gate is documented in
`LORA_BENEFIT_GATE_V2_REPORT.md`. It uses a 21-frame trailing probability
average and enables raw LoRA only above a frozen benefit threshold. In grouped
OOF development it improves all five Bonn development sequences while keeping
both TUM groups within the safety limits. Its frozen 600-frame Bonn blind test
passed every criterion: AbsRel improved from 13.435% to 10.335%. See
`LORA_BENEFIT_GATE_BLIND_REPORT.md`. A fresh TUM sequence is still needed to
validate the TUM-protection claim.

Two fresh TUM sequences were then evaluated. The gate safely fell back to Base
on every frame and avoided direct-LoRA degradation, but it produced no positive
TUM improvement. The TUM blind result is therefore "safety pass, improvement
fail"; see `LORA_GATE_TUM_BLIND_REPORT.md`.

The consolidated status across all six external validation sequences is in
`LORA_BENEFIT_GATE_FINAL_SUMMARY.md`. The current two-expert gate is stable and
is retained. A three-expert gate was tested on additional development data but
failed the large-room safety constraint, so it was rejected rather than
promoted.

The retrained gate was subsequently tested on 325 DIODE indoor validation
images. It failed: AbsRel was 23.607% versus 23.520% for Base, and several scans
exceeded the safety thresholds because of false-positive LoRA activation. DIODE
is now consumed test data; see `GATE_DIODE_BLIND_REPORT.md`.

The first-stage visual/OOD risk gate is documented in
`VISUAL_RISK_GATE_V4_REPORT.md`. It combines the existing runtime statistics
with 768-dimensional UniDepth encoder embeddings, PCA, kNN OOD detection, and
conservative q10 improvement bounds. It passes development safety constraints
but has not yet been externally blind-tested.

## Worst-group harm penalty

The next experiment adds two losses that compare LoRA directly with the frozen
base model on each training batch:

```text
harm = relu(LoRA_loss - base_loss - margin)
loss = LoRA_loss
       + harm_weight * mean(harm)
       + worst_group_weight * max(harm)
```

`GroupBalancedBatchSampler` guarantees that every training group contributes
one sample to every batch. With eight training groups, the effective batch size
is eight even though the command-line batch-size value is not used in this mode.

This mode requires a base forward and a LoRA forward for every training batch.
It is intended for the 4090/A6000 server, not the 4 GB local GPU.

Upload and extract `dist/lora_harm_loss_patch_v2.zip` over `04_lora`, then run:

```bash
bash scripts/run_training_harm.sh
```

Default output:

```text
runs/lora_rank2_harm_4090
```

## Model design

- base model: `unidepth-v2-vits14`;
- backbone: DINOv2 ViT-S/14, 12 blocks;
- injected modules: `attn.qkv` and `attn.proj` in blocks 6–11;
- LoRA rank: 4;
- LoRA alpha: 8;
- LoRA dropout: 0.05;
- frozen: patch embedding, first six blocks, decoder, all original weights;
- trainable parameters: 55,296 / 34,239,619 (0.16%);
- training size: 462 × 616 RGB-D;
- first six blocks run without gradient; only the last six blocks contain
  trainable LoRA matrices.

## Training data

`data/` is a self-contained, memory-mapped NYUv2 + TUM package:

- 1,515 frames;
- 795 NYUv2 development frames;
- 120 frames from each of six TUM development recordings;
- `images.npy`: NCHW uint8 RGB, `(1515, 3, 462, 616)`;
- `depths.npy`: float16 metres, `(1515, 462, 616)`;
- no Bonn data.

Default validation groups:

- `nyu_fold_0`;
- `tum_fr1/desk`;
- `tum_fr3/structure_notexture_near`.

All remaining groups contribute to training. The sampler weights each group
equally.

## Server recommendation

### GPU

Recommended:

```text
1 × NVIDIA RTX A6000 48 GB
```

Use batch size 4, gradient accumulation 1.

Also acceptable:

```text
1 × NVIDIA RTX 4090 24 GB
```

Use batch size 2, gradient accumulation 2.

Do not use two GPUs for this first run. The model and dataset are small enough
that distributed training adds complexity without a meaningful benefit.

### Image

Choose:

```text
ubuntu-2204-nv570-cu124
```

Reason:

- Ubuntu 22.04 has the broadest compatibility with the UniDepth dependency
  stack;
- NVIDIA driver 570 supports both A6000 and 4090;
- CUDA 12.4 matches the pinned PyTorch 2.4.1 cu124 wheel.

Avoid for this first run:

- `ubuntu-2204-base`: usually lacks the ready-to-use NVIDIA runtime;
- CUDA 13 images: unnecessary compatibility risk for this project;
- Ubuntu 24.04 images: no expected gain and less tested with this stack.

## Upload set

Upload these three files from `dist/`:

1. `lora_code_bundle.zip` — code, configs, scripts and documentation;
2. `lora_training_data.zip` — all 1,515 RGB-D training frames;
3. `unidepth_runtime_bundle.zip` — UniDepth repository and checkpoint.

Checksums are in `dist/SHA256SUMS.txt`.

If the upload location is unknown, run:

```bash
bash scripts/find_lora_uploads.sh
```

Or use the direct one-line search:

```bash
find /workspace /root /home /data /mnt /tmp \
  -type f -name 'lora_code_bundle.zip' -print 2>/dev/null
```

On the server:

```bash
mkdir -p /workspace/04_lora
unzip lora_code_bundle.zip -d /workspace/04_lora
unzip lora_training_data.zip -d /workspace/04_lora
unzip unidepth_runtime_bundle.zip -d /workspace
```

Resulting paths:

```text
/workspace/04_lora
/workspace/UniDepth
/workspace/unidepth-v2-vits14/
  config.json
  model.safetensors
  README.md
```

The dataset files are already inside the data archive; do not upload Bonn for
this training stage.

## Setup on server

```bash
cd /workspace/04_lora
bash scripts/setup_env.sh /workspace/UniDepth
```

Optional environment:

```bash
export UNIDEPTH_REPO=/workspace/UniDepth
export CHECKPOINT=/workspace/unidepth-v2-vits14
export DATA=/workspace/04_lora/data
```

## Smoke test

Run this before the full training:

```bash
python train_lora.py \
  --unidepth-repo "$UNIDEPTH_REPO" \
  --checkpoint "$CHECKPOINT" \
  --data "$DATA" \
  --output runs/smoke_server \
  --rank 4 \
  --alpha 8 \
  --last-blocks 6 \
  --batch-size 1 \
  --grad-accumulation 1 \
  --max-train-steps 2 \
  --num-workers 2 \
  --val-groups=
```

Expected:

- printed LoRA injection for blocks 6–11;
- 55,296 trainable parameters;
- finite loss;
- successful `best_adapter.pt` and `last_adapter.pt`.

Local RTX 3050 smoke result:

- 2 training steps passed;
- peak VRAM for batch size 1: 0.967 GB after model startup;
- adapter reload and 2-frame evaluation passed.

## Full training

A6000 profile:

```bash
RUN_NAME=lora_rank4_a6000 \
BATCH_SIZE=4 \
GRAD_ACCUMULATION=1 \
bash scripts/run_training.sh
```

4090 profile:

```bash
RUN_NAME=lora_rank4_4090 \
BATCH_SIZE=2 \
GRAD_ACCUMULATION=2 \
bash scripts/run_training.sh
```

Outputs:

```text
runs/<run_name>/
  run_config.json
  best_adapter.pt
  last_adapter.pt
  metrics.json
```

The adapter file contains only LoRA parameters and training metadata.

## Baseline and adapter evaluation

Base UniDepth:

```bash
python evaluate_lora.py \
  --unidepth-repo "$UNIDEPTH_REPO" \
  --checkpoint "$CHECKPOINT" \
  --data "$DATA" \
  --groups nyu_fold_0,tum_fr1/desk \
  --output runs/base_validation.json
```

LoRA adapter:

```bash
python evaluate_lora.py \
  --unidepth-repo "$UNIDEPTH_REPO" \
  --checkpoint "$CHECKPOINT" \
  --data "$DATA" \
  --adapter runs/lora_rank4_a6000/best_adapter.pt \
  --groups nyu_fold_0,tum_fr1/desk \
  --output runs/lora_validation.json
```

Compare base and LoRA on the same validation groups. Do not select the adapter
using any Bonn sequence.

## External v4 gate result

The v4 visual/OOD risk gate was frozen and evaluated on 30 independent ETH3D
views from `office`, `pipes`, and `meadow`.

The blind protocol failed:

| Method | Scene-equal AbsRel |
| --- | ---: |
| Base | 25.025% |
| Raw rank-4 LoRA | **21.865%** |
| Center-half | 23.821% |
| v4 gate | 25.212% |

Raw LoRA transferred strongly to `pipes` and `meadow`, but degraded `office`.
The gate missed most positive transfers and produced one safety-breaking Raw
selection on `office/DSC_0242`.

ETH3D is now consumed test data. Do not tune on it.

See `ETH3D_GATE_BLIND_REPORT.md` for the frozen protocol, diagnostics, and
interpretation.

## Important scientific boundary

The previous Stage 1 and strict004 Bonn blind-test sequences are consumed:

- moving_obstructing_box;
- moving_nonobstructing_box;
- static_close_far;
- balloon_tracking2;
- person_tracking;
- placing_obstructing_box;
- synchronous2.

They can be used for error analysis but cannot serve as fresh final evidence for
LoRA. A new blind-test list must be declared and frozen before LoRA scoring.

## Files

- `lora_utils.py`: dependency-free LoRA layers and injection;
- `dataset.py`: memory-mapped RGB-D loader;
- `prepare_dataset.py`: reproducible data-builder;
- `train_lora.py`: LoRA training;
- `evaluate_lora.py`: base/adapter evaluation;
- `configs/default.json`: recommended settings;
- `scripts/setup_env.sh`: CUDA/PyTorch environment;
- `scripts/run_smoke.sh`: smoke-test wrapper;
- `scripts/run_training.sh`: training wrapper;
- `scripts/find_lora_uploads.sh`: locate uploaded archives on the server;
- `data/`: self-contained NYU+TUM training package;
- `runs/smoke/`: local smoke-test evidence.
- `prepare_eth3d_gate_test.py`: build sparse ETH3D views;
- `run_eth3d_gate_blind_test.py`: freeze, dry-run, and evaluate the ETH3D gate;
- `ETH3D_GATE_BLIND_REPORT.md`: external v4 gate result.
