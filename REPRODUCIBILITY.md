# Reproducibility

## Environment

The reported experiments were run with:

- Python 3.11
- PyTorch 2.11.0 + CUDA 12.8 for local inference
- OpenCV 5.0
- NVIDIA RTX 3050 Laptop GPU for reported inference
- NVIDIA RTX 4090 for LoRA training

Set up the Python package from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Part 1

Download the Middlebury assets as described by the setup script:

```powershell
.\scripts\setup_env.ps1
.\scripts\run_part1.ps1
```

`docs/PART1_RESULTS.md` records the reported SGBM/BM and frame-wise baselines.

## Part 2

Part 2 code is under `research/tools/part2/`. Official UniDepth, Depth Anything
V2, and Video Depth Anything checkpoints are required from
[DATA_SOURCES.md](DATA_SOURCES.md).

The original evaluation preserved:

- the fixed NYU development/test split;
- a fixed crop and validity mask;
- unchanged video frame indices;
- one fixed display normalization for each complete video.

## Part 3 controlled studies

The partner research code is under `research/tools/`. Each experiment family
contains its own SPEC/PROTOCOL, result table, and verification code.

## Cross-domain LoRA and gate

`research/part3_lora/` contains:

- rank-4 LoRA training and evaluation;
- center-median scale alignment and Center-half inference;
- binary and v4 gate training/inference;
- ETH3D preprocessing and blind-test evaluator.

Required external paths include the local UniDepth repository, the
UniDepthV2-Small checkpoint, and the selected LoRA adapter. Large files are not
committed.

The ETH3D evidence package contains:

- frozen protocol and source hashes;
- no-GT dry-run report;
- 30-image per-frame results;
- summary metrics and visual quality-control images.

## Evidence boundaries

- ETH3D blind-test images are consumed and must not be used for further gate
  selection.
- Bonn/TUM sequences used in previous blind tests cannot be reused as new
  unseen evidence.
- Controlled scene conclusions are not direct measurements of live-system
  accuracy.
