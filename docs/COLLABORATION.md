# Collaboration Guide

## Ownership

The partner Markdown defines task modules rather than named owners. A practical
two-person split is:

| Owner | Primary scope |
|---|---|
| A | Part 1 stereo geometry and frame-wise Depth Anything baseline |
| B | Part 2A NYU metric evaluation and Part 2B video comparison |
| Shared | Part 3, application, report, GitHub, and final verification |

This table is a recommendation, not an instruction that exists in the partner
document.

## Shared Assets

Use the same external asset root for both members:

```text
external/
├── data/
├── checkpoints/
├── repos/
└── video/
```

The directory is ignored by Git. `scripts/download_assets.py` recreates it.

## Shared Code

The following code should have one implementation and be imported everywhere:

- PFM reading.
- Middlebury calibration parsing.
- OpenCV fixed-point disparity conversion.
- Disparity-to-depth conversion.
- Invalid masks.
- Color maps and fixed normalization.
- NYU loading.
- NYU crop/mask/clip protocol.
- AbsRel, RMSE, and delta1.
- Runtime and peak-memory logging.

Shared utilities currently live in:

```text
src/aiaa3201_depth/common.py
```

## Shared Output Contract

Every experiment should save:

```text
raw floating-point output (.npy or .npz)
visualization (.png or .mp4)
metrics (.json)
run metadata (.json)
```

Do not commit raw arrays, datasets, checkpoints, or virtual environments.
Lightweight figures may be copied into `docs/assets/` for the README/report.

## Boundaries

- Middlebury metric depth and monocular relative depth are not interchangeable.
- NYU quantitative metrics and video qualitative observations are not interchangeable.
- Fixed-normalization code is shared, but each video method keeps its own
  clip-wide normalization range.
- Part 3 and the baseline must use the same evaluation function and test split.
- Test ground truth must never be used to fit a scale or select a parameter.
- If Direction F is chosen, the application is the improvement. For A-E, the
  application is still a required output but is not a second improvement.
