# AIAA3201 Project 3 Final Release

**Group 34**

This repository is the cleaned public release for our project on monocular
metric depth, stereo rematching, and video consistency. It contains the final
CVPR-format report, the source code used for the experiments, the CVPR LaTeX
sources, lightweight evidence tables, and an optional demo clip.

## Report

- [Final CVPR-format PDF](report/Group34_Project3_CVPR.pdf)
- [CVPR LaTeX source](paper/main.tex)
- [Figure sources and captions](paper/README.md)

The report is intentionally anonymous because it follows the official CVPR
2026 review template. If the course requires named authors, the title block in
`paper/main.tex` can be replaced before generating the final submission PDF.

## Project summary

The project studies which additional source of evidence most effectively
repairs depth errors under a limited budget:

- stereo geometry and native-resolution local rematching;
- metric and relative monocular depth baselines;
- 16-point measurement allocation for repairing a virtual card;
- guarded detail transfer from a second depth model;
- second-viewpoint and endpoint measurements;
- cross-domain rank-4 LoRA and an independent ETH3D blind test.

The principal results are:

- A 4x4 grid of 16 range measurements removes 87.88% of original card errors
  on NYU. On iBims, the card error rate decreases from 8.09% to 0.45%.
- On ETH3D, card errors decrease from 770 to 173, while foreground misses
  increase from 36 to 142; both operational error types are reported.
- Under equal modified-position and edge-count budgets, DepthFM detail raises
  iBims edge recall from 33.63% to 37.86% with nearly unchanged precision.
- Native-resolution local stereo rematching improves 5-cm inlier coverage and
  uses 28.4% of full-rematch computation, but worsens the ETH3D long tail.
- Raw LoRA is a high-upside cross-domain upper bound. Center-half is the stable
  fixed candidate. The tested visual/OOD gate fails an independent ETH3D blind
  test.

## Repository layout

```text
report/           final CVPR-format PDF
paper/            anonymous CVPR 2026 LaTeX source and vector figures
src/              Part 1/2 project package
configs/          executable project configuration
scripts/          Part 1 setup and run scripts
tests/            Part 1 tests
research/tools/   controlled Part 3 experiment code from the team handoff
research/part3_lora/
                  cross-domain LoRA, Center-half, and gate code
docs/             collaboration and Part 1 result records
demo/             optional short video
```

## Installation

The project was verified with Python 3.11 and a CUDA-enabled PyTorch build.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r research/part3_lora/requirements.txt
python -m pip install -e .
```

Install a PyTorch wheel compatible with the local CUDA driver before
`requirements.txt` if the default index provides CPU-only PyTorch.

## Reproduction

Datasets, checkpoints, and third-party repositories are intentionally not
stored in Git. See [DATA_SOURCES.md](DATA_SOURCES.md) for official links and
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for environment setup and execution
entry points.

Part 1 can be launched from:

```powershell
.\scripts\run_part1.ps1
```

The controlled research tools and the cross-domain LoRA code retain their
original experiment-specific command lines. Their directories contain detailed
READMEs and evidence tables, including the frozen ETH3D protocol.

## Data and model policy

- raw datasets and official model checkpoints are not committed;
- large experiment artifacts belong in GitHub Releases rather than Git;
- ETH3D is consumed blind-test data and must not be used for further gate
  tuning;
- the report distinguishes development, external, consumed, and blind-test
  evidence.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for external software and
model sources.

## Optional demo

[Part2B_RGB_DAv2_VDA_Comparison.mp4](demo/Part2B_RGB_DAv2_VDA_Comparison.mp4)
shows the frame-wise DAv2 and VDA comparison for the 70-frame course clip.

## Links

- Public repository:
  <https://github.com/gnosis-silver/aiaa3201-project3-final>
- Submission summary: [SUBMISSION.md](SUBMISSION.md)
