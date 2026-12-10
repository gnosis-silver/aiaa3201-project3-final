# AIAA3201 Project 3 Final Release

**Group 34**

This repository is the cleaned public release for our project on monocular
metric depth, stereo rematching, and video consistency. It contains the final
CVPR-format report, the source code used for the experiments, the CVPR LaTeX
sources, lightweight evidence tables, and the mandatory depth/application demo.

## Report

- [Final CVPR-format PDF](report/Group34_Project3_CVPR.pdf)
- [Final submission ZIP](submission/AIAA3201_Group34_Project3_Final.zip)
- [CVPR LaTeX source](paper/main.tex)
- [Figure sources and captions](paper/README.md)

The report uses the official CVPR 2026 layout in named final mode.

Authors:

- Jiajin Liang, Student ID 50026602;
- Zeheng Xian, Student ID 50026212.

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
- Raw LoRA is a cross-domain direct-adaptation comparator. Center-half is the stable
  fixed candidate. The tested visual/OOD gate fails an independent ETH3D blind
  test.

## Repository layout

```text
report/           final CVPR-format PDF
paper/            named CVPR 2026 LaTeX source and vector figures
src/              Part 1/2 project package
configs/          executable project configuration
scripts/          Part 1 setup and run scripts
tests/            Part 1 tests
research/tools/   controlled Part 3 experiment code from the team handoff
research/part3_lora/
                  cross-domain LoRA, Center-half, and gate code
docs/             collaboration and Part 1 result records
demo/             mandatory depth comparison and blur application outputs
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

## Mandatory Demo

[Part2B_RGB_DAv2_VDA_Comparison.mp4](demo/Part2B_RGB_DAv2_VDA_Comparison.mp4)
shows the frame-wise DAv2 and VDA comparison for the 70-frame course clip.
The [demo guide](demo/README.md) also links all five depth-based background-blur
application outputs. The demo is **Mandatory** and is packaged in
[depth_results.zip](submission/depth_results.zip).

## Canvas delivery

**Do not submit raw code files to Canvas.**
The [Canvas ZIP](submission/AIAA3201_Group34_Project3_Final.zip) contains only
`Group34_Project3_CVPR.pdf`, `GITHUB_LINK.txt`, and `depth_results.zip`.
Source code and research evidence are delivered through the public repository.

The report PDF, the submission copy under `paper/`, and the PDF inside the
Canvas ZIP are built from the same final `paper/main.tex` source. The current
9-page CVPR report has 7+ pages of main text and begins its references on page
8. See [SUBMISSION.md](SUBMISSION.md) for the exact contents and checklist.

## Links

- Public repository:
  <https://github.com/gnosis-silver/aiaa3201-project3-final>
- Submission summary: [SUBMISSION.md](SUBMISSION.md)
