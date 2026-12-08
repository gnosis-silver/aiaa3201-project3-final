# Part 3 research code index

This directory contains the experiment-specific code from the team research
handoff. The original per-experiment READMEs are intentionally omitted from
the public release because they linked to large intermediate outputs that are
not distributed in Git.

Each directory contains its executable Python code and, where applicable,
SPEC/PROTOCOL JSON files that define the input layout, controls, and scoring
procedure.

## Main groups

| Directory | Purpose |
| --- | --- |
| `part2/` | UniDepth, DAv2, and VDA evaluation utilities |
| `part3/` | Initial metric-depth and baseline diagnostics |
| `part3_continuation/` | Calibration and continuation experiments |
| `part3_development/` | Stereo and metric-depth development utilities |
| `research_20261118/` | Card, boundary, video, and camera research |
| `research_directions_20261118/` | Broad Part 3 direction screening |
| `research_round*/` | Controlled geometry and diagnostic experiments |
| `research_pilots_20261127/` | Card, pair, stereo, scale, and cue pilot code |
| `research_20261202/` | Refined card and stereo selection code |
| `research_20261203/` | Independent edge, pseudo-label, and structure verification |

## Expected external layout

Most scripts expect relative `sources/`, `outputs/`, or `research/` paths
from the original study workspace. Before running a script, inspect its
`argparse` arguments and its adjacent SPEC/PROTOCOL file.

Official datasets, checkpoints, and model repositories are listed in
[`../../DATA_SOURCES.md`](../../DATA_SOURCES.md).

Large experiment outputs are not committed. Lightweight reproduced tables
remain in the final report, CVPR paper, and the LoRA evidence directory.
