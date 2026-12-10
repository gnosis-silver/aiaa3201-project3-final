# CVPR 2026 submission manuscript

This is the conference-format version of the project report. It is separate
from the internal technical report under `../../report/`.

## Current status

- official CVPR 2026 `cvpr.sty`;
- named final mode with student IDs;
- 9 pages total, with 7+ pages of main text and references beginning on
  page 8;
- four main figures;
- public GitHub URL at the end of the abstract;
- a Related Work section with the required literature citations;
- no appendix.

The main text stays within the official eight-page limit; the remaining pages
contain references.

## Build

Run from this directory:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The rendered submission copy is:

```text
AIAA3201_Group34_Project3_CVPR.pdf
```

## Content

- `main.tex`: document entry point;
- `sec/0_abstract.tex`: abstract and GitHub link;
- `sec/1_intro.tex`: motivation and contributions;
- `sec/1b_related.tex`: related work and required references;
- `sec/2_setup.tex`: metrics and data sources;
- `sec/3_stereo.tex`: stereo baseline and local rematching;
- `sec/4_part3.tex`: cards and guarded edge borrowing;
- `sec/5_lora.tex`: cross-domain LoRA and ETH3D;
- `sec/6_discussion.tex`: discussion, limitations, and conclusion;
- `references.bib`: references;
- `figures/`: vector figures.

The author block contains the course-required names and student IDs:

1. Jiajin Liang, 50026602;
2. Zeheng Xian, 50026212.
