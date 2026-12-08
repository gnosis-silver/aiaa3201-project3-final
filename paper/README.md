# CVPR 2026 submission manuscript

This is the conference-format version of the project report. It is separate
from the internal technical report under `../../report/`.

## Current status

- official CVPR 2026 `cvpr.sty`;
- anonymous review mode;
- 6 pages total, including figures and references;
- four main figures;
- public GitHub URL at the end of the abstract;
- no appendix.

The manuscript is already below the official eight-page main-paper limit.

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
- `sec/2_setup.tex`: metrics and data sources;
- `sec/3_stereo.tex`: stereo baseline and local rematching;
- `sec/4_part3.tex`: cards and guarded edge borrowing;
- `sec/5_lora.tex`: cross-domain LoRA and ETH3D;
- `sec/6_discussion.tex`: discussion, limitations, and conclusion;
- `references.bib`: references;
- `figures/`: vector figures.

The author block is anonymous because the official CVPR review template
requires anonymization. Replace it with the course-required author block only
if the instructor explicitly requests named authors.
