# Submission summary

- Course: AIAA3201 Project 3
- Group: 34
- Authors: Jiajin Liang (50026602), Zeheng Xian (50026212)
- Public code repository: <https://github.com/gnosis-silver/aiaa3201-project3-final>
- Report: [Group34_Project3_CVPR.pdf](report/Group34_Project3_CVPR.pdf)
- Canvas package: [AIAA3201_Group34_Project3_Final.zip](submission/AIAA3201_Group34_Project3_Final.zip)
- Mandatory Demo: [guide and all outputs](demo/README.md)
- Depth results: [depth_results.zip](submission/depth_results.zip)
- Corrected CVPR source: [paper/main.tex](paper/main.tex)

## Canvas contents (exact whitelist)

**Do not submit raw code files to Canvas.** Source/research files belong in the
GitHub repository, not in the Canvas ZIP.

```text
AIAA3201_Group34_Project3_Final.zip
  Group34_Project3_CVPR.pdf
  GITHUB_LINK.txt
  depth_results.zip
```

`GITHUB_LINK.txt` contains the repository URL, group number, names and student
IDs. The nested `depth_results.zip` is byte-identical to the standalone copy:

```text
depth_results.zip
  Part2B_RGB_DAv2_VDA_Comparison.mp4
  application_blur/rgb.png
  application_blur/result.png
  application_blur/result_comparison.png
  application_blur/dav2_bokeh.mp4
  application_blur/vda_bokeh.mp4
  README.txt
```

## Required final PDF replacement

**The current Canvas PDF is provisional:** it is copied from the existing
`report/Group34_Project3_CVPR.pdf` and does not incorporate the corrected
LaTeX sources from Step 1.

1. Upload the supplied Overleaf source ZIP as a new project.
2. Set `main.tex` as the main document and use pdfLaTeX; recompile (Overleaf
   runs the bibliography build automatically).
3. Download the new PDF, review layout/references, and replace
   `report/Group34_Project3_CVPR.pdf` and `Group34_Project3_CVPR.pdf` inside the
   Canvas ZIP. Keep the ZIP's three-entry whitelist.
4. Confirm the nested depth-results ZIP still matches the standalone copy.

Datasets, checkpoints, prediction caches and Python bytecode are excluded.
The mandatory demo and the depth-based blur application outputs are included.
