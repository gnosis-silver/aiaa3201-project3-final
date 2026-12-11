# Mandatory Demo

The demo is **Mandatory** for the course submission and is included in
[depth_results.zip](../submission/depth_results.zip).

## Depth video comparison

[Part2B_RGB_DAv2_VDA_Comparison.mp4](Part2B_RGB_DAv2_VDA_Comparison.mp4)
compares the original 70-frame clip, frame-wise Depth Anything V2-Small (DAv2),
and Video Depth Anything (VDA). All three columns use identical frame indices
and a fixed display range over the complete clip.

## Depth-based background blur application

- [Input RGB](application_blur/rgb.png)
- [Blur result](application_blur/result.png)
- [Input/result comparison](application_blur/result_comparison.png)
- [DAv2 bokeh video](application_blur/dav2_bokeh.mp4)
- [VDA bokeh video](application_blur/vda_bokeh.mp4)

These are existing application outputs copied without modification. They show
qualitative depth-based blur, rather than new quantitative evaluation results.

## Bilibili model comparison

[Bilibili model comparison](bilibili_model_comparison/README.md) contains four
five-second qualitative comparisons of original RGB, Base UniDepth, Raw
rank-4 LoRA, and Center-half. Each clip also has a colored temporal
depth-distribution map. These videos have no depth ground truth and must not be
interpreted as metric-accuracy results.
