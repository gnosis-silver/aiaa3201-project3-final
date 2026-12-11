# Bilibili Part III qualitative comparison

This directory contains a qualitative comparison of Base UniDepthV2-Small,
Raw rank-4 LoRA, and Center-half on four short external-video excerpts.

The source clips have no depth ground truth. These outputs demonstrate visual
structure and temporal behavior only; they do not establish metric-depth
accuracy or that one method is universally better.

## Contact sheet

[Open the suite contact sheet](suite_contact_sheet.jpg)

Each row is one video. The columns show:

1. original RGB;
2. Base UniDepth;
3. Raw rank-4 LoRA;
4. Center-half.

## Videos and temporal distributions

Every comparison video is a five-second, 120-frame excerpt at 24 fps and
1920x1080. The comparison videos use a fixed log-depth color range from 0.1 m
to 10 m. The temporal heatmaps show 64 log-spaced depth bins over time, with a
common color scale across the three methods in each clip.

| Clip | Source | Start | Comparison video | Temporal distribution |
| --- | --- | --- | --- | --- |
| City walk | <https://www.bilibili.com/video/BV1oiXHBQEGR> | 00:11:08 | [MP4](bili_city_walk_comparison.mp4) | [PNG](bili_city_walk_depth_timeline.png) |
| Snow night | <https://www.bilibili.com/video/BV1aY4y1M7ea> | 00:05:00 | [MP4](bili_snow_night_comparison.mp4) | [PNG](bili_snow_night_depth_timeline.png) |
| Train window | <https://www.bilibili.com/video/BV1U34y1Q735> | 00:00:15 | [MP4](bili_train_window_comparison.mp4) | [PNG](bili_train_window_depth_timeline.png) |
| Mountain walk | <https://www.bilibili.com/video/BV1me411A7fx> | 00:05:00 | [MP4](bili_mountain_walk_comparison.mp4) | [PNG](bili_mountain_walk_depth_timeline.png) |

The `*_depth_histograms.npz` files contain the heatmap matrices. Numeric run
metadata, source links, and mean Base/LoRA differences are in
[summary.json](summary.json).

## Reproduction

The generator requires the official UniDepthV2-Small checkpoint, the local
UniDepth source, and the rank-4 LoRA adapter:

```powershell
python generate_demo_suite.py `
  --manifest <clip_manifest_15s.json> `
  --clip-root <clips_15s> `
  --output . `
  --unidepth-repo <UniDepth> `
  --checkpoint <unidepth-v2-vits14> `
  --adapter <best_adapter.pt> `
  --frames 120 `
  --infer-width 640
```

The generated videos were encoded from locally retained source excerpts. The
underlying audiovisual works remain the property of their original Bilibili
uploaders and are included here only as short, attributed excerpts for
non-commercial coursework and technical discussion.
