# Part 1 Results

运行日期：2026-11-03

![Middlebury SGBM overview](assets/part1_middlebury_sgbm.jpg)

## Middlebury Stereo

数据：Middlebury Stereo v3，15 个 quarter-resolution `trainingQ` pair。  
评价：在 finite、positive GT disparity 上计算；MAE 使用 GT 与有效预测的交集。

### 汇总

| 方法 | Macro MAE | Micro MAE | Micro RMSE | Macro valid fraction | Micro valid fraction |
|---|---:|---:|---:|---:|---:|
| StereoSGBM（primary） | 1.8656 px | 1.7459 px | 6.7075 px | 0.7570 | 0.7618 |
| StereoBM | 1.5238 px | 1.4397 px | 5.6907 px | 0.5798 | 0.5824 |

解释：

- SGBM 覆盖约 75.7% 的可评价 GT pixel。
- BM 只覆盖约 58.0%，其较低 MAE 是在更容易、成功匹配的区域上取得，不能与 SGBM 的 MAE 脱离 valid fraction 单独比较。
- SGBM 更适合作为 Part 1 primary method；BM 保留为诊断/消融。

### 困难案例

SGBM 的 MAE 最高：

| Scene | MAE | Valid fraction |
|---|---:|---:|
| PianoL | 5.6384 px | 0.6062 |
| Jadeplant | 5.3353 px | 0.5554 |
| Pipes | 2.1208 px | 0.7770 |

这些场景的误差主要集中在视差边界、遮挡、弱纹理或重复结构附近，具体可由 `abs_error_vis.png` 检查。

## Frame-Wise Monocular Baseline

模型：Depth Anything V2-Small，`vits`，FP32，`input_size=518`。  
输入：指定官方视频实际可解码的全部 70 帧，原始 24 fps。

| 项目 | 结果 |
|---|---|
| Raw depth shape | `(70, 540, 960)`, float32 |
| Finite output | 是 |
| Raw value range | 0.0–3.8183（model-relative，不是米） |
| Full-clip visualization范围 | 0.0–2.6953（global 1st–99th percentile） |
| Per-frame normalization | 否 |
| Total inference | 22.19 s (latest run; varies slightly by machine load) |
| Mean inference | 0.317 s/frame |
| Peak VRAM | 0.405 GB |
| Output video | 70 frames, 24 fps, 1920×568 side-by-side |

## 证据文件

- SGBM 汇总：`middlebury/sgbm/summary.json`
- BM 汇总：`middlebury/bm/summary.json`
- SGBM 每场景指标：`middlebury/sgbm/metrics.csv`
- BM 每场景指标：`middlebury/bm/metrics.csv`
- SGBM 总览图：`middlebury/contact_sheet_sgbm.png`
- BM 总览图：`middlebury/contact_sheet_bm.png`
- 逐帧 raw depth：`frame_depth/depth_relative_raw.npy`
- 视频对比：`frame_depth/frame_depth_comparison.mp4`
- 视频运行配置：`frame_depth/run_metadata.json`

## 说明

- OpenCV disparity 已先除以 16。
- 每个 Middlebury scene 使用自己的 `calib.txt`，没有共用 calibration。
- `doffs` 和毫米到米转换均已应用。
- 视频输出始终标记为 relative depth，没有进行任何 metric scale alignment。
- 官方视频只有 70 帧，PDF 的“first 100 frames”与当前官方文件不一致。
