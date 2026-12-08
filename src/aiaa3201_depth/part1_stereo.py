from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .common import (
    add_label,
    colorize_scalar,
    metrics_summary,
    parse_middlebury_calibration,
    read_pfm,
    resize_for_sheet,
    sha256_file,
    write_json,
)


APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOWNLOAD_ROOT = APP_ROOT / "external"


def build_matcher(
    algorithm: str, calibration: dict[str, Any]
) -> tuple[cv2.StereoMatcher, dict[str, Any]]:
    ndisp = int(calibration["ndisp"])
    num_disparities = max(16, int(math.ceil(ndisp / 16.0) * 16))
    if algorithm == "sgbm":
        block_size = 5
        p1 = 8 * block_size * block_size
        p2 = 32 * block_size * block_size
        matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        params = {
            "algorithm": "StereoSGBM",
            "minDisparity": 0,
            "numDisparities": num_disparities,
            "blockSize": block_size,
            "P1": p1,
            "P2": p2,
            "disp12MaxDiff": 1,
            "uniquenessRatio": 10,
            "speckleWindowSize": 100,
            "speckleRange": 2,
            "preFilterCap": 63,
            "mode": "SGBM_3WAY",
        }
    elif algorithm == "bm":
        block_size = 15
        matcher = cv2.StereoBM_create(
            numDisparities=num_disparities,
            blockSize=block_size,
        )
        matcher.setMinDisparity(0)
        matcher.setPreFilterCap(31)
        matcher.setTextureThreshold(10)
        matcher.setUniquenessRatio(15)
        matcher.setSpeckleWindowSize(100)
        matcher.setSpeckleRange(4)
        params = {
            "algorithm": "StereoBM",
            "minDisparity": 0,
            "numDisparities": num_disparities,
            "blockSize": block_size,
            "preFilterCap": 31,
            "textureThreshold": 10,
            "uniquenessRatio": 15,
            "speckleWindowSize": 100,
            "speckleRange": 4,
        }
    else:
        raise ValueError(f"Unsupported stereo algorithm: {algorithm}")
    return matcher, params


def compute_scene(
    scene: str,
    data_root: Path,
    gt_root: Path,
    output_root: Path,
    algorithm: str,
) -> dict[str, Any]:
    scene_data = data_root / scene
    scene_gt = gt_root / scene
    scene_output = output_root / algorithm / scene
    scene_output.mkdir(parents=True, exist_ok=True)

    left_bgr = cv2.imread(str(scene_data / "im0.png"), cv2.IMREAD_COLOR)
    right_bgr = cv2.imread(str(scene_data / "im1.png"), cv2.IMREAD_COLOR)
    if left_bgr is None or right_bgr is None:
        raise ValueError(f"Could not load stereo pair for {scene}")
    left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    calibration = parse_middlebury_calibration(scene_data / "calib.txt")
    ground_truth = read_pfm(scene_gt / "disp0GT.pfm").squeeze().astype(np.float32)
    if ground_truth.shape != left_gray.shape:
        raise ValueError(
            f"{scene}: GT shape {ground_truth.shape} != image {left_gray.shape}"
        )

    matcher, params = build_matcher(algorithm, calibration)
    started = time.perf_counter()
    raw_disparity = matcher.compute(left_gray, right_gray)
    elapsed = time.perf_counter() - started
    disparity = raw_disparity.astype(np.float32) / 16.0

    denominator = disparity + float(calibration["doffs"])
    valid_prediction = (
        np.isfinite(disparity)
        & (disparity > 0)
        & np.isfinite(denominator)
        & (denominator > 0)
    )
    depth_m = np.full(disparity.shape, np.nan, dtype=np.float32)
    depth_m[valid_prediction] = (
        float(calibration["focal_px"])
        * float(calibration["baseline"])
        / denominator[valid_prediction]
        / 1000.0
    )
    valid_depth = np.isfinite(depth_m) & (depth_m > 0)
    valid_prediction &= valid_depth
    invalid_mask = ~valid_prediction

    valid_gt = np.isfinite(ground_truth) & (ground_truth > 0)
    common = valid_gt & valid_prediction
    if not common.any():
        raise ValueError(f"{scene}: no pixels shared by GT and prediction")
    residual = disparity[common] - ground_truth[common]
    abs_residual = np.abs(residual)
    mae_px = float(np.mean(abs_residual))
    rmse_px = float(np.sqrt(np.mean(residual * residual)))
    bad1_fraction = float(np.mean(abs_residual > 1.0))
    valid_fraction = float(common.sum() / valid_gt.sum())
    gt_pixels = int(valid_gt.sum())
    common_pixels = int(common.sum())

    absolute_error = np.full(disparity.shape, np.nan, dtype=np.float32)
    absolute_error[common] = abs_residual
    finite_depth = depth_m[valid_depth]
    depth_low, depth_high = np.percentile(finite_depth, [2, 98])
    if depth_high <= depth_low:
        depth_high = depth_low + 1.0

    cv2.imwrite(str(scene_output / "left.png"), left_bgr)
    cv2.imwrite(str(scene_output / "right.png"), right_bgr)
    cv2.imwrite(
        str(scene_output / "invalid_mask.png"),
        (invalid_mask.astype(np.uint8) * 255),
    )
    cv2.imwrite(
        str(scene_output / "disparity_vis.png"),
        colorize_scalar(
            disparity,
            valid_prediction,
            vmin=0.0,
            vmax=float(params["numDisparities"]),
            colormap=cv2.COLORMAP_TURBO,
        ),
    )
    cv2.imwrite(
        str(scene_output / "depth_vis.png"),
        colorize_scalar(
            depth_m,
            valid_depth,
            vmin=float(depth_low),
            vmax=float(depth_high),
            colormap=cv2.COLORMAP_INFERNO,
        ),
    )
    cv2.imwrite(
        str(scene_output / "abs_error_vis.png"),
        colorize_scalar(
            absolute_error,
            common,
            vmin=0.0,
            vmax=float(max(1.0, np.percentile(abs_residual, 95))),
            colormap=cv2.COLORMAP_HOT,
        ),
    )
    np.save(scene_output / "disparity.npy", disparity)
    np.save(scene_output / "depth_m.npy", depth_m)
    np.save(scene_output / "abs_error_px.npy", absolute_error)
    np.save(scene_output / "ground_truth_disparity.npy", ground_truth)

    metrics = {
        "scene": scene,
        "algorithm": algorithm,
        "image_shape_hw": list(left_gray.shape),
        "calibration": calibration,
        "stereo_parameters": params,
        "compute_seconds": elapsed,
        "valid_gt_pixels": gt_pixels,
        "common_pixels": common_pixels,
        "invalid_prediction_pixels": int(invalid_mask.sum()),
        "valid_prediction_fraction": valid_fraction,
        "mae_px": mae_px,
        "rmse_px": rmse_px,
        "bad1_fraction_optional": bad1_fraction,
        "absolute_error_sum_px": float(abs_residual.sum()),
        "squared_error_sum_px2": float(np.sum(residual * residual)),
        "depth_range_m": [
            float(np.nanmin(depth_m)),
            float(np.nanmax(depth_m)),
        ],
        "depth_visualization_range_m": [float(depth_low), float(depth_high)],
        "invalid_rule": (
            "Exclude non-finite disparity, disparity <= 0, "
            "disparity + doffs <= 0, and non-positive/non-finite depth."
        ),
        "mae_rule": (
            "MAE is computed only where both finite positive GT disparity "
            "and valid prediction exist. Valid fraction divides this overlap "
            "by all finite positive GT pixels."
        ),
    }
    write_json(scene_output / "metrics.json", metrics)
    return metrics


def write_contact_sheet(
    per_scene: list[dict[str, Any]], output_root: Path, algorithm: str
) -> Path:
    cards: list[np.ndarray] = []
    for item in per_scene:
        scene = item["scene"]
        scene_root = output_root / algorithm / scene
        panels = [
            add_label(
                resize_for_sheet(cv2.imread(str(scene_root / "left.png"))),
                scene,
            ),
            add_label(
                resize_for_sheet(cv2.imread(str(scene_root / "disparity_vis.png"))),
                "Disparity",
            ),
            add_label(
                resize_for_sheet(cv2.imread(str(scene_root / "depth_vis.png"))),
                "Metric depth",
            ),
            add_label(
                resize_for_sheet(cv2.imread(str(scene_root / "abs_error_vis.png"))),
                "Abs. disparity error",
            ),
        ]
        cards.append(np.hstack(panels))
    columns = 2
    card_height = max(card.shape[0] for card in cards)
    card_width = max(card.shape[1] for card in cards)
    rows = []
    for start in range(0, len(cards), columns):
        row = []
        for card in cards[start : start + columns]:
            padded = cv2.copyMakeBorder(
                card,
                0,
                card_height - card.shape[0],
                0,
                card_width - card.shape[1],
                cv2.BORDER_CONSTANT,
                value=(24, 24, 24),
            )
            row.append(padded)
        while len(row) < columns:
            row.append(
                np.full((card_height, card_width, 3), 24, dtype=np.uint8)
            )
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    output = output_root / f"contact_sheet_{algorithm}.png"
    cv2.imwrite(str(output), sheet)
    return output


def write_csv(per_scene: list[dict[str, Any]], path: Path) -> None:
    columns = [
        "scene",
        "mae_px",
        "rmse_px",
        "valid_prediction_fraction",
        "bad1_fraction_optional",
        "compute_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in per_scene:
            writer.writerow({column: row[column] for column in columns})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part 1 Middlebury stereo.")
    parser.add_argument(
        "--download-root",
        type=Path,
        default=DEFAULT_DOWNLOAD_ROOT,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=APP_ROOT / "outputs" / "part1" / "middlebury",
    )
    parser.add_argument(
        "--algorithm",
        choices=["sgbm", "bm", "both"],
        default="both",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_root = (
        args.download_root
        / "data"
        / "middlebury"
        / "data"
        / "MiddEval3"
        / "trainingQ"
    )
    gt_root = (
        args.download_root
        / "data"
        / "middlebury"
        / "ground_truth"
        / "MiddEval3"
        / "trainingQ"
    )
    if not data_root.is_dir() or not gt_root.is_dir():
        raise FileNotFoundError(
            f"Middlebury training directories not found:\n{data_root}\n{gt_root}"
        )
    scenes = sorted(path.name for path in data_root.iterdir() if path.is_dir())
    if len(scenes) != 15:
        raise ValueError(f"Expected 15 trainingQ scenes, found {len(scenes)}")

    algorithms = ["sgbm", "bm"] if args.algorithm == "both" else [args.algorithm]
    all_results: dict[str, Any] = {}
    for algorithm in algorithms:
        if args.overwrite and (args.output_root / algorithm).exists():
            shutil.rmtree(args.output_root / algorithm)
        per_scene: list[dict[str, Any]] = []
        for index, scene in enumerate(scenes, 1):
            print(f"[{algorithm}] {index:02d}/{len(scenes)} {scene}", flush=True)
            per_scene.append(
                compute_scene(scene, data_root, gt_root, args.output_root, algorithm)
            )
        summary = metrics_summary(per_scene)
        result = {
            "algorithm": algorithm,
            "scene_count": len(per_scene),
            "scenes": per_scene,
            "summary": summary,
        }
        write_json(args.output_root / algorithm / "summary.json", result)
        write_csv(per_scene, args.output_root / algorithm / "metrics.csv")
        sheet = write_contact_sheet(per_scene, args.output_root, algorithm)
        result["contact_sheet"] = str(sheet)
        all_results[algorithm] = summary
        print(
            f"[{algorithm}] macro MAE={summary['macro_mean_mae_px']:.4f} px, "
            f"macro valid={summary['macro_mean_valid_prediction_fraction']:.4f}",
            flush=True,
        )

    write_json(
        args.output_root / "run_metadata.json",
        {
            "data_root": str(data_root),
            "ground_truth_root": str(gt_root),
            "scenes": scenes,
            "results": all_results,
            "opencv_version": cv2.__version__,
            "disparity_scale_rule": "OpenCV CV_16S disparity divided by 16",
            "depth_formula": "focal_px * baseline_mm / (disparity + doffs) / 1000",
            "left_image_sha256": {
                scene: sha256_file(data_root / scene / "im0.png") for scene in scenes
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
