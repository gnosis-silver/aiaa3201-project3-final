"""Check whether distance-band depth bias co-occurs within NYUv2 images.

This development-only diagnostic reads the official trainNdxs split, saved raw
predictions, and matching filled depth GT. It does not load a model or expose a
test-split option.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from evaluate_nyu import (
    COL_START,
    COL_STOP,
    MAX_DEPTH_M,
    MIN_DEPTH_M,
    ROW_START,
    ROW_STOP,
    evaluate_image,
    resize_prediction,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "sources/datasets/nyuv2/nyu_depth_v2_labeled.mat"
DEFAULT_SPLITS = PROJECT_ROOT / "sources/datasets/nyuv2/splits.mat"
DEFAULT_BASELINE = PROJECT_ROOT / "outputs/part2/part2a_nyu/development-full-001"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/part2/part2a_nyu/development-full-001/error-overlap-001"
BANDS = (
    ("near_0_2m", 0.0, 2.0, False),
    ("middle_2_4m", 2.0, 4.0, False),
    ("far_4_10m", 4.0, 10.0, True),
)


def load_development_ids(splits_path: Path) -> np.ndarray:
    from scipy.io import loadmat

    split_data = loadmat(splits_path, variable_names=["trainNdxs"])
    if "trainNdxs" not in split_data:
        raise ValueError("official split file has no trainNdxs field")
    indices = np.asarray(split_data["trainNdxs"]).ravel().astype(np.int64) - 1
    if len(indices) != 795 or len(np.unique(indices)) != 795:
        raise ValueError(f"expected 795 unique development IDs, got {len(indices)}")
    if np.any(indices < 0) or np.any(indices >= 1449):
        raise ValueError("trainNdxs contains an out-of-range Python index")
    return indices


def make_row(sample_id: int, prediction: np.ndarray, ground_truth: np.ndarray) -> dict:
    prediction = resize_prediction(prediction)
    overall = evaluate_image(prediction, ground_truth)
    pred_crop = prediction[ROW_START:ROW_STOP, COL_START:COL_STOP].astype(np.float64)
    gt_crop = np.asarray(ground_truth, dtype=np.float32)[ROW_START:ROW_STOP, COL_START:COL_STOP].astype(np.float64)
    valid = (
        np.isfinite(gt_crop)
        & (gt_crop >= MIN_DEPTH_M)
        & (gt_crop <= MAX_DEPTH_M)
    )
    pred = np.clip(pred_crop[valid], MIN_DEPTH_M, MAX_DEPTH_M)
    gt = gt_crop[valid]
    signed_relative_error = (pred - gt) / gt

    row: dict[str, int | float | None] = {
        "sample_id_python": sample_id,
        "valid_pixels": int(valid.sum()),
        "AbsRel": float(overall["AbsRel"]),
        "RMSE": float(overall["RMSE"]),
        "delta1": float(overall["delta1"]),
        "median_prediction_to_gt_ratio": float(np.median(pred / gt)),
    }
    for name, lower, upper, include_upper in BANDS:
        in_band = (gt >= lower) & ((gt <= upper) if include_upper else (gt < upper))
        count = int(in_band.sum())
        row[f"{name}_pixels"] = count
        row[f"{name}_mean_gt_m"] = float(np.mean(gt[in_band])) if count else None
        row[f"{name}_signed_relative_bias"] = (
            float(np.mean(signed_relative_error[in_band])) if count else None
        )
        row[f"{name}_AbsRel"] = (
            float(np.mean(np.abs(signed_relative_error[in_band]))) if count else None
        )
    return row


def classify_near_far(
    rows: list[dict], minimum_pixels: int, epsilon: float
) -> dict[str, int]:
    counts = {
        "eligible_images": 0,
        "near_over_far_under": 0,
        "near_under_far_over": 0,
        "both_over": 0,
        "both_under": 0,
        "mixed_or_within_threshold": 0,
    }
    near_name, far_name = BANDS[0][0], BANDS[2][0]
    for row in rows:
        if (
            row[f"{near_name}_pixels"] < minimum_pixels
            or row[f"{far_name}_pixels"] < minimum_pixels
        ):
            continue
        counts["eligible_images"] += 1
        near_bias = row[f"{near_name}_signed_relative_bias"]
        far_bias = row[f"{far_name}_signed_relative_bias"]
        if near_bias > epsilon and far_bias < -epsilon:
            category = "near_over_far_under"
        elif near_bias < -epsilon and far_bias > epsilon:
            category = "near_under_far_over"
        elif near_bias > epsilon and far_bias > epsilon:
            category = "both_over"
        elif near_bias < -epsilon and far_bias < -epsilon:
            category = "both_under"
        else:
            category = "mixed_or_within_threshold"
        counts[category] += 1
    return counts


def summarize(rows: list[dict]) -> dict:
    band_summary = {}
    for name, *_ in BANDS:
        eligible = [row for row in rows if row[f"{name}_pixels"] > 0]
        band_summary[name] = {
            "image_count": len(eligible),
            "total_pixels": int(sum(row[f"{name}_pixels"] for row in eligible)),
            "equal_image_mean_signed_relative_bias": float(
                np.mean([row[f"{name}_signed_relative_bias"] for row in eligible])
            ) if eligible else None,
            "equal_image_mean_AbsRel": float(
                np.mean([row[f"{name}_AbsRel"] for row in eligible])
            ) if eligible else None,
        }

    overlap = {}
    for minimum_pixels in (100, 1000):
        overlap[str(minimum_pixels)] = {
            str(epsilon): classify_near_far(rows, minimum_pixels, epsilon)
            for epsilon in (0.0, 0.02, 0.05)
        }

    return {
        "image_count": len(rows),
        "overall_equal_image_mean": {
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in ("AbsRel", "RMSE", "delta1")
        },
        "band_summary": band_summary,
        "near_far_same_image_pattern_counts": {
            "definition": (
                "Compare each image's mean signed relative error on GT 0-2 m and "
                "4-10 m pixels. Positive means predicted too far; negative means "
                "predicted too near. Counts are repeated with pixel-count and "
                "bias-magnitude thresholds to show sensitivity."
            ),
            "minimum_pixels_per_band": overlap,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Development-only per-image depth-band error overlap diagnostic."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    indices = load_development_ids(args.splits)
    metric_path = args.baseline / "per_image_metrics.csv"
    with metric_path.open("r", encoding="utf-8-sig", newline="") as file:
        metric_rows = list(csv.DictReader(file))
    metric_ids = [int(row["sample_id_python"]) for row in metric_rows]
    if metric_ids != [int(index) for index in indices]:
        raise ValueError("baseline metric IDs/order do not match official trainNdxs")

    rows = []
    with h5py.File(args.data, "r") as dataset:
        if dataset["depths"].shape != (1449, 640, 480):
            raise ValueError(f"unexpected NYUv2 depth shape: {dataset['depths'].shape}")
        for sample_id_value in indices:
            sample_id = int(sample_id_value)
            prediction_path = args.baseline / "raw_predictions" / f"{sample_id:04d}.npy"
            prediction = np.load(prediction_path, allow_pickle=False)
            ground_truth = dataset["depths"][sample_id].T.astype(np.float32)
            rows.append(make_row(sample_id, prediction, ground_truth))

    for metric in ("AbsRel", "RMSE", "delta1"):
        recorded = float(np.mean([float(row[metric]) for row in metric_rows]))
        recomputed = float(np.mean([row[metric] for row in rows]))
        if not np.isclose(recorded, recomputed, rtol=0.0, atol=1e-6):
            raise ValueError(f"recomputed {metric} does not match baseline metrics")

    args.output.mkdir(parents=True, exist_ok=False)
    fields = ["sample_id_python", "valid_pixels", "AbsRel", "RMSE", "delta1", "median_prediction_to_gt_ratio"]
    for name, *_ in BANDS:
        fields.extend((f"{name}_pixels", f"{name}_mean_gt_m", f"{name}_signed_relative_bias", f"{name}_AbsRel"))
    with (args.output / "per_image_band_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "status": "development_read_only_analysis",
        "data_scope": "official NYUv2 trainNdxs only; 795 images",
        "evaluation": "existing evaluator crop, GT mask, prediction clipping, equal-image metrics",
        "distance_bands_m": {name: [lower, upper] for name, lower, upper, _ in BANDS},
        "test_indices_read": False,
        "test_ground_truth_read": False,
        "model_inference_run": False,
        "raw_predictions_modified": False,
        "summary": summarize(rows),
    }
    (args.output / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
