"""Read-only source/prediction audit for one existing NYUv2 development sample."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_nyu import evaluate_image, resize_prediction


def sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--sample-id", type=int, required=True)
    parser.add_argument("--metadata-control-ids", type=int, nargs="*", default=[])
    parser.add_argument("--scan-development-timestamps", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, sample_id = args.project.resolve(), args.sample_id
    run = root / "outputs/part2/part2a_nyu/development-full-001"
    with (run.parent / "indices/development.csv").open(encoding="utf-8-sig", newline="") as file:
        development = {int(row["sample_id_python"]) for row in csv.DictReader(file)}
    if sample_id not in development:
        raise ValueError("Only a whitelisted development ID may be read")
    if not set(args.metadata_control_ids).issubset(development):
        raise ValueError("Metadata controls must also be whitelisted development IDs")

    def timestamps(metadata: dict) -> dict:
        rgb_seconds = float(re.search(r"/r-(\d+\.\d+)", metadata["rawRgbFilenames"])[1])
        depth_seconds = float(re.search(r"/d-(\d+\.\d+)", metadata["rawDepthFilenames"])[1])
        return {"rgb_timestamp_s": rgb_seconds, "depth_timestamp_s": depth_seconds, "rgb_minus_depth_s": rgb_seconds - depth_seconds}

    with h5py.File(root / "sources/datasets/nyuv2/nyu_depth_v2_labeled.mat", "r") as data:
        arrays = {}
        for key in ("images", "depths", "rawDepths"):
            dataset = data[key]
            if not dataset.chunks or dataset.chunks[0] != 1:
                raise ValueError(f"{key} chunks must not cross sample boundaries")
            arrays[key] = dataset[sample_id]
        metadata = {}
        for key in ("scenes", "sceneTypes", "rawRgbFilenames", "rawDepthFilenames"):
            metadata[key] = "".join(map(chr, data[data[key][0, sample_id]][()].ravel()))
        metadata_rows = []
        metadata_ids = sorted(development) if args.scan_development_timestamps else args.metadata_control_ids
        for control_id in metadata_ids:
            control_meta = {key: "".join(map(chr, data[data[key][0, control_id]][()].ravel())) for key in ("scenes", "rawRgbFilenames", "rawDepthFilenames")}
            metadata_rows.append({"sample_id_python": control_id, "metadata": control_meta, **timestamps(control_meta)})
        controls = [row for row in metadata_rows if row["sample_id_python"] in args.metadata_control_ids]
    rgb = arrays["images"].transpose(2, 1, 0)
    gt = arrays["depths"].T
    raw = arrays["rawDepths"].T
    saved_prediction = np.load(run / f"raw_predictions/{sample_id:04d}.npy")
    pred = resize_prediction(saved_prediction)
    crop = np.s_[45:471, 41:601]
    valid = np.isfinite(gt) & (gt >= 0.001) & (gt <= 10)
    eval_mask = np.zeros_like(valid)
    eval_mask[crop] = True
    valid &= eval_mask
    observed = np.isfinite(raw) & (raw >= 0.001) & (raw <= 10)
    measured = valid & observed
    missing = valid & ~observed
    clipped = np.clip(pred, 0.001, 10)

    def stats(mask: np.ndarray) -> dict:
        return {
            "pixels": int(mask.sum()),
            "fraction_of_evaluation_pixels": float(mask.sum() / valid.sum()),
            "filled_gt_median_m": float(np.median(gt[mask])),
            "prediction_median_m": float(np.median(pred[mask])),
            "AbsRel_against_filled_gt": float(np.mean(np.abs(clipped[mask] - gt[mask]) / gt[mask])),
            "prediction_minus_filled_gt_mean_m": float(np.mean(clipped[mask] - gt[mask])),
        }

    recomputed = evaluate_image(pred, gt)
    with (run / "per_image_metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        old = next(row for row in csv.DictReader(file) if int(row["sample_id_python"]) == sample_id)
    metric_difference = {key: float(recomputed[key]) - float(old[key]) for key in recomputed}
    if max(abs(value) for value in metric_difference.values()) > 1e-10:
        raise ValueError(f"Existing metrics did not reproduce: {metric_difference}")
    record = {
        "sample_id_python_zero_based": sample_id,
        "matlab_one_based_index": sample_id + 1,
        "split": "development",
        "development_id_confirmed": True,
        "sample_ids_read": [sample_id],
        "test_ground_truth_read": False,
        "source_metadata": metadata,
        "source_timestamps": timestamps(metadata),
        "development_metadata_controls": controls,
        "metadata_sample_ids_read": sorted({sample_id, *metadata_ids}),
        "indexing": {"rgb": "images[id].transpose(2,1,0)", "filled_gt": "depths[id].T", "raw_depth": "rawDepths[id].T", "prediction": f"raw_predictions/{sample_id:04d}.npy"},
        "saved_prediction_shape": list(saved_prediction.shape),
        "comparison_shape": list(gt.shape),
        "resize_was_needed": saved_prediction.shape != gt.shape,
        "evaluation_crop_y0_y1_x0_x1": [45, 471, 41, 601],
        "sha256_array_bytes": {**{key: sha256(value) for key, value in arrays.items()}, "saved_prediction": sha256(saved_prediction)},
        "existing_metrics_reproduced": recomputed,
        "metric_differences": metric_difference,
        "filled_gt_on_sensor_valid_pixels": stats(measured),
        "filled_gt_on_sensor_missing_pixels": stats(missing),
        "sensor_valid_only_diagnostic": {
            "prediction_vs_raw_AbsRel": float(np.mean(np.abs(clipped[measured] - raw[measured]) / raw[measured])),
            "filled_vs_raw_AbsRel": float(np.mean(np.abs(gt[measured] - raw[measured]) / raw[measured])),
            "filled_raw_absolute_difference_p95_m": float(np.percentile(np.abs(gt[measured] - raw[measured]), 95)),
            "note": "Diagnostic subset only; not a replacement for the course evaluation protocol. Sensor validity does not prove sensor correctness.",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.scan_development_timestamps:
        timestamp_record = {
            "split": "development", "metadata_only": True, "test_ground_truth_read": False,
            "sample_count": len(metadata_rows),
            "median_absolute_time_gap_s": float(np.median([abs(row["rgb_minus_depth_s"]) for row in metadata_rows])),
            "gaps_above_0_1_s": [row for row in metadata_rows if abs(row["rgb_minus_depth_s"]) > 0.1],
            "rows": metadata_rows,
        }
        (args.output / "development_timestamp_audit.json").write_text(json.dumps(timestamp_record, indent=2) + "\n", encoding="utf-8")
        record["timestamp_metadata_audit"] = {key: value for key, value in timestamp_record.items() if key != "rows"}
    with (run / "per_image_metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        scores = list(csv.DictReader(file))
    record["diagnostic_sensitivity_only"] = {
        "note": "Stored metrics only; omitting this sample here does not alter the official 795-image baseline.",
        "all_795": {key: float(np.mean([float(row[key]) for row in scores])) for key in ("AbsRel", "RMSE", "delta1")},
        "without_this_sample": {key: float(np.mean([float(row[key]) for row in scores if int(row["sample_id_python"]) != sample_id])) for key in ("AbsRel", "RMSE", "delta1")},
    }
    for image_name, array in (("rgb", rgb), ("filled_gt", gt), ("prediction", pred), ("raw_depth", raw)):
        if image_name == "rgb":
            plt.imsave(args.output / f"{image_name}.png", array)
        else:
            plt.imsave(args.output / f"{image_name}.png", np.ma.masked_where(array <= 0, array), cmap="viridis", vmin=0, vmax=10)
    for depth_min, depth_max, suffix in ((0, 10, "course_scale"), (0.8, 3.5, "detail_scale")):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
        axes[0, 0].imshow(rgb[crop])
        axes[0, 0].set_title("RGB (same evaluation crop)")
        for ax, array, title in ((axes[0, 1], gt, "Filled GT: depths"), (axes[0, 2], pred, "Saved UniDepthV2 prediction"), (axes[1, 0], raw, "Projected rawDepths (gray = missing)")):
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("#b0b0b0")
            depth_im = ax.imshow(np.ma.masked_where(array[crop] <= 0, array[crop]), cmap=cmap, vmin=depth_min, vmax=depth_max)
            ax.set_title(title)
        axes[1, 1].imshow((~observed)[crop], cmap="gray", vmin=0, vmax=1)
        axes[1, 1].set_title("Raw missing mask (white = no sensor depth)")
        diff = axes[1, 2].imshow((clipped - gt)[crop], cmap="coolwarm", vmin=-2, vmax=2)
        axes[1, 2].set_title("Prediction - filled GT (red = farther)")
        for ax in axes.ravel():
            ax.set_axis_off()
        fig.colorbar(depth_im, ax=[axes[0, 1], axes[0, 2], axes[1, 0]], shrink=0.72, label="Depth (m), shared range")
        fig.colorbar(diff, ax=axes[1, 2], shrink=0.72, label="Signed error (m)")
        fig.suptitle(f"NYUv2 development ID {sample_id} (MATLAB {sample_id + 1}); {metadata['scenes']}")
        fig.savefig(args.output / f"sample_{sample_id}_{suffix}.png", dpi=140)
        plt.close(fig)
    (args.output / "audit.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
