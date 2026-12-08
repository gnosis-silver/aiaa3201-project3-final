"""Development-only cross-validation screen of one NYUv2 global scale.

This script deliberately exposes no test-split option. It uses deterministic
five-fold cross-validation within the official 795-image development split;
it does not create a frozen Part 3 decision or a test lock.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from evaluate_nyu import COL_START, COL_STOP, MAX_DEPTH_M, MIN_DEPTH_M, ROW_START, ROW_STOP, evaluate_image, resize_prediction, summarize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "sources/datasets/nyuv2/nyu_depth_v2_labeled.mat"
DEFAULT_SPLITS = PROJECT_ROOT / "sources/datasets/nyuv2/splits.mat"
DEFAULT_BASELINE = PROJECT_ROOT / "outputs/part2/part2a_nyu/development-full-001"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/part2/part2a_nyu/development-full-001/global-scale-crossval-002"


def load_development_ids(splits_path: Path) -> np.ndarray:
    from scipy.io import loadmat

    split_data = loadmat(splits_path, variable_names=["trainNdxs"])
    if "trainNdxs" not in split_data:
        raise ValueError("official splits.mat has no trainNdxs field")
    indices = np.asarray(split_data["trainNdxs"]).ravel().astype(np.int64) - 1
    if len(indices) != 795 or len(np.unique(indices)) != 795:
        raise ValueError(f"expected 795 unique development IDs, got {len(indices)}")
    if np.any(indices < 0) or np.any(indices >= 1449):
        raise ValueError("trainNdxs contains an out-of-range Python index")
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit one global depth scale on NYUv2 development only.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    indices = load_development_ids(args.splits)
    metrics_path = args.baseline / "per_image_metrics.csv"
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as file:
        metric_rows = list(csv.DictReader(file))
    if len(metric_rows) != len(indices):
        raise ValueError("baseline must contain exactly 795 development metric rows")
    metric_ids = [int(row["sample_id_python"]) for row in metric_rows]
    if metric_ids != [int(index) for index in indices]:
        raise ValueError("baseline metric ID order does not match official trainNdxs")

    numerator_by_id: dict[int, float] = {}
    denominator_by_id: dict[int, float] = {}
    baseline_by_id: dict[int, dict] = {}
    with h5py.File(args.data, "r") as dataset:
        if dataset["images"].shape != (1449, 3, 640, 480) or dataset["depths"].shape != (1449, 640, 480):
            raise ValueError("unexpected NYUv2 labeled .mat dataset shape")
        for sample_id in indices:
            sample_id = int(sample_id)
            raw_path = args.baseline / "raw_predictions" / f"{sample_id:04d}.npy"
            if not raw_path.is_file():
                raise FileNotFoundError(f"missing development raw prediction: {raw_path}")
            prediction = resize_prediction(np.load(raw_path, allow_pickle=False))
            gt = dataset["depths"][sample_id].T.astype(np.float32)
            pred_crop = prediction[ROW_START:ROW_STOP, COL_START:COL_STOP].astype(np.float64)
            gt_crop = gt[ROW_START:ROW_STOP, COL_START:COL_STOP].astype(np.float64)
            valid = np.isfinite(gt_crop) & (gt_crop >= MIN_DEPTH_M) & (gt_crop <= MAX_DEPTH_M)
            if not valid.any():
                raise ValueError(f"development sample {sample_id} has no valid evaluation pixels")
            pred_values = pred_crop[valid]
            gt_values = gt_crop[valid]
            # Least-squares scalar with equal image weight, matching the course's
            # per-image aggregation rather than weighting images by pixel count.
            numerator_by_id[sample_id] = float(np.mean(pred_values * gt_values))
            denominator_by_id[sample_id] = float(np.mean(pred_values * pred_values))
            baseline_by_id[sample_id] = {
                "sample_id_python": sample_id,
                **evaluate_image(prediction, gt),
            }

    rng = np.random.default_rng(3201)
    shuffled_ids = np.array(indices, copy=True)
    rng.shuffle(shuffled_ids)
    folds = np.array_split(shuffled_ids, 5)
    fold_records = []
    out_of_fold_rows = []
    fold_for_id: dict[int, int] = {}
    with h5py.File(args.data, "r") as dataset:
        for fold_index, validation_ids in enumerate(folds):
            validation_set = {int(sample_id) for sample_id in validation_ids}
            training_ids = [int(sample_id) for sample_id in indices if int(sample_id) not in validation_set]
            numerator = float(np.mean([numerator_by_id[sample_id] for sample_id in training_ids]))
            denominator = float(np.mean([denominator_by_id[sample_id] for sample_id in training_ids]))
            if not denominator > 0:
                raise ValueError("cannot fit a scale from a zero prediction denominator")
            scale = numerator / denominator
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"fitted scale must be finite and positive, got {scale}")

            validation_rows = []
            for sample_id_value in validation_ids:
                sample_id = int(sample_id_value)
                prediction = resize_prediction(
                    np.load(args.baseline / "raw_predictions" / f"{sample_id:04d}.npy", allow_pickle=False)
                )
                gt = dataset["depths"][sample_id].T.astype(np.float32)
                row = {
                    "sample_id_python": sample_id,
                    **evaluate_image(prediction * scale, gt),
                }
                validation_rows.append(row)
                out_of_fold_rows.append(row)
                fold_for_id[sample_id] = fold_index
            fold_records.append({
                "fold": fold_index,
                "fit_sample_count": len(training_ids),
                "validation_sample_count": len(validation_rows),
                "scale_fit_on_other_folds": scale,
                "baseline_validation": summarize([baseline_by_id[int(sample_id)] for sample_id in validation_ids]),
                "scaled_validation": summarize(validation_rows),
            })

    before_rows = [baseline_by_id[int(sample_id)] for sample_id in indices]
    out_of_fold_rows.sort(key=lambda row: row["sample_id_python"])
    oof_baseline_rows = [baseline_by_id[row["sample_id_python"]] for row in out_of_fold_rows]
    all_development_scale = float(
        np.mean([numerator_by_id[int(sample_id)] for sample_id in indices])
        / np.mean([denominator_by_id[int(sample_id)] for sample_id in indices])
    )

    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ["sample_id_python", "before_AbsRel", "after_AbsRel", "before_RMSE", "after_RMSE", "before_delta1", "after_delta1"]
        writer = csv.DictWriter(file, fieldnames=["sample_id_python", "validation_fold", *fields[1:]])
        writer.writeheader()
        for before, after in zip(oof_baseline_rows, out_of_fold_rows):
            writer.writerow({
                "sample_id_python": before["sample_id_python"],
                "validation_fold": fold_for_id[before["sample_id_python"]],
                "before_AbsRel": before["AbsRel"], "after_AbsRel": after["AbsRel"],
                "before_RMSE": before["RMSE"], "after_RMSE": after["RMSE"],
                "before_delta1": before["delta1"], "after_delta1": after["delta1"],
            })
    record = {
        "status": "development_candidate_only",
        "split": "official NYUv2 trainNdxs development",
        "sample_count": len(indices),
        "cross_validation": "deterministic 5-fold split of official development IDs using NumPy default_rng(seed=3201); each validation image is scored only with a scale fit on the other four folds",
        "scale_fit": "one positive scalar minimizing equal-image-weighted mean squared metric-depth error; per-image valid-pixel means are averaged before solving the scalar least-squares objective",
        "all_development_scale_for_reference_only": all_development_scale,
        "evaluation": "course evaluator: resize 480x640, crop [45:471,41:601], valid GT 0.001..10m, prediction clipping 0.001..10m, equal-image means",
        "baseline_development": summarize(before_rows),
        "out_of_fold_baseline": summarize(oof_baseline_rows),
        "out_of_fold_scaled": summarize(out_of_fold_rows),
        "folds": fold_records,
        "warning": "Exploratory development-only cross-validation. It is candidate evidence, not a frozen Part 3 choice or a test result, and does not authorize reading test GT.",
        "raw_predictions_modified": False,
        "test_split_indices_read": False,
        "test_ground_truth_read": False,
    }
    (args.output / "result.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
