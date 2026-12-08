from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_nyu import resize_prediction


HEIGHT, WIDTH = 480, 640
ROW_START, ROW_STOP = 45, 471
COL_START, COL_STOP = 41, 601


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review high-error samples using only NYUv2 development IDs."
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--development-indices", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    development_ids = {
        int(row["sample_id_python"])
        for row in read_rows(args.development_indices)
    }
    if len(development_ids) != 795:
        raise ValueError(f"expected 795 development IDs, found {len(development_ids)}")

    rows = read_rows(args.metrics)
    metrics_by_id = {int(row["sample_id_python"]): row for row in rows}
    if len(metrics_by_id) != len(rows):
        raise ValueError("per-image metrics contain duplicate sample IDs")
    if set(metrics_by_id) != development_ids:
        raise ValueError("per-image metric IDs do not exactly match development IDs")

    rankings = {
        "top_AbsRel": sorted(
            rows, key=lambda row: float(row["AbsRel"]), reverse=True
        )[: args.top_k],
        "top_RMSE": sorted(
            rows, key=lambda row: float(row["RMSE"]), reverse=True
        )[: args.top_k],
        "lowest_delta1": sorted(rows, key=lambda row: float(row["delta1"]))[
            : args.top_k
        ],
    }
    tags: dict[int, list[str]] = defaultdict(list)
    selected_ids: list[int] = []
    for rank_name, ranked_rows in rankings.items():
        for row in ranked_rows:
            sample_id = int(row["sample_id_python"])
            tags[sample_id].append(rank_name)
            if sample_id not in selected_ids:
                selected_ids.append(sample_id)

    args.output.mkdir(parents=True, exist_ok=True)
    selected_rows = [metrics_by_id[sample_id] for sample_id in selected_ids]
    csv_path = args.output / "high_error_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sample_id_python",
                "AbsRel",
                "RMSE",
                "delta1",
                "valid_pixels",
                "selected_by",
            ],
        )
        writer.writeheader()
        for row in selected_rows:
            sample_id = int(row["sample_id_python"])
            writer.writerow(
                {
                    **{key: row[key] for key in writer.fieldnames[:-1]},
                    "selected_by": ";".join(tags[sample_id]),
                }
            )

    diagnostic_rows: list[dict[str, int | float | str]] = []
    fig, axes = plt.subplots(
        len(selected_ids),
        5,
        figsize=(16, max(3.0 * len(selected_ids), 4)),
        gridspec_kw={"width_ratios": [0.8, 1.25, 1, 1, 1]},
        squeeze=False,
        constrained_layout=True,
    )
    depth_image = None
    error_image = None
    with h5py.File(args.data, "r") as data:
        if data["images"].shape != (1449, 3, 640, 480):
            raise ValueError(f"unexpected RGB dataset shape: {data['images'].shape}")
        if data["depths"].shape != (1449, 640, 480):
            raise ValueError(f"unexpected depth dataset shape: {data['depths'].shape}")
        if data["depths"].chunks and data["depths"].chunks[0] != 1:
            raise ValueError("depth storage chunks cross sample boundaries")

        for row_index, sample_id in enumerate(selected_ids):
            if sample_id not in development_ids:
                raise ValueError(f"refusing to inspect non-development ID {sample_id}")
            rgb = data["images"][sample_id].transpose(2, 1, 0)
            gt = data["depths"][sample_id].T.astype(np.float32)
            prediction_path = args.predictions / f"{sample_id:04d}.npy"
            if not prediction_path.exists():
                prediction_path = args.predictions / f"{sample_id}.npy"
            prediction = resize_prediction(np.load(prediction_path))

            crop = np.s_[ROW_START:ROW_STOP, COL_START:COL_STOP]
            rgb_crop = rgb[crop]
            gt_crop = gt[crop]
            pred_crop = prediction[crop]
            valid = np.isfinite(gt_crop) & (gt_crop >= 0.001) & (gt_crop <= 10.0)
            relative_error = np.full(gt_crop.shape, np.nan, dtype=np.float32)
            clipped_pred = np.clip(pred_crop[valid], 0.001, 10.0).astype(np.float64)
            valid_gt = gt_crop[valid].astype(np.float64)
            relative_error[valid] = (np.abs(clipped_pred - valid_gt) / valid_gt).astype(
                np.float32
            )
            ratio = clipped_pred / valid_gt
            abs_rel = np.abs(clipped_pred - valid_gt) / valid_gt

            row = metrics_by_id[sample_id]
            diagnostic_rows.append(
                {
                    "sample_id_python": sample_id,
                    "gt_median_m": float(np.median(valid_gt)),
                    "prediction_median_raw_m": float(np.median(pred_crop[valid])),
                    "median_clipped_prediction_to_gt_ratio": float(np.median(ratio)),
                    "prediction_too_near_fraction": float(np.mean(ratio < 1.0)),
                    "prediction_too_far_fraction": float(np.mean(ratio > 1.0)),
                    "absrel_p50": float(np.percentile(abs_rel, 50)),
                    "absrel_p90": float(np.percentile(abs_rel, 90)),
                    "selected_by": ";".join(tags[sample_id]),
                }
            )
            axes[row_index, 0].set_axis_off()
            axes[row_index, 0].text(
                0.98,
                0.5,
                f"ID {sample_id}\nAbsRel {float(row['AbsRel']):.3f}\n"
                f"RMSE {float(row['RMSE']):.3f} m\n"
                f"delta1 {float(row['delta1']):.3f}\n" + ", ".join(tags[sample_id]),
                ha="right",
                va="center",
                fontsize=8,
                transform=axes[row_index, 0].transAxes,
            )
            axes[row_index, 1].imshow(rgb_crop)
            axes[row_index, 2].imshow(
                np.ma.masked_where(~valid, gt_crop),
                cmap="viridis",
                vmin=0,
                vmax=10,
            )
            depth_image = axes[row_index, 3].imshow(
                np.ma.masked_where(~valid, pred_crop),
                cmap="viridis",
                vmin=0,
                vmax=10,
            )
            error_image = axes[row_index, 4].imshow(
                np.ma.masked_invalid(relative_error),
                cmap="magma",
                vmin=0,
                vmax=1,
            )
            for column, title in enumerate(
                ("RGB eval crop", "Ground truth (m)", "Prediction (m)", "AbsRel error map"),
                start=1,
            ):
                axes[row_index, column].set_axis_off()
                if row_index == 0:
                    axes[row_index, column].set_title(title)

    fig.suptitle(
        "NYUv2 development high-error review; depth scale 0-10 m; "
        "error map clipped at 1.0"
    )
    if depth_image is not None and error_image is not None:
        fig.colorbar(
            depth_image,
            ax=axes[:, 2:4].ravel().tolist(),
            shrink=0.7,
            label="Depth (m)",
        )
        fig.colorbar(
            error_image,
            ax=axes[:, 4].ravel().tolist(),
            shrink=0.7,
            label="Absolute relative error (clipped)",
        )
    panel_path = args.output / "high_error_cases.png"
    fig.savefig(panel_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    diagnostic_path = args.output / "per_case_diagnostics.csv"
    with diagnostic_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)

    record = {
        "split": "development",
        "development_id_count": len(development_ids),
        "top_k_per_metric": args.top_k,
        "rankings": {
            key: [int(row["sample_id_python"]) for row in value]
            for key, value in rankings.items()
        },
        "selected_ids": selected_ids,
        "analysis_crop": [ROW_START, ROW_STOP, COL_START, COL_STOP],
        "per_case_diagnostics": diagnostic_path.name,
        "comparison_figure": panel_path.name,
        "ground_truth_sample_ids_read": selected_ids,
        "test_ground_truth_read": False,
        "notes": "RGB and GT were indexed by official development IDs only; depth chunks span one sample.",
    }
    (args.output / "review.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
