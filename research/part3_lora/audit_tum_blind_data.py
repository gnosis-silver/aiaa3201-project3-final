"""Audit the two fresh TUM blind sequences against the known-good desk set."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from audit_fr1_desk_data import gradient_edge_score, quantiles, read_image


DATASETS = {
    "fr1_room": (
        "rgbd_dataset_freiburg1_room",
        Path("runs/gate_tum_blind_20261202/frame_manifest.csv"),
    ),
    "fr2_xyz": (
        "rgbd_dataset_freiburg2_xyz",
        Path("runs/gate_tum_blind_20261202/frame_manifest.csv"),
    ),
    "fr1_desk_reference": (
        "rgbd_dataset_freiburg1_desk",
        Path("runs/fr1_desk_strict_pairs_20261130.csv"),
    ),
}


def evenly_spaced_indices(count: int, maximum: int) -> list[int]:
    if count <= maximum:
        return list(range(count))
    return sorted(
        {
            int(index)
            for index in np.linspace(0, count - 1, maximum, dtype=int)
        }
    )


def distribution(values: list[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    result = quantiles(data)
    result.update(
        {
            "mean": float(data.mean()),
            "std": float(data.std()),
            "min": float(data.min()),
            "max": float(data.max()),
            "count": int(data.size),
        }
    )
    return result


def path_exists(path: Path) -> bool:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return os.path.isfile(source)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tum-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=150)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    results = {}
    montage_rows = []

    for label, (sequence, manifest_path) in DATASETS.items():
        with manifest_path.open(encoding="utf-8") as handle:
            all_rows = [
                row
                for row in csv.DictReader(handle)
                if row.get("sequence", sequence) == sequence
            ]
        selected = [
            all_rows[index]
            for index in evenly_spaced_indices(len(all_rows), args.frames)
        ]
        root = args.tum_root / sequence
        rgb_shapes: dict[str, int] = {}
        depth_shapes: dict[str, int] = {}
        depth_types: dict[str, int] = {}
        valid_fraction = []
        zero_fraction = []
        above_ten = []
        depth_medians = []
        depth_p01 = []
        depth_p99 = []
        gray_means = []
        gray_stds = []
        blur_values = []
        edge_correlations = []
        missing = []
        for index, row in enumerate(selected):
            rgb_path = root / row["rgb_file"]
            depth_path = root / row["depth_file"]
            if not path_exists(rgb_path):
                missing.append(row["rgb_file"])
                continue
            if not path_exists(depth_path):
                missing.append(row["depth_file"])
                continue
            rgb = read_image(rgb_path, cv2.IMREAD_COLOR)
            raw_depth = read_image(depth_path, cv2.IMREAD_UNCHANGED)
            rgb_key = f"{rgb.shape[1]}x{rgb.shape[0]}x{rgb.shape[2]}"
            depth_key = f"{raw_depth.shape[1]}x{raw_depth.shape[0]}"
            rgb_shapes[rgb_key] = rgb_shapes.get(rgb_key, 0) + 1
            depth_shapes[depth_key] = depth_shapes.get(depth_key, 0) + 1
            depth_types[str(raw_depth.dtype)] = (
                depth_types.get(str(raw_depth.dtype), 0) + 1
            )
            depth = raw_depth.astype(np.float32) / 5000.0
            valid = np.isfinite(depth) & (depth > 0.001)
            valid_fraction.append(float(valid.mean()))
            zero_fraction.append(float((~valid).mean()))
            above_ten.append(float((depth > 10.0).mean()))
            values = depth[valid]
            if values.size:
                depth_medians.append(float(np.median(values)))
                depth_p01.append(float(np.quantile(values, 0.01)))
                depth_p99.append(float(np.quantile(values, 0.99)))
            gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            gray_means.append(float(np.mean(gray)))
            gray_stds.append(float(np.std(gray)))
            blur_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if index % max(1, len(selected) // 20) == 0:
                correlation, _ = gradient_edge_score(rgb, depth)
                if np.isfinite(correlation):
                    edge_correlations.append(correlation)

        offsets = np.asarray(
            [abs(float(row["timestamp_offset_ms"])) for row in selected],
            dtype=np.float64,
        )
        results[label] = {
            "sequence": sequence,
            "selected_frames": len(selected),
            "missing_files": missing,
            "rgb_shapes": rgb_shapes,
            "depth_shapes": depth_shapes,
            "depth_dtypes": depth_types,
            "timestamp_absolute_offset_ms": distribution(offsets.tolist()),
            "valid_fraction": distribution(valid_fraction),
            "zero_fraction": distribution(zero_fraction),
            "fraction_above_10m": distribution(above_ten),
            "depth_median_m": distribution(depth_medians),
            "depth_p01_m": distribution(depth_p01),
            "depth_p99_m": distribution(depth_p99),
            "rgb_gray_mean": distribution(gray_means),
            "rgb_gray_std": distribution(gray_stds),
            "rgb_laplacian_variance": distribution(blur_values),
            "rgb_depth_edge_correlation": distribution(edge_correlations),
        }

        if label in ("fr1_room", "fr2_xyz"):
            for frame in (0, len(selected) // 2, len(selected) - 1):
                montage_rows.append((label, frame, selected[frame]))

    montage_panels = []
    for label, frame_index, row in montage_rows:
        sequence = DATASETS[label][0]
        root = args.tum_root / sequence
        rgb = read_image(root / row["rgb_file"], cv2.IMREAD_COLOR)
        depth = (
            read_image(root / row["depth_file"], cv2.IMREAD_UNCHANGED)
            .astype(np.float32)
            / 5000.0
        )
        low, high = np.percentile(depth[depth > 0], [2, 98])
        normalized = np.clip(
            (depth - low) / max(high - low, 1e-8),
            0,
            1,
        )
        depth_color = cv2.applyColorMap(
            (normalized * 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )
        pair = np.concatenate((rgb, depth_color), axis=1)
        pair = cv2.resize(pair, (640, 240), interpolation=cv2.INTER_AREA)
        cv2.rectangle(pair, (0, 210), (640, 240), (0, 0, 0), -1)
        cv2.putText(
            pair,
            f"{label} frame {frame_index}",
            (8, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        montage_panels.append(pair)
    cv2.imwrite(
        str(args.output / "contact_sheet.png"),
        np.concatenate(montage_panels, axis=0),
    )
    (args.output / "audit.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
