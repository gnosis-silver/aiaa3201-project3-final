"""Audit the TUM fr1/desk frames used by the LiDAR-depth diagnostics.

This script checks dataset health independently from model quality:
timestamp association, image integrity, depth units/coverage, cross-modal edge
alignment, and whether direct-LoRA degradation is concentrated in bad frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np


def read_entries(path: Path) -> list[tuple[float, str]]:
    entries: list[tuple[float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        timestamp, relative_path = line.split(maxsplit=1)
        entries.append((float(timestamp), relative_path.strip()))
    return entries


def associate(
    first: list[tuple[float, str]],
    second: list[tuple[float, str]],
    max_difference: float,
) -> list[tuple[float, str, float, str, float]]:
    candidates: list[tuple[float, int, int]] = []
    start = 0
    for first_index, (first_time, _) in enumerate(first):
        while (
            start < len(second)
            and second[start][0] < first_time - max_difference
        ):
            start += 1
        second_index = start
        while (
            second_index < len(second)
            and second[second_index][0] <= first_time + max_difference
        ):
            candidates.append(
                (
                    abs(second[second_index][0] - first_time),
                    first_index,
                    second_index,
                )
            )
            second_index += 1
    candidates.sort()
    used_first: set[int] = set()
    used_second: set[int] = set()
    matches = []
    for _, first_index, second_index in candidates:
        if first_index in used_first or second_index in used_second:
            continue
        used_first.add(first_index)
        used_second.add(second_index)
        first_time, first_path = first[first_index]
        second_time, second_path = second[second_index]
        matches.append(
            (
                first_time,
                first_path,
                second_time,
                second_path,
                second_time - first_time,
            )
        )
    matches.sort(key=lambda item: item[0])
    return matches


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def quantiles(values: np.ndarray | list[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    points = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    result = np.quantile(data, points)
    return {
        f"p{int(point * 100):02d}": float(value)
        for point, value in zip(points, result)
    }


def distribution(values: np.ndarray | list[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    result = quantiles(data)
    result.update(
        {
            "mean": float(data.mean()),
            "std": float(data.std()),
            "count": int(data.size),
        }
    )
    return result


def gradient_edge_score(
    rgb_bgr: np.ndarray,
    depth_metres: np.ndarray,
) -> tuple[float, float]:
    gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    rgb_dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    rgb_dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    rgb_edge = cv2.magnitude(rgb_dx, rgb_dy)

    depth = depth_metres.copy()
    valid = np.isfinite(depth) & (depth > 0.001) & (depth <= 10.0)
    depth[~valid] = np.nan
    depth = cv2.GaussianBlur(depth, (5, 5), 1.2)
    depth_dx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    depth_dy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    depth_edge = cv2.magnitude(depth_dx, depth_dy)
    common = np.isfinite(depth_edge) & (rgb_edge > 0) & (depth_edge > 0)
    if common.sum() < 1000:
        return math.nan, math.nan

    rgb_values = np.log1p(rgb_edge[common])
    depth_values = np.log1p(
        depth_edge[common] / np.nanmedian(depth_edge[common])
    )
    rgb_values -= rgb_values.mean()
    depth_values -= depth_values.mean()
    denominator = math.sqrt(
        float((rgb_values**2).sum() * (depth_values**2).sum())
    )
    correlation = (
        float((rgb_values * depth_values).sum()) / denominator
        if denominator > 0
        else math.nan
    )

    crop = (slice(45, 471), slice(41, 601))
    rgb_crop = cv2.resize(
        rgb_edge[crop],
        (140, 106),
        interpolation=cv2.INTER_AREA,
    )
    depth_crop = cv2.resize(
        depth_edge[crop],
        (140, 106),
        interpolation=cv2.INTER_AREA,
    )
    rgb_crop = (rgb_crop - rgb_crop.mean()) / (rgb_crop.std() + 1e-8)
    depth_crop = depth_crop - depth_crop.mean()
    correlations: list[tuple[float, int, int]] = []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            shifted_rgb = rgb_crop[3:-3, 3:-3]
            shifted_depth = depth_crop[
                3 + dy : depth_crop.shape[0] - 3 + dy,
                3 + dx : depth_crop.shape[1] - 3 + dx,
            ]
            shifted_depth = (
                shifted_depth - shifted_depth.mean()
            ) / (shifted_depth.std() + 1e-8)
            score = float((shifted_rgb * shifted_depth).mean())
            correlations.append((score, dx, dy))
    best_score, best_dx, best_dy = max(correlations)
    return correlation, float(math.hypot(best_dx, best_dy))


def make_montage(
    root: Path,
    frame_rows: list[dict[str, str]],
    indices: list[int],
    output: Path,
) -> None:
    panels = []
    for index in indices:
        row = frame_rows[index]
        rgb = read_image(root / row["rgb_file"], cv2.IMREAD_COLOR)
        raw_depth = read_image(root / row["depth_file"], cv2.IMREAD_UNCHANGED)
        depth = raw_depth.astype(np.float32) / 5000.0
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
        frame_text = (
            f"frame {index} | base {float(row['base_AbsRel']):.3f} | "
            f"LoRA {float(row['rank4_AbsRel']):.3f}"
        )
        cv2.rectangle(pair, (0, 210), (640, 240), (0, 0, 0), -1)
        cv2.putText(
            pair,
            frame_text,
            (8, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(pair)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), np.concatenate(panels, axis=0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--per-frame-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-samples", type=int, default=40)
    parser.add_argument("--montage-output", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()

    root = args.sequence_root
    rgb_entries = read_entries(root / "rgb.txt")
    depth_entries = read_entries(root / "depth.txt")
    matches = associate(rgb_entries, depth_entries, 0.02)
    time_offsets_ms = np.asarray([match[4] for match in matches]) * 1000.0
    depth_times = np.asarray([entry[0] for entry in depth_entries])
    nearest_depth_differences_ms = np.asarray(
        [
            depth_times[np.argmin(np.abs(depth_times - rgb_time))] - rgb_time
            for rgb_time, _ in rgb_entries
        ]
    ) * 1000.0
    nearest_threshold_counts = {
        f"{threshold_ms}ms": int(
            (np.abs(nearest_depth_differences_ms) <= threshold_ms).sum()
        )
        for threshold_ms in (20, 25, 30, 35, 40, 50, 100)
    }

    with args.per_frame_csv.open(encoding="utf-8") as handle:
        frame_rows = list(csv.DictReader(handle))
    csv_times = {float(row["rgb_time"]) for row in frame_rows}
    csv_rgb_files = [row["rgb_file"] for row in frame_rows]
    csv_depth_files = [row["depth_file"] for row in frame_rows]
    matched_csv = {time for time in csv_times if any(
        abs(time - match[0]) < 1e-6 for match in matches
    )}
    official_match_times = {match[0] for match in matches}
    csv_offsets_ms = []
    for row in frame_rows:
        rgb_time = float(row["rgb_time"])
        depth_name = row["depth_file"].rsplit("/", 1)[-1]
        depth_time = float(Path(depth_name).stem)
        csv_offsets_ms.append((depth_time - rgb_time) * 1000.0)
    csv_rows_with_official_match = sum(
        float(row["rgb_time"]) in official_match_times for row in frame_rows
    )
    nearest_index = {
        rgb_time: index for index, (rgb_time, _) in enumerate(rgb_entries)
    }
    csv_nearest_offsets_ms = [
        float(
            nearest_depth_differences_ms[
                nearest_index[float(row["rgb_time"])]
            ]
        )
        for row in frame_rows
        if float(row["rgb_time"]) in nearest_index
    ]

    rgb_shapes: dict[str, int] = {}
    depth_shapes: dict[str, int] = {}
    depth_types: dict[str, int] = {}
    valid_fractions: list[float] = []
    zero_fractions: list[float] = []
    clipped_fractions: list[float] = []
    depth_medians: list[float] = []
    depth_p01: list[float] = []
    depth_p99: list[float] = []
    all_valid_depths: list[np.ndarray] = []
    missing: list[str] = []
    alignment_stride = max(1, len(matches) // args.alignment_samples)
    edge_correlations: list[float] = []
    edge_shift_magnitudes: list[float] = []

    for match_index, (_, rgb_relative, _, depth_relative, _) in enumerate(matches):
        rgb_path = root / rgb_relative
        depth_path = root / depth_relative
        if not rgb_path.is_file():
            missing.append(rgb_relative)
            continue
        if not depth_path.is_file():
            missing.append(depth_relative)
            continue
        rgb = read_image(rgb_path, cv2.IMREAD_COLOR)
        raw_depth = read_image(depth_path, cv2.IMREAD_UNCHANGED)
        rgb_key = f"{rgb.shape[2]}x{rgb.shape[1]}"
        depth_key = f"{raw_depth.shape[1]}x{raw_depth.shape[0]}"
        rgb_shapes[rgb_key] = rgb_shapes.get(rgb_key, 0) + 1
        depth_shapes[depth_key] = depth_shapes.get(depth_key, 0) + 1
        depth_types[str(raw_depth.dtype)] = (
            depth_types.get(str(raw_depth.dtype), 0) + 1
        )

        depth = raw_depth.astype(np.float32) / 5000.0
        valid = np.isfinite(depth) & (depth > 0.001)
        valid_fractions.append(float(valid.mean()))
        zero_fractions.append(float((~valid).mean()))
        clipped_fractions.append(float((depth > 10.0).mean()))
        values = depth[valid]
        if values.size:
            depth_medians.append(float(np.median(values)))
            depth_p01.append(float(np.quantile(values, 0.01)))
            depth_p99.append(float(np.quantile(values, 0.99)))
            if match_index % 10 == 0:
                all_valid_depths.append(
                    values[:: max(1, values.size // 5000)]
                )

        if match_index % alignment_stride == 0:
            correlation, shift = gradient_edge_score(rgb, depth)
            if math.isfinite(correlation):
                edge_correlations.append(correlation)
                edge_shift_magnitudes.append(shift)

    base_absrel = np.asarray(
        [float(row["base_AbsRel"]) for row in frame_rows]
    )
    rank4_absrel = np.asarray(
        [float(row["rank4_AbsRel"]) for row in frame_rows]
    )
    rank2_absrel = np.asarray(
        [float(row["rank2_AbsRel"]) for row in frame_rows]
    )
    aligned_absrel = np.asarray(
        [float(row["scale_aligned_AbsRel"]) for row in frame_rows]
    )
    scale_offsets = np.asarray(
        [float(row["median_log_rank4_over_base"]) for row in frame_rows]
    )
    changes = rank4_absrel - base_absrel
    official_subset_mask = np.asarray(
        [float(row["rgb_time"]) in official_match_times for row in frame_rows]
    )
    duplicate_depth_mask = np.asarray(
        [
            csv_depth_files[:index].count(path) > 0
            for index, path in enumerate(csv_depth_files)
        ],
        dtype=bool,
    )
    csv_valid_fraction = np.asarray(
        [float(row["valid_fraction"]) for row in frame_rows]
    )

    worst_indices = np.argsort(changes)[-10:][::-1]
    best_indices = np.argsort(changes)[:10]
    chunk_rows = []
    for start in range(0, len(frame_rows), 100):
        end = min(start + 100, len(frame_rows))
        chunk_rows.append(
            {
                "frames": f"{start}-{end - 1}",
                "base_AbsRel_mean": float(base_absrel[start:end].mean()),
                "rank4_AbsRel_mean": float(rank4_absrel[start:end].mean()),
                "rank4_improved_fraction": float(
                    (changes[start:end] < 0).mean()
                ),
                "scale_offset_median": float(
                    np.median(scale_offsets[start:end])
                ),
            }
        )

    correlation_inputs = {
        "valid_fraction": csv_valid_fraction,
        "base_AbsRel": base_absrel,
        "scale_offset": scale_offsets,
    }
    correlations = {}
    for name, values in correlation_inputs.items():
        correlations[name] = float(np.corrcoef(values, changes)[0, 1])

    result = {
        "sequence": "freiburg1_desk",
        "raw_entries": {
            "rgb": len(rgb_entries),
            "depth": len(depth_entries),
        },
        "official_association_max_difference_ms": 20.0,
        "associated_frames": len(matches),
        "diagnostic_csv_frames": len(frame_rows),
        "diagnostic_csv_unique_rgb_files": len(set(csv_rgb_files)),
        "diagnostic_csv_unique_depth_files": len(set(csv_depth_files)),
        "diagnostic_csv_official_matches": len(matched_csv),
        "diagnostic_csv_rows_with_official_match": csv_rows_with_official_match,
        "nearest_depth_for_each_rgb_absolute_offset_ms": {
            **quantiles(np.abs(nearest_depth_differences_ms)),
            "max": float(np.abs(nearest_depth_differences_ms).max()),
            "counts_at_thresholds": nearest_threshold_counts,
        },
        "diagnostic_csv_nearest_offset_ms": distribution(csv_nearest_offsets_ms),
        "diagnostic_csv_used_depth_minus_rgb_offset_ms": distribution(
            csv_offsets_ms
        ),
        "timestamp_offset_depth_minus_rgb_ms": distribution(time_offsets_ms),
        "timestamp_absolute_offset_ms": {
            **quantiles(np.abs(time_offsets_ms)),
            "max": float(np.abs(time_offsets_ms).max()),
        },
        "missing_files": missing,
        "rgb_shapes": rgb_shapes,
        "depth_shapes": depth_shapes,
        "depth_dtypes": depth_types,
        "depth_raw_scale": "uint16 / 5000 = metres",
        "depth_coverage": {
            "valid_fraction": distribution(valid_fractions),
            "zero_or_invalid_fraction": distribution(zero_fractions),
            "fraction_above_10m": distribution(clipped_fractions),
        },
        "per_frame_depth_median_m": distribution(depth_medians),
        "per_frame_depth_p01_m": distribution(depth_p01),
        "per_frame_depth_p99_m": distribution(depth_p99),
        "pooled_valid_depth_m": (
            distribution(np.concatenate(all_valid_depths))
            if all_valid_depths
            else {}
        ),
        "cross_modal_edge_alignment": {
            "sampled_frames": len(edge_correlations),
            "gradient_correlation": distribution(edge_correlations),
            "best_shift_pixels": distribution(edge_shift_magnitudes),
        },
        "model_error_distribution": {
            "base_AbsRel_per_frame": distribution(base_absrel),
            "rank4_AbsRel_per_frame": distribution(rank4_absrel),
            "rank2_AbsRel_per_frame": distribution(rank2_absrel),
            "scale_aligned_rank4_AbsRel_per_frame": distribution(aligned_absrel),
            "rank4_AbsRel_change": distribution(changes),
        },
        "frame_outcomes": {
            "rank4_improved": int((changes < 0).sum()),
            "rank4_worsened": int((changes > 0).sum()),
            "rank4_improved_fraction": float((changes < 0).mean()),
            "rank4_change_above_1pp_fraction": float((changes > 0.01).mean()),
            "rank4_change_above_3pp_fraction": float((changes > 0.03).mean()),
            "scale_aligned_improved_over_base": int(
                (aligned_absrel < base_absrel).sum()
            ),
            "scale_aligned_improved_fraction": float(
                (aligned_absrel < base_absrel).mean()
            ),
            "official_one_to_one_subset": {
                "frames": int(official_subset_mask.sum()),
                "base_AbsRel_frame_mean": float(
                    base_absrel[official_subset_mask].mean()
                ),
                "rank4_AbsRel_frame_mean": float(
                    rank4_absrel[official_subset_mask].mean()
                ),
                "rank2_AbsRel_frame_mean": float(
                    rank2_absrel[official_subset_mask].mean()
                ),
                "scale_aligned_AbsRel_frame_mean": float(
                    aligned_absrel[official_subset_mask].mean()
                ),
                "rank4_improved_fraction": float(
                    (changes[official_subset_mask] < 0).mean()
                ),
            },
            "rows_reusing_already_selected_depth": {
                "frames": int(duplicate_depth_mask.sum()),
                "base_AbsRel_frame_mean": float(
                    base_absrel[duplicate_depth_mask].mean()
                ),
                "rank4_AbsRel_frame_mean": float(
                    rank4_absrel[duplicate_depth_mask].mean()
                ),
                "rank4_improved_fraction": float(
                    (changes[duplicate_depth_mask] < 0).mean()
                ),
            },
        },
        "rank4_change_correlations": correlations,
        "chunks": chunk_rows,
        "worst_frames": [
            {
                "frame": int(frame_rows[index]["frame"]),
                "base_AbsRel": float(base_absrel[index]),
                "rank4_AbsRel": float(rank4_absrel[index]),
                "change": float(changes[index]),
                "scale_offset": float(scale_offsets[index]),
            }
            for index in worst_indices
        ],
        "most_improved_frames": [
            {
                "frame": int(frame_rows[index]["frame"]),
                "base_AbsRel": float(base_absrel[index]),
                "rank4_AbsRel": float(rank4_absrel[index]),
                "change": float(changes[index]),
                "scale_offset": float(scale_offsets[index]),
            }
            for index in best_indices
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.manifest_output is not None:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest_output.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "frame",
                    "rgb_time",
                    "rgb_file",
                    "depth_file",
                    "timestamp_offset_ms",
                ),
            )
            writer.writeheader()
            for frame, (
                rgb_time,
                rgb_file,
                depth_time,
                depth_file,
                offset,
            ) in enumerate(matches):
                writer.writerow(
                    {
                        "frame": frame,
                        "rgb_time": f"{rgb_time:.6f}",
                        "rgb_file": rgb_file,
                        "depth_file": depth_file,
                        "timestamp_offset_ms": f"{offset * 1000.0:.6f}",
                    }
                )
    if args.montage_output is not None:
        montage_indices = [0, 100, 200, 300, 400, 500, 550, 595]
        make_montage(
            root,
            frame_rows,
            [index for index in montage_indices if index < len(frame_rows)],
            args.montage_output,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
