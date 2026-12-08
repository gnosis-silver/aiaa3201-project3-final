"""Freeze and evaluate a fresh Bonn blind test for the frozen LoRA rule."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


CROP = (slice(45, 471), slice(41, 601))
DEPTH_LIMITS = (0.0, 2.0, 4.0, 10.0001)
BIN_NAMES = ("near", "middle", "far")
DEFAULT_SEQUENCES = (
    "rgbd_bonn_moving_obstructing_box2",
    "rgbd_bonn_moving_nonobstructing_box2",
    "rgbd_bonn_person_tracking2",
    "rgbd_bonn_synchronous",
)
METHODS = ("base", "raw_lora", "center_half", "distance_adaptive")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_entries(path: Path) -> list[tuple[float, str]]:
    entries = []
    for line in path.read_text(encoding="ascii").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        timestamp, relative = line.split(maxsplit=1)
        entries.append((float(timestamp), relative))
    return entries


def associate(
    rgb_entries: list[tuple[float, str]],
    depth_entries: list[tuple[float, str]],
    maximum_difference: float,
) -> list[tuple[float, str, float, str, float]]:
    candidates: list[tuple[float, int, int]] = []
    depth_times = np.asarray([item[0] for item in depth_entries])
    for rgb_index, (rgb_time, _) in enumerate(rgb_entries):
        insertion = int(np.searchsorted(depth_times, rgb_time))
        for depth_index in (insertion - 1, insertion):
            if 0 <= depth_index < len(depth_entries):
                difference = depth_times[depth_index] - rgb_time
                if abs(difference) <= maximum_difference:
                    candidates.append(
                        (abs(difference), rgb_index, depth_index)
                    )
    candidates.sort()
    used_rgb: set[int] = set()
    used_depth: set[int] = set()
    result = []
    for _, rgb_index, depth_index in candidates:
        if rgb_index in used_rgb or depth_index in used_depth:
            continue
        used_rgb.add(rgb_index)
        used_depth.add(depth_index)
        rgb_time, rgb_file = rgb_entries[rgb_index]
        depth_time, depth_file = depth_entries[depth_index]
        result.append(
            (
                rgb_time,
                rgb_file,
                depth_time,
                depth_file,
                depth_time - rgb_time,
            )
        )
    result.sort(key=lambda item: item[0])
    return result


def evenly_spaced_indices(count: int, maximum: int) -> list[int]:
    if count <= maximum:
        return list(range(count))
    return sorted(
        {
            int(index)
            for index in np.linspace(0, count - 1, maximum, dtype=int)
        }
    )


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def infer(model, rgb_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    with torch.inference_mode():
        prediction = (
            model.infer(tensor)["depth"]
            .detach()
            .float()
            .cpu()
            .numpy()
            .squeeze()
        )
    if prediction.shape != (480, 640) or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid UniDepth output")
    return np.clip(prediction, 0.001, 10.0).astype(np.float32)


def metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    pred = prediction[valid].astype(np.float64)
    target = truth[valid].astype(np.float64)
    if not target.size:
        value = {
            "pixels": 0,
            "AbsRel": math.nan,
            "RMSE": math.nan,
            "MAE": math.nan,
            "delta1": math.nan,
            "signed_bias": math.nan,
        }
        return value, {}
    error = pred - target
    absolute_relative = np.abs(error) / target
    ratio = np.maximum(pred / target, target / pred)
    value = {
        "pixels": int(target.size),
        "AbsRel": float(absolute_relative.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }
    sums = {
        "pixels": float(target.size),
        "absrel_sum": float(absolute_relative.sum()),
        "squared_error_sum": float(np.sum(error**2)),
        "absolute_error_sum": float(np.sum(np.abs(error))),
        "delta1_count": float(np.sum(ratio < 1.25)),
        "signed_relative_sum": float(np.sum(error / target)),
    }
    return value, sums


def empty_sums() -> dict[str, float]:
    return {
        "frames": 0.0,
        "pixels": 0.0,
        "absrel_sum": 0.0,
        "squared_error_sum": 0.0,
        "absolute_error_sum": 0.0,
        "delta1_count": 0.0,
        "signed_relative_sum": 0.0,
    }


def add_sums(target: dict[str, float], values: dict[str, float]) -> None:
    if not values:
        return
    for key, value in values.items():
        target[key] += value
    target["frames"] += 1.0


def finish_sums(values: dict[str, float]) -> dict[str, float]:
    pixels = max(values["pixels"], 1.0)
    return {
        "frames": int(values["frames"]),
        "pixels": int(values["pixels"]),
        "AbsRel": values["absrel_sum"] / pixels,
        "RMSE": math.sqrt(values["squared_error_sum"] / pixels),
        "MAE": values["absolute_error_sum"] / pixels,
        "delta1": values["delta1_count"] / pixels,
        "signed_bias": values["signed_relative_sum"] / pixels,
    }


def bin_index(depth: np.ndarray) -> np.ndarray:
    result = np.full(depth.shape, -1, dtype=np.int8)
    for index, (lower, upper) in enumerate(
        zip(DEPTH_LIMITS[:-1], DEPTH_LIMITS[1:])
    ):
        result[(depth >= lower) & (depth < upper)] = index
    return result


def load_models(
    unidepth_repo: Path,
    checkpoint: Path,
    adapter_path: Path,
):
    sys.path.insert(0, str(unidepth_repo))
    from unidepth.models import UniDepthV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniDepthV2.from_pretrained(str(checkpoint)).to(device)
    payload = torch.load(
        adapter_path,
        map_location="cpu",
        weights_only=False,
    )
    config = payload["config"]
    inject_lora(
        model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config["dropout"]),
        last_blocks=int(config["last_blocks"]),
    )
    load_lora_state_dict(model, payload["lora"])
    set_eval_mode(model)
    return model, payload, device


def freeze_protocol(
    dataset_root: Path,
    output: Path,
    checkpoint: Path,
    adapter_path: Path,
    sequences: tuple[str, ...],
    frames_per_sequence: int,
    maximum_difference: float,
) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    manifest_rows = []
    sequence_records = []
    for sequence in sequences:
        sequence_root = dataset_root / "sequences" / sequence
        rgb_index = sequence_root / "rgb.txt"
        depth_index = sequence_root / "depth.txt"
        entries = associate(
            read_entries(rgb_index),
            read_entries(depth_index),
            maximum_difference,
        )
        selected = evenly_spaced_indices(len(entries), frames_per_sequence)
        for frame, index in enumerate(selected):
            rgb_time, rgb_file, depth_time, depth_file, offset = entries[index]
            if not (sequence_root / rgb_file).is_file():
                raise FileNotFoundError(sequence_root / rgb_file)
            if not (sequence_root / depth_file).is_file():
                raise FileNotFoundError(sequence_root / depth_file)
            manifest_rows.append(
                {
                    "sequence": sequence,
                    "frame": frame,
                    "source_index": index,
                    "rgb_time": f"{rgb_time:.8f}",
                    "rgb_file": rgb_file,
                    "depth_time": f"{depth_time:.8f}",
                    "depth_file": depth_file,
                    "timestamp_offset_ms": f"{offset * 1000.0:.6f}",
                }
            )
        sequence_records.append(
            {
                "sequence": sequence,
                "associated_frames": len(entries),
                "selected_frames": len(selected),
                "rgb_index_sha256": sha256(rgb_index),
                "depth_index_sha256": sha256(depth_index),
            }
        )

    manifest_path = output / "frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    protocol = {
        "version": "lora-bonn-fresh-2026-11-30-v1",
        "status": (
            "predeclared before decoding any GT depth from these sequences "
            "or computing any metric"
        ),
        "sequences": sequence_records,
        "sampling": {
            "method": "evenly spaced unique associated frame indices",
            "frames_per_sequence": frames_per_sequence,
            "gt_used_for_sampling": False,
        },
        "association": {
            "method": "greedy unique nearest timestamp",
            "maximum_difference_seconds": maximum_difference,
        },
        "preprocessing": {
            "depth_scale_divisor": 5000.0,
            "crop_45_471_41_601": [45, 471, 41, 601],
            "valid_truth_meters": [0.001, 10.0],
            "same_valid_mask_for_all_methods": True,
        },
        "methods": {
            "base": "UniDepthV2-Small",
            "raw_lora": "direct rank-4 LoRA output",
            "center_half": (
                "center-median runtime scale alignment plus 0.5 blend"
            ),
            "distance_adaptive": (
                "center-median scale alignment plus near=1, middle=0, far=0"
            ),
        },
        "frozen_parameters": {
            "scale_clip": 0.3,
            "center_blend": 0.5,
            "distance_thresholds_m": [2.0, 4.0],
            "distance_lambdas": {
                "near": 1.0,
                "middle": 0.0,
                "far": 0.0,
            },
        },
        "hashes": {
            "base_checkpoint": sha256(checkpoint / "model.safetensors"),
            "rank4_adapter": sha256(adapter_path),
            "frame_manifest": sha256(manifest_path),
        },
        "no_tuning_after_first_metric": True,
    }
    protocol_path = output / "BONN_LORA_FRESH_PROTOCOL.json"
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    hash_value = sha256(protocol_path)
    (output / "BONN_LORA_FRESH_PROTOCOL.sha256").write_text(
        hash_value + "\n",
        encoding="ascii",
    )
    print(
        json.dumps(
            {
                "status": "frozen",
                "protocol_sha256": hash_value,
                "frames": len(manifest_rows),
                "sequences": {
                    record["sequence"]: record["selected_frames"]
                    for record in sequence_records
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify_protocol(output: Path) -> tuple[dict, str]:
    protocol_path = output / "BONN_LORA_FRESH_PROTOCOL.json"
    hash_path = output / "BONN_LORA_FRESH_PROTOCOL.sha256"
    expected = hash_path.read_text(encoding="ascii").strip().upper()
    actual = sha256(protocol_path)
    if expected != actual:
        raise RuntimeError(
            f"Protocol hash mismatch: expected {expected}, got {actual}"
        )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = output / "frame_manifest.csv"
    if sha256(manifest) != protocol["hashes"]["frame_manifest"]:
        raise RuntimeError("Frame manifest hash mismatch")
    return protocol, actual


def dry_run(
    dataset_root: Path,
    output: Path,
    model,
    protocol_hash: str,
) -> int:
    path = output / "DRY_RUN_PASS.json"
    if path.exists():
        raise FileExistsError(path)
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    first_rows = []
    seen: set[str] = set()
    for row in rows:
        if row["sequence"] not in seen:
            seen.add(row["sequence"])
            first_rows.append(row)
    result_rows = []
    for row in first_rows:
        sequence_root = dataset_root / "sequences" / row["sequence"]
        rgb = read_image(sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        set_lora_enabled(model, False)
        base = infer(model, rgb)
        set_lora_enabled(model, True)
        lora = infer(model, rgb)
        result_rows.append(
            {
                "sequence": row["sequence"],
                "rgb_file": row["rgb_file"],
                "base_finite": bool(np.isfinite(base).all()),
                "lora_finite": bool(np.isfinite(lora).all()),
                "base_min": float(base.min()),
                "base_max": float(base.max()),
                "lora_min": float(lora.min()),
                "lora_max": float(lora.max()),
            }
        )
    result = {
        "status": "PASS"
        if all(
            row["base_finite"] and row["lora_finite"]
            for row in result_rows
        )
        else "FAIL",
        "protocol_sha256": protocol_hash,
        "gt_metrics_computed": False,
        "depth_gt_decoded": False,
        "rows": result_rows,
    }
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


def run_final(
    dataset_root: Path,
    output: Path,
    model,
    protocol: dict,
    protocol_hash: str,
    device: torch.device,
) -> int:
    results_dir = output / "FINAL_RUN_20261130"
    if results_dir.exists():
        raise FileExistsError(results_dir)
    results_dir.mkdir()
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    per_sequence = {
        sequence: {method: empty_sums() for method in METHODS}
        for sequence in DEFAULT_SEQUENCES
    }
    overall = {method: empty_sums() for method in METHODS}
    frame_rows = []
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    started = time.perf_counter()
    for index, row in enumerate(rows):
        sequence = row["sequence"]
        sequence_root = dataset_root / "sequences" / sequence
        rgb = read_image(sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        raw_truth = read_image(
            sequence_root / row["depth_file"],
            cv2.IMREAD_UNCHANGED,
        )
        truth = raw_truth.astype(np.float32) / 5000.0

        set_lora_enabled(model, False)
        base = infer(model, rgb)
        set_lora_enabled(model, True)
        lora = infer(model, rgb)

        base_crop = base[CROP]
        lora_crop = lora[CROP]
        truth_crop = truth[CROP]
        valid = (
            np.isfinite(base_crop)
            & np.isfinite(lora_crop)
            & np.isfinite(truth_crop)
            & (base_crop > 0.001)
            & (lora_crop > 0.001)
            & (truth_crop >= 0.001)
            & (truth_crop <= 10.0)
        )
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(lora)
            & (base > 0.001)
            & (lora > 0.001)
        )
        height, width = base.shape
        yy, xx = np.indices(base.shape)
        center = (
            (yy >= height // 4)
            & (yy < 3 * height // 4)
            & (xx >= width // 4)
            & (xx < 3 * width // 4)
            & runtime_valid
        )
        safe_base = np.maximum(base, 0.001)
        safe_lora = np.maximum(lora, 0.001)
        center_delta = np.clip(
            np.log(safe_lora[center] / safe_base[center]),
            -0.3,
            0.3,
        )
        scale = float(np.median(center_delta))
        base_log = np.log(safe_base)
        aligned_log = np.log(safe_lora) - scale
        center_output = np.clip(
            np.exp(base_log + 0.5 * (aligned_log - base_log)),
            0.001,
            10.0,
        )
        base_bins = bin_index(base)
        lambdas = np.where(
            base_bins == 0,
            1.0,
            np.where(base_bins == 1, 0.0, 0.0),
        )
        adaptive_output = np.clip(
            np.exp(base_log + lambdas * (aligned_log - base_log)),
            0.001,
            10.0,
        )
        outputs = {
            "base": base_crop,
            "raw_lora": lora_crop,
            "center_half": center_output[CROP],
            "distance_adaptive": adaptive_output[CROP],
        }
        record = {
            "sequence": sequence,
            "frame": row["frame"],
            "rgb_time": row["rgb_time"],
            "rgb_file": row["rgb_file"],
            "depth_file": row["depth_file"],
            "timestamp_offset_ms": row["timestamp_offset_ms"],
            "valid_fraction": float(valid.mean()),
            "center_scale": scale,
        }
        for method, prediction in outputs.items():
            value, sums = metrics(prediction, truth_crop, valid)
            add_sums(per_sequence[sequence][method], sums)
            add_sums(overall[method], sums)
            record.update(
                {
                    f"{method}_{key}": item
                    for key, item in value.items()
                }
            )
        frame_rows.append(record)
        if (index + 1) % 50 == 0 or index + 1 == len(rows):
            print(f"[bonn] {index + 1}/{len(rows)}", flush=True)

    with (results_dir / "per_frame_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)

    sequence_metrics = {
        sequence: {
            method: finish_sums(values)
            for method, values in method_values.items()
        }
        for sequence, method_values in per_sequence.items()
    }
    weighted_metrics = {
        method: finish_sums(values) for method, values in overall.items()
    }
    sequence_equal = {}
    for method in METHODS:
        sequence_equal[method] = {
            metric: float(
                np.mean(
                    [
                        sequence_metrics[sequence][method][metric]
                        for sequence in DEFAULT_SEQUENCES
                    ]
                )
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
        }
        sequence_equal[method]["sequences"] = len(DEFAULT_SEQUENCES)

    base_sequence = sequence_metrics
    criteria = {}
    for method in ("center_half", "distance_adaptive"):
        absrel_changes = {
            sequence: (
                sequence_metrics[sequence][method]["AbsRel"]
                - base_sequence[sequence]["base"]["AbsRel"]
            )
            for sequence in DEFAULT_SEQUENCES
        }
        rmse_changes = {
            sequence: (
                sequence_metrics[sequence][method]["RMSE"]
                - base_sequence[sequence]["base"]["RMSE"]
            )
            for sequence in DEFAULT_SEQUENCES
        }
        delta_changes = {
            sequence: (
                sequence_metrics[sequence][method]["delta1"]
                - base_sequence[sequence]["base"]["delta1"]
            )
            for sequence in DEFAULT_SEQUENCES
        }
        criteria[method] = {
            "sequence_equal_absrel_below_base": bool(
                sequence_equal[method]["AbsRel"]
                < sequence_equal["base"]["AbsRel"]
            ),
            "sequence_equal_absrel_improvement_pp": float(
                (
                    sequence_equal["base"]["AbsRel"]
                    - sequence_equal[method]["AbsRel"]
                )
                * 100.0
            ),
            "absrel_changes_pp": {
                sequence: value * 100.0
                for sequence, value in absrel_changes.items()
            },
            "rmse_changes_m": rmse_changes,
            "delta1_changes_pp": {
                sequence: value * 100.0
                for sequence, value in delta_changes.items()
            },
            "no_sequence_absrel_degradation_above_0_25pp": bool(
                max(absrel_changes.values()) <= 0.0025
            ),
            "no_sequence_rmse_degradation_above_0_005m": bool(
                max(rmse_changes.values()) <= 0.005
            ),
            "no_sequence_delta1_degradation_above_1pp": bool(
                min(delta_changes.values()) >= -0.01
            ),
        }

    summary = {
        "status": "FINAL",
        "protocol_sha256": protocol_hash,
        "frames": len(frame_rows),
        "sequences": list(DEFAULT_SEQUENCES),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "sequence_equal": sequence_equal,
        "weighted": weighted_metrics,
        "per_sequence": sequence_metrics,
        "criteria": criteria,
        "methods": protocol["methods"],
        "frozen_parameters": protocol["frozen_parameters"],
    }
    (results_dir / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=("freeze", "dry-run", "run"),
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--frames-per-sequence", type=int, default=150)
    parser.add_argument("--maximum-difference", type=float, default=0.02)
    args = parser.parse_args()

    if args.mode == "freeze":
        return freeze_protocol(
            args.dataset_root.resolve(),
            args.output,
            args.checkpoint,
            args.adapter,
            DEFAULT_SEQUENCES,
            args.frames_per_sequence,
            args.maximum_difference,
        )

    protocol, protocol_hash = verify_protocol(args.output)
    model, _, device = load_models(
        args.unidepth_repo,
        args.checkpoint,
        args.adapter,
    )
    if args.mode == "dry-run":
        return dry_run(
            args.dataset_root.resolve(),
            args.output,
            model,
            protocol_hash,
        )
    return run_final(
        args.dataset_root.resolve(),
        args.output,
        model,
        protocol,
        protocol_hash,
        device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
