"""Build grouped, runtime-feature data for the Base/LoRA scale gate.

Only sequences explicitly listed as development data in the gate config are
processed. Official blind-test sequences are rejected by name.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gate_features import FEATURE_NAMES, extract_gate_features, log_interpolate_depth
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


CROP = (slice(45, 471), slice(41, 601))


def read_entries(path: Path) -> list[tuple[float, str]]:
    entries = []
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    with open(source, encoding="ascii") as handle:
        lines = handle.read().splitlines()
    for line in lines:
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


def path_exists(path: Path) -> bool:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    return os.path.isfile(source)


def infer(model, rgb_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    with torch.inference_mode():
        outputs = model.infer(tensor)
        depth = outputs["depth"].detach().float().cpu().numpy().squeeze()
        confidence = outputs.get("confidence")
        if confidence is not None:
            confidence = (
                confidence.detach().float().cpu().numpy().squeeze()
            )
    if depth.shape != (480, 640) or not np.isfinite(depth).all():
        raise RuntimeError("Invalid UniDepth depth output")
    depth = np.clip(depth, 0.001, 10.0).astype(np.float32)
    return depth, confidence


def metrics_for_alpha(
    base: np.ndarray,
    lora: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    absrel = []
    rmse = []
    mae = []
    delta1 = []
    for alpha in alphas:
        prediction = log_interpolate_depth(base, lora, float(alpha))
        pred = prediction[CROP][valid].astype(np.float64)
        target = truth[CROP][valid].astype(np.float64)
        error = pred - target
        ratio = np.maximum(pred / target, target / pred)
        absrel.append(float(np.mean(np.abs(error) / target)))
        rmse.append(float(np.sqrt(np.mean(error**2))))
        mae.append(float(np.mean(np.abs(error))))
        delta1.append(float(np.mean(ratio < 1.25)))
    return tuple(
        np.asarray(values, dtype=np.float32)
        for values in (absrel, rmse, mae, delta1)
    )


def metric_value(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    pred = prediction[CROP][valid].astype(np.float64)
    target = truth[CROP][valid].astype(np.float64)
    error = pred - target
    ratio = np.maximum(pred / target, target / pred)
    return np.asarray(
        (
            np.mean(np.abs(error) / target),
            np.sqrt(np.mean(error**2)),
            np.mean(np.abs(error)),
            np.mean(ratio < 1.25),
        ),
        dtype=np.float32,
    )


def load_model(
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
    return model, device, payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tum-root", type=Path, required=True)
    parser.add_argument("--bonn-root", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    consumed = set(config["excluded_consumed_bonn_tests"])
    groups = []
    for sequence, metadata in config["tum_datasets"].items():
        groups.append(
            (
                metadata["group"],
                "tum",
                args.tum_root / sequence,
                sequence,
            )
        )
    for sequence, metadata in config["bonn_sequences"].items():
        if sequence in consumed:
            raise RuntimeError(f"Consumed Bonn test selected: {sequence}")
        groups.append(
            (
                metadata["group"],
                "bonn",
                args.bonn_root / "sequences" / sequence,
                sequence,
            )
        )

    maximum_difference = float(
        config["selection"]["maximum_timestamp_difference_seconds"]
    )
    frames_per_sequence = int(
        config["selection"]["frames_per_sequence"]
    )
    manifest_rows = []
    for group, domain, sequence_root, sequence in groups:
        associated = associate(
            read_entries(sequence_root / "rgb.txt"),
            read_entries(sequence_root / "depth.txt"),
            maximum_difference,
        )
        associated = [
            item
            for item in associated
            if path_exists(sequence_root / item[1])
            and path_exists(sequence_root / item[3])
        ]
        selected = evenly_spaced_indices(
            len(associated),
            frames_per_sequence,
        )
        for frame, source_index in enumerate(selected):
            rgb_time, rgb_file, depth_time, depth_file, offset = associated[
                source_index
            ]
            manifest_rows.append(
                {
                    "group": group,
                    "domain": domain,
                    "sequence": sequence,
                    "frame": frame,
                    "source_index": source_index,
                    "rgb_time": f"{rgb_time:.8f}",
                    "rgb_file": rgb_file,
                    "depth_time": f"{depth_time:.8f}",
                    "depth_file": depth_file,
                    "timestamp_offset_ms": f"{offset * 1000.0:.6f}",
                }
            )

    with (args.output / "manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    model, device, adapter = load_model(
        args.unidepth_repo,
        args.checkpoint,
        args.adapter,
    )
    alphas = np.asarray(config["targets"]["alpha_grid"], dtype=np.float32)
    sequence_roots = {
        sequence: root for _, _, root, sequence in groups
    }
    feature_rows = []
    targets = []
    absrel_rows = []
    rmse_rows = []
    mae_rows = []
    delta1_rows = []
    center_absrel_rows = []
    center_rmse_rows = []
    center_mae_rows = []
    center_delta1_rows = []
    center_scale_rows = []
    pixel_rows = []
    frame_rows = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for index, row in enumerate(manifest_rows):
        sequence_root = sequence_roots[row["sequence"]]
        rgb = read_image(sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        truth = read_image(
            sequence_root / row["depth_file"],
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32) / 5000.0
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        valid = (
            np.isfinite(base[CROP])
            & np.isfinite(lora[CROP])
            & np.isfinite(truth[CROP])
            & (base[CROP] > 0.001)
            & (lora[CROP] > 0.001)
            & (truth[CROP] >= 0.001)
            & (truth[CROP] <= 10.0)
        )
        if not valid.any():
            raise RuntimeError(
                f"No valid pixels for {row['sequence']} frame {row['frame']}"
            )
        features = extract_gate_features(
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        absrel, rmse, mae, delta1 = metrics_for_alpha(
            base,
            lora,
            truth,
            valid,
            alphas,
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
        center_scale = float(
            np.median(
                np.clip(
                    np.log(lora[center] / base[center]),
                    -0.3,
                    0.3,
                )
            )
        )
        center_prediction = np.clip(
            np.exp(
                np.log(base)
                + 0.5
                * (
                    np.log(lora)
                    - center_scale
                    - np.log(base)
                )
            ),
            0.001,
            10.0,
        ).astype(np.float32)
        center_values = metric_value(
            center_prediction,
            truth,
            valid,
        )
        best = float(np.min(absrel))
        target = int(
            np.flatnonzero(absrel <= best + 0.001)[0]
        )
        feature_rows.append(features)
        targets.append(target)
        absrel_rows.append(absrel)
        rmse_rows.append(rmse)
        mae_rows.append(mae)
        delta1_rows.append(delta1)
        center_absrel_rows.append(float(center_values[0]))
        center_rmse_rows.append(float(center_values[1]))
        center_mae_rows.append(float(center_values[2]))
        center_delta1_rows.append(float(center_values[3]))
        center_scale_rows.append(center_scale)
        pixel_rows.append(int(valid.sum()))
        frame_rows.append(
            {
                "group": row["group"],
                "domain": row["domain"],
                "sequence": row["sequence"],
                "frame": row["frame"],
                "rgb_file": row["rgb_file"],
                "depth_file": row["depth_file"],
                "timestamp_offset_ms": row["timestamp_offset_ms"],
                "pixels": int(valid.sum()),
                "base_AbsRel": float(absrel[0]),
                "lora_AbsRel": float(absrel[-1]),
                "oracle_alpha": float(alphas[target]),
                "oracle_AbsRel": float(absrel[target]),
                "center_half_AbsRel": float(center_values[0]),
                "center_half_RMSE": float(center_values[1]),
                "center_half_MAE": float(center_values[2]),
                "center_half_delta1": float(center_values[3]),
                "center_scale": center_scale,
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(manifest_rows):
            print(f"[gate-data] {index + 1}/{len(manifest_rows)}", flush=True)

    np.savez_compressed(
        args.output / "gate_data.npz",
        features=np.asarray(feature_rows, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.int16),
        groups=np.asarray([row["group"] for row in manifest_rows]),
        domains=np.asarray([row["domain"] for row in manifest_rows]),
        sequences=np.asarray([row["sequence"] for row in manifest_rows]),
        frames=np.asarray([int(row["frame"]) for row in manifest_rows]),
        pixels=np.asarray(pixel_rows, dtype=np.int64),
        alphas=alphas,
        absrel=np.asarray(absrel_rows, dtype=np.float32),
        rmse=np.asarray(rmse_rows, dtype=np.float32),
        mae=np.asarray(mae_rows, dtype=np.float32),
        delta1=np.asarray(delta1_rows, dtype=np.float32),
        center_absrel=np.asarray(center_absrel_rows, dtype=np.float32),
        center_rmse=np.asarray(center_rmse_rows, dtype=np.float32),
        center_mae=np.asarray(center_mae_rows, dtype=np.float32),
        center_delta1=np.asarray(center_delta1_rows, dtype=np.float32),
        center_scale=np.asarray(center_scale_rows, dtype=np.float32),
    )
    with (args.output / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)
    metadata = {
        "version": config["version"],
        "frames": len(frame_rows),
        "groups": {
            group: {
                "sequence": sequence,
                "domain": domain,
                "frames": sum(row["group"] == group for row in manifest_rows),
            }
            for group, domain, _, sequence in groups
        },
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "adapter": str(args.adapter),
        "adapter_epoch": int(adapter["epoch"]),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "gt_used_for_features": False,
        "gt_used_for_targets": True,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
