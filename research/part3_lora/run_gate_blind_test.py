"""Freeze and run the final blind test for the causal LoRA benefit gate."""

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
import joblib
import numpy as np
import torch

from gate_features import TemporalLoRABenefitGate, log_interpolate_depth
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


CROP = (slice(45, 471), slice(41, 601))
TEST_SEQUENCES = (
    "rgbd_bonn_balloon_tracking",
    "rgbd_bonn_crowd2",
    "rgbd_bonn_kidnapping_box2",
    "rgbd_bonn_placing_nonobstructing_box3",
)
METHODS = ("base", "raw_lora", "center_half", "gate")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_entries(path: Path) -> list[tuple[float, str]]:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    with open(source, encoding="ascii") as handle:
        lines = handle.read().splitlines()
    entries = []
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
    depth_times = np.asarray([item[0] for item in depth_entries])
    candidates = []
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
    used_rgb = set()
    used_depth = set()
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
    return sorted(result, key=lambda item: item[0])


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
    return np.clip(depth, 0.001, 10.0).astype(np.float32), confidence


def frame_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    pred = prediction[valid].astype(np.float64)
    target = truth[valid].astype(np.float64)
    if not target.size:
        return {
            "pixels": 0,
            "AbsRel": math.nan,
            "RMSE": math.nan,
            "MAE": math.nan,
            "delta1": math.nan,
            "signed_bias": math.nan,
        }
    error = pred - target
    ratio = np.maximum(pred / target, target / pred)
    return {
        "pixels": int(target.size),
        "AbsRel": float(np.mean(np.abs(error) / target)),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }


def empty_sums() -> dict[str, float]:
    return {
        "frames": 0,
        "pixels": 0.0,
        "absrel_sum": 0.0,
        "squared_sum": 0.0,
        "absolute_sum": 0.0,
        "delta1_count": 0.0,
        "signed_sum": 0.0,
    }


def add_sums(accumulator: dict[str, float], metrics: dict[str, float]) -> None:
    if metrics["pixels"] == 0:
        return
    pixels = float(metrics["pixels"])
    accumulator["frames"] += 1
    accumulator["pixels"] += pixels
    accumulator["absrel_sum"] += metrics["AbsRel"] * pixels
    accumulator["squared_sum"] += metrics["RMSE"] ** 2 * pixels
    accumulator["absolute_sum"] += metrics["MAE"] * pixels
    accumulator["delta1_count"] += metrics["delta1"] * pixels
    accumulator["signed_sum"] += metrics["signed_bias"] * pixels


def finish(accumulator: dict[str, float]) -> dict[str, float]:
    pixels = max(accumulator["pixels"], 1.0)
    return {
        "frames": int(accumulator["frames"]),
        "pixels": int(accumulator["pixels"]),
        "AbsRel": accumulator["absrel_sum"] / pixels,
        "RMSE": math.sqrt(accumulator["squared_sum"] / pixels),
        "MAE": accumulator["absolute_sum"] / pixels,
        "delta1": accumulator["delta1_count"] / pixels,
        "signed_bias": accumulator["signed_sum"] / pixels,
    }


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
    return model, device


def freeze_protocol(
    sequences_root: Path,
    sequences: tuple[str, ...],
    output: Path,
    checkpoint: Path,
    adapter: Path,
    gate_model: Path,
    frames_per_sequence: int,
    maximum_difference: float,
) -> int:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    rows = []
    sequence_records = []
    if not sequences:
        raise ValueError("At least one test sequence is required")
    if len(set(sequences)) != len(sequences):
        raise ValueError("Test sequence names must be unique")
    for sequence in sequences:
        root = sequences_root / sequence
        rgb_index = root / "rgb.txt"
        depth_index = root / "depth.txt"
        associated = associate(
            read_entries(rgb_index),
            read_entries(depth_index),
            maximum_difference,
        )
        indexed_associations = len(associated)
        associated = [
            item
            for item in associated
            if path_exists(root / item[1]) and path_exists(root / item[3])
        ]
        selected = evenly_spaced_indices(
            len(associated),
            frames_per_sequence,
        )
        for frame, source_index in enumerate(selected):
            rgb_time, rgb_file, depth_time, depth_file, offset = associated[
                source_index
            ]
            rows.append(
                {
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
        sequence_records.append(
            {
                "sequence": sequence,
                "indexed_associations": indexed_associations,
                "present_associated_frames": len(associated),
                "missing_file_associations": (
                    indexed_associations - len(associated)
                ),
                "selected_frames": len(selected),
                "rgb_index_sha256": sha256(rgb_index),
                "depth_index_sha256": sha256(depth_index),
            }
        )
    manifest_path = output / "frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    gate_payload = joblib.load(gate_model)
    protocol = {
        "version": "lora-benefit-gate-blind-2026-12-02-v1",
        "status": (
            "predeclared before decoding any GT depth for the selected "
            "sequences or computing any metric"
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
            "raw_lora": "direct rank-4 LoRA",
            "center_half": (
                "center-median runtime scale alignment plus 0.5 blend"
            ),
            "gate": (
                "frozen benefit classifier with causal 21-frame smoothing"
            ),
        },
        "gate_config": {
            "window": int(gate_payload["window"]),
            "probability_threshold": float(
                gate_payload["probability_threshold"]
            ),
            "high_alpha": float(gate_payload["high_alpha"]),
            "feature_count": len(gate_payload["feature_names"]),
        },
        "hashes": {
            "base_checkpoint": sha256(checkpoint / "model.safetensors"),
            "rank4_adapter": sha256(adapter),
            "gate_model": sha256(gate_model),
            "frame_manifest": sha256(manifest_path),
        },
        "success_criteria": {
            "gate_sequence_equal_absrel_improvement_at_least_0_1pp": True,
            "no_sequence_absrel_degradation_above_0_25pp": True,
            "no_sequence_rmse_degradation_above_0_005m": True,
            "no_sequence_delta1_degradation_above_1pp": True,
        },
        "no_tuning_after_first_metric": True,
    }
    protocol_path = output / "GATE_BLIND_PROTOCOL.json"
    protocol_path.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    digest = sha256(protocol_path)
    (output / "GATE_BLIND_PROTOCOL.sha256").write_text(
        digest + "\n",
        encoding="ascii",
    )
    print(
        json.dumps(
            {
                "status": "frozen",
                "protocol_sha256": digest,
                "frames": len(rows),
                "gate_config": protocol["gate_config"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify_protocol(output: Path) -> tuple[dict, str]:
    protocol_path = output / "GATE_BLIND_PROTOCOL.json"
    digest = sha256(protocol_path)
    expected = (output / "GATE_BLIND_PROTOCOL.sha256").read_text(
        encoding="ascii"
    ).strip()
    if digest != expected:
        raise RuntimeError("Protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = output / "frame_manifest.csv"
    if sha256(manifest) != protocol["hashes"]["frame_manifest"]:
        raise RuntimeError("Manifest hash mismatch")
    return protocol, digest


def verify_assets(
    protocol: dict,
    checkpoint: Path,
    adapter: Path,
    gate_model: Path,
) -> None:
    expected = protocol["hashes"]
    checks = {
        "base_checkpoint": sha256(checkpoint / "model.safetensors"),
        "rank4_adapter": sha256(adapter),
        "gate_model": sha256(gate_model),
    }
    for name, actual in checks.items():
        if actual != expected[name]:
            raise RuntimeError(
                f"Frozen asset hash mismatch for {name}: "
                f"expected {expected[name]}, got {actual}"
            )


def dry_run(
    sequences_root: Path,
    output: Path,
    model,
    gate: TemporalLoRABenefitGate,
) -> int:
    path = output / "DRY_RUN_PASS.json"
    if path.exists():
        raise FileExistsError(path)
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    first_rows = []
    seen = set()
    for row in rows:
        if row["sequence"] not in seen:
            seen.add(row["sequence"])
            first_rows.append(row)
    checks = []
    for row in first_rows:
        root = sequences_root / row["sequence"]
        rgb = read_image(root / row["rgb_file"], cv2.IMREAD_COLOR)
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        gate.reset(row["sequence"])
        prediction, alpha, probability = gate.update(
            row["sequence"],
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        checks.append(
            {
                "sequence": row["sequence"],
                "depth_finite": bool(
                    np.isfinite(base).all()
                    and np.isfinite(lora).all()
                    and np.isfinite(prediction).all()
                ),
                "alpha": alpha,
                "smoothed_probability": probability,
            }
        )
    result = {
        "status": "PASS" if all(row["depth_finite"] for row in checks) else "FAIL",
        "gt_decoded": False,
        "checks": checks,
    }
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


def run_test(
    sequences_root: Path,
    output: Path,
    model,
    gate: TemporalLoRABenefitGate,
    protocol: dict,
    protocol_hash: str,
    device: torch.device,
) -> int:
    test_sequences = tuple(
        record["sequence"] for record in protocol["sequences"]
    )
    results = output / "FINAL_RUN_20261202"
    if results.exists():
        raise FileExistsError(results)
    results.mkdir()
    with (output / "frame_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    totals = {
        sequence: {method: empty_sums() for method in METHODS}
        for sequence in test_sequences
    }
    records = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    current_sequence = None
    for index, row in enumerate(rows):
        sequence = row["sequence"]
        if sequence != current_sequence:
            gate.reset(sequence)
            current_sequence = sequence
        root = sequences_root / sequence
        rgb = read_image(root / row["rgb_file"], cv2.IMREAD_COLOR)
        truth = (
            read_image(
                root / row["depth_file"],
                cv2.IMREAD_UNCHANGED,
            ).astype(np.float32)
            / 5000.0
        )
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        gate_prediction, alpha, probability = gate.update(
            sequence,
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(lora)
            & (base > 0.001)
            & (lora > 0.001)
        )
        yy, xx = np.indices(base.shape)
        center = (
            (yy >= base.shape[0] // 4)
            & (yy < 3 * base.shape[0] // 4)
            & (xx >= base.shape[1] // 4)
            & (xx < 3 * base.shape[1] // 4)
            & runtime_valid
        )
        scale = float(
            np.median(
                np.clip(
                    np.log(lora[center] / base[center]),
                    -0.3,
                    0.3,
                )
            )
        )
        center_half = log_interpolate_depth(
            base,
            lora,
            0.5,
        )
        center_half *= np.exp(-0.5 * scale)
        center_half = np.clip(center_half, 0.001, 10.0).astype(np.float32)
        truth_crop = truth[CROP]
        valid = (
            np.isfinite(base[CROP])
            & np.isfinite(lora[CROP])
            & np.isfinite(truth_crop)
            & (base[CROP] > 0.001)
            & (lora[CROP] > 0.001)
            & (truth_crop >= 0.001)
            & (truth_crop <= 10.0)
        )
        outputs = {
            "base": base[CROP],
            "raw_lora": lora[CROP],
            "center_half": center_half[CROP],
            "gate": gate_prediction[CROP],
        }
        values = {
            method: frame_metrics(output, truth_crop, valid)
            for method, output in outputs.items()
        }
        for method, metrics in values.items():
            add_sums(totals[sequence][method], metrics)
        records.append(
            {
                "sequence": sequence,
                "frame": row["frame"],
                "rgb_time": row["rgb_time"],
                "rgb_file": row["rgb_file"],
                "depth_file": row["depth_file"],
                "valid_fraction": float(valid.mean()),
                "center_scale": scale,
                "gate_alpha": alpha,
                "gate_probability": probability,
                **{
                    f"{method}_{metric}": value
                    for method, metrics in values.items()
                    for metric, value in metrics.items()
                },
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(rows):
            print(f"[gate-blind] {index + 1}/{len(rows)}", flush=True)
    with (results / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    per_sequence = {
        sequence: {
            method: finish(accumulator)
            for method, accumulator in method_values.items()
        }
        for sequence, method_values in totals.items()
    }
    sequence_equal = {
        method: {
            metric: float(
                np.mean(
                    [
                        per_sequence[sequence][method][metric]
                        for sequence in test_sequences
                    ]
                )
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
        }
        for method in METHODS
    }
    gate_changes = {}
    for metric in ("AbsRel", "RMSE", "delta1"):
        gate_changes[metric] = {
            sequence: (
                per_sequence[sequence]["gate"][metric]
                - per_sequence[sequence]["base"][metric]
            )
            for sequence in test_sequences
        }
    criteria = {
        "gate_absrel_improvement_pp": float(
            (
                sequence_equal["base"]["AbsRel"]
                - sequence_equal["gate"]["AbsRel"]
            )
            * 100.0
        ),
        "gate_improvement_at_least_0_1pp": bool(
            sequence_equal["gate"]["AbsRel"]
            <= sequence_equal["base"]["AbsRel"] - 0.001
        ),
        "gate_absrel_changes_pp": {
            sequence: value * 100.0
            for sequence, value in gate_changes["AbsRel"].items()
        },
        "gate_rmse_changes_m": gate_changes["RMSE"],
        "gate_delta1_changes_pp": {
            sequence: value * 100.0
            for sequence, value in gate_changes["delta1"].items()
        },
        "no_sequence_absrel_degradation_above_0_25pp": bool(
            max(gate_changes["AbsRel"].values()) <= 0.0025
        ),
        "no_sequence_rmse_degradation_above_0_005m": bool(
            max(gate_changes["RMSE"].values()) <= 0.005
        ),
        "no_sequence_delta1_degradation_above_1pp": bool(
            min(gate_changes["delta1"].values()) >= -0.01
        ),
    }
    summary = {
        "status": "FINAL",
        "protocol_sha256": protocol_hash,
        "frames": len(records),
        "sequences": list(test_sequences),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated() / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "gate_config": protocol["gate_config"],
        "sequence_equal": sequence_equal,
        "per_sequence": per_sequence,
        "criteria": criteria,
    }
    (results / "SUMMARY.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "dry-run", "run"))
    parser.add_argument("--sequences-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument(
        "--sequence",
        action="append",
        default=[],
        help="Repeat for each test sequence; defaults to the frozen Bonn set",
    )
    parser.add_argument("--frames-per-sequence", type=int, default=150)
    parser.add_argument("--maximum-difference", type=float, default=0.02)
    args = parser.parse_args()
    sequences = tuple(args.sequence) if args.sequence else TEST_SEQUENCES
    if args.mode == "freeze":
        return freeze_protocol(
            args.sequences_root.resolve(),
            sequences,
            args.output,
            args.checkpoint,
            args.adapter,
            args.gate_model,
            args.frames_per_sequence,
            args.maximum_difference,
        )
    protocol, protocol_hash = verify_protocol(args.output)
    verify_assets(
        protocol,
        args.checkpoint,
        args.adapter,
        args.gate_model,
    )
    model, device = load_model(
        args.unidepth_repo,
        args.checkpoint,
        args.adapter,
    )
    gate = TemporalLoRABenefitGate.load(args.gate_model)
    if args.mode == "dry-run":
        return dry_run(
            args.sequences_root.resolve(),
            args.output,
            model,
            gate,
        )
    return run_test(
        args.sequences_root.resolve(),
        args.output,
        model,
        gate,
        protocol,
        protocol_hash,
        device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
