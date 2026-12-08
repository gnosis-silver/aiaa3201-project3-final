"""Apply the frozen causal Base/LoRA gate to one RGB-D sequence."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from gate_features import TemporalLoRABenefitGate
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


CROP = (slice(45, 471), slice(41, 601))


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


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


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
        raise RuntimeError("Invalid UniDepth depth")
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gate-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-limit", type=int, default=0)
    parser.add_argument("--maximum-difference", type=float, default=0.02)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    frames = associate(
        read_entries(args.sequence_root / "rgb.txt"),
        read_entries(args.sequence_root / "depth.txt"),
        args.maximum_difference,
    )
    if args.frame_limit > 0:
        frames = frames[: args.frame_limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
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
    gate = TemporalLoRABenefitGate.load(args.gate_model)
    sequence_id = args.sequence_root.name
    gate.reset(sequence_id)
    totals = {name: empty_sums() for name in ("base", "raw_lora", "gate")}
    rows = []
    started = time.perf_counter()
    for index, (
        rgb_time,
        rgb_file,
        depth_time,
        depth_file,
        offset,
    ) in enumerate(frames):
        rgb = read_image(args.sequence_root / rgb_file, cv2.IMREAD_COLOR)
        truth = read_image(
            args.sequence_root / depth_file,
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32) / 5000.0
        set_lora_enabled(model, False)
        base, base_confidence = infer(model, rgb)
        set_lora_enabled(model, True)
        lora, lora_confidence = infer(model, rgb)
        gate_prediction, alpha, probability = gate.update(
            sequence_id,
            base,
            lora,
            cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB),
            base_confidence,
            lora_confidence,
        )
        truth_crop = truth[CROP]
        valid = (
            np.isfinite(base[CROP])
            & np.isfinite(lora[CROP])
            & np.isfinite(gate_prediction[CROP])
            & np.isfinite(truth_crop)
            & (base[CROP] > 0.001)
            & (lora[CROP] > 0.001)
            & (gate_prediction[CROP] > 0.001)
            & (truth_crop >= 0.001)
            & (truth_crop <= 10.0)
        )
        values = {
            "base": frame_metrics(base[CROP], truth_crop, valid),
            "raw_lora": frame_metrics(lora[CROP], truth_crop, valid),
            "gate": frame_metrics(gate_prediction[CROP], truth_crop, valid),
        }
        for method, metrics in values.items():
            add_sums(totals[method], metrics)
        rows.append(
            {
                "frame": index,
                "rgb_time": rgb_time,
                "rgb_file": rgb_file,
                "depth_file": depth_file,
                "timestamp_offset_ms": offset * 1000.0,
                "gate_probability": probability,
                "gate_alpha": alpha,
                **{
                    f"{method}_{metric}": value
                    for method, metrics in values.items()
                    for metric, value in metrics.items()
                },
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(frames):
            print(f"[gate] {index + 1}/{len(frames)}", flush=True)
    with (args.output / "per_frame_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "sequence": args.sequence_root.name,
        "frames": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "gate_model": str(args.gate_model),
        "gate_config": {
            "window": gate.window,
            "probability_threshold": gate.probability_threshold,
            "high_alpha": gate.high_alpha,
        },
        "methods": {
            method: finish(accumulator)
            for method, accumulator in totals.items()
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
