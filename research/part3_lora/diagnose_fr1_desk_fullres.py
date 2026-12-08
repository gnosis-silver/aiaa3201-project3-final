"""Full-resolution fr1/desk diagnostic for base and two LoRA adapters."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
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
BLENDS = np.round(np.linspace(0.0, 1.0, 21), 2)


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def predict(model, rgb_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    prediction = (
        model.infer(tensor)["depth"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .squeeze()
    )
    if prediction.shape != (480, 640) or not np.isfinite(prediction).all():
        raise RuntimeError("Invalid UniDepth prediction")
    return np.clip(prediction, 0.001, 10.0).astype(np.float32)


def metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    pred = prediction[valid]
    target = truth[valid]
    error = pred - target
    relative = np.abs(error) / target
    ratio = np.maximum(pred / target, target / pred)
    result = {
        "pixels": int(valid.sum()),
        "valid_fraction": float(valid.sum() / valid.size),
        "AbsRel": float(relative.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }
    for name, lower, upper in (
        ("near", 0.0, 2.0),
        ("middle", 2.0, 4.0),
        ("far", 4.0, 10.0001),
    ):
        selected = (target >= lower) & (target < upper)
        result[f"{name}_pixels"] = int(selected.sum())
        result[f"{name}_AbsRel"] = (
            float(relative[selected].mean()) if selected.any() else np.nan
        )
    return result


def load_adapter_model(
    base_factory,
    checkpoint: Path,
    adapter_path: Path,
    device: torch.device,
):
    model = base_factory.from_pretrained(str(checkpoint)).to(device)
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
    return model, int(payload["epoch"])


def run_model(
    model,
    frames: list[dict[str, str]],
    sequence_root: Path,
) -> np.ndarray:
    predictions = []
    for frame_index, row in enumerate(frames):
        rgb = read_image(sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        predictions.append(predict(model, rgb))
        if (frame_index + 1) % 50 == 0 or frame_index + 1 == len(frames):
            print(f"[predict] {frame_index + 1}/{len(frames)}", flush=True)
    return np.asarray(predictions, dtype=np.float16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--frame-csv", type=Path, required=True)
    parser.add_argument("--rank4-adapter", type=Path, required=True)
    parser.add_argument("--rank2-adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    with args.frame_csv.open(encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    set_eval_mode(base_model)
    base_predictions = run_model(base_model, frames, args.sequence_root)
    del base_model
    torch.cuda.empty_cache()

    truths = []
    for row in frames:
        depth = read_image(
            args.sequence_root / row["depth_file"],
            cv2.IMREAD_UNCHANGED,
        )
        truths.append(depth.astype(np.float32) / 5000.0)
    truths_array = np.asarray(truths, dtype=np.float16)

    rank4_model, rank4_epoch = load_adapter_model(
        UniDepthV2,
        args.checkpoint,
        args.rank4_adapter,
        device,
    )
    rank4_predictions = run_model(rank4_model, frames, args.sequence_root)
    del rank4_model
    torch.cuda.empty_cache()

    rank2_model, rank2_epoch = load_adapter_model(
        UniDepthV2,
        args.checkpoint,
        args.rank2_adapter,
        device,
    )
    rank2_predictions = run_model(rank2_model, frames, args.sequence_root)
    del rank2_model
    torch.cuda.empty_cache()

    records = []
    blend_sums = [
        {"pixels": 0.0, "absrel": 0.0, "squared": 0.0, "absolute": 0.0, "delta1": 0.0, "signed": 0.0}
        for _ in BLENDS
    ]
    scale_aligned_sums = {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        "signed": 0.0,
    }
    center_aligned_sums = {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        "signed": 0.0,
    }
    for index, row in enumerate(frames):
        base = base_predictions[index].astype(np.float32)
        rank4 = rank4_predictions[index].astype(np.float32)
        rank2 = rank2_predictions[index].astype(np.float32)
        truth = truths_array[index].astype(np.float32)
        base_crop = base[CROP]
        truth_crop = truth[CROP]
        valid = (
            np.isfinite(base_crop)
            & np.isfinite(truth_crop)
            & (base_crop > 0.001)
            & (truth_crop >= 0.001)
            & (truth_crop <= 10.0)
        )
        base_values = metrics(base[CROP], truth_crop, valid)
        rank4_values = metrics(rank4[CROP], truth_crop, valid)
        rank2_values = metrics(rank2[CROP], truth_crop, valid)
        ratio = np.log(rank4[CROP][valid] / base_crop[valid])
        scale_offset = float(np.median(ratio))
        aligned = rank4.copy()
        aligned[CROP] = rank4[CROP] / math.exp(scale_offset)
        aligned_values = metrics(aligned[CROP], truth_crop, valid)
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(rank4)
            & (base > 0.001)
            & (rank4 > 0.001)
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
        center_delta = np.clip(
            np.log(rank4[center] / base[center]),
            -0.3,
            0.3,
        )
        center_scale_offset = float(np.median(center_delta))
        center_aligned = np.exp(
            np.log(base)
            + 0.5
            * (
                np.log(rank4)
                - center_scale_offset
                - np.log(base)
            )
        )
        center_aligned = np.clip(center_aligned, 0.001, 10.0)
        center_values = metrics(center_aligned[CROP], truth_crop, valid)
        for key, values in (
            ("pixels", valid.sum().item()),
            ("absrel", aligned_values["AbsRel"] * valid.sum()),
            ("absolute", aligned_values["MAE"] * valid.sum()),
            ("delta1", aligned_values["delta1"] * valid.sum()),
            ("signed", aligned_values["signed_bias"] * valid.sum()),
        ):
            scale_aligned_sums[key] += values
        scale_aligned_sums["squared"] += aligned_values["RMSE"] ** 2 * valid.sum()
        for key, values in (
            ("pixels", valid.sum().item()),
            ("absrel", center_values["AbsRel"] * valid.sum()),
            ("absolute", center_values["MAE"] * valid.sum()),
            ("delta1", center_values["delta1"] * valid.sum()),
            ("signed", center_values["signed_bias"] * valid.sum()),
        ):
            center_aligned_sums[key] += values
        center_aligned_sums["squared"] += (
            center_values["RMSE"] ** 2 * valid.sum()
        )
        for blend_index, blend in enumerate(BLENDS):
            prediction = np.clip(
                base_crop + float(blend) * (rank4[CROP] - base_crop),
                0.001,
                10.0,
            )
            values = metrics(prediction, truth_crop, valid)
            pixels = valid.sum().item()
            blend_sums[blend_index]["pixels"] += pixels
            blend_sums[blend_index]["absrel"] += values["AbsRel"] * pixels
            blend_sums[blend_index]["squared"] += values["RMSE"] ** 2 * pixels
            blend_sums[blend_index]["absolute"] += values["MAE"] * pixels
            blend_sums[blend_index]["delta1"] += values["delta1"] * pixels
            blend_sums[blend_index]["signed"] += values["signed_bias"] * pixels
        records.append(
            {
                "frame": row["frame"],
                "rgb_time": row["rgb_time"],
                "rgb_file": row["rgb_file"],
                "depth_file": row["depth_file"],
                "valid_fraction": base_values["valid_fraction"],
                "base_AbsRel": base_values["AbsRel"],
                "rank4_AbsRel": rank4_values["AbsRel"],
                "rank2_AbsRel": rank2_values["AbsRel"],
                "base_signed_bias": base_values["signed_bias"],
                "rank4_signed_bias": rank4_values["signed_bias"],
                "rank2_signed_bias": rank2_values["signed_bias"],
                "rank4_AbsRel_change": rank4_values["AbsRel"] - base_values["AbsRel"],
                "rank2_AbsRel_change": rank2_values["AbsRel"] - base_values["AbsRel"],
                "median_log_rank4_over_base": scale_offset,
                "scale_aligned_AbsRel": aligned_values["AbsRel"],
                "center_scale_offset": center_scale_offset,
                "center_median_half_AbsRel": center_values["AbsRel"],
            }
        )
        if (index + 1) % 50 == 0 or index + 1 == len(frames):
            print(f"[diagnose] {index + 1}/{len(frames)}", flush=True)

    def finish(sums):
        pixels = max(sums["pixels"], 1.0)
        return {
            "AbsRel": sums["absrel"] / pixels,
            "RMSE": math.sqrt(sums["squared"] / pixels),
            "MAE": sums["absolute"] / pixels,
            "delta1": sums["delta1"] / pixels,
            "signed_bias": sums["signed"] / pixels,
        }

    fields = list(records[0])
    with (args.output / "per_frame_fullres.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    blend_report = {
        str(float(blend)): finish(sums)
        for blend, sums in zip(BLENDS, blend_sums)
    }
    result = {
        "sequence": "fr1/desk",
        "frames": len(frames),
        "rank4_adapter_epoch": rank4_epoch,
        "rank2_adapter_epoch": rank2_epoch,
        "frame_mean": {
            "base_AbsRel": float(np.mean([row["base_AbsRel"] for row in records])),
            "rank4_AbsRel": float(np.mean([row["rank4_AbsRel"] for row in records])),
            "rank2_AbsRel": float(np.mean([row["rank2_AbsRel"] for row in records])),
            "base_signed_bias": float(np.mean([row["base_signed_bias"] for row in records])),
            "rank4_signed_bias": float(np.mean([row["rank4_signed_bias"] for row in records])),
            "rank2_signed_bias": float(np.mean([row["rank2_signed_bias"] for row in records])),
        },
        "rank4_blend_sweep": blend_report,
        "rank4_scale_aligned": finish(scale_aligned_sums),
        "rank4_center_median_half": finish(center_aligned_sums),
        "frame_improved_rank4": int(
            sum(row["rank4_AbsRel_change"] < 0 for row in records)
        ),
        "frame_improved_rank2": int(
            sum(row["rank2_AbsRel_change"] < 0 for row in records)
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
