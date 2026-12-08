"""Evaluate a scale-anchored LoRA adapter on an associated TUM-format sequence."""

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


def read_image(path: Path, flags: int) -> np.ndarray:
    source = str(path.resolve())
    if os.name == "nt" and not source.startswith("\\\\?\\"):
        source = "\\\\?\\" + source
    data = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise RuntimeError(f"Cannot decode {path}")
    return image


def infer(model, rgb_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    prediction = (
        model.infer(tensor)["depth"].detach().float().cpu().numpy().squeeze()
    )
    return np.clip(prediction, 0.001, 10.0).astype(np.float32)


def metrics(prediction, truth, valid):
    pred = prediction[valid]
    target = truth[valid]
    error = pred - target
    relative = np.abs(error) / target
    ratio = np.maximum(pred / target, target / pred)
    return {
        "pixels": int(valid.sum()),
        "AbsRel": float(relative.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence-root", type=Path, required=True)
    parser.add_argument("--frame-csv", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--scale-estimator",
        choices=("median_all", "center_median"),
        default="median_all",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    with args.frame_csv.open(encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    payload = torch.load(args.adapter, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    inject_lora(
        model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config["dropout"]),
        last_blocks=int(config["last_blocks"]),
    )
    load_lora_state_dict(model, payload["lora"])
    set_eval_mode(model)
    rows = []
    totals = {
        method: {"pixels": 0.0, "absrel": 0.0, "squared": 0.0, "absolute": 0.0, "delta1": 0.0, "signed": 0.0}
        for method in ("base", "scale_anchor")
    }
    for index, row in enumerate(frames):
        rgb = read_image(args.sequence_root / row["rgb_file"], cv2.IMREAD_COLOR)
        depth = read_image(
            args.sequence_root / row["depth_file"],
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32) / 5000.0
        set_lora_enabled(model, False)
        base = infer(model, rgb)
        set_lora_enabled(model, True)
        lora = infer(model, rgb)
        truth = depth[CROP]
        base_crop = base[CROP]
        lora_crop = lora[CROP]
        valid = (
            np.isfinite(base_crop)
            & np.isfinite(truth)
            & (base_crop > 0.001)
            & (truth >= 0.001)
            & (truth <= 10.0)
        )
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(lora)
            & (base > 0.001)
            & (lora > 0.001)
        )
        delta = np.clip(
            np.log(lora[runtime_valid] / base[runtime_valid]),
            -float(config.get("scale_clip", 0.3)),
            float(config.get("scale_clip", 0.3)),
        )
        if args.scale_estimator == "center_median":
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
                np.log(lora[center] / base[center]),
                -float(config.get("scale_clip", 0.3)),
                float(config.get("scale_clip", 0.3)),
            )
            scale_offset = float(np.median(center_delta))
        else:
            scale_offset = float(np.median(delta))
        aligned_log = np.log(lora) - scale_offset
        prediction = np.exp(
            np.log(base)
            + float(config.get("scale_blend", 0.5))
            * (aligned_log - np.log(base))
        )
        prediction = np.clip(prediction, 0.001, 10.0)
        outputs = {
            "base": base_crop,
            "scale_anchor": prediction[CROP],
        }
        record = {
            "frame": row["frame"],
            "rgb_time": row["rgb_time"],
            "valid_fraction": float(valid.sum() / valid.size),
            "scale_offset": scale_offset,
        }
        for method, output in outputs.items():
            values = metrics(output, truth, valid)
            record.update(
                {
                    f"{method}_{key}": value
                    for key, value in values.items()
                }
            )
            for key in ("pixels", "absrel", "squared", "absolute", "delta1", "signed"):
                if key == "pixels":
                    totals[method][key] += values["pixels"]
                elif key == "absrel":
                    totals[method][key] += values["AbsRel"] * values["pixels"]
                elif key == "squared":
                    totals[method][key] += values["RMSE"] ** 2 * values["pixels"]
                elif key == "absolute":
                    totals[method][key] += values["MAE"] * values["pixels"]
                elif key == "delta1":
                    totals[method][key] += values["delta1"] * values["pixels"]
                elif key == "signed":
                    totals[method][key] += values["signed_bias"] * values["pixels"]
        rows.append(record)
        if (index + 1) % 50 == 0 or index + 1 == len(frames):
            print(f"[scale-anchor] {index + 1}/{len(frames)}", flush=True)
    with (args.output / "per_frame_fullres.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method, values in totals.items():
        pixels = max(values["pixels"], 1.0)
        summary[method] = {
            "frames": len(rows),
            "pixels": int(values["pixels"]),
            "AbsRel": values["absrel"] / pixels,
            "RMSE": math.sqrt(values["squared"] / pixels),
            "MAE": values["absolute"] / pixels,
            "delta1": values["delta1"] / pixels,
            "signed_bias": values["signed"] / pixels,
        }
    result = {
        "sequence": args.sequence_root.name,
        "adapter": str(args.adapter),
        "scale_anchor": bool(
            config.get("scale_anchor", False)
            or config.get("scale_regularizer", False)
        ),
        "scale_blend": float(config.get("scale_blend", 0.5)),
        "scale_clip": float(config.get("scale_clip", 0.3)),
        "scale_estimator": args.scale_estimator,
        "metrics": summary,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
