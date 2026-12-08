"""No-training ablation of LoRA blending and scale stabilization."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter
from torch.utils.data import DataLoader, Subset

from dataset import UniDepthRGBDDataset
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


def new_accumulator() -> dict[str, float]:
    return {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        "signed": 0.0,
    }


def add_metrics(
    accumulator: dict[str, float],
    prediction: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    pred = prediction[valid]
    target = truth[valid]
    error = pred - target
    absrel = np.abs(error) / target
    ratio = np.maximum(pred / target, target / pred)
    pixels = float(valid.sum())
    accumulator["pixels"] += pixels
    accumulator["absrel"] += float(absrel.sum())
    accumulator["squared"] += float(np.square(error).sum())
    accumulator["absolute"] += float(np.abs(error).sum())
    accumulator["delta1"] += float((ratio < 1.25).sum())
    accumulator["signed"] += float(np.sum(error / target))
    return {
        "pixels": int(pixels),
        "AbsRel": float(absrel.mean()),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "delta1": float(np.mean(ratio < 1.25)),
        "signed_bias": float(np.mean(error / target)),
    }


def finish(accumulator: dict[str, float]) -> dict[str, float]:
    pixels = max(accumulator["pixels"], 1.0)
    return {
        "pixels": int(accumulator["pixels"]),
        "AbsRel": accumulator["absrel"] / pixels,
        "RMSE": math.sqrt(accumulator["squared"] / pixels),
        "MAE": accumulator["absolute"] / pixels,
        "delta1": accumulator["delta1"] / pixels,
        "signed_bias": accumulator["signed"] / pixels,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    requested_groups = {
        group.strip() for group in args.groups.split(",") if group.strip()
    }
    dataset = UniDepthRGBDDataset(args.data)
    selected_indices = [
        index
        for index, group in enumerate(dataset.groups)
        if group in requested_groups
    ]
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
    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    base_predictions = []
    lora_predictions = []
    truths = []
    groups = []
    names = []
    raw_scales = []
    for index, batch in enumerate(loader):
        image = batch["image"].to(device)
        set_lora_enabled(model, False)
        with torch.inference_mode():
            _, base_outputs = model.encode_decode(
                {"image": image},
                image_metas=[],
            )
        set_lora_enabled(model, True)
        with torch.inference_mode():
            _, lora_outputs = model.encode_decode(
                {"image": image},
                image_metas=[],
            )
        base = (
            base_outputs["depth"].float().squeeze().cpu().numpy()
        ).astype(np.float16)
        lora = (
            lora_outputs["depth"].float().squeeze().cpu().numpy()
        ).astype(np.float16)
        base_predictions.append(base)
        lora_predictions.append(lora)
        truths.append(batch["depth"][0].numpy().astype(np.float16))
        groups.append(batch["group"][0])
        names.append(batch["name"][0])
        base_float = base.astype(np.float32)
        lora_float = lora.astype(np.float32)
        runtime_valid = (
            np.isfinite(base_float)
            & np.isfinite(lora_float)
            & (base_float > 0.001)
            & (lora_float > 0.001)
        )
        raw_scales.append(
            float(
                np.median(
                    np.log(lora_float[runtime_valid] / base_float[runtime_valid])
                )
            )
        )
        if (index + 1) % 25 == 0 or index + 1 == len(selected_indices):
            print(f"[predict] {index + 1}/{len(selected_indices)}", flush=True)
    raw_scales = np.asarray(raw_scales, dtype=np.float32)
    groups_array = np.asarray(groups)
    smoothed_scales = raw_scales.copy()
    for group in sorted(set(groups)):
        selected = np.flatnonzero(groups_array == group)
        smoothed_scales[selected] = median_filter(
            raw_scales[selected],
            size=5,
            mode="nearest",
        )
    scale_steps = np.zeros_like(smoothed_scales)
    for group in sorted(set(groups)):
        selected = np.flatnonzero(groups_array == group)
        values = smoothed_scales[selected]
        scale_steps[selected[1:]] = np.abs(np.diff(values))
    drift_flags = (
        (np.abs(smoothed_scales) > 0.05)
        | (scale_steps > 0.02)
    )
    methods = (
        "base",
        "direct_lora",
        "scale_raw",
        "scale_smooth",
        "scale_clipped_5pct",
        "scale_half",
        "scale_middle_far",
        "drift_fallback",
    )
    totals = {method: new_accumulator() for method in methods}
    group_totals = {
        group: {method: new_accumulator() for method in methods}
        for group in sorted(set(groups))
    }
    records = []
    for index, group in enumerate(groups):
        base = base_predictions[index].astype(np.float32)
        lora = lora_predictions[index].astype(np.float32)
        truth = truths[index].astype(np.float32)
        valid = (
            np.isfinite(base)
            & np.isfinite(truth)
            & (base > 0.001)
            & (truth >= 0.001)
            & (truth <= 10.0)
        )
        aligned_raw = (
            lora / math.exp(float(raw_scales[index]))
        ).astype(np.float32)
        aligned_smooth = (
            lora / math.exp(float(smoothed_scales[index]))
        ).astype(np.float32)
        log_correction = np.clip(
            np.log(np.maximum(aligned_smooth, 0.001) / np.maximum(base, 0.001)),
            -0.05,
            0.05,
        )
        predictions = {
            "base": base,
            "direct_lora": lora,
            "scale_raw": aligned_raw,
            "scale_smooth": aligned_smooth,
            "scale_clipped_5pct": base * np.exp(log_correction),
            "scale_half": base * np.exp(
                0.5
                * np.log(
                    np.maximum(aligned_smooth, 0.001)
                    / np.maximum(base, 0.001)
                )
            ),
            "scale_middle_far": np.where(
                base < 2.0,
                base,
                aligned_smooth,
            ),
            "drift_fallback": (
                base if drift_flags[index] else aligned_smooth
            ),
        }
        row = {
            "group": group,
            "name": names[index],
            "raw_scale": raw_scales[index],
            "smooth_scale": smoothed_scales[index],
            "scale_step": scale_steps[index],
            "drift_flag": bool(drift_flags[index]),
        }
        for method, prediction in predictions.items():
            prediction = np.clip(prediction, 0.001, 10.0)
            values = add_metrics(
                totals[method],
                prediction,
                truth,
                valid,
            )
            add_metrics(
                group_totals[group][method],
                prediction,
                truth,
                valid,
            )
            for key, value in values.items():
                row[f"{method}_{key}"] = value
        records.append(row)
        if (index + 1) % 50 == 0 or index + 1 == len(groups):
            print(f"[evaluate] {index + 1}/{len(groups)}", flush=True)
    global_metrics = {
        method: finish(accumulator) for method, accumulator in totals.items()
    }
    per_group = {
        group: {
            method: finish(accumulator)
            for method, accumulator in method_values.items()
        }
        for group, method_values in group_totals.items()
    }
    with (args.output / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {
        "sequence_count": len(group_totals),
        "frames": len(records),
        "group_equal_mean": {
            method: {
                metric: float(
                    np.mean(
                        [
                            per_group[group][method][metric]
                            for group in sorted(per_group)
                        ]
                    )
                )
                for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
            }
            for method in methods
        },
        "pixel_weighted": global_metrics,
        "per_group": per_group,
        "drift_flags": int(drift_flags.sum()),
        "raw_scale_quantiles": {
            str(q): float(np.quantile(raw_scales, q))
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
        "smooth_scale_quantiles": {
            str(q): float(np.quantile(smoothed_scales, q))
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(result["group_equal_mean"], ensure_ascii=False, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
