"""Compare runtime-only estimators for the LoRA/base scale offset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import UniDepthRGBDDataset
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


def robust_median(values: np.ndarray) -> float:
    return float(np.median(values))


def trimmed_mean(values: np.ndarray, fraction: float = 0.1) -> float:
    values = np.sort(values)
    trim = int(len(values) * fraction)
    if trim:
        values = values[trim:-trim]
    return float(np.mean(values))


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


def empty_accumulator():
    return {
        "pixels": 0.0,
        "absrel": 0.0,
        "squared": 0.0,
        "absolute": 0.0,
        "delta1": 0.0,
        "signed": 0.0,
    }


def accumulate(accumulator, values):
    pixels = float(values["pixels"])
    accumulator["pixels"] += pixels
    accumulator["absrel"] += values["AbsRel"] * pixels
    accumulator["squared"] += values["RMSE"] ** 2 * pixels
    accumulator["absolute"] += values["MAE"] * pixels
    accumulator["delta1"] += values["delta1"] * pixels
    accumulator["signed"] += values["signed_bias"] * pixels


def finish(accumulator):
    pixels = max(accumulator["pixels"], 1.0)
    return {
        "pixels": int(accumulator["pixels"]),
        "AbsRel": accumulator["absrel"] / pixels,
        "RMSE": math.sqrt(accumulator["squared"] / pixels),
        "MAE": accumulator["absolute"] / pixels,
        "delta1": accumulator["delta1"] / pixels,
        "signed_bias": accumulator["signed"] / pixels,
    }


def scale_estimates(
    base: np.ndarray,
    lora: np.ndarray,
    base_confidence: np.ndarray,
    lora_confidence: np.ndarray,
) -> dict[str, float]:
    valid = (
        np.isfinite(base)
        & np.isfinite(lora)
        & np.isfinite(base_confidence)
        & np.isfinite(lora_confidence)
        & (base > 0.001)
        & (lora > 0.001)
    )
    delta = np.log(
        np.maximum(lora, 0.001) / np.maximum(base, 0.001)
    )
    values = delta[valid]
    h, w = base.shape
    yy, xx = np.indices(base.shape)
    center = (
        (yy >= h // 4)
        & (yy < 3 * h // 4)
        & (xx >= w // 4)
        & (xx < 3 * w // 4)
        & valid
    )
    grad_y, grad_x = np.gradient(np.log(np.maximum(base, 0.001)))
    grad = np.hypot(grad_x, grad_y)
    low_gradient = valid & (grad <= np.quantile(grad[valid], 0.6))
    high_confidence = valid & (base_confidence >= np.median(base_confidence[valid]))
    high_both = (
        high_confidence
        & (lora_confidence >= np.median(lora_confidence[valid]))
    )
    confidence_weights = base_confidence[valid]
    confidence_weights = np.clip(
        confidence_weights,
        0.0,
        np.quantile(confidence_weights, 0.95),
    )
    confidence_weights = confidence_weights / max(confidence_weights.sum(), 1e-8)
    return {
        "median_all": robust_median(values),
        "trimmed_mean": trimmed_mean(values),
        "center_median": robust_median(delta[center]),
        "low_gradient_median": robust_median(delta[low_gradient]),
        "high_confidence_median": robust_median(delta[high_confidence]),
        "high_confidence_low_gradient_median": robust_median(
            delta[high_both & low_gradient]
        ),
        "confidence_weighted_mean": float(np.sum(values * confidence_weights)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--blend", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    groups_wanted = {
        group.strip() for group in args.groups.split(",") if group.strip()
    }
    dataset = UniDepthRGBDDataset(args.data)
    indices = [
        index
        for index, group in enumerate(dataset.groups)
        if group in groups_wanted
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    adapter = torch.load(args.adapter, map_location="cpu", weights_only=False)
    config = adapter["config"]
    model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    inject_lora(
        model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config["dropout"]),
        last_blocks=int(config["last_blocks"]),
    )
    load_lora_state_dict(model, adapter["lora"])
    set_eval_mode(model)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    base_predictions = []
    lora_predictions = []
    base_confidences = []
    lora_confidences = []
    truths = []
    groups = []
    names = []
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
        base_predictions.append(
            base_outputs["depth"].float().squeeze().cpu().numpy().astype(np.float16)
        )
        lora_predictions.append(
            lora_outputs["depth"].float().squeeze().cpu().numpy().astype(np.float16)
        )
        base_confidences.append(
            base_outputs["confidence"].float().squeeze().cpu().numpy().astype(np.float16)
        )
        lora_confidences.append(
            lora_outputs["confidence"].float().squeeze().cpu().numpy().astype(np.float16)
        )
        truths.append(batch["depth"][0].numpy().astype(np.float16))
        groups.append(batch["group"][0])
        names.append(batch["name"][0])
        if (index + 1) % 25 == 0 or index + 1 == len(indices):
            print(f"[predict] {index + 1}/{len(indices)}", flush=True)

    methods = (
        "base",
        "direct_lora",
        "median_all",
        "trimmed_mean",
        "center_median",
        "low_gradient_median",
        "high_confidence_median",
        "high_confidence_low_gradient_median",
        "confidence_weighted_mean",
    )
    totals = {method: empty_accumulator() for method in methods}
    group_totals = {
        group: {method: empty_accumulator() for method in methods}
        for group in sorted(set(groups))
    }
    rows = []
    for index, group in enumerate(groups):
        base = base_predictions[index].astype(np.float32)
        lora = lora_predictions[index].astype(np.float32)
        base_confidence = base_confidences[index].astype(np.float32)
        lora_confidence = lora_confidences[index].astype(np.float32)
        truth_full = truths[index].astype(np.float32)
        truth = truth_full[45:471, 41:601]
        runtime_valid = (
            np.isfinite(base)
            & np.isfinite(lora)
            & (base > 0.001)
            & (lora > 0.001)
        )
        valid = (
            np.isfinite(truth)
            & (truth >= 0.001)
            & (truth <= 10.0)
            & runtime_valid[45:471, 41:601]
        )
        estimates = scale_estimates(
            base,
            lora,
            base_confidence,
            lora_confidence,
        )
        outputs = {"base": base, "direct_lora": lora}
        for method, scale in estimates.items():
            aligned_log = np.log(np.maximum(lora, 0.001)) - scale
            outputs[method] = np.exp(
                np.log(np.maximum(base, 0.001))
                + args.blend
                * (
                    aligned_log
                    - np.log(np.maximum(base, 0.001))
                )
            )
            outputs[method] = np.clip(outputs[method], 0.001, 10.0)
        row = {"group": group, "name": names[index]}
        for method, prediction in outputs.items():
            values = metrics(prediction[45:471, 41:601], truth, valid)
            accumulate(totals[method], values)
            accumulate(group_totals[group][method], values)
            for key, value in values.items():
                row[f"{method}_{key}"] = value
            if method in estimates:
                row[f"{method}_scale"] = estimates[method]
        rows.append(row)
        if (index + 1) % 50 == 0 or index + 1 == len(groups):
            print(f"[evaluate] {index + 1}/{len(groups)}", flush=True)
    grouped = {
        group: {
            method: finish(accumulator)
            for method, accumulator in method_values.items()
        }
        for group, method_values in group_totals.items()
    }
    group_equal = {
        method: {
            metric: float(
                np.mean(
                    [
                        grouped[group][method][metric]
                        for group in sorted(grouped)
                    ]
                )
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1", "signed_bias")
        }
        for method in methods
    }
    with (args.output / "per_frame.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "frames": len(rows),
        "blend": args.blend,
        "group_equal_mean": group_equal,
        "pixel_weighted": {
            method: finish(accumulator)
            for method, accumulator in totals.items()
        },
        "per_group": grouped,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(group_equal, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
