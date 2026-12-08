"""Fit a feature-conditioned blend gate between base and LoRA depth."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch.utils.data import DataLoader, Subset

from dataset import IMAGENET_MEAN, IMAGENET_STD, UniDepthRGBDDataset
from lora_utils import (
    inject_lora,
    load_lora_state_dict,
    set_eval_mode,
    set_lora_enabled,
)


BLEND_VALUES = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)


def extract_features(
    base: np.ndarray,
    lora: np.ndarray,
    normalized_image: torch.Tensor,
) -> np.ndarray:
    base = np.clip(base, 0.001, 10.0)
    lora = np.clip(lora, 0.001, 10.0)
    quantiles = np.quantile(base, [0.1, 0.25, 0.5, 0.75, 0.9])
    log_depth = np.log(base)
    height, width = base.shape
    grad_y, grad_x = np.gradient(log_depth)
    grad = np.minimum(np.hypot(grad_x, grad_y), 2.0)
    center = log_depth[
        height // 4 : 3 * height // 4,
        width // 4 : 3 * width // 4,
    ]
    border = np.concatenate(
        [
            log_depth[: height // 4].ravel(),
            log_depth[3 * height // 4 :].ravel(),
            log_depth[height // 4 : 3 * height // 4, : width // 4].ravel(),
            log_depth[height // 4 : 3 * height // 4, 3 * width // 4 :].ravel(),
        ]
    )
    correction = (lora - base) / base
    near = base < 2.0
    middle = (base >= 2.0) & (base < 4.0)
    far = base >= 4.0
    rgb = (
        normalized_image.cpu().numpy()
        * IMAGENET_STD.numpy()
        + IMAGENET_MEAN.numpy()
    ).transpose(1, 2, 0)
    rgb = np.clip(rgb, 0.0, 1.0)
    gray = rgb @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    rgb_gy, rgb_gx = np.gradient(gray)
    rgb_grad = np.hypot(rgb_gx, rgb_gy)
    values = [
        np.log(quantiles[0]),
        np.log(quantiles[2]),
        np.log(quantiles[4]),
        np.log(quantiles[3] / quantiles[1]),
        np.mean(near),
        np.mean(far),
        np.median(log_depth[height // 2 :]) - np.median(log_depth[: height // 2]),
        np.median(log_depth[:, width // 2 :]) - np.median(log_depth[:, : width // 2]),
        np.median(center) - np.median(border),
        grad.mean(),
        np.quantile(grad, 0.9),
        np.mean(grad > 0.04),
        np.median(correction),
        np.quantile(np.abs(correction), 0.9),
        np.mean(np.abs(correction) > 0.05),
        np.mean(correction[near]) if near.any() else 0.0,
        np.mean(correction[middle]) if middle.any() else 0.0,
        np.mean(correction[far]) if far.any() else 0.0,
        np.mean(np.abs(correction[near])) if near.any() else 0.0,
        np.mean(np.abs(correction[middle])) if middle.any() else 0.0,
        np.mean(np.abs(correction[far])) if far.any() else 0.0,
        gray.mean(),
        gray.std(),
        np.mean(gray > 0.95),
        np.mean(gray < 0.05),
        rgb_grad.mean(),
        np.quantile(rgb_grad, 0.9),
    ]
    result = np.asarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite gate feature")
    return result


def metrics_for_frame(
    base: np.ndarray,
    lora: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    absrel = []
    rmse = []
    delta1 = []
    for blend in BLEND_VALUES:
        prediction = np.clip(
            base + blend * (lora - base),
            0.001,
            10.0,
        )
        pred = prediction[valid]
        target = truth[valid]
        error = pred - target
        relative = np.abs(error) / target
        ratio = np.maximum(pred / target, target / pred)
        absrel.append(float(relative.mean()))
        rmse.append(float(np.sqrt(np.mean(error**2))))
        delta1.append(float(np.mean(ratio < 1.25)))
    return tuple(np.asarray(values, dtype=np.float32) for values in (absrel, rmse, delta1))


def choose_target(absrel: np.ndarray, tolerance: float = 0.001) -> int:
    best = float(absrel.min())
    eligible = np.flatnonzero(absrel <= best + tolerance)
    return int(eligible[0])


def model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.04,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=13,
    )


def aggregate(
    indices: np.ndarray,
    selected_blend: np.ndarray,
    absrel: np.ndarray,
    rmse: np.ndarray,
    delta1: np.ndarray,
) -> dict[str, float]:
    return {
        "frames": int(len(indices)),
        "AbsRel": float(np.mean(absrel[indices, selected_blend[indices]])),
        "RMSE": float(np.mean(rmse[indices, selected_blend[indices]])),
        "delta1": float(np.mean(delta1[indices, selected_blend[indices]])),
        "mean_blend": float(np.mean(BLEND_VALUES[selected_blend[indices]])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unidepth-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(args.unidepth_repo))
    from unidepth.models import UniDepthV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = UniDepthRGBDDataset(args.data)
    adapter = torch.load(args.adapter, map_location="cpu", weights_only=False)
    config = adapter["config"]
    base_model = UniDepthV2.from_pretrained(str(args.checkpoint)).to(device)
    inject_lora(
        base_model,
        rank=int(config["rank"]),
        alpha=float(config["alpha"]),
        dropout=float(config["dropout"]),
        last_blocks=int(config["last_blocks"]),
    )
    load_lora_state_dict(base_model, adapter["lora"])
    set_eval_mode(base_model)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    feature_rows = []
    absrel_rows = []
    rmse_rows = []
    delta1_rows = []
    targets = []
    for index, batch in enumerate(loader):
        image = batch["image"].to(device)
        truth = batch["depth"][0].numpy()
        valid = batch["valid"][0].numpy()
        with torch.inference_mode():
            set_lora_enabled(base_model, False)
            _, base_outputs = base_model.encode_decode(
                {"image": image},
                image_metas=[],
            )
            set_lora_enabled(base_model, True)
            _, lora_outputs = base_model.encode_decode(
                {"image": image},
                image_metas=[],
            )
        base = base_outputs["depth"].float().squeeze().cpu().numpy()
        lora = lora_outputs["depth"].float().squeeze().cpu().numpy()
        feature_rows.append(
            extract_features(base, lora, batch["image"][0])
        )
        absrel, rmse, delta1 = metrics_for_frame(
            base,
            lora,
            truth,
            valid,
        )
        absrel_rows.append(absrel)
        rmse_rows.append(rmse)
        delta1_rows.append(delta1)
        targets.append(choose_target(absrel))
        if (index + 1) % 50 == 0 or index + 1 == len(dataset):
            print(f"[gate-data] {index + 1}/{len(dataset)}", flush=True)
    features = np.asarray(feature_rows, dtype=np.float32)
    absrel = np.asarray(absrel_rows, dtype=np.float32)
    rmse = np.asarray(rmse_rows, dtype=np.float32)
    delta1 = np.asarray(delta1_rows, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    groups = np.asarray(dataset.groups)
    group_names = sorted(set(groups.tolist()))
    oof = np.zeros(len(dataset), dtype=np.int64)
    for group in group_names:
        validation = groups == group
        train = ~validation
        regressor = model()
        regressor.fit(features[train], BLEND_VALUES[targets[train]])
        prediction = np.clip(regressor.predict(features[validation]), 0.0, 1.0)
        oof[validation] = np.argmin(
            np.abs(prediction[:, None] - BLEND_VALUES[None, :]),
            axis=1,
        )
    report = {
        "feature_count": int(features.shape[1]),
        "target_counts": {
            str(float(BLEND_VALUES[index])): int(count)
            for index, count in enumerate(np.bincount(targets, minlength=5))
        },
        "per_group": {},
    }
    for group in group_names:
        indices = np.flatnonzero(groups == group)
        report["per_group"][group] = {
            "base": aggregate(indices, np.zeros_like(oof), absrel, rmse, delta1),
            "lora": aggregate(indices, np.full_like(oof, 4), absrel, rmse, delta1),
            "gate": aggregate(indices, oof, absrel, rmse, delta1),
            "oracle": aggregate(indices, targets, absrel, rmse, delta1),
        }
    global_summary = {}
    for method, blends in (
        ("base", np.zeros_like(oof)),
        ("lora", np.full_like(oof, 4)),
        ("gate", oof),
        ("oracle", targets),
    ):
        global_summary[method] = {
            metric: float(
                np.mean(
                    [
                        report["per_group"][group][method][metric]
                        for group in group_names
                    ]
                )
            )
            for metric in ("AbsRel", "RMSE", "delta1", "mean_blend")
        }
    final = model()
    final.fit(features, BLEND_VALUES[targets])
    joblib.dump(
        {
            "model": final,
            "blend_values": BLEND_VALUES,
            "feature_count": int(features.shape[1]),
        },
        args.output / "gate_model.joblib",
    )
    np.savez_compressed(
        args.output / "gate_data.npz",
        features=features,
        groups=groups,
        names=np.asarray(dataset.names),
        targets=targets,
        oof_blend=oof,
        absrel=absrel,
        rmse=rmse,
        delta1=delta1,
    )
    result = {
        "adapter": str(args.adapter),
        "groups": group_names,
        "global": global_summary,
        "per_group": report["per_group"],
        "target_counts": report["target_counts"],
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result["global"], ensure_ascii=False, indent=2))
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
