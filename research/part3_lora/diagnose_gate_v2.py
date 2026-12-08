"""Evaluate temporal smoothing and conservative shrinkage for the LoRA gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gate_features import FEATURE_NAMES
from train_gate_v2 import (
    check_constraints,
    evaluate_predictions,
    feature_indices,
    fit_model,
    group_weights,
    risk_adjusted_targets,
)


def rolling_median(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return np.asarray(values, dtype=np.float32)
    if width % 2 == 0:
        raise ValueError("Median window must be odd")
    radius = width // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1).astype(np.float32)


def oof_predictions(
    model_name: str,
    features: np.ndarray,
    alphas: np.ndarray,
    absrel: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    model_features = features[:, feature_indices(model_name)]
    if model_name == "hgb_risk_0005":
        fit_targets = risk_adjusted_targets(absrel, alphas, 0.005)
    else:
        fit_targets = targets
    output = np.zeros(len(targets), dtype=np.float32)
    for group in sorted(np.unique(groups).tolist()):
        validation = groups == group
        train = ~validation
        model = fit_model(
            model_name,
            model_features[train],
            alphas[fit_targets[train]],
            weights[train],
        )
        output[validation] = np.clip(
            model.predict(model_features[validation]),
            0.0,
            1.0,
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    data = np.load(args.data, allow_pickle=False)
    features = np.asarray(data["features"], dtype=np.float32)
    targets = np.asarray(data["targets"], dtype=np.int16)
    groups = np.asarray(data["groups"])
    pixels = np.asarray(data["pixels"], dtype=np.int64)
    alphas = np.asarray(data["alphas"], dtype=np.float32)
    absrel = np.asarray(data["absrel"], dtype=np.float32)
    rmse = np.asarray(data["rmse"], dtype=np.float32)
    mae = np.asarray(data["mae"], dtype=np.float32)
    delta1 = np.asarray(data["delta1"], dtype=np.float32)
    weights = group_weights(groups)
    group_names = sorted(np.unique(groups).tolist())
    base_eval = evaluate_predictions(
        np.zeros(len(targets), dtype=np.int16),
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )
    raw_lora_eval = evaluate_predictions(
        np.full(len(targets), len(alphas) - 1, dtype=np.int16),
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )
    oracle_eval = evaluate_predictions(
        targets,
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )
    model_names = ("hgb_abs", "hgb_risk_0005", "ridge_scale")
    results = {}
    for model_name in model_names:
        raw_alpha = oof_predictions(
            model_name,
            features,
            alphas,
            absrel,
            targets,
            groups,
            weights,
        )
        variants = {}
        for width in (1, 5, 11, 31, 101):
            for shrink in (0.5, 0.75, 1.0):
                smoothed = raw_alpha.copy()
                if width > 1:
                    for group in group_names:
                        selected = groups == group
                        smoothed[selected] = rolling_median(
                            raw_alpha[selected],
                            width,
                        )
                adjusted = np.clip(smoothed * shrink, 0.0, 1.0)
                indices = np.argmin(
                    np.abs(adjusted[:, None] - alphas[None, :]),
                    axis=1,
                ).astype(np.int16)
                evaluation = evaluate_predictions(
                    indices,
                    groups,
                    pixels,
                    absrel,
                    rmse,
                    mae,
                    delta1,
                )
                constraints = check_constraints(evaluation, base_eval)
                key = f"window{width}_shrink{shrink:g}"
                variants[key] = {
                    **evaluation,
                    "constraints_vs_base": constraints,
                    "mean_alpha": float(np.mean(alphas[indices])),
                    "mean_alpha_by_group": {
                        group: float(
                            np.mean(alphas[indices[groups == group]])
                        )
                        for group in group_names
                    },
                }
        results[model_name] = variants

    flattened = [
        (model_name, variant_name, result)
        for model_name, variants in results.items()
        for variant_name, result in variants.items()
    ]

    def passes(result):
        constraints = result["constraints_vs_base"]
        return (
            constraints["no_group_absrel_degradation_above_0_25pp"]
            and constraints["no_group_rmse_degradation_above_0_005m"]
            and constraints["no_group_delta1_degradation_above_1pp"]
        )

    eligible = [item for item in flattened if passes(item[2])]
    if eligible:
        selected_model, selected_variant, selected_result = min(
            eligible,
            key=lambda item: item[2]["sequence_equal"]["AbsRel"],
        )
        selection_reason = (
            "best smoothed OOF AbsRel among variants passing all constraints"
        )
    else:
        selected_model, selected_variant, selected_result = min(
            flattened,
            key=lambda item: (
                item[2]["sequence_equal"]["AbsRel"]
                + max(
                    item[2]["constraints_vs_base"][
                        "absrel_changes_pp"
                    ].values()
                )
                / 100.0
            ),
        )
        selection_reason = "no smoothed candidate passed every constraint"

    summary = {
        "frames": len(targets),
        "groups": group_names,
        "baselines": {
            "base": base_eval,
            "raw_lora": raw_lora_eval,
            "oracle": oracle_eval,
        },
        "candidates": results,
        "selected": {
            "model": selected_model,
            "variant": selected_variant,
            "reason": selection_reason,
            "metrics": selected_result,
        },
    }
    (args.output / "smoothing_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected": summary["selected"],
                "baselines": {
                    name: value["sequence_equal"]
                    for name, value in summary["baselines"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
