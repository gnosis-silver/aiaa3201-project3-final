"""Diagnose a safer classifier gate: Base versus raw LoRA improvement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from gate_features import FEATURE_NAMES
from train_gate_v2 import (
    check_constraints,
    evaluate_predictions,
    group_weights,
)


def rolling_mean(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return np.asarray(values, dtype=np.float32)
    radius = width // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.mean(windows, axis=1).astype(np.float32)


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
    groups = np.asarray(data["groups"])
    pixels = np.asarray(data["pixels"], dtype=np.int64)
    alphas = np.asarray(data["alphas"], dtype=np.float32)
    absrel = np.asarray(data["absrel"], dtype=np.float32)
    rmse = np.asarray(data["rmse"], dtype=np.float32)
    mae = np.asarray(data["mae"], dtype=np.float32)
    delta1 = np.asarray(data["delta1"], dtype=np.float32)
    group_names = sorted(np.unique(groups).tolist())
    weights = group_weights(groups)
    labels = (absrel[:, -1] < absrel[:, 0]).astype(np.int8)
    probability = np.zeros(len(groups), dtype=np.float32)
    for group in group_names:
        validation = groups == group
        train = ~validation
        model = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=180,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=23,
        )
        model.fit(
            features[train],
            labels[train],
            sample_weight=weights[train],
        )
        probability[validation] = model.predict_proba(
            features[validation]
        )[:, 1]

    base_eval = evaluate_predictions(
        np.zeros(len(groups), dtype=np.int16),
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )
    candidates = {}
    for width in (1, 5, 11, 31, 101):
        smoothed = probability.copy()
        if width > 1:
            for group in group_names:
                selected = groups == group
                smoothed[selected] = rolling_mean(
                    probability[selected],
                    width,
                )
        for threshold in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            for high_alpha in (0.5, 0.75, 1.0):
                alpha = np.where(
                    smoothed >= threshold,
                    high_alpha,
                    0.0,
                )
                indices = np.argmin(
                    np.abs(alpha[:, None] - alphas[None, :]),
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
                key = (
                    f"window{width}_threshold{threshold:g}_"
                    f"high{high_alpha:g}"
                )
                candidates[key] = {
                    **evaluation,
                    "constraints_vs_base": check_constraints(
                        evaluation,
                        base_eval,
                    ),
                    "mean_alpha": float(np.mean(alphas[indices])),
                    "mean_alpha_by_group": {
                        group: float(
                            np.mean(alphas[indices[groups == group]])
                        )
                        for group in group_names
                    },
                }

    def passes(result):
        c = result["constraints_vs_base"]
        return (
            c["no_group_absrel_degradation_above_0_25pp"]
            and c["no_group_rmse_degradation_above_0_005m"]
            and c["no_group_delta1_degradation_above_1pp"]
        )

    eligible = [
        (name, result)
        for name, result in candidates.items()
        if passes(result)
    ]
    if eligible:
        selected_name, selected_result = min(
            eligible,
            key=lambda item: item[1]["sequence_equal"]["AbsRel"],
        )
        reason = "best classifier threshold passing every group constraint"
    else:
        selected_name, selected_result = min(
            candidates.items(),
            key=lambda item: (
                item[1]["sequence_equal"]["AbsRel"]
                + max(
                    item[1]["constraints_vs_base"][
                        "absrel_changes_pp"
                    ].values()
                )
                / 100.0
            ),
        )
        reason = "no classifier threshold passed every group constraint"

    summary = {
        "groups": group_names,
        "positive_count": int(labels.sum()),
        "negative_count": int(len(labels) - labels.sum()),
        "base": base_eval,
        "candidates": candidates,
        "selected": {
            "variant": selected_name,
            "reason": reason,
            "metrics": selected_result,
        },
    }
    (args.output / "classifier_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "positive_count": summary["positive_count"],
                "negative_count": summary["negative_count"],
                "selected": summary["selected"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
