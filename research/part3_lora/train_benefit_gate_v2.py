"""Train, validate, and freeze the causal Base/LoRA benefit gate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from gate_features import FEATURE_NAMES
from train_gate_v2 import (
    check_constraints,
    evaluate_predictions,
    group_weights,
)


def causal_mean(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return np.asarray(values, dtype=np.float32)
    output = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        start = max(0, index - width + 1)
        output[index] = float(np.mean(values[start : index + 1]))
    return output


def fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=180,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=23,
    )
    model.fit(features, labels, sample_weight=weights)
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    data = np.load(args.data, allow_pickle=False)
    features = np.asarray(data["features"], dtype=np.float32)
    groups = np.asarray(data["groups"])
    domains = np.asarray(data["domains"])
    sequences = np.asarray(data["sequences"])
    frames = np.asarray(data["frames"])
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
        model = fit_classifier(
            features[train],
            labels[train],
            weights[train],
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
    raw_lora_eval = evaluate_predictions(
        np.full(len(groups), len(alphas) - 1, dtype=np.int16),
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )
    oracle_eval = evaluate_predictions(
        np.asarray(data["targets"], dtype=np.int16),
        groups,
        pixels,
        absrel,
        rmse,
        mae,
        delta1,
    )

    candidates = {}
    for window in (5, 11, 21, 31, 51):
        smoothed = probability.copy()
        for group in group_names:
            selected = groups == group
            smoothed[selected] = causal_mean(
                probability[selected],
                window,
            )
        for threshold in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
            for high_alpha in (0.25, 0.5, 0.75, 1.0):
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
                    f"window{window}_threshold{threshold:g}_"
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
                    "frozen_config": {
                        "window": window,
                        "probability_threshold": threshold,
                        "high_alpha": high_alpha,
                    },
                }

    def passes(result):
        constraints = result["constraints_vs_base"]
        return (
            constraints["no_group_absrel_degradation_above_0_25pp"]
            and constraints["no_group_rmse_degradation_above_0_005m"]
            and constraints["no_group_delta1_degradation_above_1pp"]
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
        selection_reason = (
            "best causal OOF AbsRel among variants passing every constraint"
        )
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
        selection_reason = "no causal candidate passed every constraint"

    selected_config = selected_result["frozen_config"]
    final_model = fit_classifier(features, labels, weights)
    payload = {
        "version": "lora-benefit-gate-v2",
        "kind": "lora_benefit_classifier",
        "model": final_model,
        "feature_names": list(FEATURE_NAMES),
        "feature_indices": list(range(len(FEATURE_NAMES))),
        "probability_threshold": selected_config["probability_threshold"],
        "high_alpha": selected_config["high_alpha"],
        "window": selected_config["window"],
        "training_groups": group_names,
        "training_domains": sorted(np.unique(domains).tolist()),
        "training_frames": len(features),
        "positive_label": "raw LoRA AbsRel lower than Base AbsRel",
        "sample_weighting": "inverse group frequency, normalized to mean 1",
        "gt_used_at_inference": False,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(payload, args.output / "gate_model.joblib")

    per_frame_path = args.output / "oof_predictions.csv"
    with per_frame_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "group",
                "domain",
                "sequence",
                "frame",
                "probability",
            ),
        )
        writer.writeheader()
        for index in range(len(groups)):
            writer.writerow(
                {
                    "group": groups[index],
                    "domain": domains[index],
                    "sequence": sequences[index],
                    "frame": int(frames[index]),
                    "probability": float(probability[index]),
                }
            )
    summary = {
        "version": "lora-benefit-gate-v2",
        "frames": len(groups),
        "groups": group_names,
        "positive_count": int(labels.sum()),
        "negative_count": int(len(labels) - labels.sum()),
        "baselines": {
            "base": base_eval,
            "raw_lora": raw_lora_eval,
            "oracle": oracle_eval,
        },
        "candidates": candidates,
        "selected_variant": selected_name,
        "selection_reason": selection_reason,
        "selected": selected_result,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_variant": selected_name,
                "selection_reason": selection_reason,
                "selected": selected_result,
                "baselines": {
                    name: result["sequence_equal"]
                    for name, result in summary["baselines"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
