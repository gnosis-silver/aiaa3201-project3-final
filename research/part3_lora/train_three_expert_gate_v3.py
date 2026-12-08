"""Train the Base / center-aligned / raw-LoRA three-expert gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gate_features import FEATURE_NAMES
from train_gate_v2 import group_weights


EXPERTS = ("base", "center", "raw")
MODEL_NAMES = ("logistic", "hgb", "random_forest")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_model(name: str):
    if name == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=31,
                    ),
                ),
            ]
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=150,
            max_leaf_nodes=8,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=31,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=5,
            min_samples_leaf=10,
            max_features=0.7,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=31,
        )
    raise ValueError(name)


def fit_model(
    name: str,
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
):
    model = build_model(name)
    if name == "logistic":
        model.fit(
            features,
            labels,
            model__sample_weight=weights,
        )
    else:
        model.fit(features, labels, sample_weight=weights)
    return model


def rolling_mean(values: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return np.asarray(values, dtype=np.float32)
    output = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        start = max(0, index - width + 1)
        output[index] = np.mean(values[start : index + 1])
    return output


def smooth_probabilities(
    probabilities: np.ndarray,
    groups: np.ndarray,
    window: int,
) -> np.ndarray:
    output = probabilities.copy()
    for group in sorted(np.unique(groups).tolist()):
        selected = np.flatnonzero(groups == group)
        for class_index in range(probabilities.shape[1]):
            output[selected, class_index] = rolling_mean(
                probabilities[selected, class_index],
                window,
            )
    return output


def expert_metrics(data, indices: np.ndarray, expert: str) -> dict[str, float]:
    pixels = data["pixels"][indices].astype(np.float64)
    total = max(float(pixels.sum()), 1.0)
    if expert == "base":
        absrel = data["absrel"][indices, 0]
        rmse = data["rmse"][indices, 0]
        mae = data["mae"][indices, 0]
        delta1 = data["delta1"][indices, 0]
    elif expert == "center":
        absrel = data["center_absrel"][indices]
        rmse = data["center_rmse"][indices]
        mae = data["center_mae"][indices]
        delta1 = data["center_delta1"][indices]
    elif expert == "raw":
        absrel = data["absrel"][indices, -1]
        rmse = data["rmse"][indices, -1]
        mae = data["mae"][indices, -1]
        delta1 = data["delta1"][indices, -1]
    else:
        raise ValueError(expert)
    return {
        "frames": int(indices.size),
        "pixels": int(pixels.sum()),
        "AbsRel": float(np.sum(absrel * pixels) / total),
        "RMSE": float(np.sqrt(np.sum(rmse**2 * pixels) / total)),
        "MAE": float(np.sum(mae * pixels) / total),
        "delta1": float(np.sum(delta1 * pixels) / total),
    }


def evaluate_selection(
    data,
    groups: np.ndarray,
    selected_experts: np.ndarray,
) -> dict:
    group_names = sorted(np.unique(groups).tolist())
    per_group = {}
    for group in group_names:
        indices = np.flatnonzero(groups == group)
        presence = {
            expert: int(np.sum(selected_experts[indices] == label_index))
            for label_index, expert in enumerate(EXPERTS)
        }
        class_indices = {
            "base": indices[selected_experts[indices] == 0],
            "center": indices[selected_experts[indices] == 1],
            "raw": indices[selected_experts[indices] == 2],
        }
        count_pixels = data["pixels"][indices].astype(np.float64)
        total = max(float(count_pixels.sum()), 1.0)
        values = {}
        for expert in EXPERTS:
            selected = class_indices[expert]
            if not selected.size:
                continue
            weight = data["pixels"][selected].astype(np.float64)
            if expert == "base":
                absrel = data["absrel"][selected, 0]
                rmse = data["rmse"][selected, 0]
                mae = data["mae"][selected, 0]
                delta1 = data["delta1"][selected, 0]
            elif expert == "center":
                absrel = data["center_absrel"][selected]
                rmse = data["center_rmse"][selected]
                mae = data["center_mae"][selected]
                delta1 = data["center_delta1"][selected]
            else:
                absrel = data["absrel"][selected, -1]
                rmse = data["rmse"][selected, -1]
                mae = data["mae"][selected, -1]
                delta1 = data["delta1"][selected, -1]
            values[expert] = {
                "frames": int(selected.size),
                "pixels": int(weight.sum()),
                "absrel_sum": float(np.sum(absrel * weight)),
                "squared_sum": float(np.sum(rmse**2 * weight)),
                "mae_sum": float(np.sum(mae * weight)),
                "delta1_sum": float(np.sum(delta1 * weight)),
            }
        for expert in EXPERTS:
            values.setdefault(
                expert,
                {
                    "frames": 0,
                    "pixels": 0,
                    "absrel_sum": 0.0,
                    "squared_sum": 0.0,
                    "mae_sum": 0.0,
                    "delta1_sum": 0.0,
                },
            )
        aggregate = {
            "frames": int(indices.size),
            "pixels": int(count_pixels.sum()),
            "AbsRel": sum(
                values[expert]["absrel_sum"] for expert in values
            ) / total,
            "RMSE": math.sqrt(
                sum(values[expert]["squared_sum"] for expert in values)
                / total
            ),
            "MAE": sum(values[expert]["mae_sum"] for expert in values)
            / total,
            "delta1": sum(
                values[expert]["delta1_sum"] for expert in values
            )
            / total,
            "selection_counts": presence,
        }
        per_group[group] = aggregate
    sequence_equal = {
        metric: float(
            np.mean([per_group[group][metric] for group in group_names])
        )
        for metric in ("AbsRel", "RMSE", "MAE", "delta1")
    }
    return {
        "sequence_equal": sequence_equal,
        "per_group": per_group,
    }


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
    domains = np.asarray(data["domains"])
    sequences = np.asarray(data["sequences"])
    frames = np.asarray(data["frames"])
    alphas = np.asarray(data["alphas"], dtype=np.float32)
    group_names = sorted(np.unique(groups).tolist())
    weights = group_weights(groups)
    labels = np.argmin(
        np.stack(
            [
                data["absrel"][:, 0],
                data["center_absrel"],
                data["absrel"][:, -1],
            ],
            axis=1,
        ),
        axis=1,
    ).astype(np.int8)

    baseline_indices = {
        "base": np.zeros(len(groups), dtype=np.int16),
        "center": np.ones(len(groups), dtype=np.int16),
        "raw": np.full(len(groups), 2, dtype=np.int16),
        "oracle": labels.astype(np.int16),
    }
    baselines = {
        name: evaluate_selection(data, groups, selected)
        for name, selected in baseline_indices.items()
    }

    candidates = {}
    for model_name in MODEL_NAMES:
        probabilities = np.zeros((len(groups), 3), dtype=np.float32)
        for group in group_names:
            validation = groups == group
            train = ~validation
            model = fit_model(
                model_name,
                features[train],
                labels[train],
                weights[train],
            )
            probabilities[validation] = model.predict_proba(
                features[validation]
            )
        for window in (1, 5, 11, 21, 31):
            smoothed = smooth_probabilities(probabilities, groups, window)
            for confidence in (0.0, 0.4, 0.5, 0.6, 0.7):
                chosen = np.argmax(smoothed, axis=1).astype(np.int16)
                confidence_value = np.max(smoothed, axis=1)
                chosen[confidence_value < confidence] = 0
                key = f"{model_name}_window{window}_conf{confidence:g}"
                candidates[key] = evaluate_selection(data, groups, chosen)

    def constraints(result):
        base = baselines["base"]["per_group"]
        per_group = result["per_group"]
        absrel = {
            group: per_group[group]["AbsRel"] - base[group]["AbsRel"]
            for group in group_names
        }
        rmse = {
            group: per_group[group]["RMSE"] - base[group]["RMSE"]
            for group in group_names
        }
        delta = {
            group: per_group[group]["delta1"] - base[group]["delta1"]
            for group in group_names
        }
        return {
            "absrel_changes_pp": {
                key: value * 100.0 for key, value in absrel.items()
            },
            "rmse_changes_m": rmse,
            "delta1_changes_pp": {
                key: value * 100.0 for key, value in delta.items()
            },
            "no_group_absrel_degradation_above_0_25pp": bool(
                max(absrel.values()) <= 0.0025
            ),
            "no_group_rmse_degradation_above_0_005m": bool(
                max(rmse.values()) <= 0.005
            ),
            "no_group_delta1_degradation_above_1pp": bool(
                min(delta.values()) >= -0.01
            ),
        }

    for result in candidates.values():
        result["constraints_vs_base"] = constraints(result)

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
        reason = "best OOF AbsRel among candidates passing all group constraints"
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
        reason = "no candidate passed all group constraints"

    selected_model_name = selected_name.split("_window", 1)[0]
    selected_window = int(
        selected_name.split("_window", 1)[1].split("_", 1)[0]
    )
    selected_confidence = float(
        selected_name.split("_conf", 1)[1]
    )
    final_model = fit_model(
        selected_model_name,
        features,
        labels,
        weights,
    )
    joblib.dump(
        {
            "version": "lora-three-expert-gate-v3",
            "kind": "three_expert_classifier",
            "model": final_model,
            "model_name": selected_model_name,
            "feature_names": list(FEATURE_NAMES),
            "feature_indices": list(range(len(FEATURE_NAMES))),
            "experts": list(EXPERTS),
            "window": selected_window,
            "confidence_threshold": selected_confidence,
            "training_groups": group_names,
            "training_domains": sorted(np.unique(domains).tolist()),
            "training_frames": len(features),
            "class_counts": {
                expert: int(np.sum(labels == index))
                for index, expert in enumerate(EXPERTS)
            },
            "gt_used_at_inference": False,
            "sklearn_version": sklearn.__version__,
        },
        args.output / "gate_model.joblib",
    )
    with (args.output / "oof_predictions.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "group",
                "domain",
                "sequence",
                "frame",
                "label_expert",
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
                    "label_expert": EXPERTS[int(labels[index])],
                }
            )
    summary = {
        "version": "lora-three-expert-gate-v3",
        "frames": len(groups),
        "groups": group_names,
        "expert_order": list(EXPERTS),
        "class_counts": {
            expert: int(np.sum(labels == index))
            for index, expert in enumerate(EXPERTS)
        },
        "baselines": baselines,
        "candidates": candidates,
        "selected_variant": selected_name,
        "selection_reason": reason,
        "selected": selected_result,
        "sklearn_version": sklearn.__version__,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_variant": selected_name,
                "selection_reason": reason,
                "baselines": {
                    name: result["sequence_equal"]
                    for name, result in baselines.items()
                },
                "selected": selected_result,
            },
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
