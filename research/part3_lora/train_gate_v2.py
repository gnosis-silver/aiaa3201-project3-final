"""Train and freeze a grouped-OOF Base/LoRA scale gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gate_features import FEATURE_NAMES


MODEL_NAMES = (
    "ridge_all",
    "ridge_scale",
    "hgb_abs",
    "hgb_q025",
    "hgb_q040",
    "hgb_harm2",
    "hgb_risk_0002",
    "hgb_risk_0005",
    "random_forest",
)

SCALE_FEATURE_INDICES = (
    2,
    5,
    6,
    7,
    8,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    35,
    39,
    42,
    44,
)


def build_model(name: str):
    if name in ("ridge_all", "ridge_scale"):
        alpha = 10.0 if name == "ridge_all" else 25.0
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ]
        )
    if name in (
        "hgb_abs",
        "hgb_harm2",
        "hgb_risk_0002",
        "hgb_risk_0005",
    ):
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.035,
            max_iter=220,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=17,
        )
    if name in ("hgb_q025", "hgb_q040"):
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.25 if name == "hgb_q025" else 0.40,
            learning_rate=0.035,
            max_iter=220,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=17,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            max_depth=6,
            min_samples_leaf=8,
            max_features=0.7,
            n_jobs=-1,
            random_state=17,
        )
    raise ValueError(f"Unknown model: {name}")


def group_weights(groups: np.ndarray) -> np.ndarray:
    counts = {
        group: int(np.sum(groups == group)) for group in np.unique(groups)
    }
    weights = np.asarray(
        [1.0 / counts[group] for group in groups],
        dtype=np.float64,
    )
    return weights / weights.mean()


def fit_model(name: str, features: np.ndarray, target: np.ndarray, weights: np.ndarray):
    model = build_model(name)
    if name.startswith("ridge_"):
        model.fit(
            features,
            target,
            model__sample_weight=weights,
        )
    else:
        model.fit(features, target, sample_weight=weights)
    return model


def feature_indices(name: str) -> np.ndarray:
    if name == "ridge_scale":
        return np.asarray(SCALE_FEATURE_INDICES, dtype=np.int64)
    return np.arange(len(FEATURE_NAMES), dtype=np.int64)


def risk_adjusted_targets(
    absrel: np.ndarray,
    alphas: np.ndarray,
    penalty: float,
) -> np.ndarray:
    scores = absrel + float(penalty) * alphas[None, :]
    return np.argmin(scores, axis=1).astype(np.int16)


def aggregate(
    indices: np.ndarray,
    alpha_indices: np.ndarray,
    pixels: np.ndarray,
    absrel: np.ndarray,
    rmse: np.ndarray,
    mae: np.ndarray,
    delta1: np.ndarray,
) -> dict[str, float]:
    selected_alpha = alpha_indices[indices]
    selected_absrel = absrel[indices, selected_alpha]
    selected_rmse = rmse[indices, selected_alpha]
    selected_mae = mae[indices, selected_alpha]
    selected_delta = delta1[indices, selected_alpha]
    weight = pixels[indices].astype(np.float64)
    total = max(float(weight.sum()), 1.0)
    return {
        "frames": int(indices.size),
        "pixels": int(weight.sum()),
        "AbsRel": float(np.sum(selected_absrel * weight) / total),
        "RMSE": float(
            math.sqrt(np.sum(selected_rmse**2 * weight) / total)
        ),
        "MAE": float(np.sum(selected_mae * weight) / total),
        "delta1": float(np.sum(selected_delta * weight) / total),
    }


def evaluate_predictions(
    alpha_indices: np.ndarray,
    groups: np.ndarray,
    pixels: np.ndarray,
    absrel: np.ndarray,
    rmse: np.ndarray,
    mae: np.ndarray,
    delta1: np.ndarray,
) -> dict:
    group_names = sorted(np.unique(groups).tolist())
    per_group = {}
    for group in group_names:
        indices = np.flatnonzero(groups == group)
        per_group[group] = aggregate(
            indices,
            alpha_indices,
            pixels,
            absrel,
            rmse,
            mae,
            delta1,
        )
    sequence_equal = {
        metric: float(
            np.mean(
                [per_group[group][metric] for group in group_names]
            )
        )
        for metric in ("AbsRel", "RMSE", "MAE", "delta1")
    }
    return {
        "sequence_equal": sequence_equal,
        "per_group": per_group,
    }


def check_constraints(
    evaluation: dict,
    base_evaluation: dict,
) -> dict:
    per_group = evaluation["per_group"]
    base = base_evaluation["per_group"]
    absrel_changes = {
        group: per_group[group]["AbsRel"] - base[group]["AbsRel"]
        for group in per_group
    }
    rmse_changes = {
        group: per_group[group]["RMSE"] - base[group]["RMSE"]
        for group in per_group
    }
    delta_changes = {
        group: per_group[group]["delta1"] - base[group]["delta1"]
        for group in per_group
    }
    return {
        "absrel_changes_pp": {
            group: value * 100.0
            for group, value in absrel_changes.items()
        },
        "rmse_changes_m": rmse_changes,
        "delta1_changes_pp": {
            group: value * 100.0
            for group, value in delta_changes.items()
        },
        "no_group_absrel_degradation_above_0_25pp": bool(
            max(absrel_changes.values()) <= 0.0025
        ),
        "no_group_rmse_degradation_above_0_005m": bool(
            max(rmse_changes.values()) <= 0.005
        ),
        "no_group_delta1_degradation_above_1pp": bool(
            min(delta_changes.values()) >= -0.01
        ),
    }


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
    targets = np.asarray(data["targets"], dtype=np.int16)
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
    if features.shape != (len(targets), len(FEATURE_NAMES)):
        raise RuntimeError("Feature matrix does not match runtime schema")
    group_names = sorted(np.unique(groups).tolist())
    weights = group_weights(groups)
    base_indices = np.zeros(len(targets), dtype=np.int16)
    lora_indices = np.full(len(targets), len(alphas) - 1, dtype=np.int16)
    anchored_indices = np.full(
        len(targets),
        int(np.argmin(np.abs(alphas - 0.5))),
        dtype=np.int16,
    )
    baselines = {
        "base": evaluate_predictions(
            base_indices, groups, pixels, absrel, rmse, mae, delta1
        ),
        "raw_lora": evaluate_predictions(
            lora_indices, groups, pixels, absrel, rmse, mae, delta1
        ),
        "half_blend": evaluate_predictions(
            anchored_indices, groups, pixels, absrel, rmse, mae, delta1
        ),
        "oracle": evaluate_predictions(
            targets, groups, pixels, absrel, rmse, mae, delta1
        ),
    }

    model_results = {}
    for model_name in MODEL_NAMES:
        selected_features = feature_indices(model_name)
        model_features = features[:, selected_features]
        if model_name == "hgb_risk_0002":
            fit_targets = risk_adjusted_targets(absrel, alphas, 0.002)
        elif model_name == "hgb_risk_0005":
            fit_targets = risk_adjusted_targets(absrel, alphas, 0.005)
        else:
            fit_targets = targets
        if model_name == "hgb_harm2":
            harmful = absrel[:, -1] > absrel[:, 0]
            model_weights = weights * np.where(harmful, 2.0, 1.0)
            model_weights /= model_weights.mean()
        else:
            model_weights = weights
        oof_alpha = np.zeros(len(targets), dtype=np.float32)
        for group in group_names:
            validation = groups == group
            train = ~validation
            model = fit_model(
                model_name,
                model_features[train],
                alphas[fit_targets[train]],
                model_weights[train],
            )
            raw_prediction = np.clip(
                model.predict(model_features[validation]),
                0.0,
                1.0,
            )
            oof_alpha[validation] = raw_prediction
        oof_indices = np.argmin(
            np.abs(oof_alpha[:, None] - alphas[None, :]),
            axis=1,
        ).astype(np.int16)
        evaluation = evaluate_predictions(
            oof_indices,
            groups,
            pixels,
            absrel,
            rmse,
            mae,
            delta1,
        )
        constraints = check_constraints(
            evaluation,
            baselines["base"],
        )
        model_results[model_name] = {
            **evaluation,
            "constraints_vs_base": constraints,
            "mean_alpha": float(np.mean(alphas[oof_indices])),
            "mean_alpha_by_group": {
                group: float(
                    np.mean(alphas[oof_indices[groups == group]])
                )
                for group in group_names
            },
            "feature_count": int(selected_features.size),
            "alpha_counts": {
                f"{alpha:.2f}": int(np.sum(oof_indices == index))
                for index, alpha in enumerate(alphas)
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
        name for name in MODEL_NAMES if passes(model_results[name])
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda name: model_results[name]["sequence_equal"]["AbsRel"],
        )
        selection_reason = "best OOF AbsRel among candidates passing all group constraints"
    else:
        selected = min(
            MODEL_NAMES,
            key=lambda name: (
                model_results[name]["sequence_equal"]["AbsRel"]
                + max(
                    model_results[name]["constraints_vs_base"][
                        "absrel_changes_pp"
                    ].values()
                )
                / 100.0
            ),
        )
        selection_reason = "no candidate passed every group constraint; chose balanced fallback"

    final_model = fit_model(
        selected,
        features[:, feature_indices(selected)],
        alphas[
            (
                risk_adjusted_targets(absrel, alphas, 0.002)
                if selected == "hgb_risk_0002"
                else risk_adjusted_targets(absrel, alphas, 0.005)
                if selected == "hgb_risk_0005"
                else targets
            )
        ],
        (
            weights
            * np.where(absrel[:, -1] > absrel[:, 0], 2.0, 1.0)
            if selected == "hgb_harm2"
            else weights
        ),
    )
    if selected == "hgb_harm2":
        final_weights = weights * np.where(
            absrel[:, -1] > absrel[:, 0],
            2.0,
            1.0,
        )
        final_weights /= final_weights.mean()
        final_model = fit_model(
            selected,
            features[:, feature_indices(selected)],
            alphas[targets],
            final_weights,
        )
    payload = {
        "version": "lora-scale-gate-v2",
        "model": final_model,
        "model_name": selected,
        "feature_names": list(FEATURE_NAMES),
        "feature_indices": feature_indices(selected).tolist(),
        "alpha_grid": alphas.tolist(),
        "training_groups": group_names,
        "training_domains": sorted(np.unique(domains).tolist()),
        "training_frames": len(targets),
        "sample_weighting": "inverse group frequency, normalized to mean 1",
        "target": "per-frame minimum-AbsRel alpha in log-depth interpolation",
        "gt_used_at_inference": False,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(payload, args.output / "gate_model.joblib")

    oof_rows = []
    for method, result in model_results.items():
        for group, metrics in result["per_group"].items():
            oof_rows.append(
                {
                    "method": method,
                    "group": group,
                    "AbsRel": metrics["AbsRel"],
                    "RMSE": metrics["RMSE"],
                    "MAE": metrics["MAE"],
                    "delta1": metrics["delta1"],
                    "mean_alpha": result["mean_alpha_by_group"][group],
                }
            )
    with (args.output / "oof_group_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(oof_rows[0]))
        writer.writeheader()
        writer.writerows(oof_rows)

    result = {
        "version": "lora-scale-gate-v2",
        "data": str(args.data),
        "frames": len(targets),
        "groups": group_names,
        "target_counts": {
            f"{alpha:.2f}": int(np.sum(targets == index))
            for index, alpha in enumerate(alphas)
        },
        "baselines": baselines,
        "candidates": model_results,
        "selected_model": selected,
        "selection_reason": selection_reason,
        "feature_names": list(FEATURE_NAMES),
        "sklearn_version": sklearn.__version__,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_model": selected,
                "selection_reason": selection_reason,
                "baselines": {
                    name: value["sequence_equal"]
                    for name, value in baselines.items()
                },
                "candidate_sequence_equal": {
                    name: value["sequence_equal"]
                    for name, value in model_results.items()
                },
                "candidate_constraints": {
                    name: value["constraints_vs_base"]
                    for name, value in model_results.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
