"""Train an embedding/OOD/risk-lower-bound gate on development groups."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from gate_features import FEATURE_NAMES
from train_gate_v2 import group_weights


EXPERTS = ("base", "center", "raw")
QUANTILES = (0.10, 0.25)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def expert_arrays(data, expert: str):
    if expert == "base":
        return (
            data["absrel"][:, 0],
            data["rmse"][:, 0],
            data["mae"][:, 0],
            data["delta1"][:, 0],
        )
    if expert == "center":
        return (
            data["center_absrel"],
            data["center_rmse"],
            data["center_mae"],
            data["center_delta1"],
        )
    if expert == "raw":
        return (
            data["absrel"][:, -1],
            data["rmse"][:, -1],
            data["mae"][:, -1],
            data["delta1"][:, -1],
        )
    raise ValueError(expert)


def evaluate_selection(data, groups: np.ndarray, selected: np.ndarray) -> dict:
    group_names = sorted(np.unique(groups).tolist())
    per_group = {}
    for group in group_names:
        indices = np.flatnonzero(groups == group)
        weight = data["pixels"][indices].astype(np.float64)
        total = max(float(weight.sum()), 1.0)
        absrel_sum = squared_sum = mae_sum = delta_sum = 0.0
        counts = {}
        for class_index, expert in enumerate(EXPERTS):
            chosen = selected[indices] == class_index
            counts[expert] = int(chosen.sum())
            if not chosen.any():
                continue
            frame_indices = indices[chosen]
            selected_weight = data["pixels"][frame_indices].astype(np.float64)
            absrel, rmse, mae, delta1 = expert_arrays(data, expert)
            absrel_sum += float(np.sum(absrel[frame_indices] * selected_weight))
            squared_sum += float(
                np.sum(rmse[frame_indices] ** 2 * selected_weight)
            )
            mae_sum += float(np.sum(mae[frame_indices] * selected_weight))
            delta_sum += float(
                np.sum(delta1[frame_indices] * selected_weight)
            )
        per_group[group] = {
            "frames": int(indices.size),
            "pixels": int(weight.sum()),
            "AbsRel": absrel_sum / total,
            "RMSE": math.sqrt(squared_sum / total),
            "MAE": mae_sum / total,
            "delta1": delta_sum / total,
            "selection_counts": counts,
        }
    return {
        "sequence_equal": {
            metric: float(
                np.mean([per_group[group][metric] for group in group_names])
            )
            for metric in ("AbsRel", "RMSE", "MAE", "delta1")
        },
        "per_group": per_group,
    }


def constraints(result: dict, base: dict) -> dict:
    per_group = result["per_group"]
    base_group = base["per_group"]
    absrel = {
        group: per_group[group]["AbsRel"] - base_group[group]["AbsRel"]
        for group in per_group
    }
    rmse = {
        group: per_group[group]["RMSE"] - base_group[group]["RMSE"]
        for group in per_group
    }
    delta = {
        group: per_group[group]["delta1"] - base_group[group]["delta1"]
        for group in per_group
    }
    return {
        "absrel_changes_pp": {
            group: value * 100.0 for group, value in absrel.items()
        },
        "rmse_changes_m": rmse,
        "delta1_changes_pp": {
            group: value * 100.0 for group, value in delta.items()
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


def smooth(values: np.ndarray, groups: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    output = values.copy()
    for group in sorted(np.unique(groups).tolist()):
        selected = np.flatnonzero(groups == group)
        for local_index, global_index in enumerate(selected):
            start = max(0, local_index - window + 1)
            output[global_index] = float(
                np.mean(values[selected[start : local_index + 1]])
            )
    return output


def build_regressor(quantile: float):
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        learning_rate=0.035,
        max_iter=160,
        max_leaf_nodes=8,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=41,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pca-dim", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    data = np.load(args.data, allow_pickle=False)
    embeddings = np.load(args.embeddings, allow_pickle=False).astype(
        np.float32
    )
    statistics = np.asarray(data["features"], dtype=np.float32)
    groups = np.asarray(data["groups"])
    domains = np.asarray(data["domains"])
    if embeddings.shape[0] != len(groups):
        raise RuntimeError("Embedding and sample counts differ")
    weights = group_weights(groups)
    base_absrel = np.asarray(data["absrel"][:, 0], dtype=np.float32)
    raw_gain = base_absrel - np.asarray(data["absrel"][:, -1])
    center_gain = base_absrel - np.asarray(data["center_absrel"])
    group_names = sorted(np.unique(groups).tolist())

    lower = {
        name: {
            "raw": np.zeros(len(groups), dtype=np.float32),
            "center": np.zeros(len(groups), dtype=np.float32),
        }
        for name in (f"q{int(q * 100)}" for q in QUANTILES)
    }
    ood_ratio = np.zeros(len(groups), dtype=np.float32)
    fold_thresholds = []

    for group in group_names:
        validation = groups == group
        train = ~validation
        scaler = StandardScaler().fit(embeddings[train])
        train_embedding = scaler.transform(embeddings[train])
        validation_embedding = scaler.transform(embeddings[validation])
        pca = PCA(
            n_components=min(args.pca_dim, len(train_embedding) - 1),
            whiten=True,
            random_state=41,
        ).fit(train_embedding)
        train_visual = pca.transform(train_embedding)
        validation_visual = pca.transform(validation_embedding)
        train_features = np.concatenate(
            (statistics[train], train_visual),
            axis=1,
        )
        validation_features = np.concatenate(
            (statistics[validation], validation_visual),
            axis=1,
        )
        neighbors = NearestNeighbors(n_neighbors=6).fit(train_visual)
        train_distances, _ = neighbors.kneighbors(train_visual)
        train_ood = train_distances[:, 1:].mean(axis=1)
        threshold = float(np.quantile(train_ood, 0.99))
        fold_thresholds.append(threshold)
        validation_distances, _ = neighbors.kneighbors(validation_visual)
        validation_ood = validation_distances.mean(axis=1)
        ood_ratio[validation] = validation_ood / max(threshold, 1e-8)

        for quantile in QUANTILES:
            key = f"q{int(quantile * 100)}"
            for expert, target in (
                ("raw", raw_gain),
                ("center", center_gain),
            ):
                model = build_regressor(quantile)
                model.fit(
                    train_features,
                    target[train],
                    sample_weight=weights[train],
                )
                lower[key][expert][validation] = model.predict(
                    validation_features
                )

    base_eval = evaluate_selection(
        data,
        groups,
        np.zeros(len(groups), dtype=np.int16),
    )
    center_eval = evaluate_selection(
        data,
        groups,
        np.ones(len(groups), dtype=np.int16),
    )
    raw_eval = evaluate_selection(
        data,
        groups,
        np.full(len(groups), 2, dtype=np.int16),
    )
    candidates = {}
    for quantile_key, gains in lower.items():
        for window in (1, 11, 21, 51):
            center_score = smooth(gains["center"], groups, window)
            raw_score = smooth(gains["raw"], groups, window)
            for margin in (-0.002, 0.0, 0.001, 0.002, 0.005):
                for ood_cut in (None, 1.0, 1.1, 1.25):
                    selected = np.zeros(len(groups), dtype=np.int16)
                    for index in range(len(groups)):
                        if ood_cut is not None and ood_ratio[index] > ood_cut:
                            selected[index] = 0
                            continue
                        if raw_score[index] > margin and raw_score[
                            index
                        ] >= center_score[index]:
                            selected[index] = 2
                        elif center_score[index] > margin:
                            selected[index] = 1
                        else:
                            selected[index] = 0
                    result = evaluate_selection(data, groups, selected)
                    result["constraints_vs_base"] = constraints(
                        result,
                        base_eval,
                    )
                    key = (
                        f"{quantile_key}_window{window}_margin{margin:g}_"
                        f"ood{ood_cut if ood_cut is not None else 'none'}"
                    )
                    candidates[key] = result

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
        def preference(item):
            name, result = item
            ood_priority = 0 if name.endswith("_ood1.0") else (
                1 if not name.endswith("_oodnone") else 2
            )
            return (
                round(result["sequence_equal"]["AbsRel"], 12),
                ood_priority,
                name,
            )

        selected_name, selected_result = min(
            eligible,
            key=preference,
        )
        reason = "best OOF AbsRel among risk-gate variants passing all constraints"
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
        reason = "no risk-gate variant passed all constraints"

    # Refit the frozen final components on all development samples.
    scaler = StandardScaler().fit(embeddings)
    scaled = scaler.transform(embeddings)
    pca = PCA(
        n_components=min(args.pca_dim, len(scaled) - 1),
        whiten=True,
        random_state=41,
    ).fit(scaled)
    visual = pca.transform(scaled)
    final_features = np.concatenate((statistics, visual), axis=1)
    neighbors = NearestNeighbors(n_neighbors=6).fit(visual)
    train_distances, _ = neighbors.kneighbors(visual)
    train_ood = train_distances[:, 1:].mean(axis=1)
    ood_threshold = float(np.quantile(train_ood, 0.99))
    regressors = {}
    for quantile in QUANTILES:
        key = f"q{int(quantile * 100)}"
        regressors[key] = {}
        for expert, target in (("raw", raw_gain), ("center", center_gain)):
            model = build_regressor(quantile)
            model.fit(
                final_features,
                target,
                sample_weight=weights,
            )
            regressors[key][expert] = model

    quantile_key = selected_name.split("_window", 1)[0]
    window = int(selected_name.split("_window", 1)[1].split("_", 1)[0])
    margin = float(selected_name.split("_margin", 1)[1].split("_", 1)[0])
    ood_text = selected_name.split("_ood", 1)[1]
    ood_cut = None if ood_text == "none" else float(ood_text)
    payload = {
        "version": "lora-visual-risk-gate-v4",
        "kind": "visual_risk_gate",
        "statistics_scaler": None,
        "embedding_scaler": scaler,
        "embedding_pca": pca,
        "nearest_neighbors": neighbors,
        "regressors": regressors,
        "quantile_key": quantile_key,
        "window": window,
        "margin": margin,
        "ood_threshold": ood_threshold,
        "ood_cut": ood_cut,
        "statistics_feature_names": list(FEATURE_NAMES),
        "embedding_dimension": int(embeddings.shape[1]),
        "pca_dimension": int(pca.n_components_),
        "training_groups": group_names,
        "training_domains": sorted(np.unique(domains).tolist()),
        "training_frames": len(groups),
        "gt_used_at_inference": False,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(payload, args.output / "gate_model.joblib")
    summary = {
        "version": "lora-visual-risk-gate-v4",
        "frames": len(groups),
        "groups": group_names,
        "baselines": {
            "base": base_eval,
            "center": center_eval,
            "raw": raw_eval,
        },
        "fold_ood_thresholds": fold_thresholds,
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
                    for name, result in summary["baselines"].items()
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
