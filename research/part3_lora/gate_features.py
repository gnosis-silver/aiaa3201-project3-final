"""Runtime-only features and interpolation for the Base/LoRA scale gate."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np


FEATURE_NAMES = (
    "base_log_p10",
    "base_log_p25",
    "base_log_median",
    "base_log_p75",
    "base_log_p90",
    "base_log_iqr",
    "base_near_fraction",
    "base_middle_fraction",
    "base_far_fraction",
    "base_center_minus_border_log",
    "base_top_bottom_log_difference",
    "base_left_right_log_difference",
    "base_depth_gradient_mean",
    "base_depth_gradient_p90",
    "base_edge_fraction",
    "lora_log_ratio_p10",
    "lora_log_ratio_median",
    "lora_log_ratio_p90",
    "lora_log_ratio_mean",
    "lora_log_ratio_std",
    "lora_abs_log_ratio_mean",
    "lora_abs_log_ratio_p90",
    "lora_fraction_abs_ratio_gt_005",
    "lora_fraction_abs_ratio_gt_010",
    "lora_center_scale",
    "lora_near_mean_ratio",
    "lora_middle_mean_ratio",
    "lora_far_mean_ratio",
    "lora_near_abs_ratio",
    "lora_middle_abs_ratio",
    "lora_far_abs_ratio",
    "rgb_gray_mean",
    "rgb_gray_std",
    "rgb_dark_fraction",
    "rgb_bright_fraction",
    "rgb_gradient_mean",
    "rgb_gradient_p90",
    "rgb_saturation_mean",
    "base_confidence_mean",
    "base_confidence_p10",
    "base_confidence_p90",
    "lora_confidence_mean",
    "lora_confidence_p10",
    "lora_confidence_p90",
    "confidence_log_ratio_median",
)


def _safe_quantile(values: np.ndarray, quantile: float) -> float:
    return float(np.quantile(values, quantile)) if values.size else 0.0


def extract_gate_features(
    base: np.ndarray,
    lora: np.ndarray,
    rgb_uint8: np.ndarray,
    base_confidence: np.ndarray | None = None,
    lora_confidence: np.ndarray | None = None,
) -> np.ndarray:
    """Extract features without ground truth or dataset identity."""
    base = np.clip(np.asarray(base, dtype=np.float32), 0.001, 10.0)
    lora = np.clip(np.asarray(lora, dtype=np.float32), 0.001, 10.0)
    valid = (
        np.isfinite(base)
        & np.isfinite(lora)
        & (base > 0.001)
        & (lora > 0.001)
    )
    log_base = np.log(base)
    log_lora = np.log(lora)
    delta = np.clip(log_lora - log_base, -0.3, 0.3)
    delta_valid = delta[valid]
    base_values = log_base[valid]
    if not delta_valid.size:
        raise RuntimeError("No runtime-valid pixels for gate features")

    height, width = base.shape
    yy, xx = np.indices(base.shape)
    center = (
        (yy >= height // 4)
        & (yy < 3 * height // 4)
        & (xx >= width // 4)
        & (xx < 3 * width // 4)
        & valid
    )
    border = (
        ((yy < height // 4) | (yy >= 3 * height // 4))
        | ((xx < width // 4) | (xx >= 3 * width // 4))
    ) & valid
    gradient_y, gradient_x = np.gradient(log_base)
    gradient = np.minimum(np.hypot(gradient_x, gradient_y), 2.0)
    gradient_values = gradient[valid]

    near = valid & (base < 2.0)
    middle = valid & (base >= 2.0) & (base < 4.0)
    far = valid & (base >= 4.0)

    rgb = np.asarray(rgb_uint8, dtype=np.float32) / 255.0
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    gray = rgb @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    gray_y, gray_x = np.gradient(gray)
    gray_gradient = np.hypot(gray_x, gray_y)
    saturation = rgb.max(axis=2) - rgb.min(axis=2)

    def confidence_stats(values: np.ndarray, prefix: str) -> list[float]:
        if values is None:
            return [0.0, 0.0, 0.0]
        values = np.asarray(values, dtype=np.float32)
        if values.shape != base.shape:
            values = np.squeeze(values)
        if values.shape != base.shape:
            return [0.0, 0.0, 0.0]
        selected = values[valid]
        if not selected.size:
            return [0.0, 0.0, 0.0]
        return [
            float(np.mean(selected)),
            _safe_quantile(selected, 0.1),
            _safe_quantile(selected, 0.9),
        ]

    base_confidence_values = (
        np.asarray(base_confidence, dtype=np.float32)
        if base_confidence is not None
        else None
    )
    lora_confidence_values = (
        np.asarray(lora_confidence, dtype=np.float32)
        if lora_confidence is not None
        else None
    )
    base_conf_stats = confidence_stats(base_confidence_values, "base")
    lora_conf_stats = confidence_stats(lora_confidence_values, "lora")
    if (
        base_confidence_values is not None
        and lora_confidence_values is not None
        and np.squeeze(base_confidence_values).shape == base.shape
        and np.squeeze(lora_confidence_values).shape == base.shape
    ):
        base_conf = np.maximum(
            np.squeeze(base_confidence_values),
            1e-6,
        )
        lora_conf = np.maximum(
            np.squeeze(lora_confidence_values),
            1e-6,
        )
        confidence_log_ratio = float(
            np.median(np.log(lora_conf[valid] / base_conf[valid]))
        )
    else:
        confidence_log_ratio = 0.0

    def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
        return float(np.mean(values[mask])) if mask.any() else 0.0

    quantiles = np.quantile(base_values, [0.1, 0.25, 0.5, 0.75, 0.9])
    values = [
        float(quantiles[0]),
        float(quantiles[1]),
        float(quantiles[2]),
        float(quantiles[3]),
        float(quantiles[4]),
        float(quantiles[3] - quantiles[1]),
        float(np.mean(base < 2.0)),
        float(np.mean((base >= 2.0) & (base < 4.0))),
        float(np.mean(base >= 4.0)),
        (
            float(np.median(log_base[center]))
            - float(np.median(log_base[border]))
            if center.any() and border.any()
            else 0.0
        ),
        (
            float(np.median(log_base[height // 2 :]))
            - float(np.median(log_base[: height // 2]))
        ),
        (
            float(np.median(log_base[:, width // 2 :]))
            - float(np.median(log_base[:, : width // 2]))
        ),
        float(np.mean(gradient_values)),
        _safe_quantile(gradient_values, 0.9),
        float(np.mean(gradient_values > 0.04)),
        _safe_quantile(delta_valid, 0.1),
        _safe_quantile(delta_valid, 0.5),
        _safe_quantile(delta_valid, 0.9),
        float(np.mean(delta_valid)),
        float(np.std(delta_valid)),
        float(np.mean(np.abs(delta_valid))),
        _safe_quantile(np.abs(delta_valid), 0.9),
        float(np.mean(np.abs(delta_valid) > 0.05)),
        float(np.mean(np.abs(delta_valid) > 0.10)),
        float(np.median(delta[center])) if center.any() else 0.0,
        masked_mean(delta, near),
        masked_mean(delta, middle),
        masked_mean(delta, far),
        masked_mean(np.abs(delta), near),
        masked_mean(np.abs(delta), middle),
        masked_mean(np.abs(delta), far),
        float(np.mean(gray)),
        float(np.std(gray)),
        float(np.mean(gray < 0.05)),
        float(np.mean(gray > 0.95)),
        float(np.mean(gray_gradient)),
        _safe_quantile(gray_gradient, 0.9),
        float(np.mean(saturation)),
        *base_conf_stats,
        *lora_conf_stats,
        confidence_log_ratio,
    ]
    result = np.asarray(values, dtype=np.float32)
    if result.size != len(FEATURE_NAMES):
        raise RuntimeError(
            f"Feature count mismatch: {result.size} != {len(FEATURE_NAMES)}"
        )
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite gate feature")
    return result


def log_interpolate_depth(
    base: np.ndarray,
    lora: np.ndarray,
    alpha: float,
) -> np.ndarray:
    base = np.clip(np.asarray(base, dtype=np.float32), 0.001, 10.0)
    lora = np.clip(np.asarray(lora, dtype=np.float32), 0.001, 10.0)
    return np.clip(
        np.exp(
            (1.0 - float(alpha)) * np.log(base)
            + float(alpha) * np.log(lora)
        ),
        0.001,
        10.0,
    ).astype(np.float32)


class LoRAScaleGate:
    """Serializable runtime wrapper for the learned scale gate."""

    def __init__(self, payload: dict):
        self.model = payload["model"]
        self.feature_names = tuple(payload["feature_names"])
        self.feature_indices = np.asarray(
            payload.get("feature_indices", np.arange(len(FEATURE_NAMES))),
            dtype=np.int64,
        )
        self.alpha_grid = np.asarray(payload["alpha_grid"], dtype=np.float32)
        if self.feature_names != FEATURE_NAMES:
            raise RuntimeError("Gate feature schema differs from runtime schema")

    @classmethod
    def load(cls, path: str | Path) -> "LoRAScaleGate":
        return cls(joblib.load(path))

    def predict_alpha(
        self,
        base: np.ndarray,
        lora: np.ndarray,
        rgb_uint8: np.ndarray,
        base_confidence: np.ndarray | None = None,
        lora_confidence: np.ndarray | None = None,
    ) -> float:
        features = extract_gate_features(
            base,
            lora,
            rgb_uint8,
            base_confidence,
            lora_confidence,
        )
        selected = features[self.feature_indices]
        raw = float(self.model.predict(selected[None])[0])
        index = int(np.argmin(np.abs(self.alpha_grid - raw)))
        return float(self.alpha_grid[index])

    def apply(
        self,
        base: np.ndarray,
        lora: np.ndarray,
        rgb_uint8: np.ndarray,
        base_confidence: np.ndarray | None = None,
        lora_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        alpha = self.predict_alpha(
            base,
            lora,
            rgb_uint8,
            base_confidence,
            lora_confidence,
        )
        return log_interpolate_depth(base, lora, alpha), alpha


class TemporalLoRABenefitGate:
    """Causal video gate between Base and raw LoRA.

    The classifier estimates P(raw LoRA is better than Base). A trailing mean
    reduces frame-to-frame switching. LoRA is enabled only when the smoothed
    probability exceeds the frozen threshold.
    """

    def __init__(self, payload: dict):
        if payload.get("kind") != "lora_benefit_classifier":
            raise RuntimeError("Unexpected gate artifact type")
        self.model = payload["model"]
        self.feature_names = tuple(payload["feature_names"])
        self.feature_indices = np.asarray(
            payload.get("feature_indices", np.arange(len(FEATURE_NAMES))),
            dtype=np.int64,
        )
        self.probability_threshold = float(payload["probability_threshold"])
        self.high_alpha = float(payload["high_alpha"])
        self.window = int(payload["window"])
        if self.feature_names != FEATURE_NAMES:
            raise RuntimeError("Gate feature schema differs from runtime schema")
        self.history: dict[str, list[float]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "TemporalLoRABenefitGate":
        return cls(joblib.load(path))

    def reset(self, sequence_id: str | None = None) -> None:
        if sequence_id is None:
            self.history.clear()
        else:
            self.history.pop(sequence_id, None)

    def predict_probability(
        self,
        base: np.ndarray,
        lora: np.ndarray,
        rgb_uint8: np.ndarray,
        base_confidence: np.ndarray | None = None,
        lora_confidence: np.ndarray | None = None,
    ) -> float:
        features = extract_gate_features(
            base,
            lora,
            rgb_uint8,
            base_confidence,
            lora_confidence,
        )
        selected = features[self.feature_indices]
        return float(self.model.predict_proba(selected[None])[0, 1])

    def update(
        self,
        sequence_id: str,
        base: np.ndarray,
        lora: np.ndarray,
        rgb_uint8: np.ndarray,
        base_confidence: np.ndarray | None = None,
        lora_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        probability = self.predict_probability(
            base,
            lora,
            rgb_uint8,
            base_confidence,
            lora_confidence,
        )
        history = self.history.setdefault(sequence_id, [])
        history.append(probability)
        if len(history) > self.window:
            del history[: len(history) - self.window]
        smoothed = float(np.mean(history))
        alpha = (
            self.high_alpha
            if smoothed >= self.probability_threshold
            else 0.0
        )
        prediction = log_interpolate_depth(base, lora, alpha)
        return prediction, alpha, smoothed


class TemporalVisualRiskGate:
    """Causal risk gate with visual embedding and OOD fallback."""

    def __init__(self, payload: dict):
        if payload.get("kind") != "visual_risk_gate":
            raise RuntimeError("Unexpected visual gate artifact type")
        self.payload = payload
        self.window = int(payload["window"])
        self.margin = float(payload["margin"])
        self.ood_threshold = float(payload["ood_threshold"])
        self.ood_cut = payload["ood_cut"]
        self.history: dict[str, dict[str, list[float]]] = {}
        if tuple(payload["statistics_feature_names"]) != FEATURE_NAMES:
            raise RuntimeError("Visual gate statistics schema mismatch")

    @classmethod
    def load(cls, path: str | Path) -> "TemporalVisualRiskGate":
        return cls(joblib.load(path))

    def reset(self, sequence_id: str | None = None) -> None:
        if sequence_id is None:
            self.history.clear()
        else:
            self.history.pop(sequence_id, None)

    def _scores(
        self,
        statistics: np.ndarray,
        embedding: np.ndarray,
    ) -> tuple[dict[str, float], float]:
        scaled = self.payload["embedding_scaler"].transform(
            np.asarray(embedding, dtype=np.float32)[None]
        )
        visual = self.payload["embedding_pca"].transform(scaled)
        features = np.concatenate(
            (np.asarray(statistics, dtype=np.float32)[None], visual),
            axis=1,
        )
        distances, _ = self.payload["nearest_neighbors"].kneighbors(visual)
        ood_ratio = float(np.mean(distances[0])) / max(
            self.ood_threshold,
            1e-8,
        )
        regressors = self.payload["regressors"][
            self.payload["quantile_key"]
        ]
        return (
            {
                "raw": float(regressors["raw"].predict(features)[0]),
                "center": float(regressors["center"].predict(features)[0]),
            },
            ood_ratio,
        )

    def update(
        self,
        sequence_id: str,
        base: np.ndarray,
        lora: np.ndarray,
        rgb_uint8: np.ndarray,
        embedding: np.ndarray,
        base_confidence: np.ndarray | None = None,
        lora_confidence: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, dict[str, float], float]:
        statistics = extract_gate_features(
            base,
            lora,
            rgb_uint8,
            base_confidence,
            lora_confidence,
        )
        scores, ood_ratio = self._scores(statistics, embedding)
        history = self.history.setdefault(
            sequence_id,
            {"raw": [], "center": []},
        )
        for expert in ("raw", "center"):
            history[expert].append(scores[expert])
            if len(history[expert]) > self.window:
                del history[expert][: len(history[expert]) - self.window]
        smoothed = {
            expert: float(np.mean(history[expert]))
            for expert in ("raw", "center")
        }

        ood_rejected = (
            self.ood_cut is not None and ood_ratio > float(self.ood_cut)
        )
        if ood_rejected:
            expert = "base"
        elif (
            smoothed["raw"] > self.margin
            and smoothed["raw"] >= smoothed["center"]
        ):
            expert = "raw"
        elif smoothed["center"] > self.margin:
            expert = "center"
        else:
            expert = "base"

        if expert == "base":
            prediction = np.clip(base, 0.001, 10.0).astype(np.float32)
        elif expert == "raw":
            prediction = np.clip(lora, 0.001, 10.0).astype(np.float32)
        else:
            height, width = base.shape
            yy, xx = np.indices(base.shape)
            valid = (
                np.isfinite(base)
                & np.isfinite(lora)
                & (base > 0.001)
                & (lora > 0.001)
            )
            center = (
                (yy >= height // 4)
                & (yy < 3 * height // 4)
                & (xx >= width // 4)
                & (xx < 3 * width // 4)
                & valid
            )
            scale = float(
                np.median(
                    np.clip(
                        np.log(lora[center] / base[center]),
                        -0.3,
                        0.3,
                    )
                )
            )
            prediction = np.clip(
                np.exp(
                    np.log(base)
                    + 0.5
                    * (
                        np.log(lora)
                        - scale
                        - np.log(base)
                    )
                ),
                0.001,
                10.0,
            ).astype(np.float32)
        return prediction, expert, smoothed, ood_ratio
