"""Unit tests for the runtime LoRA benefit gate."""

from __future__ import annotations

import unittest

import numpy as np

from gate_features import (
    FEATURE_NAMES,
    TemporalLoRABenefitGate,
    TemporalVisualRiskGate,
    extract_gate_features,
    log_interpolate_depth,
)


class DeterministicModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability
        self.seen_shapes: list[tuple[int, ...]] = []

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self.seen_shapes.append(features.shape)
        value = np.full(
            (features.shape[0], 2),
            (1.0 - self.probability, self.probability),
            dtype=np.float32,
        )
        return value


class IdentityTransform:
    def transform(self, values):
        return values


class FixedNeighbors:
    def __init__(self, distance: float) -> None:
        self.distance = distance

    def kneighbors(self, values):
        return np.full((1, 3), self.distance, dtype=np.float32), None


class FixedRegressor:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features):
        return np.asarray([self.value], dtype=np.float32)


class GateFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = np.full((480, 640), 2.0, dtype=np.float32)
        self.lora = np.full((480, 640), 2.2, dtype=np.float32)
        self.rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
        self.confidence = np.ones((480, 640), dtype=np.float32)

    def test_feature_schema_and_finite_values(self) -> None:
        features = extract_gate_features(
            self.base,
            self.lora,
            self.rgb,
            self.confidence,
            self.confidence,
        )
        self.assertEqual(features.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(features).all())

    def test_log_interpolation_endpoints(self) -> None:
        base_only = log_interpolate_depth(self.base, self.lora, 0.0)
        lora_only = log_interpolate_depth(self.base, self.lora, 1.0)
        np.testing.assert_allclose(base_only, self.base, rtol=1e-6)
        np.testing.assert_allclose(lora_only, self.lora, rtol=1e-6)

    def test_causal_gate_uses_past_window(self) -> None:
        high = DeterministicModel(0.95)
        gate = TemporalLoRABenefitGate(
            {
                "kind": "lora_benefit_classifier",
                "model": high,
                "feature_names": list(FEATURE_NAMES),
                "feature_indices": list(range(len(FEATURE_NAMES))),
                "probability_threshold": 0.8,
                "high_alpha": 1.0,
                "window": 3,
            }
        )
        alphas = []
        probabilities = []
        for _ in range(3):
            _, alpha, probability = gate.update(
                "sequence-a",
                self.base,
                self.lora,
                self.rgb,
                self.confidence,
                self.confidence,
            )
            alphas.append(alpha)
            probabilities.append(probability)
        self.assertEqual(alphas, [1.0, 1.0, 1.0])
        np.testing.assert_allclose(probabilities, [0.95, 0.95, 0.95])
        self.assertEqual(len(high.seen_shapes), 3)
        self.assertEqual(high.seen_shapes[0], (1, len(FEATURE_NAMES)))

    def test_low_probability_falls_back_to_base(self) -> None:
        low = DeterministicModel(0.2)
        gate = TemporalLoRABenefitGate(
            {
                "kind": "lora_benefit_classifier",
                "model": low,
                "feature_names": list(FEATURE_NAMES),
                "feature_indices": list(range(len(FEATURE_NAMES))),
                "probability_threshold": 0.8,
                "high_alpha": 1.0,
                "window": 3,
            }
        )
        prediction, alpha, _ = gate.update(
            "sequence-b",
            self.base,
            self.lora,
            self.rgb,
            self.confidence,
            self.confidence,
        )
        self.assertEqual(alpha, 0.0)
        np.testing.assert_allclose(prediction, self.base, rtol=1e-6)

    def _visual_gate(self, distance: float) -> TemporalVisualRiskGate:
        return TemporalVisualRiskGate(
            {
                "kind": "visual_risk_gate",
                "window": 1,
                "margin": 0.001,
                "ood_threshold": 1.0,
                "ood_cut": 1.0,
                "statistics_feature_names": list(FEATURE_NAMES),
                "embedding_scaler": IdentityTransform(),
                "embedding_pca": IdentityTransform(),
                "nearest_neighbors": FixedNeighbors(distance),
                "quantile_key": "q10",
                "regressors": {
                    "q10": {
                        "raw": FixedRegressor(0.01),
                        "center": FixedRegressor(0.005),
                    }
                },
            }
        )

    def test_visual_gate_selects_positive_raw_lower_bound(self) -> None:
        gate = self._visual_gate(distance=0.5)
        prediction, expert, scores, ood_ratio = gate.update(
            "sequence-a",
            self.base,
            self.lora,
            self.rgb,
            np.zeros(8, dtype=np.float32),
            self.confidence,
            self.confidence,
        )
        self.assertEqual(expert, "raw")
        np.testing.assert_allclose(prediction, self.lora, rtol=1e-6)
        self.assertAlmostEqual(scores["raw"], 0.01, places=6)
        self.assertAlmostEqual(ood_ratio, 0.5, places=6)

    def test_visual_gate_ood_falls_back_to_base(self) -> None:
        gate = self._visual_gate(distance=2.0)
        prediction, expert, _, ood_ratio = gate.update(
            "sequence-b",
            self.base,
            self.lora,
            self.rgb,
            np.zeros(8, dtype=np.float32),
            self.confidence,
            self.confidence,
        )
        self.assertEqual(expert, "base")
        np.testing.assert_allclose(prediction, self.base, rtol=1e-6)
        self.assertAlmostEqual(ood_ratio, 2.0, places=6)


if __name__ == "__main__":
    unittest.main()
