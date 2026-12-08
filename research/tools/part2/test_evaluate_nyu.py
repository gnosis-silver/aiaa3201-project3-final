import hashlib
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from evaluate_nyu import evaluate_image, summarize
from test_lock import EVALUATION_PROTOCOL, claim_test_attempt, digest_indices, lock_checksum_path, read_verified_lock, validate_test_lock


class EvaluateNyuTests(unittest.TestCase):
    def test_perfect_prediction_and_crop_size(self) -> None:
        gt = np.full((480, 640), 2.0, dtype=np.float32)
        result = evaluate_image(gt.copy(), gt)
        self.assertEqual(result["valid_pixels"], 426 * 560)
        self.assertAlmostEqual(result["AbsRel"], 0.0)
        self.assertAlmostEqual(result["RMSE"], 0.0)
        self.assertAlmostEqual(result["delta1"], 1.0)

    def test_invalid_ground_truth_is_excluded_and_prediction_is_clipped(self) -> None:
        gt = np.full((480, 640), 2.0, dtype=np.float32)
        gt[100, 100] = 0.0
        pred = np.full((480, 640), 0.0, dtype=np.float32)
        result = evaluate_image(pred, gt)
        self.assertEqual(result["valid_pixels"], 426 * 560 - 1)
        self.assertAlmostEqual(result["RMSE"], 1.999)
        self.assertAlmostEqual(result["delta1"], 0.0)

    def test_summary_uses_equal_image_weighting(self) -> None:
        rows = [
            {"AbsRel": 0.1, "RMSE": 1.0, "delta1": 0.8},
            {"AbsRel": 0.3, "RMSE": 3.0, "delta1": 0.4},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["image_count"], 2)
        self.assertAlmostEqual(summary["AbsRel"], 0.2)
        self.assertAlmostEqual(summary["RMSE"], 2.0)
        self.assertAlmostEqual(summary["delta1"], 0.6)

    def test_outside_crop_does_not_affect_scores_and_raw_is_unchanged(self) -> None:
        gt = np.full((480, 640), 2.0, dtype=np.float32)
        pred = gt.copy()
        pred[:45] = -100
        raw_copy = pred.copy()
        result = evaluate_image(pred, gt)
        self.assertEqual(result["AbsRel"], 0.0)
        np.testing.assert_array_equal(pred, raw_copy)

    def test_nonfinite_prediction_is_an_explicit_failure(self) -> None:
        gt = np.full((480, 640), 2.0, dtype=np.float32)
        pred = gt.copy()
        pred[100, 100] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            evaluate_image(pred, gt)


class TestLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.indices = np.arange(654, dtype=np.int64)
        self.artifacts = {"runner_sha256": "runner", "dataset_sha256": "dataset"}
        self.paths = {
            "repository": "repo",
            "checkpoint": "checkpoint",
            "data": "data",
            "splits": "splits",
            "decision_file": "decision",
        }
        self.decision = {
            "status": "frozen",
            "decision_id": "joint-decision-001",
            "method": "Direction B global metric scale calibration",
            "parameters": {"fit_split": "development", "fit_samples": 795},
            "implementation_files": ["tools/part2/calibrate_global_scale.py"],
            "approved_by": ["user", "teammate"],
        }
        self.lock = {
            "schema_version": 1,
            "status": "frozen",
            "test_locked_at": datetime.now(timezone.utc).isoformat(),
            "split": "test",
            "expected_sample_count": 654,
            "test_indices_sha256": digest_indices(self.indices),
            "selected_improvement": self.decision,
            "execution": {"limit": 0, "resolution_level": None},
            "evaluation": EVALUATION_PROTOCOL,
            "artifacts": self.artifacts,
            "paths": self.paths,
        }

    def validate(self, **overrides) -> None:
        arguments = {
            "lock": self.lock,
            "test_indices": self.indices,
            "current_artifacts": self.artifacts,
            "split": "test",
            "limit": 0,
            "resolution_level": None,
            "actual_paths": self.paths,
        }
        arguments.update(overrides)
        validate_test_lock(**arguments)

    def test_valid_frozen_lock_passes_without_dataset_access(self) -> None:
        self.validate()

    def test_part3_must_be_frozen_and_approved_by_both_members(self) -> None:
        self.lock["selected_improvement"]["approved_by"] = ["user"]
        with self.assertRaisesRegex(ValueError, "both user and teammate"):
            self.validate()

    def test_lock_rejects_partial_or_reordered_test_split(self) -> None:
        with self.assertRaisesRegex(ValueError, "654"):
            self.validate(test_indices=self.indices[:10])
        reordered = self.indices[::-1]
        with self.assertRaisesRegex(ValueError, "index order or membership"):
            self.validate(test_indices=reordered)

    def test_lock_rejects_protocol_or_artifact_drift(self) -> None:
        changed_artifacts = {**self.artifacts, "runner_sha256": "changed"}
        with self.assertRaisesRegex(ValueError, "fingerprints changed"):
            self.validate(current_artifacts=changed_artifacts)
        self.lock["evaluation"] = {**EVALUATION_PROTOCOL, "test_scale_fitting": True}
        with self.assertRaisesRegex(ValueError, "evaluation protocol"):
            self.validate()

    def test_test_must_be_full_and_not_already_sampled(self) -> None:
        with self.assertRaisesRegex(ValueError, "--limit 0"):
            self.validate(limit=10)
        with self.assertRaisesRegex(ValueError, "only valid for the test split"):
            self.validate(split="development")

    def test_lock_json_must_match_detached_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lock_path = Path(directory) / "test-lock.json"
            raw = b'{"status":"frozen"}\n'
            lock_path.write_bytes(raw)
            lock_checksum_path(lock_path).write_text(
                hashlib.sha256(raw).hexdigest() + "  test-lock.json\n",
                encoding="ascii",
            )
            lock, digest = read_verified_lock(lock_path)
            self.assertEqual(lock["status"], "frozen")
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
            lock_path.write_bytes(b'{"status":"edited"}\n')
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_verified_lock(lock_path)

    def test_only_one_concurrent_attempt_can_claim_the_test_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "attempt.json"
            claim_test_attempt(marker, lock_hash="locked-hash", output_path="outputs/test-001")
            with self.assertRaisesRegex(ValueError, "already been reserved"):
                claim_test_attempt(marker, lock_hash="locked-hash", output_path="outputs/test-002")


if __name__ == "__main__":
    unittest.main()
