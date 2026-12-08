"""NYUv2 test split lock creation and validation; never reads depth labels."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PDF = PROJECT_ROOT / "sources/inbox/latest-2026-11-02/Project-3-monocular-metric-depth-video-consistency.pdf"
RUN_MANIFEST = PROJECT_ROOT / "outputs/part2/manifests/part2a_run_manifest.json"
PREPARATION_RECORD = PROJECT_ROOT / "outputs/part2/part2a_nyu/indices/preparation.json"
DEVELOPMENT_RUN = PROJECT_ROOT / "outputs/part2/part2a_nyu/development-full-001/run.json"
SCHEMA_VERSION = 1

EVALUATION_PROTOCOL = {
    "prediction_size_hw": [480, 640],
    "resize_interpolation": "OpenCV INTER_LINEAR",
    "crop_rows_half_open": [45, 471],
    "crop_cols_half_open": [41, 601],
    "valid_ground_truth_m_inclusive": [0.001, 10.0],
    "prediction_clip_m_inclusive": [0.001, 10.0],
    "metrics": ["AbsRel", "RMSE", "delta1"],
    "aggregation": "equal mean of per-image metrics over all 654 test images",
    "test_scale_fitting": False,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_indices(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype="<i8").reshape(-1)
    return hashlib.sha256(values.tobytes()).hexdigest()


def lock_checksum_path(lock_path: Path) -> Path:
    return lock_path.with_suffix(lock_path.suffix + ".sha256")


def read_verified_lock(lock_path: Path) -> tuple[dict, str]:
    raw = lock_path.read_bytes()
    checksum_path = lock_checksum_path(lock_path)
    expected = checksum_path.read_text(encoding="ascii").strip().split()[0]
    actual = hashlib.sha256(raw).hexdigest()
    if expected != actual:
        raise ValueError("test-lock JSON hash does not match its .sha256 sidecar")
    return json.loads(raw.decode("utf-8")), actual


def claim_test_attempt(marker_path: Path, *, lock_hash: str, output_path: str) -> None:
    marker = {
        "status": "started",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "lock_sha256": lock_hash,
        "output_path": output_path,
        "pid": os.getpid(),
        "note": "The one-time test attempt is reserved immediately before opening the NYUv2 HDF5 data file.",
    }
    try:
        with marker_path.open("x", encoding="utf-8") as file:
            json.dump(marker, file, indent=2)
            file.write("\n")
    except FileExistsError as error:
        raise ValueError("a test evaluation attempt has already been reserved; inspect its marker before proceeding") from error


def read_test_indices(splits_path: Path) -> np.ndarray:
    split_data = loadmat(splits_path)
    if "testNdxs" not in split_data:
        raise ValueError("splits.mat has no testNdxs field")
    indices = np.asarray(split_data["testNdxs"]).ravel().astype(np.int64) - 1
    if len(indices) != 654 or len(np.unique(indices)) != 654:
        raise ValueError(f"expected 654 unique test IDs, got {len(indices)}")
    if np.any(indices < 0) or np.any(indices >= 1449):
        raise ValueError("testNdxs contains an out-of-range Python index")
    return indices


def checkpoint_file(checkpoint: Path) -> Path:
    if checkpoint.is_file():
        return checkpoint
    candidates = sorted(checkpoint.rglob("*.safetensors"))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one safetensors checkpoint under {checkpoint}, found {len(candidates)}")
    return candidates[0]


def project_relative_path(path: Path, project_root: Path = PROJECT_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(project_root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"path must be inside the project: {resolved}") from error


def collect_artifact_fingerprints(
    *,
    repository: Path,
    checkpoint: Path,
    data: Path,
    splits: Path,
    decision_file: Path,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, str | int]:
    preparation = json.loads(PREPARATION_RECORD.read_text(encoding="utf-8"))
    manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    if preparation["data_sha256"] != manifest["dataset_sha256"]:
        raise ValueError("dataset hash in preparation record disagrees with the run manifest")
    if preparation["splits_sha256"] != sha256_file(splits):
        raise ValueError("splits.mat no longer matches the preparation record")
    if data.stat().st_size != manifest["dataset_size_bytes"]:
        raise ValueError("NYUv2 data file size no longer matches the recorded dataset")

    repo_result = subprocess.run(
        ["git", "-C", str(repository.resolve()), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    repo_commit = repo_result.stdout.strip()
    fingerprints: dict[str, str | int] = {
        "source_pdf_sha256": sha256_file(SOURCE_PDF),
        "dataset_sha256": preparation["data_sha256"],
        "dataset_size_bytes": data.stat().st_size,
        "dataset_mtime_ns": data.stat().st_mtime_ns,
        "splits_sha256": sha256_file(splits),
        "preparation_record_sha256": sha256_file(PREPARATION_RECORD),
        "repository_commit": repo_commit,
        "checkpoint_sha256": sha256_file(checkpoint_file(checkpoint)),
        "runner_sha256": sha256_file(Path(__file__).with_name("run_unidepth_nyu.py")),
        "evaluator_sha256": sha256_file(Path(__file__).with_name("evaluate_nyu.py")),
        "test_lock_module_sha256": sha256_file(Path(__file__)),
        "lock_creator_sha256": sha256_file(Path(__file__).with_name("create_test_lock.py")),
        "part3_decision_sha256": sha256_file(decision_file),
    }
    if repo_commit != manifest["repository_commit"]:
        raise ValueError("UniDepth repository commit differs from the recorded development run")
    if fingerprints["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
        raise ValueError("checkpoint hash differs from the recorded development run")
    if fingerprints["source_pdf_sha256"] != manifest["source_pdf_sha256"]:
        raise ValueError("latest Project 3 PDF hash differs from the run manifest")
    return fingerprints


def validate_frozen_decision(decision: dict) -> None:
    if decision.get("status") != "frozen":
        raise ValueError("Part 3 decision must have status='frozen' before the test lock can be created")
    if not isinstance(decision.get("decision_id"), str) or not decision["decision_id"].strip():
        raise ValueError("frozen Part 3 decision needs a non-empty decision_id")
    if not isinstance(decision.get("method"), str) or not decision["method"].strip():
        raise ValueError("frozen Part 3 decision needs a non-empty method")
    if not isinstance(decision.get("parameters"), dict):
        raise ValueError("frozen Part 3 decision needs a parameters object")
    implementation_files = decision.get("implementation_files")
    if not isinstance(implementation_files, list) or not implementation_files:
        raise ValueError("frozen Part 3 decision must list the implementation files used by its test comparison")
    if any(not isinstance(value, str) or not value.strip() for value in implementation_files):
        raise ValueError("Part 3 implementation_files must contain non-empty project-relative paths")
    approved_by = set(decision.get("approved_by", []))
    if not {"user", "teammate"}.issubset(approved_by):
        raise ValueError("both user and teammate must approve the frozen Part 3 decision")


def validate_runtime(expected: dict, actual: dict) -> None:
    if expected != actual:
        changed = [key for key in sorted(set(expected) | set(actual)) if expected.get(key) != actual.get(key)]
        raise ValueError("runtime differs from the frozen test lock: " + ", ".join(changed))


def validate_test_lock(
    lock: dict,
    *,
    test_indices: np.ndarray,
    current_artifacts: dict[str, str | int],
    split: str,
    limit: int,
    resolution_level: int | None,
    actual_paths: dict[str, str],
) -> None:
    if lock.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported test-lock schema version: {lock.get('schema_version')}")
    if lock.get("status") != "frozen":
        raise ValueError("test lock status must be frozen")
    if split != "test" or lock.get("split") != "test":
        raise ValueError("this lock is only valid for the test split")
    if limit != 0 or lock.get("execution", {}).get("limit") != 0:
        raise ValueError("test evaluation must run the complete locked split with --limit 0")
    try:
        datetime.fromisoformat(lock["test_locked_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("test_locked_at must be a valid ISO timestamp") from error

    validate_frozen_decision(lock.get("selected_improvement", {}))
    if len(test_indices) != 654:
        raise ValueError(f"expected 654 test indices, got {len(test_indices)}")
    if lock.get("expected_sample_count") != 654:
        raise ValueError("test lock must specify exactly 654 samples")
    if lock.get("test_indices_sha256") != digest_indices(test_indices):
        raise ValueError("test index order or membership differs from the frozen lock")
    if lock.get("evaluation") != EVALUATION_PROTOCOL:
        raise ValueError("evaluation protocol differs from the frozen lock")
    if lock.get("execution", {}).get("resolution_level") != resolution_level:
        raise ValueError("resolution_level differs from the frozen lock")
    if lock.get("artifacts") != current_artifacts:
        expected = lock.get("artifacts", {})
        mismatches = [key for key in sorted(set(expected) | set(current_artifacts)) if expected.get(key) != current_artifacts.get(key)]
        raise ValueError("locked artifact fingerprints changed: " + ", ".join(mismatches))
    if lock.get("paths") != actual_paths:
        raise ValueError("repository, checkpoint, data, splits, or Part 3 decision path differs from the lock")
