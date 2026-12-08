"""RGB-only NYUv2 inference with persistent results and a frozen test gate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat

from evaluate_nyu import evaluate_image, summarize
from test_lock import (
    PROJECT_ROOT,
    RUN_MANIFEST,
    claim_test_attempt,
    collect_artifact_fingerprints,
    project_relative_path,
    read_test_indices,
    read_verified_lock,
    validate_test_lock,
    validate_runtime,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--split", choices=["development", "test"], default="development")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--resolution-level", type=int, default=None)
    parser.add_argument("--test-lock", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    indices = None
    if args.split == "test":
        if not args.test_lock:
            raise ValueError("test requires --test-lock created before the first test run")
        if args.limit != 0:
            raise ValueError("test evaluation must run the complete split with --limit 0")
        lock_path = args.test_lock.resolve()
        lock, lock_hash = read_verified_lock(lock_path)
        run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
        if run_manifest.get("test_evaluation_run"):
            raise ValueError("the one-time test evaluation has already been started")
        attempt_marker = RUN_MANIFEST.with_name("part2a_test_evaluation_started.json")
        if attempt_marker.exists():
            raise ValueError("a test evaluation attempt marker already exists; inspect it before proceeding")
        if run_manifest.get("test_lock_sha256") != lock_hash:
            raise ValueError("test lock hash does not match the canonical Part 2A run manifest")
        if run_manifest.get("test_lock_path") != project_relative_path(lock_path):
            raise ValueError("test lock path does not match the canonical Part 2A run manifest")
        if run_manifest.get("test_locked_at") != lock.get("test_locked_at"):
            raise ValueError("test lock timestamp does not match the canonical Part 2A run manifest")
        paths = lock.get("paths", {})
        actual_paths = {
            "repository": project_relative_path(args.repository),
            "checkpoint": project_relative_path(args.checkpoint),
            "data": project_relative_path(args.data),
            "splits": project_relative_path(args.splits),
            "decision_file": paths.get("decision_file", ""),
        }
        if run_manifest.get("test_locked_decision_id") != lock.get("selected_improvement", {}).get("decision_id"):
            raise ValueError("selected Part 3 decision does not match the canonical Part 2A run manifest")
        decision_path = PROJECT_ROOT / actual_paths["decision_file"]
        frozen_decision = json.loads(decision_path.read_text(encoding="utf-8"))
        expected_decision = {
            **frozen_decision,
            "source_file": actual_paths["decision_file"],
        }
        if lock.get("selected_improvement") != expected_decision:
            raise ValueError("Part 3 decision content differs from the frozen test lock")
        current_implementation_hashes = {}
        for relative in frozen_decision["implementation_files"]:
            implementation_path = PROJECT_ROOT / relative
            current_implementation_hashes[relative] = hashlib.sha256(implementation_path.read_bytes()).hexdigest()
        artifacts = collect_artifact_fingerprints(
            repository=args.repository,
            checkpoint=args.checkpoint,
            data=args.data,
            splits=args.splits,
            decision_file=decision_path,
        )
        artifacts["part3_implementation_sha256"] = json.dumps(current_implementation_hashes, sort_keys=True)
        runtime = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": "cuda:0",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "precision": "official infer CUDA FP16 autocast",
        }
        validate_runtime(lock.get("runtime", {}), runtime)
        indices = read_test_indices(args.splits)
        validate_test_lock(
            lock,
            test_indices=indices,
            current_artifacts=artifacts,
            split=args.split,
            limit=args.limit,
            resolution_level=args.resolution_level,
            actual_paths=actual_paths,
        )
        output_relative = project_relative_path(args.output.resolve())
        if args.output.exists():
            raise FileExistsError("Choose a new test output directory; existing outputs are never overwritten")
        args.output.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this runner")
    if args.split != "test":
        args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "run.json").exists():
        raise FileExistsError("Choose a new output directory to preserve previous run metadata")
    sys.path.insert(0, str(args.repository.resolve()))
    from unidepth.models import UniDepthV2

    model = UniDepthV2.from_pretrained(str(args.checkpoint.resolve())).cuda().eval()
    if args.resolution_level is not None:
        model.resolution_level = args.resolution_level
    if indices is None:
        split_key = "trainNdxs" if args.split == "development" else "testNdxs"
        indices = loadmat(args.splits)[split_key].ravel().astype(int) - 1
    if args.limit > 0:
        indices = indices[:args.limit]
    raw_dir = args.output / "raw_predictions"
    raw_dir.mkdir(exist_ok=True)
    rows = []
    failures = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if args.split == "test":
        claim_test_attempt(
            attempt_marker,
            lock_hash=lock_hash,
            output_path=output_relative,
        )
        run_manifest["test_evaluation_run"] = True
        run_manifest["test_evaluation_started_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        run_manifest["test_evaluation_output_path"] = output_relative
        run_manifest["test_evaluation_attempt_marker"] = project_relative_path(attempt_marker)
        RUN_MANIFEST.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with h5py.File(args.data, "r") as data, (args.output / "samples.jsonl").open("a", encoding="utf-8") as log:
        for idx in indices:
            idx = int(idx)
            try:
                rgb = data["images"][idx].transpose(2, 1, 0)
                tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    result = model.infer(tensor)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                raw = result["depth"].detach().float().cpu().numpy().squeeze()
                if raw.ndim != 2 or not np.isfinite(raw).all():
                    raise ValueError(f"Invalid raw prediction shape/finiteness: {raw.shape}")
                np.save(raw_dir / f"{idx:04d}.npy", raw)
                gt = data["depths"][idx].T
                metrics = evaluate_image(raw, gt)
                row = {"sample_id_python": idx, "inference_seconds": elapsed, **metrics}
                rows.append(row)
                log.write(json.dumps({**row, "shape": list(raw.shape), "dtype": str(raw.dtype), "min_m": float(raw.min()), "max_m": float(raw.max())}) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
            except Exception:
                failure = {"sample_id_python": idx, "error": traceback.format_exc()}
                failures.append(failure)
                log.write(json.dumps(failure) + "\n")
                log.flush()
                print(json.dumps(failure), flush=True)
                break
    with (args.output / "per_image_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    record = {
        "arguments": {key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()},
        "status": "passed" if len(rows) == len(indices) else "failed",
        "requested_count": len(indices),
        "completed_count": len(rows),
        "failures": failures,
        "summary": summarize(rows) if rows else None,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "evaluator_sha256": hashlib.sha256(Path(__file__).with_name("evaluate_nyu.py").read_bytes()).hexdigest(),
        "input": "RGB only, official infer(rgb), official CUDA autocast FP16",
    }
    if args.split == "test":
        record["test_lock_path"] = project_relative_path(args.test_lock.resolve())
        record["test_lock_sha256"] = lock_hash
        record["test_locked_decision_id"] = lock["selected_improvement"]["decision_id"]
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if args.split == "test":
        run_manifest["test_evaluation_status"] = record["status"]
        run_manifest["test_evaluation_completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        RUN_MANIFEST.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
