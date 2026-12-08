"""Create a frozen NYUv2 test lock from an explicitly frozen Part 3 decision."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

from test_lock import (
    DEVELOPMENT_RUN,
    EVALUATION_PROTOCOL,
    PROJECT_ROOT,
    RUN_MANIFEST,
    collect_artifact_fingerprints,
    digest_indices,
    project_relative_path,
    read_test_indices,
    sha256_file,
    validate_frozen_decision,
)


def resolve_arg_path(value: Path) -> Path:
    resolved = value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()
    resolved.relative_to(PROJECT_ROOT.resolve())
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a NYUv2 test lock without opening NYUv2 depth data.")
    parser.add_argument("--decision-json", required=True, type=Path, help="group-approved Part 3 decision with status=frozen")
    parser.add_argument("--output", required=True, type=Path, help="new lock JSON path; existing files are never overwritten")
    parser.add_argument("--repository", type=Path, default=Path("sources/repositories/unidepth"))
    parser.add_argument("--checkpoint", type=Path, default=Path("sources/checkpoints/unidepth-v2-vits14"))
    parser.add_argument("--data", type=Path, default=Path("sources/datasets/nyuv2/nyu_depth_v2_labeled.mat"))
    parser.add_argument("--splits", type=Path, default=Path("sources/datasets/nyuv2/splits.mat"))
    args = parser.parse_args()

    decision_file = resolve_arg_path(args.decision_json)
    output = resolve_arg_path(args.output)
    sidecar = output.with_suffix(output.suffix + ".sha256")
    run_manifest = json.loads(RUN_MANIFEST.read_text(encoding="utf-8"))
    if run_manifest.get("test_locked_at"):
        raise ValueError("the canonical Part 2A run manifest already records a test lock")
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"refusing to overwrite existing lock or checksum: {output}")
    decision = json.loads(decision_file.read_text(encoding="utf-8"))
    validate_frozen_decision(decision)
    implementation_hashes = {}
    for relative in decision["implementation_files"]:
        implementation_path = resolve_arg_path(Path(relative))
        implementation_hashes[relative] = sha256_file(implementation_path)

    repository = resolve_arg_path(args.repository)
    checkpoint = resolve_arg_path(args.checkpoint)
    data = resolve_arg_path(args.data)
    splits = resolve_arg_path(args.splits)
    indices = read_test_indices(splits)
    artifacts = collect_artifact_fingerprints(
        repository=repository,
        checkpoint=checkpoint,
        data=data,
        splits=splits,
        decision_file=decision_file,
    )
    artifacts["part3_implementation_sha256"] = json.dumps(implementation_hashes, sort_keys=True)
    decision_record = {
        **decision,
        "source_file": project_relative_path(decision_file),
    }
    development = json.loads(DEVELOPMENT_RUN.read_text(encoding="utf-8"))
    lock = {
        "schema_version": 1,
        "status": "frozen",
        "test_locked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": "AIAA3201 Project 3 Part 2A NYUv2 one-time test evaluation",
        "split": "test",
        "expected_sample_count": 654,
        "test_indices_sha256": digest_indices(indices),
        "selected_improvement": decision_record,
        "paths": {
            "repository": project_relative_path(repository),
            "checkpoint": project_relative_path(checkpoint),
            "data": project_relative_path(data),
            "splits": project_relative_path(splits),
            "decision_file": project_relative_path(decision_file),
        },
        "model": {
            "name": "UniDepthV2 ViT-S/14",
            "repository_commit": artifacts["repository_commit"],
            "checkpoint_sha256": artifacts["checkpoint_sha256"],
            "input": "RGB only; official model.infer(rgb) path",
            "precision": "official CUDA autocast FP16",
        },
        "execution": {
            "limit": 0,
            "resolution_level": development["arguments"]["resolution_level"],
            "batch_size": 1,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": "cuda:0",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "precision": "official infer CUDA FP16 autocast",
        },
        "evaluation": EVALUATION_PROTOCOL,
        "artifacts": artifacts,
        "creation_note": "This generator reads split indices and run metadata only; it does not open the NYUv2 data file or read depth labels.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_text = json.dumps(lock, indent=2, ensure_ascii=False) + "\n"
    lock_hash = hashlib.sha256(lock_text.encode("utf-8")).hexdigest()
    with output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(lock_text)
    with sidecar.open("x", encoding="ascii", newline="\n") as file:
        file.write(lock_hash + "  " + output.name + "\n")
    run_manifest["test_locked_at"] = lock["test_locked_at"]
    run_manifest["test_lock_path"] = project_relative_path(output)
    run_manifest["test_lock_sha256"] = lock_hash
    run_manifest["test_locked_decision_id"] = decision["decision_id"]
    run_manifest["test_evaluation_run"] = False
    RUN_MANIFEST.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "locked", "path": str(output), "test_sample_count": len(indices), "test_gt_read": False}, indent=2))


if __name__ == "__main__":
    main()
