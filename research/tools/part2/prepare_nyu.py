"""Validate course NYUv2 indices and export development-only inspection samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = loadmat(args.splits)
    indices = {
        "development": np.asarray(splits["trainNdxs"]).ravel().astype(int) - 1,
        "test": np.asarray(splits["testNdxs"]).ravel().astype(int) - 1,
    }
    assert len(indices["development"]) == 795
    assert len(indices["test"]) == 654
    all_ids = np.concatenate(list(indices.values()))
    assert len(np.unique(all_ids)) == 1449
    assert sorted(all_ids.tolist()) == list(range(1449))
    for name, ids in indices.items():
        with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["split_position", "sample_id_python", "sample_id_matlab"])
            writer.writerows((pos, int(idx), int(idx) + 1) for pos, idx in enumerate(ids))

    inspection = []
    with h5py.File(args.data, "r") as data:
        assert data["images"].shape == (1449, 3, 640, 480)
        assert data["depths"].shape == (1449, 640, 480)
        # Never read test GT during development inspection.
        for idx in indices["development"][:3]:
            rgb = data["images"][int(idx)].transpose(2, 1, 0)
            gt = data["depths"][int(idx)].T.astype(np.float32)
            assert rgb.shape == (480, 640, 3)
            assert gt.shape == (480, 640)
            assert np.isfinite(gt).all()
            stem = f"development_{int(idx):04d}"
            Image.fromarray(rgb).save(args.output / f"{stem}_rgb.png")
            np.save(args.output / f"{stem}_gt_m.npy", gt)
            display = (np.clip(gt / 10.0, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(display).save(args.output / f"{stem}_gt_0to10m.png")
            inspection.append({"sample_id_python": int(idx), "gt_min_m": float(gt.min()), "gt_max_m": float(gt.max())})
    record = {
        "data_sha256": sha256(args.data),
        "splits_sha256": sha256(args.splits),
        "development_count": 795,
        "test_count": 654,
        "inspection": inspection,
        "test_gt_read": False,
        "depth_field": "depths (filled, meters); rawDepths is not used",
    }
    (args.output / "preparation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
