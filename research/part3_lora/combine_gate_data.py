"""Combine compatible gate-development NPZ files without dropping groups."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


COMMON_KEYS = (
    "features",
    "targets",
    "groups",
    "domains",
    "sequences",
    "frames",
    "pixels",
    "alphas",
    "absrel",
    "rmse",
    "mae",
    "delta1",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loaded = [np.load(path, allow_pickle=False) for path in args.input]
    base_alphas = np.asarray(loaded[0]["alphas"])
    for path, data in zip(args.input[1:], loaded[1:]):
        if not np.allclose(base_alphas, np.asarray(data["alphas"])):
            raise RuntimeError(f"Alpha grids differ: {path}")
    group_sets = [
        set(np.asarray(data["groups"]).tolist()) for data in loaded
    ]
    for first in range(len(group_sets)):
        for second in range(first + 1, len(group_sets)):
            overlap = group_sets[first] & group_sets[second]
            if overlap:
                raise RuntimeError(
                    f"Duplicate groups across inputs: {sorted(overlap)}"
                )
    combined = {}
    for key in COMMON_KEYS:
        if key == "alphas":
            combined[key] = base_alphas
        else:
            combined[key] = np.concatenate(
                [np.asarray(data[key]) for data in loaded],
                axis=0,
            )
    groups = combined["groups"]
    np.savez_compressed(args.output, **combined)
    print(
        {
            "output": str(args.output),
            "frames": len(combined["features"]),
            "groups": np.unique(groups).tolist(),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
