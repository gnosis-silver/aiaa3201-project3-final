"""Small shared readers and statistical helpers for the December 3 experiments."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
OUT = ROOT / "outputs/part3/independent-evaluation-20261203"
DEV = ROOT / "outputs/part3/development-20261111"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csvrows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def by_group(values, groups):
    bins = defaultdict(list)
    for g, v in zip(groups, values, strict=True):
        bins[g].append(v)
    return np.array([np.mean(bins[g], axis=0) for g in sorted(bins)])


def interval(values, seed=32011203):
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(x), size=(5000, len(x)))
    return dict(mean=float(x.mean()), ci95=np.quantile(x[draws].mean(1), [.025, .975]).tolist(),
                groups=len(x), negative=int((x < 0).sum()), positive=int((x > 0).sum()))

