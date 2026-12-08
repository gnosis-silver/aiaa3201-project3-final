"""Shared paths and output utilities for the four frozen comparisons."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "tools/research_pilots_20261127"
sys.path.insert(0, str(PILOT))
from pilot_io import document

PREVIOUS = ROOT / "outputs/part3/research-pilots-20261127"
OUT = ROOT / "outputs/part3/independent-evaluation-20261202"
OUT.mkdir(parents=True, exist_ok=True)
CFG = document(Path(__file__).with_name("design.json"))


def table(name, rows):
    if not rows:
        raise ValueError(name)
    dest = OUT / (name + ".csv")
    with dest.with_suffix(".partial").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".partial").replace(dest)


def save(name, data):
    path = OUT / (name + ".json")
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def interval(values):
    values = np.array(values, dtype=float)
    if len(values) < 2:
        return [None, None]
    rng = np.random.default_rng(32011202)
    pick = rng.integers(len(values), size=(5000, len(values)))
    return np.quantile(values[pick].mean(axis=1), [.025, .975]).tolist()
