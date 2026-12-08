"""Recompute the shared-frame summaries and verify the distributed result files."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/part3/research-pilots-20261127"
SOURCE = ROOT / "sources/partner-deliveries/2026-11-29-tum/shared-frame-metrics.csv"
GROUP = ("sequence", "image_grid", "reference", "region")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, expected):
    assert isclose(float(actual), expected, abs_tol=1e-12, rel_tol=0.), (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--write-receipt", action="store_true")
    args = parser.parse_args()
    folder = OUT / f"tum-shared-frames-{args.attempt:03}"
    receipt = json.loads((folder / "run.json").read_text(encoding="utf-8-sig"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8-sig"))
    cfg = json.loads(Path(__file__).with_name("tum_shared_frames_spec.json").read_text(encoding="utf-8-sig"))["tum-shared-frames"]
    assert receipt["status"] == "completed"
    for path, sha256 in receipt["output_sha256"].items():
        assert digest(ROOT / path) == sha256
    assert digest(SOURCE) == receipt["input_sha256"][SOURCE.relative_to(ROOT).as_posix()]
    for name in ("tum_shared_frames.py", "tum_shared_frames_spec.json"):
        source = Path(__file__).with_name(name)
        assert digest(source) == receipt["source_sha256"][source.relative_to(ROOT).as_posix()]

    scores = rows(folder / "per-frame.csv")
    partner = {(r["sequence"], r["frame"]): r for r in rows(SOURCE)}
    assert len(partner) == result["frames"] == 72
    groups = defaultdict(dict)
    for row in scores:
        key = tuple(row[k] for k in (*GROUP, "method"))
        assert row["frame"] not in groups[key]
        original = partner[row["sequence"], row["frame"]]
        assert all(row[k] == original[k] for k in ("block", "rgb_file", "depth_file"))
        assert float(row["absrel"]) + 1e-12 >= abs(float(row["signed"]))
        groups[key][row["frame"]] = row
    comparisons = rows(folder / "paired.csv")
    summary = rows(folder / "summary.csv")
    assert len(scores) == result["score_rows"]
    assert len(summary) == len(groups) == result["summary_rows"]
    assert len(comparisons) == result["comparison_rows"]
    for row in summary:
        entries = groups[tuple(row[k] for k in (*GROUP, "method"))]
        assert int(row["frames"]) == len(entries)
        assert int(row["pixels"]) == sum(int(item["pixels"]) for item in entries.values())
        for metric in ("absrel", "signed", "rmse", "delta1"):
            compare(row[metric], fmean(float(item[metric]) for item in entries.values()))
    for row in comparisons:
        key = tuple(row[k] for k in GROUP)
        control, arm = groups[(*key, "raw")], groups[(*key, row["method"])]
        assert control.keys() == arm.keys()
        assert all(control[k]["pixels"] == arm[k]["pixels"] for k in control)
        diff = [float(a["absrel"]) - float(control[i]["absrel"]) for i, a in arm.items()]
        compare(row["absrel_change"], fmean(diff))
        assert int(row["worsened"]) == sum(d > 0. for d in diff)
        assert int(row["major_regressions"]) == sum(d > cfg["large_frame_change_absrel"] for d in diff)

    partner_check = rows(folder / "partner-check.csv")
    assert len(partner_check) == 2 * len(partner)
    n_exact_support = 0
    max_gap = defaultdict(float)
    for row in partner_check:
        seq, frame = row["sequence"], row["frame"]
        side = "raw" if row["method"] == "raw" else "strict"
        current = groups[seq, "native", "partner", "all", row["method"]][frame]
        initial = partner[seq, frame]
        assert current["pixels"] == row["pixels"] == initial[f"{side}_crop_pixels"]
        n_exact_support += 1
        for metric in ("absrel", "rmse", "delta1"):
            value = float(initial[f"{side}_crop_{metric}"])
            compare(row[f"partner_{metric}"], value)
            delta = float(current[metric]) - value
            compare(row[f"local_minus_partner_{metric}"], delta)
            max_gap[metric] = max(max_gap[metric], abs(delta))
    compare(result["partner_max_absrel_gap"], max_gap["absrel"])
    for figure in result["figures"]:
        seq, frame = figure["sequence"], str(figure["frame"])
        base, strict = [groups[seq, "native", "partner", "all", m][frame] for m in ("raw", "strict003")]
        compare(figure["absrel_change"], float(strict["absrel"]) - float(base["absrel"]))
        assert (figure["absrel_change"] > 0) == (cfg["examples"][seq] == "worsened")
        with Image.open(folder / figure["file"]) as image:
            image.verify()
    verification = dict(status="verified", per_frame_rows=len(scores), summary_rows=len(summary), paired_rows=len(comparisons),
                        matching_partner_pixel_counts=n_exact_support, maximum_metric_gaps=max_gap,
                        run_sha256=digest(folder / "run.json"))
    if args.write_receipt:
        (OUT / f"tum-shared-frames-verification-{args.attempt:03}.json").write_text(
            json.dumps(verification, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
