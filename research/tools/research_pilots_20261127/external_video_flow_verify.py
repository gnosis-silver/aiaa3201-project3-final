"""Verify the published seven-clip score tables and pooled-median bounds on CPU."""

import argparse
import ast
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from external_video_flow import PILOTS
from external_video_inputs import CLIPS, LEDGER, ORIGINAL, SOURCE
from external_video_replay import SPEC, decoded_frames
from pilot_io import ROOT, dev_core, document, fingerprints


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(got, expected):
    assert isclose(float(got), float(expected), rel_tol=1e-10, abs_tol=1e-12), (got, expected)


def check_histogram(scores, table, bins):
    gaps = []
    for index, owner in enumerate(("DAv2", "VDA")):
        counts = np.cumsum(scores[index])
        assert len(counts) == bins + 1 and counts[-1] == int(table["points"])
        for name, q in (("median", .50), ("p95", .95)):
            rank = (counts[-1] - 1) * q
            a, b = np.searchsorted(counts, [np.floor(rank), np.ceil(rank)], side="right")
            lower_edge = a + (b - a) * (rank % 1.)
            minimum = lower_edge / bins
            maximum = min(1., (lower_edge + 1) / bins)
            actual = float(table[f"{owner}_{name}"])
            assert minimum - 1e-12 <= actual <= maximum + 1e-12
            gaps.append(actual - minimum)
    return max(gaps)


def verify_ledger(folder, result):
    clip_rows = records(folder / "by-clip.csv")
    pair_rows = records(folder / "per-pair.csv")
    categories = records(folder / "by-rgb-group.csv")
    source = {r["id"]: r for r in document(LEDGER)["clips"]}
    assert result["clips"] == list(source)
    expected_protocols = result["protocols"]
    by_pair, by_clip, by_group = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in pair_rows:
        clip, arm, frame = row["clip"], row["protocol"], int(row["frame"])
        assert 1 <= frame < source[clip]["frames"]
        close(row["seconds"], frame / source[clip]["fps"])
        points, pixels = [int(row[k]) for k in ("points", "available_pixels")]
        assert 0 <= points <= pixels
        for name in ("DAv2_median", "VDA_median"):
            if points:
                assert 0. <= float(row[name]) <= 1.
            else:
                assert not row[name]
        by_pair[clip, frame].append(row)
        by_clip[clip, arm].append(row)
        by_group[clip, arm, row["rgb_group"]].append(row)
    assert len(by_pair) == result["frame_pairs"] == sum(r["frames"] - 1 for r in source.values())
    for rows in by_pair.values():
        assert [r["protocol"] for r in rows] == expected_protocols
        assert len({r["rgb_group"] for r in rows}) == len({r["available_pixels"] for r in rows}) == 1
        a, b, c, d = [int(r["points"]) for r in rows]
        assert a >= b == c >= d
    for row in categories:
        values = by_group.pop((row["clip"], row["protocol"], row["rgb_group"]))
        used = [r for r in values if int(r["points"]) > 0]
        assert len(values) == int(row["total_pairs"]) and len(used) == int(row["scored_pairs"])
        close(row["coverage"], sum(int(r["points"]) for r in values) / sum(int(r["available_pixels"]) for r in values))
        if used:
            da, vda = [median(float(r[name + "_median"]) for r in used) for name in ("DAv2", "VDA")]
            close(row["DAv2_pair_medians_median"], da)
            close(row["VDA_pair_medians_median"], vda)
            close(row["reduction_pct"], 100 * (1 - vda / max(da, 1e-12)))
    assert not by_group
    with np.load(folder / "residual-histograms.npz", allow_pickle=False) as data:
        histograms = data["counts"]
    assert histograms.shape == (len(source), len(expected_protocols), 2, result["bins"] + 1)
    assert np.issubdtype(histograms.dtype, np.integer) and (histograms >= 0).all()
    maximum_gap = 0.
    aggregate = defaultdict(list)
    for row in clip_rows:
        clip, arm = row["clip"], row["protocol"]
        values = by_clip.pop((clip, arm))
        assert sum(int(r["points"]) for r in values) == int(row["points"])
        assert sum(int(r["available_pixels"]) for r in values) == int(row["available_pixels"])
        close(row["coverage"], int(row["points"]) / int(row["available_pixels"]))
        close(row["reduction_pct"], 100 * (1 - float(row["VDA_median"]) / max(float(row["DAv2_median"]), 1e-12)))
        maximum_gap = max(maximum_gap, check_histogram(
            histograms[result["clips"].index(clip), expected_protocols.index(arm)], row, result["bins"]))
        aggregate[arm].append(row)
    assert not by_clip
    for arm, rows in aggregate.items():
        actual = result["original_score_each_clip"][arm]
        close(actual["mean_reduction_pct"], mean(float(r["reduction_pct"]) for r in rows))
        close(actual["mean_clip_coverage"], mean(float(r["coverage"]) for r in rows))
        assert actual["lower_in_vda"] == sum(float(r["reduction_pct"]) > 0. for r in rows)
    return dict(frame_pairs=len(by_pair), pair_rows=len(pair_rows), clip_rows=len(clip_rows), rgb_group_rows=len(categories),
                pooled_quantile_max_distance_from_histogram_lower_bound=maximum_gap)


def compare_packaged_code(folder, result):
    """Use the original function on the full shortest clip with the same prediction caches."""
    cfg = document(SPEC)["external-video-flow"]
    replay = PILOTS / f"external-video-replay-{cfg['replay_attempt']:03d}"
    source = document(LEDGER)
    assert dev_core.legacy.sha(ORIGINAL) == source["scoring_script_sha256"]
    parsed = ast.parse(ORIGINAL.read_text(encoding="utf-8"))
    function = next(node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "temporal_metrics")
    namespace = {"cv2": cv2, "np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(ORIGINAL), "exec"), namespace)
    clip = min(source["clips"], key=lambda r: r["frames"])
    row = next(r for r in records(folder / "by-clip.csv") if r["clip"] == clip["id"] and r["protocol"] == "original")
    with np.load(replay / f"{clip['id']}.npz", allow_pickle=False) as data:
        shape = data["DAv2"].shape[1:]
        grays = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), shape[::-1])
                 for frame in decoded_frames(CLIPS / clip["file"], clip)]
        gaps = {}
        for name in result["models"]:
            original = namespace["temporal_metrics"](data[name], grays)
            for field, key in (("median", "warped_median"), ("p95", "warped_p95")):
                error = abs(float(row[f"{name}_{field}"]) - original[key])
                assert error < 2e-8, (name, field, error)
                gaps[f"{name}_{field}"] = error
    return dict(clip=clip["id"], frames=clip["frames"], exact_original_function_gaps=gaps)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--attempt", type=int, required=True)
    cli.add_argument("--compare-original", action="store_true",
                     help="also compare against the packaged CPU scoring function with local video and predictions")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(2)
    folder = PILOTS / f"external-video-flow-{args.attempt:03d}"
    receipt_path = folder / "run.json"
    receipt = document(receipt_path)
    assert receipt["status"] == "completed"
    assert receipt["output_sha256"] == fingerprints([ROOT / name for name in receipt["output_sha256"]])
    result = document(folder / "result.json")
    report = dict(status="verified", scoring_receipt_sha256=dev_core.legacy.sha(receipt_path),
                  source_ledger_sha256=dev_core.legacy.sha(LEDGER), **verify_ledger(folder, result))
    if args.compare_original:
        report["packaged_code_check"] = compare_packaged_code(folder, result)
    if args.output:
        assert not args.output.exists()
        dev_core.dump(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
