"""Independently review saved Depth Pro video-donor outputs without rerunning inference."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/research_pilots_20261127"
sys.path.insert(0, str(TOOLS))

from pilot_io import document  # noqa: E402
from video_depth_pro_continuous import first_two_frame_recovery  # noqa: E402


RUN_DIR = ROOT / "outputs/part3/research-pilots-20261127/video-depth-pro-continuous-003"
BASE_DIR = ROOT / "outputs/part3/research-pilots-20261127/video-thin-recovery-002"
SOURCE = TOOLS / "video_depth_pro_continuous.py"
SPEC = TOOLS / "video_depth_pro_continuous_spec.json"
VIDEO_SPEC = TOOLS / "video_thin_recovery_spec.json"
OUT_DIR = ROOT / "outputs/part3/independent-evaluation-20261203/depth-pro-continuous-review-001"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_rows():
    return read_csv(RUN_DIR / "per-frame.csv"), read_csv(RUN_DIR / "anchor-comparison.csv")


def check_run_receipt():
    receipt = document(RUN_DIR / "run.json")
    snapshot = RUN_DIR / "source_snapshot/video_depth_pro_continuous.py"
    output_hashes = {name: sha256(ROOT / name) for name in receipt["output_sha256"]}
    assert output_hashes == receipt["output_sha256"]
    assert sha256(snapshot) == receipt["source_sha256"]["tools/research_pilots_20261127/video_depth_pro_continuous.py"]
    assert sha256(SOURCE) != sha256(snapshot), "Expected the current source to differ from the archived run source."
    return receipt, output_hashes, sha256(SOURCE), sha256(snapshot)


def summarize_counts(frame_rows, anchor_rows):
    frame_summary = {}
    for arm in ("thin", "reveal"):
        for kind in ("rod", "paint"):
            rows = [row for row in frame_rows if row["arm"] == arm and row["kind"] == kind]
            frame_summary[f"{arm}_{kind}"] = {
                "unique_layout_frames": len({(row["layout"], int(row["frame"])) for row in rows}),
                "target_strip_observations": len(rows),
                "detections_joint_02": sum(int(row["joint_02"]) for row in rows),
                "detections_joint_03": sum(int(row["joint_03"]) for row in rows),
                "detections_joint_05": sum(int(row["joint_05"]) for row in rows),
                "layouts": len({row["layout"] for row in rows}),
            }

    matched_summary = {}
    per_layout = {}
    for threshold in ("02", "03", "05"):
        threshold_summary = {}
        for arm, kind in (("thin", "rod"), ("thin", "paint"), ("reveal", "rod")):
            selected = [row for row in anchor_rows if row["arm"] == arm and row["kind"] == kind]
            threshold_summary[f"{arm}_{kind}"] = {
                method: sum(int(row[f"joint_{threshold}"]) for row in selected if row["method"] == method)
                for method in ("depth_pro", "ordered", "repeat", "dav2")
            }
        matched_summary[threshold] = threshold_summary

    threshold = "03"
    for layout in sorted({row["layout"] for row in anchor_rows}):
        per_layout[layout] = {}
        for arm, kind in (("thin", "rod"), ("thin", "paint"), ("reveal", "rod")):
            selected = [row for row in anchor_rows if row["layout"] == layout and row["arm"] == arm and row["kind"] == kind]
            per_layout[layout][f"{arm}_{kind}"] = {
                method: sum(int(row[f"joint_{threshold}"]) for row in selected if row["method"] == method)
                for method in ("depth_pro", "ordered", "repeat", "dav2")
            }
    return frame_summary, matched_summary, per_layout


def matched_anchor_recovery(frame_rows, anchor_rows):
    depth_pro = defaultdict(list)
    for row in frame_rows:
        if row["arm"] == "reveal" and row["kind"] == "rod":
            depth_pro[(row["layout"], int(row["strip"]))].append(row)

    by_layout = {}
    by_method = {method: [] for method in ("depth_pro", "ordered", "repeat", "dav2")}
    rod_layouts = sorted({row["layout"] for row in anchor_rows if row["arm"] == "reveal" and row["kind"] == "rod"})
    for layout in rod_layouts:
        strip = next(int(row["strip"]) for row in anchor_rows
                     if row["layout"] == layout and row["arm"] == "reveal" and row["kind"] == "rod")
        sequence = {method: [] for method in by_method}
        sequence["depth_pro"] = [row for row in depth_pro[(layout, strip)] if 16 <= int(row["frame"]) <= 23]
        sequence["depth_pro"].sort(key=lambda row: int(row["frame"]))
        for row in anchor_rows:
            if row["layout"] == layout and row["arm"] == "reveal" and row["kind"] == "rod":
                sequence[row["method"]].append(row)
        layout_result = {}
        for method, rows in sequence.items():
            rows.sort(key=lambda row: int(row["frame"]))
            visible = [row for row in rows if int(row["frame"]) >= 18]
            covered = [row for row in rows if 16 <= int(row["frame"]) <= 17]
            recovery = first_two_frame_recovery(rows, first_visible=18)
            item = {
                "two_consecutive_frame_delay": recovery,
                "detections_after_reveal_joint_03": sum(int(row["joint_03"]) for row in visible),
                "covered_false_detections_joint_03": sum(int(row["joint_03"]) for row in covered),
            }
            layout_result[method] = item
            if recovery is not None:
                by_method[method].append(recovery)
        by_layout[layout] = layout_result
    return {
        "layouts_with_rod_reveal": len(by_layout),
        "comparison_window": "The same eight predeclared reveal anchors, frames 16-23, for all methods. Frames 16-17 are covered and frames 18-23 are visible.",
        "by_layout": by_layout,
        "aggregate": {
            method: {
                "layouts_with_two_frame_recovery": len(by_method[method]),
                "median_delay_frames_when_recovered": float(np.median(by_method[method])) if by_method[method] else None,
                "recovered_layout_delays": by_method[method],
            }
            for method in ("depth_pro", "ordered", "repeat", "dav2")
        },
    }


def main():
    receipt, output_hashes, current_source_hash, archived_source_hash = check_run_receipt()
    frame_rows, anchor_rows = read_rows()
    assert len(frame_rows) == 3072
    assert len(anchor_rows) == 1152
    assert len({(r["layout"], r["arm"], int(r["frame"]), int(r["strip"])) for r in frame_rows}) == len(frame_rows)
    assert len({(r["layout"], r["arm"], int(r["frame"]), int(r["strip"]), r["method"]) for r in anchor_rows}) == len(anchor_rows)
    assert len({(r["layout"], r["arm"], int(r["frame"]), int(r["strip"])) for r in anchor_rows}) == 288
    frame_summary, matched_summary, per_layout = summarize_counts(frame_rows, anchor_rows)
    recovery = matched_anchor_recovery(frame_rows, anchor_rows)
    result = {
        "status": "completed",
        "analysis": "Independent recalculation from saved CSV and cached control profiles. No model inference was run.",
        "original_run_status": receipt["status"],
        "original_run_source_sha256": archived_source_hash,
        "current_source_sha256_after_count_correction": current_source_hash,
        "original_output_sha256_verified": output_hashes,
        "frame_rows": len(frame_rows),
        "matched_anchor_rows": len(anchor_rows),
        "unique_matched_targets": 288,
        "full_sequence_counts": frame_summary,
        "matched_anchor_detections_by_threshold": matched_summary,
        "matched_anchor_joint_03_by_layout": per_layout,
        "matched_anchor_reveal_recovery_joint_03": recovery,
        "inputs_sha256": {
            "run.json": sha256(RUN_DIR / "run.json"),
            "result.json": sha256(RUN_DIR / "result.json"),
            "per-frame.csv": sha256(RUN_DIR / "per-frame.csv"),
            "anchor-comparison.csv": sha256(RUN_DIR / "anchor-comparison.csv"),
            "baseline_profiles.npz": sha256(BASE_DIR / "profiles.npz"),
            "video_depth_pro_continuous_spec.json": sha256(SPEC),
            "video_thin_recovery_spec.json": sha256(VIDEO_SPEC),
        },
        "reviewer_script_sha256": sha256(Path(__file__)),
        "test_scope": "Development-only synthetic sequences and cached controls. Frozen NYUv2 test RGB, depth, and predictions were not accessed.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
