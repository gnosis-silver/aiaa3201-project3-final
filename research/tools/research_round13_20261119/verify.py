"""Verify round 13 provenance, pose joins, score ranges, and analysis summaries."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze

QUERY_DIR = ROOT / "outputs/part3/round11-20261119/queries-004"
SCORE11_DIR = ROOT / "outputs/part3/round11-20261119/score-006"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def bool_value(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Expected boolean string, got {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    folder = ROOT / f"outputs/part3/round13-20261119/observed-right-{args.attempt:03}"
    checks = 0

    def verify(condition: bool, name: str) -> None:
        nonlocal checks
        if not condition:
            raise AssertionError(f"Failed check: {name}")
        checks += 1

    run_path = folder / "run.json"
    run = read_json(run_path)
    verify(run["status"] == "completed", "score run completed")
    verify(run["stage"] == "observed_right_geometry_score", "score run stage")
    for relative, expected in run["source_sha256"].items():
        source = ROOT / relative
        snapshot = folder / "source_snapshot" / relative
        verify(digest(source) == expected, f"current source hash {relative}")
        verify(digest(snapshot) == expected, f"source snapshot hash {relative}")
    for relative, expected in run["input_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"input hash {relative}")
    for relative, expected in run["output_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"score output hash {relative}")

    query_doc = read_json(QUERY_DIR / "queries.json")
    poses = {(row["scene"], int(row["query_id"])): row for row in query_doc["boxes"]}
    paired_rows = read_csv(SCORE11_DIR / "paired_views.csv")
    per_rows = read_csv(SCORE11_DIR / "per_view.csv")
    paired = {(row["scene"], int(row["query_id"]), float(row["tolerance_m"])): row for row in paired_rows}
    per_view = {(row["scene"], int(row["query_id"]), float(row["tolerance_m"]), row["view"]): row
                for row in per_rows}
    rows = read_csv(folder / "per_pose.csv")
    verify(len(poses) == 891, "frozen query count")
    verify(len(paired) == 1782 and len(per_view) == 3564, "round 11 ledger dimensions")
    verify(len(rows) == 1782, "round 13 pose/tolerance count")
    verify(len({(row["scene"], int(row["query_id"]), float(row["tolerance_m"])) for row in rows}) == len(rows),
           "unique round 13 keys")

    for row in rows:
        scene = row["scene"]
        query_id = int(row["query_id"])
        tolerance = float(row["tolerance_m"])
        pair = paired[(scene, query_id, tolerance)]
        left = per_view[(scene, query_id, tolerance, "left")]
        right = per_view[(scene, query_id, tolerance, "right")]
        verify(row["left_state"] == pair["left_state"] == left["supported_state"],
               f"left state join {scene}/{query_id}/{tolerance}")
        verify(row["right_state"] == pair["right_state"] == right["supported_state"],
               f"right state join {scene}/{query_id}/{tolerance}")
        verify(bool_value(row["left_unknown_right_resolved"]) ==
               bool_value(pair["left_unknown_right_resolved"]), f"resolution label {scene}/{query_id}/{tolerance}")
        verify(bool_value(row["new_collision"]) == bool_value(pair["left_unknown_right_hit"]),
               f"collision label {scene}/{query_id}/{tolerance}")
        verify(bool_value(row["new_clear"]) == bool_value(pair["left_unknown_right_clear"]),
               f"clear label {scene}/{query_id}/{tolerance}")
        rays = int(right["supported_rays"])
        known = rays - int(right["supported_invalid_pixels"])
        verify(int(row["right_query_rays"]) == rays, f"right query ray count {scene}/{query_id}/{tolerance}")
        verify(int(row["right_reference_valid_rays"]) == known,
               f"right valid reference rays {scene}/{query_id}/{tolerance}")
        expected_valid_fraction = known / rays if rays else 0.0
        verify(math.isclose(float(row["right_reference_valid_fraction"]), expected_valid_fraction,
                            rel_tol=0.0, abs_tol=1e-12), f"right valid fraction {scene}/{query_id}/{tolerance}")
        predicted = float(row["predicted_unoccluded_fraction"])
        predicted_rays = int(row["predicted_total_rays"])
        predicted_blocked = int(row["predicted_blocked_rays"])
        verify(0.0 <= predicted <= 1.0, f"score range {scene}/{query_id}/{tolerance}")
        verify(predicted_rays > 0 and 0 <= predicted_blocked <= predicted_rays,
               f"predicted ray counts {scene}/{query_id}/{tolerance}")
        verify((scene, query_id) in poses and poses[(scene, query_id)]["scene"] == scene,
               f"pose source membership {scene}/{query_id}")

    verify(run["stage"] == "observed_right_geometry_score", "score stage remains explicit")
    score_result = read_json(folder / "result.json")
    verify(score_result["source_depth"] == "left disp0 structural-light reference depth only",
           "prediction source disclosed")
    verify(score_result["outcome"] == "right supported state from frozen round 11 reference ledger",
           "outcome source disclosed")

    analysis_run_path = folder / "analysis_run.json"
    analysis_run = read_json(analysis_run_path)
    verify(analysis_run["status"] == "completed", "analysis run completed")
    for relative, expected in analysis_run["source_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis source hash {relative}")
        verify(digest(folder / "source_snapshot" / relative) == expected,
               f"analysis source snapshot hash {relative}")
    for relative, expected in analysis_run["input_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis input hash {relative}")
    for relative, expected in analysis_run["output_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis output hash {relative}")

    analysis_doc = read_json(folder / "analysis.json")
    verify(analysis_doc["status"] == "completed", "analysis complete")
    expected_summaries = [analyze.summarize(rows, tolerance)[0] for tolerance in (0.02, 0.05)]
    verify(len(analysis_doc["summaries"]) == 2, "two tolerance summaries")
    for expected_summary, actual_summary in zip(expected_summaries, analysis_doc["summaries"], strict=True):
        verify(expected_summary.keys() == actual_summary.keys(),
               f"summary fields for tolerance {expected_summary['tolerance_m']}")
        for key, expected in expected_summary.items():
            actual = actual_summary[key]
            if isinstance(expected, float):
                verify(math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12),
                       f"summary {key} at tolerance {expected_summary['tolerance_m']}")
            else:
                verify(actual == expected, f"summary {key} at tolerance {expected_summary['tolerance_m']}")

    scene_rows = read_csv(folder / "per_scene.csv")
    rank_rows = read_csv(folder / "ranked_unknown.csv")
    verify(len(scene_rows) == 22, "scene summary rows")
    verify(len(rank_rows) == sum(row["left_state"] == "unknown" for row in rows), "ranked unknown rows")
    for tolerance, expected_resolved, expected_unknown in ((0.02, 11, 842), (0.05, 12, 852)):
        subset = [row for row in rows if float(row["tolerance_m"]) == tolerance]
        unknown = [row for row in subset if row["left_state"] == "unknown"]
        verify(len(unknown) == expected_unknown, f"left unknown total at {tolerance}")
        verify(sum(bool_value(row["left_unknown_right_resolved"]) for row in unknown) == expected_resolved,
               f"resolved total at {tolerance}")

    qa = {
        "status": "passed",
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_run": folder.name,
        "checks_passed": checks,
        "scenes": 11,
        "poses": 891,
        "scored_rows": len(rows),
        "scores_use_left_reference_only": True,
        "right_reference_used_only_as_outcome_source": True,
        "summaries": analysis_doc["summaries"],
        "run_record_sha256": digest(run_path),
        "analysis_record_sha256": digest(analysis_run_path),
        "source_sha256": run["source_sha256"],
        "input_sha256": run["input_sha256"],
        "score_output_sha256": run["output_sha256"],
        "analysis_output_sha256": analysis_run["output_sha256"],
    }
    qa_path = ROOT / "outputs/part3/round13-20261119/DELIVERY_QA.json"
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "checks_passed": checks, "qa": str(qa_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
