"""Audit a round 12 run record, hashes, paired scenes, and derived summaries."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ROUND_OUTPUT = ROOT / "outputs/part3/round12-20261119"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def truth(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Expected a CSV boolean, got {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=2)
    parser.add_argument("--output", type=Path, help="Optional path for a new verification record")
    args = parser.parse_args()
    run_dir = ROUND_OUTPUT / f"synthetic-{args.attempt:03}"
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checks: list[str] = []

    def verify(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(f"Failed check: {name}")
        checks.append(name)

    verify(run["status"] == "completed", "run completed")
    verify(run["stage"] == "synthetic", "run stage")

    source_hashes = run["source_sha256"]
    for relative, expected in source_hashes.items():
        source = ROOT / Path(relative)
        snapshot = run_dir / "source_snapshot" / Path(relative)
        verify(digest(source) == expected, f"current source hash: {relative}")
        verify(digest(snapshot) == expected, f"source snapshot hash: {relative}")

    output_hashes = run["output_sha256"]
    for relative, expected in output_hashes.items():
        output = ROOT / Path(relative)
        verify(digest(output) == expected, f"output hash: {relative}")

    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    case_rows = rows(run_dir / "per_case.csv")
    candidate_rows = rows(run_dir / "all_candidates.csv")
    summary_rows = rows(run_dir / "summary.csv")
    verify(result["patterns"] == 8 and result["scene_pairs"] == 8, "eight scene pairs")
    verify(result["candidate_views"] == 24, "24 candidate views")
    verify(result["depth_scales"] == [0.9, 1.0, 1.1], "three recorded depth scales")
    verify(len(case_rows) == 48, "48 per-case rows")
    verify(len(candidate_rows) == 384, "384 candidate-evaluation rows")
    verify(len(summary_rows) == 3, "three scale summaries")

    cases_by_key = {}
    pairs_by_scale: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in case_rows:
        key = (row["pattern"], row["occupied"], row["depth_scale"])
        verify(key not in cases_by_key, f"unique per-case key: {key}")
        cases_by_key[key] = row
        pairs_by_scale[(row["pattern"], row["depth_scale"])].append(row)
        occupied = truth(row["occupied"])
        expected_correct = row["planner_state"] == ("hit" if occupied else "clear")
        expected_fixed_correct = row["fixed_state"] == ("hit" if occupied else "clear")
        verify(row["first_state"] == "unknown", f"first-view state unknown: {key}")
        verify(truth(row["planner_correct"]) == expected_correct, f"planner correctness: {key}")
        verify(truth(row["fixed_correct"]) == expected_fixed_correct, f"fixed-view correctness: {key}")
        verify(math.isclose(float(row["selected_movement_m"]), float(row["selected_radius_m"]), abs_tol=1e-9),
               f"selected movement matches radius: {key}")

    for key, pair in pairs_by_scale.items():
        verify(len(pair) == 2 and {row["occupied"] for row in pair} == {"True", "False"},
               f"occupied/empty pair exists: {key}")
        verify(len({row["first_rgb_sha256"] for row in pair}) == 1, f"paired first RGB hash: {key}")
        verify(len({row["first_depth_sha256"] for row in pair}) == 1, f"paired first depth hash: {key}")
        verify(pair[0]["selected_view"] == pair[1]["selected_view"], f"paired planner view: {key}")
        empty_case = next(row for row in pair if row["occupied"] == "False")
        for row in pair:
            verify(row["planner_empty_pair_state"] == empty_case["planner_state"],
                   f"same-view empty-pair outcome: {key}")
            verify(row["fixed_empty_pair_state"] == empty_case["fixed_state"],
                   f"fixed-view empty-pair outcome: {key}")

    candidate_by_key = {}
    candidates_by_case: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in candidate_rows:
        key = (row["pattern"], row["occupied"], row["candidate"])
        verify(key not in candidate_by_key, f"unique candidate row: {key}")
        candidate_by_key[key] = row
        candidates_by_case[(row["pattern"], row["occupied"])].append(row)
        occupied = truth(row["occupied"])
        expected_correct = row["observed_state"] == ("hit" if occupied else "clear")
        verify(truth(row["correct"]) == expected_correct, f"candidate correctness: {key}")
        if not occupied:
            verify(row["empty_pair_state"] == row["observed_state"], f"empty candidate pair: {key}")
        else:
            empty_row = candidate_by_key.get((row["pattern"], "False", row["candidate"]))
            if empty_row is None:
                empty_row = next(item for item in candidate_rows
                                 if item["pattern"] == row["pattern"] and item["occupied"] == "False"
                                 and item["candidate"] == row["candidate"])
            verify(row["empty_pair_state"] == empty_row["observed_state"], f"occupied candidate pair: {key}")

    for key, group in candidates_by_case.items():
        verify(len(group) == 24 and len({row["candidate"] for row in group}) == 24,
               f"24 unique candidates for scene: {key}")

    for row in case_rows:
        if float(row["depth_scale"]) != 1.0:
            continue
        occupied = row["occupied"]
        candidate = candidate_by_key[(row["pattern"], occupied, row["selected_view"])]
        verify(row["planner_state"] == candidate["observed_state"],
               f"nominal selected-view state: {row['pattern']}, {occupied}")
        verify(row["planner_empty_pair_state"] == candidate["empty_pair_state"],
               f"nominal selected-view empty state: {row['pattern']}, {occupied}")
        group = candidates_by_case[(row["pattern"], occupied)]
        ranked = sorted(group, key=lambda item:(-float(item["predicted_unoccluded_fraction"]),
                                                 float(item["radius_m"]), float(item["azimuth_deg"])))
        verify(row["selected_view"] == ranked[0]["candidate"],
               f"nominal planner ranking: {row['pattern']}, {occupied}")

    static_scores = []
    for name in sorted({row["candidate"] for row in candidate_rows}):
        group = [row for row in candidate_rows if row["candidate"] == name]
        correct = [row for row in group if truth(row["correct"])]
        static_scores.append({
            "candidate": name,
            "radius_m": float(group[0]["radius_m"]),
            "azimuth_deg": int(group[0]["azimuth_deg"]),
            "correct_cases": len(correct),
            "collision_hits": sum(truth(row["occupied"]) for row in correct),
            "clear_answers": sum(not truth(row["occupied"]) for row in correct),
        })
    best_static = sorted(static_scores,
                         key=lambda item:(-item["correct_cases"], item["radius_m"], item["azimuth_deg"]))[0]

    oracle_by_case = {}
    for key, group in candidates_by_case.items():
        oracle_by_case[key] = any(truth(row["correct"]) for row in group)
    candidate_oracle = {
        "correct_cases": sum(oracle_by_case.values()),
        "collision_hits": sum(correct for (pattern, occupied), correct in oracle_by_case.items()
                               if truth(occupied)),
        "clear_answers": sum(correct for (pattern, occupied), correct in oracle_by_case.items()
                              if not truth(occupied)),
    }

    summary_by_scale = {row["depth_scale"]: row for row in summary_rows}
    per_scale = []
    for scale in ("0.9", "1.0", "1.1"):
        group = [row for row in case_rows if row["depth_scale"] == scale]
        summary = summary_by_scale[scale]
        planner_states = {state:sum(row["planner_state"] == state for row in group)
                          for state in ("hit", "clear", "unknown")}
        fixed_states = {state:sum(row["fixed_state"] == state for row in group)
                        for state in ("hit", "clear", "unknown")}
        planner_correct = sum(truth(row["planner_correct"]) for row in group)
        fixed_correct = sum(truth(row["fixed_correct"]) for row in group)
        pair_gains = []
        for pattern in sorted({row["pattern"] for row in group}):
            pair = [row for row in group if row["pattern"] == pattern]
            pair_gains.append(sum(truth(row["planner_correct"]) for row in pair) -
                              sum(truth(row["fixed_correct"]) for row in pair))
        expected = {
            "cases": len(group),
            "left_images_identical_pairs": len({row["pattern"] for row in group}),
            "planner_hit_cases": planner_states["hit"],
            "planner_clear_cases": planner_states["clear"],
            "planner_unknown_cases": planner_states["unknown"],
            "planner_collision_hits": sum(row["planner_state"] == "hit" and truth(row["occupied"]) for row in group),
            "planner_clear_answers": sum(row["planner_state"] == "clear" and not truth(row["occupied"]) for row in group),
            "planner_false_collision_cases": sum(row["planner_state"] == "hit" and not truth(row["occupied"]) for row in group),
            "planner_false_clear_cases": sum(row["planner_state"] == "clear" and truth(row["occupied"]) for row in group),
            "planner_correct_cases": planner_correct,
            "fixed_hit_cases": fixed_states["hit"],
            "fixed_clear_cases": fixed_states["clear"],
            "fixed_unknown_cases": fixed_states["unknown"],
            "fixed_collision_hits": sum(row["fixed_state"] == "hit" and truth(row["occupied"]) for row in group),
            "fixed_clear_answers": sum(row["fixed_state"] == "clear" and not truth(row["occupied"]) for row in group),
            "fixed_false_collision_cases": sum(row["fixed_state"] == "hit" and not truth(row["occupied"]) for row in group),
            "fixed_false_clear_cases": sum(row["fixed_state"] == "clear" and truth(row["occupied"]) for row in group),
            "fixed_correct_cases": fixed_correct,
            "planner_minus_fixed_correct_cases": sum(pair_gains),
            "planner_helped_pairs": sum(gain > 0 for gain in pair_gains),
            "planner_hurt_pairs": sum(gain < 0 for gain in pair_gains),
            "planner_unchanged_pairs": sum(gain == 0 for gain in pair_gains),
        }
        for field, value in expected.items():
            verify(int(summary[field]) == value, f"summary field {field} at scale {scale}")
        mean_move = sum(float(row["selected_movement_m"]) for row in group) / len(group)
        verify(math.isclose(float(summary["planner_mean_movement_m"]), mean_move, abs_tol=1e-8),
               f"mean planner movement at scale {scale}")
        per_scale.append({
            "depth_scale": float(scale),
            "cases": len(group),
            "planner_states": planner_states,
            "planner_correct_cases": planner_correct,
            "fixed_states": fixed_states,
            "fixed_correct_cases": fixed_correct,
            "planner_minus_fixed_correct_cases": sum(pair_gains),
            "planner_mean_movement_m": mean_move,
        })

    nominal_summary = summary_by_scale["1.0"]
    verify(nominal_summary["best_static_candidate"] == best_static["candidate"], "best static candidate label")
    verify(int(nominal_summary["best_static_correct_cases"]) == best_static["correct_cases"],
           "best static candidate accuracy")
    verify(int(nominal_summary["best_static_collision_hits"]) == best_static["collision_hits"],
           "best static collision hits")
    verify(int(nominal_summary["best_static_clear_answers"]) == best_static["clear_answers"],
           "best static clear answers")
    verify(int(nominal_summary["candidate_oracle_correct_cases"]) == candidate_oracle["correct_cases"],
           "candidate oracle accuracy")
    verify(int(nominal_summary["candidate_oracle_collision_hits"]) == candidate_oracle["collision_hits"],
           "candidate oracle collision hits")
    verify(int(nominal_summary["candidate_oracle_clear_answers"]) == candidate_oracle["clear_answers"],
           "candidate oracle clear answers")

    qa = {
        "status": "passed",
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_run": run_dir.name,
        "run_status": run["status"],
        "checks_passed": len(checks),
        "experiment": {
            "scene_pairs": result["scene_pairs"],
            "candidate_views": result["candidate_views"],
            "per_case_rows": len(case_rows),
            "candidate_rows": len(candidate_rows),
            "scales": per_scale,
        },
        "nominal_static_view_comparison": {
            "best_static_candidate_same_cases_posthoc": best_static,
            "scene_specific_candidate_hindsight_upper_bound": candidate_oracle,
        },
        "provenance": {
            "run_record_sha256": digest(run_path),
            "source_sha256": source_hashes,
            "output_sha256": output_hashes,
        },
    }
    qa_path = args.output or (ROUND_OUTPUT / "DELIVERY_QA.json")
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": qa["status"], "checks_passed": len(checks), "qa": str(qa_path)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
