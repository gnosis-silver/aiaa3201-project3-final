"""Check experiment scope, matched controls, and published numerical evidence."""
from __future__ import annotations

import csv
import importlib.util
from collections import defaultdict

import numpy as np

from run import OUTPUT, ROOT, dev_core
from protocol import cv_tables, document

SELECTED = ("pair-geometry-001", "pair-selection-002", "calibration-001", "crop-cards-002",
            "narrow-cards-001", "stereo-holdout-001", "video-events-002")


def csv_rows(run, filename):
    with (OUTPUT / run / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def result(run):
    return document(OUTPUT / run / "result.json")


def assert_mean(rows, recorded, column, tolerance=1e-10):
    mean = float(np.mean([float(r[column]) for r in rows if r[column] != ""]))
    assert abs(mean-recorded[column]) < tolerance, (column, mean, recorded[column])


def check_inputs():
    # Reuse the second-round frozen-file checks. Only their read-only routine
    # is called, so no earlier receipts are updated.
    previous = ROOT / "tools/research_directions_20261118/verify.py"
    specification = importlib.util.spec_from_file_location("earlier_verification", previous)
    checks = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(checks)
    return checks.check_inputs()


def check_runs():
    attempts = {}
    sha = dev_core.legacy.sha
    for marker in sorted(OUTPUT.glob("*/run.json")):
        info = document(marker)
        attempts[marker.parent.name] = info["status"]
        assert info["status"] in ("completed", "failed")
        for relative, digest in info["source_sha256"].items():
            assert sha(marker.parent / "source_snapshot" / relative) == digest, (relative, marker)
        if info["status"] == "completed":
            assert document(marker.parent/"result.json")
    assert all(attempts.get(run) == "completed" for run in SELECTED)
    return attempts


def check_geometry():
    run = "pair-geometry-001"
    roster = defaultdict(list)
    for row in csv_rows(run, "selected_pairs.csv"):
        assert float(row["gt_near"]) > float(row["gt_far"])
        assert float(row["estimated_near"]) <= float(row["estimated_far"])
        roster[row["scene"]].append(row)
    assert len(roster) == 15
    for scene, rows in roster.items():
        all_endpoints = [int(r[k]) for r in rows for k in ("near", "far")]
        assert len(all_endpoints) == len(set(all_endpoints))
        with np.load(OUTPUT/run/f"{scene}_input.npz", allow_pickle=False) as src:
            assert np.array_equal(src["selected_near"], [int(r["near"]) for r in rows])
            assert np.array_equal(src["selected_far"], [int(r["far"]) for r in rows])
            assert np.isfinite(src["depth"]).all() and np.min(src["depth"]) > 0
    rows = csv_rows(run, "per_scene.csv")
    summary = result(run)
    assert summary["selected_pairs"] == sum(map(len, roster.values()))
    for scene, pairs in roster.items():
        use = {r["method"]: r for r in rows if r["scene"] == scene}
        assert len(use) == 7
        assert all(int(r["targeted_pairs"]) == len(pairs) and int(r["nonpositive_endpoints"]) == 0
                   for r in use.values())
        assert float(use["gap_only"]["selected_wrong_order"]) == 0
        assert float(use["center_only"]["selected_wrong_order"]) == 1
        assert float(use["full_pair"]["selected_both_within1"]) == 1
        assert abs(float(use["gap_only"]["selected_mean_projection_error"]) -
                   float(use["baseline"]["selected_mean_projection_error"])) < 5e-6
        assert float(use["center_only"]["selected_mean_projection_error"]) < 5e-6
    for method, values in summary["mean"].items():
        group = [r for r in rows if r["method"] == method]
        for column in ("near_pair_projection_mixed", "right_shared_mixed", "near_pair_projection_holes"):
            assert_mean(group, values, column)
    return summary["selected_pairs"]


def check_selection():
    name = "pair-selection-002"
    candidates = defaultdict(list)
    for row in csv_rows(name, "candidate_precision.csv"):
        candidates[row["scene"]].append(row)
        assert 0 <= int(row["collision_pairs_found"]) <= int(row["wrong_pairs_found"]) <= int(row["scored_pairs"])
        assert int(row["scored_pairs"]) <= int(row["proposed_pairs"])
    for rows in candidates.values():
        assert len(rows) == 4 and len({r["proposed_pairs"] for r in rows}) == 1
    edits = csv_rows(name, "method_comparison.csv")
    summary = result(name)
    for scene in candidates:
        comparison = {r["method"]: r for r in edits if r["scene"] == scene}
        assert int(comparison["pixel_matched_pair"]["changed_pixels"]) == int(comparison["pixel_matched_single"]["changed_pixels"])
        assert int(comparison["structure_budget_capped"]["changed_pixels"]) <= int(comparison["bounded_gap_and_center"]["changed_pixels"])
    for method, values in summary["repairs"].items():
        for col in ("global_wrong_order", "right_shared_mixed", "near_pair_projection_mixed"):
            assert_mean([r for r in edits if r["method"] == method], values, col)
    assert len(candidates) == summary["scenes"] == 15
    return len(candidates)


def check_calibration():
    name = "calibration-001"
    ids, _, fold_of, _, current = cv_tables()
    tables = csv_rows(name, "per_image.csv")
    summary = result(name)
    assert summary["images"] == len(ids) == 795
    for method, values in summary["methods"].items():
        block = [r for r in tables if r["method"] == method]
        assert len(block) == len(ids) and {int(r["id"]) for r in block} == set(ids)
        assert all(fold_of[int(r["id"])] == int(r["fold"]) for r in block)
        assert_mean(block, values, "AbsRel")
        assert_mean(block, values, "far_AbsRel")
        if method == "strict":
            assert all(abs(float(r["AbsRel"])-float(current[int(r["id"])]["AbsRel"])) < 2e-7 for r in block)
    assert all(all(items.values()) for items in summary["training_convergence"].values())
    range_samples = csv_rows(name, "oracle_range.csv")
    assert len(range_samples) == len(ids) and all(float(r["min_wider_slope"]) >= .15 - 1e-8 for r in range_samples)
    assert all(float(r["bounded_absrel"]) + 1e-10 >= float(r["wider_absrel"]) for r in range_samples)
    return len(ids)


def check_cards():
    total, strict = 0, 0
    clicks = set()
    for run in ("crop-cards-002", "narrow-cards-001"):
        frozen = document(OUTPUT/run/"frozen_clicks.json")
        summary = result(run)
        rows = csv_rows(run, "per_card.csv")
        for name, value in summary["results_by_card"].items():
            block = [r for r in rows if r["method"] == name]
            assert len(block) == summary["cards"]
            for key in ("balanced_loss", "thin_miss", "narrow_cross_section_miss", "false_occlusion"):
                assert_mean(block, value, key)
        reference = [r for r in rows if r["method"] == "full"]
        new = {(r["scene"], int(r["x"]), int(r["y"])) for r in reference}
        frozen_coordinates = {(scene, q["x"], q["y"]) for scene, item in frozen.items() for q in item["points"]}
        assert not new & clicks and new == frozen_coordinates
        clicks |= new
        total += len(reference)
        strict += sum(int(r["narrow_cross_section_px"]) >= 12 for r in reference)
        if run == "narrow-cards-001":
            assert all(int(r["narrow_cross_section_px"]) >= 12 for r in reference)
        assert all(r["balanced_loss"] and abs(float(r["balanced_loss"]) -
                   .5*(float(r["thin_miss"])+float(r["false_occlusion"]))) < 1e-9 for r in rows)
    return dict(total_operations=total, operations_with_strict_cross_sections=strict)


def check_stereo_and_video():
    run = "stereo-holdout-001"
    table = defaultdict(list)
    for row in csv_rows(run, "held_out_shapes.csv"):
        table[row["scene"], row["repeat"]].append(row)
    assert len(table) == 60
    assert all(len(pair)==2 and pair[0]["withheld_pixels"] == pair[1]["withheld_pixels"] for pair in table.values())
    checks = csv_rows(run, "per_scene.csv")
    for name, values in result(run)["methods"].items():
        assert [r["scene"] for r in checks if float(r[name]) > 0 > float(r["true_gain_px"])] == values["false_positive"]
    movie = "video-events-002"
    report = result(movie)
    rows = csv_rows(movie, "per_sequence.csv")
    for split, methods in report["summaries"].items():
        for name, values in methods.items():
            group = [r for r in rows if r["split"] == split and r["method"] == name]
            assert len(group) == 36
            for label in ("false_switches", "missed_events", "delay_or_penalty"):
                assert_mean(group, values, label)
    requested = ROOT/"outputs/part2/part2b_video/baseline-001/rgb.mp4"
    assert report["qualitative_course_clip"]["frames"] == 70
    assert dev_core.legacy.sha(requested) == report["qualitative_course_clip"]["hash"]
    return dict(matched_stereo_holdouts=len(table), video_sequences=report["synthetic_sequences"])


def main():
    attempts = check_runs()
    inputs = check_inputs()
    qa = dict(status="passed", runs=attempts, published=list(SELECTED), inputs=inputs,
              paired_endpoints=check_geometry(), selection_scenes=check_selection(),
              calibration_images=check_calibration(), cards=check_cards(), **check_stereo_and_video())
    dev_core.dump(OUTPUT/"DELIVERY_QA.json", qa)
    print(f"Verified {len(attempts)} runs, {qa['calibration_images']} development predictions, "
          f"{qa['selection_scenes']} stereo scenes, {qa['cards']['total_operations']} cards and the event results.")


if __name__ == "__main__":
    main()
