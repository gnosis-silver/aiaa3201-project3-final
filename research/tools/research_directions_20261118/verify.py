"""Recompute the follow-up comparisons and verify the archived inputs and runs."""

from __future__ import annotations

import csv

import numpy as np

from run import OUTPUT, ROOT, dev_core
from protocol import DATA, DEVELOPMENT, OLD_INPUTS, cv_tables, document
from oracle import verify_isotonic

SELECTED = {
    "oracle-001", "crop-camera-004", "crop-holdout-004", "right-view-003",
    "right-mono-002", "right-restoration-003", "natural-stereo-003",
}


def table(run, filename):
    with (OUTPUT / run / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def result(run):
    return document(OUTPUT / run / "result.json")


def mean(rows, key):
    return float(np.mean([float(row[key]) for row in rows]))


def close(actual, expected, tolerance=1e-9):
    assert abs(actual - expected) < tolerance, (actual, expected)


def check_inputs():
    digest = dev_core.legacy.sha
    source = document(OLD_INPUTS)
    ids = set(source["development_ids"])
    assert ids == set(dev_core.legacy.development_ids())
    assert digest(DATA) == source["data_sha256"]
    assert digest(dev_core.legacy.SPLITS) == source["split_sha256"]
    for image_id in ids:
        p = DEVELOPMENT / "raw_predictions" / f"{image_id:04d}.npy"
        assert digest(p) == source["prediction_sha256"][str(image_id)], p

    middlebury = document(dev_core.PILOTS / "stereo-002/inputs.json")
    assert len(middlebury) == 75
    for entry in middlebury:
        assert digest(ROOT / entry["path"]) == entry["sha256"], entry["path"]

    freeze = ROOT / "outputs/part2/part2a_nyu/test-frozen-20261114-001"
    audit = document(freeze / "QA.json")
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert digest(freeze / filename) == audit[key]
    checkpoints = ROOT / "sources/checkpoints/unidepth-v2-vits14"
    return dict(nyu_development_ids=len(ids), middlebury_inputs=len(middlebury),
                original_frozen_plan_and_result_match=True,
                weights={p.name: digest(p) for p in checkpoints.iterdir() if p.is_file()})


def check_attempts():
    findings = {}
    digest = dev_core.legacy.sha
    for marker in OUTPUT.glob("*/run.json"):
        info = document(marker)
        name = marker.parent.name
        assert info["status"] in {"completed", "failed"}, name
        for filename, expected in info["source_sha256"].items():
            assert digest(marker.parent / "source_snapshot" / filename) == expected, (name, filename)
        if info["status"] == "completed":
            assert document(marker.parent / "result.json")
        findings[name] = info["status"]
    assert all(findings[name] == "completed" for name in SELECTED)
    return findings


def check_oracle():
    verify_isotonic()
    name = "oracle-001"
    rows = table(name, "per_image.csv")
    ids, _, _, _, original = cv_tables()
    assert len(rows) == len(ids) and {int(r["id"]) for r in rows} == set(ids)
    findings = result(name)
    for method in ("raw", "strict", "best_two", "monotone"):
        close(mean(rows, method), findings["metrics"][method])
    for row in rows:
        assert float(row["monotone"]) <= float(row["best_two"]) + 2e-7
        assert float(row["best_two"]) <= float(row["strict"]) + 2e-7
        close(float(row["strict"]), float(original[int(row["id"])]["AbsRel"]), 2e-7)
    return len(rows)


def check_camera():
    first = result("crop-camera-004")
    hold = result("crop-holdout-004")
    assert len(first["scenes"]) == len(hold["scenes"]) == 6
    assert not set(first["scenes"]) & set(hold["scenes"])
    for name, summary in (("crop-camera-004", first), ("crop-holdout-004", hold)):
        rows = table(name, "per_comparison.csv")
        assert len(rows) == 6 * 4 * len(summary["real"])
        subsets = {variant: [r for r in rows if r["variant"] == variant] for variant in summary["real"]}
        for variant, subset in subsets.items():
            for key in ("AbsRel", "abs_drift", "edge_f1", "total_model_input_pixels"):
                close(mean(subset, key), summary["real"][variant][key])
        for control in ("crop_auto_anchored", "crop_spatially_anchored", "crop_calibrated_anchored"):
            assert all(int(r["total_model_input_pixels"]) == 2 * int(r["model_input_pixels"]) for r in subsets[control])
        context = table(name, "synthetic_context.csv")
        assert len(context) == 48
        for variant, modes in summary["synthetic_context"].items():
            for mode, expected in modes.items():
                chosen = [r for r in context if r["context"] == variant and r["mode"] == mode]
                close(mean(chosen, "abs_change_m"), expected["abs_change_m"])
    return first["scenes"] + hold["scenes"]


def check_right_view():
    name = "right-view-003"
    data = result(name)
    references = document(OUTPUT / name / "reference_per_scene.json")
    assert len(references) == len(data["scenes"]) == 15
    assert all(r["common_region"]["reference"]["photo_MAE"] < r["common_region"]["plane"]["photo_MAE"]
               for r in references)
    for row in data["synthetic"]:
        assert row["shared_px"] + row["disoccluded_px"] + row["outside_left_frame_px"] == row["pixels"]
    records = table(name, "paired_perturbations.csv")
    assert len(records) == 180
    pairs = {}
    for row in records:
        key = (row["scene"], row["relative_depth_error"], row["repeat"])
        pairs.setdefault(key, {})[row["variant"]] = row
    for edge, flat in ((pair["foreground_boundary"], pair["flat_interior"]) for pair in pairs.values()):
        assert edge["injection_pixels"] == flat["injection_pixels"]
        close(float(edge["overall_injected_AbsRel"]), float(flat["overall_injected_AbsRel"]), 1e-8)

    restoration = table("right-restoration-003", "repair_budget.csv")
    assert len(restoration) == 15 * 7
    report = result("right-restoration-003")
    for key in data["scenes"]:
        budgets = {row["repair_pixels"] for row in restoration if row["scene"] == key and row["variant"] != "raw"}
        assert len(budgets) == 1
    for mode, summary in report["repairs"].items():
        chosen = [r for r in restoration if r["variant"] == mode]
        for key in ("overall_AbsRel", "collision_order_error", "right_raster_photo_MAE"):
            close(mean(chosen, key), summary[key])
    side = [r for r in restoration if r["variant"] == "reference_boundary"]
    for key, value in report["collisions_under_reference_boundary_repairs"].items():
        assert sum(int(row[key]) for row in side) == value
    assert result("right-mono-002")["scenes"] == 15
    return len(pairs), len(restoration)


def check_stereo():
    name = "natural-stereo-003"
    scene = table(name, "per_scene.csv")
    holes = table(name, "peri_hole_anchors.csv")
    info = result(name)
    assert len(scene) == info["scenes"] == 15 and len(holes) == info["qualifying_components"]
    assert all(int(row["ring_pixels"]) >= 32 and int(row["target_pixels"]) >= 128 for row in holes)
    disagree = [r["scene"] for r in scene if float(r["matched_self_gain_px"]) > 0 > float(r["matched_hole_gain_px"])]
    assert disagree == info["same_candidate_gain_disagreement"]
    return disagree


def main():
    attempts = check_attempts()
    inputs = check_inputs()
    camera_scenes = check_camera()
    perturbations, restorations = check_right_view()
    qa = dict(status="passed", attempts=attempts, cited_attempts=sorted(SELECTED),
              inputs=inputs, oracle_images=check_oracle(), camera_scenes=camera_scenes,
              paired_perturbation_conditions=perturbations, repair_rows=restorations,
              natural_stereo_disagreement=check_stereo())
    dev_core.dump(OUTPUT / "DELIVERY_QA.json", qa)
    print(f"Verified {len(attempts)} runs, {qa['oracle_images']} development predictions, "
          f"{len(camera_scenes)} camera scenes, {perturbations} perturbation pairs, and the stereo evidence.")


if __name__ == "__main__":
    main()
