"""Audit the frozen coordinates, sensing and published summaries for round eight."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import cache
from hashlib import file_digest
from math import isclose
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np
from scipy.io import loadmat

from run import OUTPUT, ROOT
from protocol import CI, DATA, OLD_INPUTS, current_depth, cv_tables, dev_core, document
from score import BASES, CONDITIONS, FIELDS
from sites import BASELINE_TABLE, POLICIES, choose_sites

DEFAULTS = {"sites": 1, "score": 1, "followup": 2}
POLICIES_WITH_CONTROL = ("no_read", *POLICIES)
IDENTITY = ("scene", "fold", "pixels")
FLAGS = ("both_classes", "threshold_in_reach", "complete_sensor", "stable_threshold_same")


@cache
def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def table(path, *key_fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            parts = tuple(row[f] for f in key_fields)
            key = parts[0] if len(parts) == 1 else parts
            assert key not in rows, (path, key)
            rows[key] = row
    return rows


def close(observed, expected):
    assert isclose(float(observed), float(expected), rel_tol=1e-12, abs_tol=1e-12), (observed, expected)


def by_scene(rows, field):
    means = defaultdict(list)
    for r in rows:
        if r[field] != "":
            means[r["scene"]].append(float(r[field]))
    return fmean(map(fmean, means.values())) if means else None


def verify_receipts(selected):
    inputs = set()
    snapshots = 0
    # Retain verification of the original follow-up when the expanded attempt is used.
    stages = set(selected.values()) | {OUTPUT/"followup-001"}
    for directory in sorted(stages):
        run = document(directory/"run.json")
        assert run["status"] == "completed"
        for path, expected in run["source_sha256"].items():
            assert digest(directory/"source_snapshot"/path) == expected, (directory, path)
            snapshots += 1
        for path, expected in document(directory/"result.json")["input_sha256"].items():
            assert digest(ROOT/path) == expected, (directory, path)
            inputs.add(path)
    frozen = selected["sites"]/"sites.json"
    score_results = document(selected["score"]/"result.json")
    followup_inputs = document(selected["followup"]/"result.json")["input_sha256"]
    assert digest(frozen) == document(selected["sites"]/"result.json")["frozen_sites_sha256"]
    assert score_results["input_sha256"][frozen.relative_to(ROOT).as_posix()] == digest(frozen)
    for name in ("run.json", "result.json", "per_image.csv", "readings.csv", "scoring_masks.csv", "threshold_oracle.csv"):
        assert (selected["score"]/name).relative_to(ROOT).as_posix() in followup_inputs
    official = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    receipt = document(official/"QA.json")
    assert receipt["sample_count"] == 654
    for name, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert digest(official/name) == receipt[key]
    artifacts = [p for d in stages for p in d.iterdir() if p.is_file() and p.name != "DELIVERY_QA.json"]
    return dict(checksummed_input_files=len(inputs), checksummed_source_snapshots=snapshots,
                official_654_receipt_verified=True,
                published_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(artifacts)})


def valid(value):
    return np.isfinite(value) & (value >= 0.001) & (value <= 10.0)


def verify_mask(truth, sensor, points, row):
    yy, xx = np.ogrid[CI[0], CI[1]]
    excluded = np.logical_or.reduce([((yy - p["y"])**2 + (xx - p["x"])**2) <= 324 for p in points.values()])
    keep = valid(truth[CI]) & ~excluded
    target = truth[CI][keep].astype(np.float64)
    near_count = np.count_nonzero(target <= 2.0)
    band_count = np.count_nonzero(np.abs(target - 2.0) <= 0.25)
    sensor_ok = []
    for policy, p in points.items():
        x, y = p["x"], p["y"]
        on_grid = (x - CI[1].start - 18) % 16 == (y - CI[0].start - 18) % 16 == 0
        assert on_grid and CI[1].start + 18 <= x < CI[1].stop - 18 and CI[0].start + 18 <= y < CI[0].stop - 18
        assert row[f"{policy}_ideal_available"] == str(bool(valid(truth[y, x])))
        sensor_ok.append(bool(valid(sensor[y, x])))
        assert row[f"{policy}_sensor_available"] == str(sensor_ok[-1])
    assert int(row["pixels"]) == target.size
    assert int(row["reference_near_pixels"]) == near_count and int(row["near_threshold_pixels"]) == band_count
    assert row["both_classes"] == str(0 < near_count < target.size)
    assert row["complete_sensor"] == str(all(sensor_ok))
    for policy in ("stable", "threshold"):
        close(row[f"{policy}_predicted_m"], points[policy]["predicted_m"])
    assert row["threshold_in_reach"] == str(abs(points["threshold"]["predicted_m"] - 2.0) <= 0.20)
    same = all(points["stable"][k] == points["threshold"][k] for k in ("x", "y"))
    assert row["stable_threshold_same"] == str(same)
    return keep, target


def verify_reading(row, x, y, depth_at_site, truth, sensor, mask, identity):
    assert all(row[k] == identity[k] for k in IDENTITY)
    dx, dy, noise = int(row["dx"]), int(row["dy"]), float(row["noise_m"])
    sample_x, sample_y = x + dx, y + dy
    assert not mask[sample_y - CI[0].start, sample_x - CI[1].start]
    source = sensor if row["reading_source"] == "raw" else truth
    reference = float(source[sample_y, sample_x])
    close(row["predicted_m"], depth_at_site)
    factor = 1.0
    measured = bool(valid(reference) and valid(reference + noise))
    if measured:
        close(row["measurement_m"], reference + noise)
        factor = (reference + noise) / float(depth_at_site)
    else:
        assert row["measurement_m"] == ""
    close(row["factor"], factor)
    return factor, measured


def scores_at_scale(pixels, target, factor):
    depth = np.clip(pixels * factor, 0.001, 10.0)
    residual = depth - target
    estimated_near = depth <= 2.0
    reference_near = target <= 2.0
    fp = int(np.count_nonzero(estimated_near & ~reference_near)) / len(target)
    fn = int(np.count_nonzero(~estimated_near & reference_near)) / len(target)
    return (np.mean(np.abs(residual) / target), np.sqrt(np.mean(residual**2)), fp + fn, fp, fn)


def verify_per_image(selected, per_image, masks, oracle):
    roster = {str(row["id"]): row for row in document(selected["sites"]/"sites.json")}
    coords = table(selected["sites"]/"sites.csv", "id", "policy")
    readings = table(selected["score"]/"readings.csv", "id", "base", "policy", "reading_source", "dx", "dy", "noise_m")
    ids, groups, folds, models, historical_cal = cv_tables()
    splits = loadmat(dev_core.legacy.SPLITS, variable_names=["trainNdxs", "testNdxs"])
    development = set(splits["trainNdxs"].ravel() - 1)
    assert len(development) == 795 and set(ids) == development
    assert not development.intersection(splits["testNdxs"].ravel() - 1)
    assert set(map(str, ids)) == roster.keys() == masks.keys()
    assert len(set(groups.values())) == 249
    assert len(set((groups[i], folds[i]) for i in ids)) == 249
    previous = table(BASELINE_TABLE, "sample_id_python")
    assert previous.keys() == roster.keys()
    assert set(document(OLD_INPUTS)["prediction_sha256"]) == roster.keys()
    checked_full = {52, 264}
    checked_full.update(next(i for i in ids if folds[i] == fold) for fold in set(folds.values()))
    checked_full.add(int(next(i for i, row in masks.items() if row["complete_sensor"] == "False")))
    masks_totals = Counter()
    spec_count = len({(c == "projected_sensor", dx, dy, n) for c, specs in CONDITIONS.items() for dx,dy,n in specs})
    metric_fields = FIELDS[:5]
    with h5py.File(DATA, "r") as data:
        for i in ids:
            image = str(i)
            entry, mask_row = roster[image], masks[image]
            assert entry["scene"] == mask_row["scene"] == groups[i]
            assert entry["fold"] == int(mask_row["fold"]) == folds[i]
            rgb = data["images"][i].transpose(2, 1, 0)
            truth, sensor = data["depths"][i].T, data["rawDepths"][i].T
            original = dev_core.legacy.pred(i)
            fitted, _ = current_depth(original, i, folds, models, rgb)
            raw = np.clip(original, 0.001, 10.0)
            calibrated = np.clip(fitted, 0.001, 10.0)
            points, median, candidates = choose_sites(rgb, raw)
            assert entry["sites"] == points and entry["median_predicted_m"] == median and entry["eligible_sites"] == candidates
            for policy, p in points.items():
                coord = coords[image, policy]
                assert coord["scene"] == groups[i] and int(coord["fold"]) == folds[i]
                assert all(float(coord[k]) == v for k, v in p.items())
                close(coord["median_predicted_m"], median)
            keep, truth_pixels = verify_mask(truth, sensor, points, mask_row)
            masks_totals["scored_pixels"] += truth_pixels.size
            masks_totals["all_policies_distinct"] += len({(p["x"], p["y"]) for p in points.values()}) == 3
            masks_totals.update({k: int(mask_row[k] == "True") for k in FLAGS})
            masks_totals.update({f"{p}_sensor_available": int(mask_row[f"{p}_sensor_available"] == "True") for p in POLICIES})
            for base, depth, prior in zip(BASES, (raw, calibrated), (previous[image], historical_cal[i]), strict=True):
                initial = dev_core.legacy.evaluate_image(depth, truth)
                for field in ("AbsRel", "RMSE", "delta1"):
                    close(initial[field], prior[field])
                pixels = depth[CI][keep].astype(np.float64)
                noise_cache = {}
                ideal_control = per_image[image, base, "ideal", "no_read"]
                optimum = oracle[image, base]
                assert all(optimum[k] == mask_row[k] for k in IDENTITY)
                close(optimum["original_error"], ideal_control["error"])
                actual = truth_pixels <= 2.0
                close(optimum["min_error"], np.mean((pixels <= float(optimum["best_threshold_m"])) != actual))
                for condition, perturbations in CONDITIONS.items():
                    source = "raw" if condition == "projected_sensor" else "filled"
                    for policy in POLICIES_WITH_CONTROL:
                        row = per_image[image, base, condition, policy]
                        assert all(row[k] == mask_row[k] for k in (*IDENTITY, *FLAGS))
                        trials = [(1.0, False)]
                        if policy == "no_read":
                            assert all(row[k] == ideal_control[k] for k in FIELDS)
                        else:
                            p = points[policy]
                            trials = []
                            for dx, dy, noise in perturbations:
                                key = (image, base, policy, source, str(dx), str(dy), str(noise))
                                if key not in noise_cache:
                                    noise_cache[key] = verify_reading(readings[key], p["x"], p["y"], depth[p["y"], p["x"]],
                                                                      truth, sensor, keep, mask_row)
                                trials.append(noise_cache[key])
                        close(row["usable_fraction"], fmean(use for _, use in trials))
                        close(row["mean_abs_scale_change"], fmean(abs(scale - 1.0) for scale, _ in trials))
                        close(row["error"], float(row["false_include"]) + float(row["false_exclude"]))
                        close(row["error"], float(ideal_control["error"]) - float(row["corrected_fraction"]) + float(row["new_error_fraction"]))
                        if condition == "ideal" or i in checked_full:
                            metrics = zip(*(scores_at_scale(pixels, truth_pixels, scale) for scale, _ in trials), strict=True)
                            for field, estimates in zip(metric_fields, metrics, strict=True):
                                close(row[field], fmean(estimates))
                assert float(optimum["min_error"]) <= min(float(per_image[image, base, "ideal", p]["error"])
                                                          for p in POLICIES_WITH_CONTROL) + 1e-12
    assert len(coords) == 2385 and len(readings) == 795 * len(BASES) * len(POLICIES) * spec_count == 76320
    assert len(per_image) == 31800 and len(oracle) == 1590 and masks_totals["scored_pixels"] == 187302466
    return dict(images=len(ids), scenes=len(set(groups.values())), coordinates=len(coords), readings=len(readings),
                scenario_rows=len(per_image), oracle_rows=len(oracle), mask_totals=dict(masks_totals),
                perturbations_rescored_on=sorted(checked_full))


def verify_bootstrap(intervals, per_image, scene_count):
    by_condition = defaultdict(lambda: defaultdict(list))
    for r in per_image.values():
        if r["policy"] == "median_depth":
            by_condition[r["base"], r["condition"]][r["scene"]].append(r)
    rng = np.random.default_rng(29019)
    for key, scenes in by_condition.items():
        assert len(scenes) == scene_count
        differences = []
        for center in scenes.values():
            near = [per_image[r["id"], *key, "threshold"] for r in center]
            differences.append([fmean(float(b[f]) - float(a[f]) for a, b in zip(center, near, strict=True))
                                for f in ("false_include", "false_exclude")])
        far, missed = np.transpose(differences)
        samples = rng.integers(0, scene_count, size=(4000, scene_count))
        for ratio in (1.0, 1.5, 2.0):
            row = intervals[*key, str(ratio)]
            costs = far + ratio*missed
            bounds = np.percentile(costs[samples].mean(axis=1), [2.5, 97.5])
            close(row["ci_lower"], bounds[0])
            close(row["ci_upper"], bounds[1])


def verify_summary(selected, per_image, oracle, counts):
    result = document(selected["score"]/"result.json")
    followup = document(selected["followup"]/"result.json")
    intervals = table(selected["followup"]/"decision_cost_intervals.csv", "base", "condition", "relative_miss_cost")
    regressions = table(selected["followup"]/"regression_counts.csv", "base", "condition", "policy")
    costs = table(selected["followup"]/"decision_cost.csv", "cohort", "base", "condition")
    assert (result["images"], result["scenes"]) == (counts["images"], counts["scenes"])
    assert all(counts["mask_totals"][k] == v for k, v in result["mask_counts"].items())
    assert all(counts["mask_totals"][f"{k}_sensor_available"] == v for k, v in followup["sensor_available_images"].items())
    assert len(intervals) == len(regressions) == 30
    verify_bootstrap(intervals, per_image, counts["scenes"])
    for base in BASES:
        close(by_scene([o for o in oracle.values() if o["base"] == base], "min_error"), result["optimal_threshold_scene_mean_error"][base])
    cohorts = defaultdict(list)
    for row in per_image.values():
        key = tuple(row[k] for k in ("base", "condition", "policy"))
        cohorts[("all", *key)].append(row)
        if row["both_classes"] == "True":
            cohorts[("mixed_images", *key)].append(row)
        if row["threshold_in_reach"] == "True":
            cohorts[("predicted_threshold_reachable", *key)].append(row)
        if row["condition"] == "projected_sensor" and row["complete_sensor"] == "True":
            cohorts[("complete_sensor", *key)].append(row)
    scene_values = {}
    for key, rows in cohorts.items():
        cohort, base, condition, policy = key
        summary = result["cohorts"][cohort][base][condition][policy]
        assert len(rows) == summary["images"] and len({r["scene"] for r in rows}) == summary["scenes"]
        scene_values[key] = {f: by_scene(rows, f) for f in (*FIELDS, "usable_fraction", "mean_abs_scale_change")}
        for field, value in scene_values[key].items():
            if value is None:
                assert summary["scene_mean"][field] is None
            else:
                close(value, summary["scene_mean"][field])
    for key, row in costs.items():
        mid, near = (scene_values[(*key, p)] for p in ("median_depth", "threshold"))
        far_added = near["false_include"] - mid["false_include"]
        near_saved = mid["false_exclude"] - near["false_exclude"]
        close(row["more_included_far"], far_added)
        close(row["fewer_excluded_near"], near_saved)
        close(row["break_even_miss_cost"], far_added/near_saved)
        if key[0] == "all":
            for ratio in (1.0, 1.5, 2.0):
                entry = intervals[key[1], key[2], str(ratio)]
                close(entry["mean"], far_added - ratio*near_saved)
                assert int(entry["scenes"]) == counts["scenes"]
                assert float(entry["ci_lower"]) < float(entry["mean"]) < float(entry["ci_upper"])
    for key, row in regressions.items():
        alternatives = cohorts[("all", *key)]
        assert len(alternatives) == int(row["images"])
        for metric, limit, name in (("error", .05, "decision_regression_over_5pp"),
                                    ("error", .10, "decision_regression_over_10pp"),
                                    ("AbsRel", .02, "absrel_regression_over_2pp")):
            actual = sum(float(r[metric]) - float(per_image[r["id"], *key[:2], "no_read"][metric]) > limit for r in alternatives)
            assert actual == int(row[name]), (key, name)
    for example in followup["examples"]:
        for policy, metrics in example["stats"].items():
            row = per_image[str(example["id"]), "existing_calibration", "ideal", policy]
            assert row["scene"] == example["scene"]
            for name, value in metrics.items():
                close(row[name], value)
        assert digest(selected["followup"]/example["file"]) == digest(OUTPUT/"followup-001"/example["file"])
    return dict(scene_weighted_groups=len(cohorts), cost_ratio_rows=len(costs), bootstrap_intervals=len(intervals),
                regression_count_rows=len(regressions), examples=len(followup["examples"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, attempt in DEFAULTS.items():
        parser.add_argument(f"--{name}-attempt", type=int, default=attempt)
    args = parser.parse_args()
    selected = {name: OUTPUT/f"{name}-{getattr(args, f'{name}_attempt'):03}" for name in DEFAULTS}
    receipt = verify_receipts(selected)
    scores = selected["score"]
    per_image = table(scores/"per_image.csv", "id", "base", "condition", "policy")
    masks = table(scores/"scoring_masks.csv", "id")
    oracle = table(scores/"threshold_oracle.csv", "id", "base")
    counts = verify_per_image(selected, per_image, masks, oracle)
    stats = verify_summary(selected, per_image, oracle, counts)
    original = all(selected[name].name == f"{name}-{attempt:03}" for name, attempt in DEFAULTS.items())
    destination = OUTPUT if original else selected["followup"]
    dev_core.dump(destination/"DELIVERY_QA.json", dict(status="passed", checked_utc=dev_core.stamp(),
                  selected_runs={k: p.name for k,p in selected.items()}, counts=counts, summaries=stats,
                  verifier_sha256=digest(Path(__file__)), **receipt))
    print(f"Verified all {counts['coordinates']} frozen coordinates, {counts['readings']} readings and {counts['scenario_rows']} scenario rows.")


if __name__ == "__main__":
    main()
