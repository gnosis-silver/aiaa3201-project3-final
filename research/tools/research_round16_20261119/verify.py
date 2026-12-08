"""Recompute all point-pair combinations, scene statistics, and provenance."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run import METHODS, OUTPUT, PAIRS, ROOT, nyu, read_csv, source_receipt


def close(actual, expected, message):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=message)


def check_pairs(old, new, camera):
    fields = ("id", "scene", "fold", "pair_id", "group", "sensor_support", "u_a", "v_a", "u_b", "v_b")
    assert len(new) == 36506
    for before, after in zip(old, new, strict=True):
        assert all(before[key] == after[key] for key in fields)

    def column(table, name):
        return np.asarray([float(row[name] or "nan") for row in table])

    depths = {method: np.column_stack([column(old, f"{field}_{end}") for end in ("a", "b")])
              for method, field in (("filled", "reference"), ("raw", "sensor"),
                                    ("original", "original"), ("calibrated", "calibrated"))}
    baseline, full = depths["original"], depths["calibrated"]
    lo, hi = .001, 10.
    center_shift = (full-baseline).mean(axis=1)
    mean_shift = np.minimum(np.maximum(center_shift, lo-baseline.min(axis=1)), hi-baseline.max(axis=1))
    depths["mean_only"] = baseline + mean_shift[:, None]
    gap_change = (full[:, 1]-full[:, 0] - baseline[:, 1]+baseline[:, 0])/2
    change = np.minimum(np.maximum(gap_change, np.maximum(baseline[:, 0]-hi, lo-baseline[:, 1])),
                        np.minimum(baseline[:, 0]-lo, hi-baseline[:, 1]))
    depths["difference_only"] = baseline + np.column_stack((-change, change))
    mean_limited = np.abs(mean_shift-center_shift) > 1e-12
    difference_limited = np.abs(change-gap_change) > 1e-12
    assert np.array_equal(mean_limited, [row["mean_limited"] == "True" for row in new])
    assert np.array_equal(difference_limited, [row["difference_limited"] == "True" for row in new])

    pixels = np.empty((len(new), 2, 3))
    for index, end in enumerate(("a", "b")):
        pixels[:, index] = np.column_stack((column(new, f"u_{end}"), column(new, f"v_{end}"), np.ones(len(new))))
    intrinsic = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]])
    rays = pixels @ np.linalg.inv(intrinsic).T
    lengths = {}
    for name, z in depths.items():
        points = rays*z[:, :, None]
        lengths[name] = np.sqrt(np.sum((points[:, 1]-points[:, 0])**2, axis=1))
    support = np.array([row["sensor_support"] == "True" for row in new])
    assert support.sum() == 33938
    assert np.array_equal(support, ((depths["raw"] >= lo) & (depths["raw"] <= hi)
                                   & (np.abs(depths["raw"]-depths["filled"]) <= .03)).all(axis=1))
    close(column(new, "original_axial_share"), np.abs(baseline[:, 1]-baseline[:, 0])/lengths["original"],
          "original axial share")
    errors = {}
    for method in METHODS:
        for end, expected in zip(("a", "b"), depths[method].T, strict=True):
            close(column(new, f"{method}_{end}_m"), expected, f"{method} endpoint {end}")
        close(column(new, f"{method}_length_m"), lengths[method], f"{method} length")
        for ref, accepted in (("filled", np.ones(len(new), dtype=bool)), ("raw", support)):
            recorded = column(new, f"{method}_abs_error_{ref}_cm")
            close(recorded[accepted], 100*np.abs(lengths[method][accepted]-lengths[ref][accepted]),
                  f"{method} vs {ref} error")
            assert np.isnan(recorded[~accepted]).all()
            errors[ref, method] = recorded
    for recorded, ref in (("reference", "filled"), ("sensor", "raw")):
        for method in ("original", "calibrated"):
            if ref == "raw":
                close(column(old, f"{recorded}_{method}_length_m")[support], lengths[method][support], "prior raw length")
            else:
                close(column(old, f"{recorded}_{method}_length_m"), lengths[method], "prior filled length")
    limits = dict(mean_only=int(mean_limited.sum()), difference_only=int(difference_limited.sum()))
    return depths, lengths, errors, support, mean_limited | difference_limited, limits


def check_summary(table, pairs, depths, lens_errors, support, constrained):
    scenes = np.array([r["scene"] for r in pairs])
    folds = np.array([r["fold"] for r in pairs])
    groups = np.array([r["group"] for r in pairs])
    axial_share = np.array([float(r["original_axial_share"]) for r in pairs])
    keys = set()
    for row in table:
        ref, subset, group, axis, bucket, method = (
            row[k] for k in ("reference", "subset", "group", "axis", "bucket", "method")
        )
        label = (ref, subset, group, axis, bucket, method)
        assert label not in keys
        keys.add(label)
        accepted = (groups == group) if group != "all" else np.ones(len(pairs), dtype=bool)
        if subset == "raw_supported":
            accepted &= support
        if axis == "fold":
            accepted &= folds == bucket
        elif axis == "axial_share":
            low, high = {"<0.25": (0., .25), "0.25–<0.75": (.25, .75), ">=0.75": (.75, np.inf)}[bucket]
            accepted &= (axial_share >= low) & (axial_share < high)
        elif axis == "without_depth_limits":
            accepted &= ~constrained
        else:
            assert axis == bucket == "all"

        current = lens_errors[ref, method][accepted]
        z_diff = depths[method][accepted]-depths[ref][accepted]
        units = scenes[accepted]
        blocks = {name: units == name for name in np.unique(units)}
        assert int(row["pairs"]) == len(current) > 0 and int(row["scenes"]) == len(blocks)
        for field, expected in (
            ("endpoint_mae_cm", 100*np.abs(z_diff).mean()),
            ("mean_depth_mae_cm", 100*np.abs((z_diff[:, 1]+z_diff[:, 0])/2).mean()),
            ("depth_difference_mae_cm", 100*np.abs(z_diff[:, 1]-z_diff[:, 0]).mean()),
            ("length_mae_cm", current.mean()), ("median_length_error_cm", np.median(current)),
        ):
            close(float(row[field]), expected, label)
        for threshold in (2, 5):
            assert int(row[f"length_error_gt_{threshold}cm"]) == (current > threshold).sum(), label
        for baseline in ("original", "calibrated"):
            diff = current-lens_errors[ref, baseline][accepted]
            scene_deltas = np.array([diff[select].mean() for select in blocks.values()])
            close(float(row[f"scene_delta_vs_{baseline}_cm"]), scene_deltas.mean(), label)
            if len(scene_deltas) > 1:
                estimates = np.random.default_rng(320116).choice(
                    scene_deltas, size=(4000, len(scene_deltas))
                ).mean(axis=1)
                close([float(row[f"scene_95_{k}_vs_{baseline}_cm"]) for k in ("low", "high")],
                      np.percentile(estimates, [2.5, 97.5]), label)
            else:
                assert row[f"scene_95_low_vs_{baseline}_cm"] == row[f"scene_95_high_vs_{baseline}_cm"] == ""
            for threshold in (1, 5):
                assert int(row[f"worse_by_{threshold}cm_vs_{baseline}"]) == (diff >= threshold).sum(), label
    assert len(keys) == 264


def check_diagnostics(pairs, depths, errors, support, result):
    reversals = support.copy()
    former_help = support.copy()
    relief = support.copy()
    loss = support.copy()
    still_worse = support.copy()
    for ref in ("filled", "raw"):
        better_endpoints = (
            np.abs(depths["original"]-depths[ref]) - np.abs(depths["calibrated"]-depths[ref])
        )
        baseline, full, center = (errors[ref, method] for method in ("original", "calibrated", "mean_only"))
        reversals &= (better_endpoints >= .01).all(axis=1) & (full-baseline >= 1)
        former_help &= baseline-full >= 1
        relief &= full-center >= 1
        loss &= center-full >= 1
        still_worse &= center-baseline >= 1
    groups = np.array([row["group"] for row in pairs])
    for group, found in result["diagnostics"].items():
        use = np.ones(len(pairs), dtype=bool) if group == "all" else groups == group
        assert found == dict(
            former_strict_reversals=int((use & reversals).sum()),
            relief_by_1cm_on_both_references=int((use & reversals & relief).sum()),
            still_worse_by_1cm_than_original_on_both_references=int((use & reversals & still_worse).sum()),
            former_improvements_by_1cm=int((use & former_help).sum()),
            loss_of_at_least_1cm_vs_calibrated_on_both_references=int((use & former_help & loss).sum()),
            worse_by_1cm_than_original_on_both_references=int((use & former_help & still_worse).sum()),
        )


def check_shift_bound(pairs, camera, depths, lengths, errors, support):
    positions = np.array([[int(row[f"{field}_{end}"]) for end in ("a", "b") for field in ("u", "v")]
                          for row in pairs]).reshape(len(pairs), 2, 2)
    ray_separation = (positions[:, 1]-positions[:, 0]) / (camera["fx"], camera["fy"])
    shift = (depths["mean_only"]-depths["original"]).mean(axis=1)
    bound = 100*np.abs(shift)*np.linalg.norm(ray_separation, axis=1)
    changed_length = 100*np.abs(lengths["mean_only"]-lengths["original"])
    assert np.all(changed_length <= bound+1e-10)
    cohort = support & np.array([row["group"] == "depth_step" for row in pairs])
    assert (np.abs(errors["raw", "mean_only"][cohort]-errors["raw", "original"][cohort])
            <= bound[cohort]+1e-10).all()
    effects = {}
    for method in METHODS[1:]:
        diff = errors["raw", method][cohort]-errors["raw", "original"][cohort]
        effects[method] = dict(better_by_5cm=int((diff <= -5).sum()), worse_by_5cm=int((diff >= 5).sum()))
    return dict(pairs=int(cohort.sum()), bound_lt_5cm=int((bound[cohort] < 5.).sum()),
                median_bound_cm=float(np.median(bound[cohort])),
                median_realized_length_change_cm=float(np.median(changed_length[cohort])),
                effect_on_raw_length_error=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    folder = OUTPUT/f"mean-{args.attempt:03}"
    record = nyu.document(folder/"run.json")
    assert record["status"] == "completed" and record["input_sha256"] == source_receipt()
    assert nyu.fingerprints(ROOT/path for path in record["output_sha256"]) == record["output_sha256"]
    for name, digest in record["source_sha256"].items():
        assert nyu.dev_core.legacy.sha(ROOT/name) == nyu.dev_core.legacy.sha(folder/"source_snapshot"/name) == digest

    old, new = map(read_csv, (PAIRS/"per_pair.csv", folder/"per_pair.csv"))
    camera = nyu.document(PAIRS/"freeze.json")["camera"]
    depths, lengths, errors, support, constrained, limits = check_pairs(old, new, camera)
    shift_check = check_shift_bound(new, camera, depths, lengths, errors, support)
    summary = read_csv(folder/"summary.csv")
    check_summary(summary, new, depths, errors, support, constrained)
    result = nyu.document(folder/"result.json")
    check_diagnostics(new, depths, errors, support, result)
    assert result["limits_by_method"] == limits and result["any_limit"] == int(constrained.sum())
    assert (result["pairs"], result["scenes"], result["raw_supported"], result["summary_rows"]) == (
        len(new), len({row["scene"] for row in new}), int(support.sum()), len(summary)
    )
    for example in result["examples"]:
        index, = [i for i, row in enumerate(new) if (int(row["id"]), int(row["pair_id"])) ==
                  (example["id"], example["pair_id"])]
        assert example["group"] == new[index]["group"] and support[index]
        for method in depths:
            close(example["coordinates_m"][method], depths[method][index], method)
            close(example["lengths_m"][method], lengths[method][index], method)

    formal = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    qa = nyu.document(formal/"QA.json")
    assert qa["status"] == "passed" and qa["sample_count"] == 654
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert nyu.dev_core.legacy.sha(formal/filename) == qa[key]
    nyu.dev_core.dump(OUTPUT/"DELIVERY_QA.json", dict(
        status="passed", selected_run=folder.name, checked_utc=nyu.dev_core.stamp(), pairs=len(new),
        checked_method_lengths=len(new)*len(METHODS), raw_supported=int(support.sum()),
        scene_summary_rows=len(summary), original_654_receipts_verified=True,
        depth_step_raw_supported_shift_check=shift_check,
        scripts_and_receipt=nyu.fingerprints([folder/"run.json", Path(__file__).resolve()]),
        output_sha256=record["output_sha256"],
    ))
    print(f"Verified {len(new):,} pairs, {len(METHODS)} methods, {len(summary)} summary rows and prior 654-study receipts.")


if __name__ == "__main__":
    main()
