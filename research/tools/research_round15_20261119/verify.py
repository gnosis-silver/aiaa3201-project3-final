"""Audit the frozen point pairs, cached endpoints, geometry, and published results."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import dist, isclose
from pathlib import Path

import h5py
import numpy as np

from experiment import CLASSES, OUTPUT, ROOT, candidate_pairs, cohort, nyu, read_csv
from protocol import calibration


def valid(depth):
    return np.isfinite(depth) & (depth >= .001) & (depth <= 10.)


def audit_source_rows(folder, rows, images):
    roster = read_csv(folder / "pair_roster.csv")
    counts = {int(row["id"]): row for row in read_csv(folder / "selection_counts.csv")}
    assert len(roster) == len(rows)
    assert len(counts) == len(images)
    grouped = defaultdict(list)
    for planned, scored in zip(roster, rows, strict=True):
        assert {key: scored[key] for key in planned} == planned
        grouped[int(scored["id"])].append(scored)

    pairs = candidate_pairs()
    assert len(pairs) == 463
    a, b = [np.array([(row[f"u_{end}"], row[f"v_{end}"]) for row in pairs]) for end in ("a", "b")]
    offset = np.linspace(0, 1, 25)[None, :, None]*(b-a)[:, None, :]
    direction = (b-a) / np.linalg.norm(b-a, axis=1, keepdims=True)
    strip = np.rint(a[:, None, None, :] + offset[:, :, None, :] +
                    np.arange(-2, 3)[None, None, :, None]*direction[:, None, None, ::-1]).astype(int)
    around = np.array([(u, v) for v in range(-2, 3) for u in range(-2, 3)])
    neighbors = np.stack((a, b), axis=1)[:, :, None, :] + around
    x, y = np.meshgrid(np.linspace(-1, 1, 25), np.arange(-2, 3), indexing="ij")
    design = np.column_stack((np.ones(x.size), x.ravel(), y.ravel()))
    projector = np.linalg.pinv(design).T @ design.T
    _, _, folds, models, _ = nyu.cv_tables()
    max_runtime_rounding_m = 0.

    with h5py.File(nyu.DATA, "r") as data:
        for image in images:
            image_id = image["id"]
            filled = data["depths"][image_id].T
            projected = data["rawDepths"][image_id].T
            baseline = nyu.dev_core.legacy.pred(image_id)
            calibrated = calibration.apply(baseline, models[str(folds[image_id])]["risk_strict"])
            values = filled[strip[..., 1], strip[..., 0]].astype(np.float64)
            line_ok = valid(values).all(axis=(1, 2))
            values = np.where(line_ok[:, None, None], values, 1.0)
            two_ends = filled[neighbors[..., 1], neighbors[..., 0]].astype(np.float64)
            stable_ends = valid(two_ends).all(axis=(1, 2)) & (np.ptp(two_ends, axis=2) <= .08).all(axis=1)

            flattened = values.reshape(len(pairs), -1)
            inverse_fit = (1/flattened) @ projector
            with np.errstate(divide="ignore"):
                fit = np.where(inverse_fit > 0, 1/inverse_fit, np.inf)
            planar_residual = np.max(np.abs(fit-flattened), axis=1)
            changes = np.diff(np.sort(values, axis=2)[:, :, 2], axis=1)
            ranking = np.argsort(-np.abs(changes), axis=1, kind="stable")
            which = np.arange(len(pairs))
            first, second = ranking[:, 0], ranking[:, 1]
            jump = changes[which, first]
            planar = line_ok & stable_ends & (planar_residual <= .03) & (np.abs(jump) <= .08)

            endpoint_gap = values[:, -1, 2]-values[:, 0, 2]
            around_jump = values[which, first+1]-values[which, first]
            agrees = (around_jump*np.sign(jump[:, None]) >= .12).sum(axis=1)
            step = (line_ok & stable_ends & (np.abs(endpoint_gap) >= .25)
                    & (4 <= first) & (first <= 19) & (np.abs(changes[which, second]) <= .08)
                    & (jump*np.sign(endpoint_gap) >= np.maximum(.18, .6*np.abs(endpoint_gap))) & (agrees >= 4))
            assert not np.any(planar & step)
            seen = grouped[image_id]
            assert [int(row["pair_id"]) for row in seen] == np.flatnonzero(planar | step).tolist()
            for row in seen:
                pair_id = int(row["pair_id"])
                assert row["group"] == CLASSES[int(step[pair_id])]
                for field in pairs[pair_id]:
                    assert row[field] == str(pairs[pair_id][field])
                assert all(row[key] == str(value) for key, value in image.items())
            for field, value in (
                ("candidates", len(pairs)), ("invalid_reference", (~line_ok).sum()),
                ("near_planar", planar.sum()), ("depth_step", step.sum()),
                ("other", (line_ok & ~(planar | step)).sum()),
            ):
                assert int(counts[image_id][field]) == value, (image_id, field)

            for end in ("a", "b"):
                u = np.array([int(row[f"u_{end}"]) for row in seen], dtype=int)
                v = np.array([int(row[f"v_{end}"]) for row in seen], dtype=int)
                for field, array in (("reference", filled), ("sensor", projected),
                                     ("original", np.clip(baseline, .001, 10.)), ("calibrated", calibrated)):
                    recorded = np.array([float(row[f"{field}_{end}"] or "nan") for row in seen])
                    if field == "calibrated":
                        # The existing deployment API returns float32. The development ledger
                        # scores the same mapping before this final cast.
                        exact = recorded.astype(np.float32)
                        assert np.array_equal(exact, array[v, u]), (image_id, end, field)
                        max_runtime_rounding_m = max(
                            max_runtime_rounding_m, float(np.max(np.abs(recorded-exact), initial=0.))
                        )
                    else:
                        assert np.array_equal(recorded, array[v, u], equal_nan=True), (image_id, end, field)
    return max_runtime_rounding_m


def audit_lengths(rows, camera):
    number = len(rows)
    dims = {field: np.array([float(row[field] or "nan") for row in rows]) for field in (
        "u_a", "v_a", "u_b", "v_b", "reference_a", "reference_b", "sensor_a", "sensor_b",
        "original_a", "original_b", "calibrated_a", "calibrated_b",
    )}
    pairs = np.column_stack((dims["u_a"], dims["v_a"], np.ones(number),
                             dims["u_b"], dims["v_b"], np.ones(number))).reshape(-1, 2, 3)
    k = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    rays = np.linalg.solve(k, pairs.reshape(-1, 3).T).T.reshape(number, 2, 3)
    depths = {label: np.column_stack((dims[f"{label}_a"], dims[f"{label}_b"]))
              for label in ("reference", "sensor", "original", "calibrated")}
    support = (valid(depths["sensor"]) & (np.abs(depths["sensor"]-depths["reference"]) <= .03)).all(axis=1)
    assert np.array_equal(support, [row["sensor_support"] == "True" for row in rows])
    points = {key: rays*depth[:, :, None] for key, depth in depths.items()}
    lengths = {key: np.sqrt(np.sum((value[:, 1]-value[:, 0])**2, axis=1)) for key, value in points.items()}
    metrics = {}
    for label, use in (("reference", np.ones(number, dtype=bool)), ("sensor", support)):
        for method in ("original", "calibrated"):
            candidates = [row for row, keep in zip(rows, use, strict=True) if keep]
            def value(field):
                return np.array([float(row[field]) for row in candidates])

            signed = value(f"{label}_{method}_signed_error_m")
            endpoint_a, endpoint_b, common, differential = [
                value(f"{label}_{method}_{field}_m")
                for field in ("endpoint_a", "endpoint_b", "common", "differential")
            ]
            actual_vector = points[label][use, 1]-points[label][use, 0]
            model_vector = points[method][use, 1]-points[method][use, 0]
            impact = points[method][use]-points[label][use]
            comparison_vector = (actual_vector+model_vector)/(lengths[label][use]+lengths[method][use])[:, None]
            a = -np.einsum("ij,ij->i", impact[:, 0], comparison_vector)
            b = np.einsum("ij,ij->i", impact[:, 1], comparison_vector)
            axial = (depths[method]-depths[label])[use]
            common_vector = axial.mean(axis=1)[:, None]*(rays[use, 1]-rays[use, 0])
            relative_vector = (impact[:, 1]-impact[:, 0])-common_vector
            for expected, published in (
                (lengths[method][use], value(f"{label}_{method}_length_m")),
                (lengths[label][use], value(f"{label}_length_m")),
                (lengths[method][use]-lengths[label][use], signed),
                (a, endpoint_a), (b, endpoint_b),
                (np.einsum("ij,ij->i", common_vector, comparison_vector), common),
                (np.einsum("ij,ij->i", relative_vector, comparison_vector), differential),
            ):
                assert np.allclose(expected, published, rtol=0, atol=1e-12)

        error = np.abs(depths["original"]-depths[label])
        new_error = np.abs(depths["calibrated"]-depths[label])
        previous = np.abs(lengths["original"]-lengths[label])
        after = np.abs(lengths["calibrated"]-lengths[label])
        # Read the frozen length arithmetic for threshold checks at exact centimetre boundaries.
        signed_previous = np.array([float(row.get(f"{label}_original_signed_error_m") or "nan") for row in rows])
        signed_after = np.array([float(row.get(f"{label}_calibrated_signed_error_m") or "nan") for row in rows])
        assert np.allclose(previous[use], abs(signed_previous[use]), rtol=0, atol=1e-12)
        assert np.allclose(after[use], abs(signed_after[use]), rtol=0, atol=1e-12)
        delta = np.abs(signed_after)-np.abs(signed_previous)
        both_cm = ((error-new_error) >= .01).all(axis=1)
        both_smaller = (error > new_error+1e-9).all(axis=1)
        metrics[label] = dict(
            use=use, depths=depths[label], lengths=lengths[label],
            original=abs(signed_previous), calibrated=abs(signed_after), length_delta=delta,
            original_endpoint_error=error, calibrated_endpoint_error=new_error,
            both_cm=both_cm, both_smaller=both_smaller,
            any_reversal=use & both_smaller & (delta > 1e-9), strict=use & both_cm & (delta >= .01),
        )
    return support, metrics


def audit_summary(folder, rows, support, metrics):
    ids = np.array([int(row["id"]) for row in rows])
    categories = np.array([row["group"] for row in rows])
    published = read_csv(folder/"summary.csv")
    seen = set()
    for row in published:
        label, cohort_name, group, axis, level = (
            row[key] for key in ("source", "cohort", "group", "slice_axis", "slice_value")
        )
        key = label, cohort_name, group, axis, level
        assert key not in seen
        seen.add(key)
        m = metrics[label]
        include = m["use"].copy()
        if cohort_name == "raw_supported":
            include &= support
        if group != "all":
            include &= categories == group
        if axis == "length":
            value = m["lengths"]
            limits = {"<0.20": (0, .2), "0.20–0.50": (.2, .5), "≥0.50": (.5, np.inf)}
            lo, hi = limits[level]
            include &= (value >= lo) & (value < hi)
        elif axis == "depth":
            value = m["depths"].mean(axis=1)
            limits = {"<2": (0, 2), "2–3.5": (2, 3.5), "≥3.5": (3.5, np.inf)}
            lo, hi = limits[level]
            include &= (value >= lo) & (value < hi)
        originals, calibrated = m["original"][include], m["calibrated"][include]
        assert int(row["pairs"]) == include.sum() > 0
        counts = dict(
            both_endpoints_better=m["both_smaller"][include].sum(),
            both_endpoints_better_by_1cm=m["both_cm"][include].sum(),
            length_worse_among_both_better=m["any_reversal"][include].sum(),
            strict_reversal=m["strict"][include].sum(),
        )
        for method, errors in (("original", originals), ("calibrated", calibrated)):
            counts[f"{method}_length_gt_2cm"] = (errors > .02).sum()
            counts[f"{method}_length_gt_5cm"] = (errors > .05).sum()
            for field, value in (("depth_mae", m[f"{method}_endpoint_error"][include].mean()),
                                 ("length_mae", errors.mean()), ("length_median", np.median(errors))):
                assert isclose(float(row[f"{method}_{field}_cm"]), 100*value, abs_tol=1e-11)
        assert all(int(row[field]) == value for field, value in counts.items())
        members = ids[include]
        blocks = [m["length_delta"][include][members == i].mean() for i in np.unique(members)]
        assert int(row["scenes"]) == len(blocks)
        assert isclose(float(row["scene_equal_length_delta_cm"]), 100*np.mean(blocks), abs_tol=1e-11)
        if len(blocks) > 1:
            rng = np.random.default_rng(320115)
            samples = rng.choice(blocks, size=(4000, len(blocks)))
            limits = 100*np.quantile(samples.mean(axis=1), [.025, .975])
            assert np.allclose(limits, [float(row[f"scene_bootstrap_95_{limit}_cm"]) for limit in ("low", "high")])
    assert len(published) == 26

    mechanism_rows = read_csv(folder/"mechanism.csv")
    assert len(mechanism_rows) == 8
    for row in mechanism_rows:
        source, group, method = (row[field] for field in ("source", "group", "method"))
        use = metrics[source]["use"] & (categories == group)
        a, b, shared, relative = [
            np.array([float(pair[f"{source}_{method}_{field}_m"])
                      for pair, included in zip(rows, use, strict=True) if included])
            for field in ("endpoint_a", "endpoint_b", "common", "differential")
        ]
        assert int(row["pairs"]) == use.sum()
        assert int(row["opposed_endpoint_contributions"]) == (a*b < 0).sum()
        for field, value in (
            ("mean_cancellation_cm", (abs(a)+abs(b)-abs(a+b)).mean()),
            ("mean_abs_common_contribution_cm", abs(shared).mean()),
            ("mean_abs_differential_contribution_cm", abs(relative).mean()),
        ):
            assert isclose(float(row[field]), 100*value, abs_tol=1e-11)

    examples = nyu.document(folder/"examples.json")
    diagnostic = {}
    for group in CLASSES:
        selected = categories == group
        ref_events = metrics["reference"]["strict"] & selected
        raw_events = metrics["sensor"]["strict"] & selected
        dual = np.flatnonzero(ref_events & raw_events)
        example = examples[group]
        assert example["reference_and_raw_reversals"] == len(dual)
        assert example["raw_supported_pairs"] == int((selected & support).sum())
        if len(dual):
            worsening = np.minimum(metrics["reference"]["length_delta"][dual], metrics["sensor"]["length_delta"][dual])
            chosen = rows[dual[np.argmax(worsening)]]
            assert all(chosen[field] == str(example["pair"][field]) for field in ("id", "pair_id", "scene", "group"))
        differential = abs(np.array([float(row["reference_calibrated_differential_m"]) for row in rows]))
        common = abs(np.array([float(row["reference_calibrated_common_m"]) for row in rows]))
        missing_sensor = selected & ~support
        diagnostic[group] = dict(
            strict_reversal_scenes=len(set(ids[ref_events])),
            dual_reference_strict_reversals=len(dual),
            dominant_differential_in_strict_reversals=int((ref_events & (differential > common)).sum()),
            no_raw_corroboration_pairs=int(missing_sensor.sum()),
            no_raw_corroboration_length_mae_cm=[
                100*float(metrics["reference"][field][missing_sensor].mean())
                for field in ("original", "calibrated")
            ],
        )
    return diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    folder = OUTPUT / f"length-{args.attempt:03}"
    receipt = nyu.document(folder/"run.json")
    assert receipt["status"] == "completed"
    for field in ("input_sha256", "output_sha256"):
        assert nyu.fingerprints(ROOT/path for path in receipt[field]) == receipt[field]
    for path, sha256 in receipt["source_sha256"].items():
        assert nyu.dev_core.legacy.sha(ROOT/path) == sha256
        assert nyu.dev_core.legacy.sha(folder/"source_snapshot"/path) == sha256
    frozen = nyu.document(folder/"freeze.json")
    assert frozen["output_sha256"] == nyu.fingerprints([folder/"pair_roster.csv", folder/"selection_counts.csv"])
    camera, images = cohort()
    assert frozen["camera"] == vars(camera)
    rows = read_csv(folder/"per_pair.csv")
    assert len({(row["id"], row["pair_id"]) for row in rows}) == len(rows) == frozen["selected"]
    max_runtime_rounding_m = audit_source_rows(folder, rows, images)
    support, metrics = audit_lengths(rows, camera)
    diagnostic = audit_summary(folder, rows, support, metrics)

    scenarios = read_csv(folder/"synthetic.csv")
    expected = (.2, .2, dist((-.1, 0, 2), (.15, .05, 3)), dist((-.1, 0, 2), (.15, .05, 3)))
    for row, length in zip(scenarios, expected, strict=True):
        assert isclose(float(row["reference_length"]), length, abs_tol=1e-12)
        coordinates = []
        for end in ("a", "b"):
            u, v, ref, error = [float(row[f"{field}_{end}"]) for field in ("u", "v", "ref", "axial_error")]
            z = ref+error
            coordinates.append(((u-camera.cx)*z/camera.fx, (v-camera.cy)*z/camera.fy, z))
        assert isclose(dist(*coordinates)-length, float(row["signed_error"]), abs_tol=1e-12)

    formal = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    qa = nyu.document(formal/"QA.json")
    assert qa["sample_count"] == 654 and qa["status"] == "passed"
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert nyu.dev_core.legacy.sha(formal/filename) == qa[key]
    published = dict(
        status="passed", checked_utc=nyu.dev_core.stamp(), selected_run=folder.name,
        scenes=len(images), candidate_roster_checks=463*len(images), verified_pairs=len(rows),
        verified_projected_raw_pairs=int(support.sum()), synthetic_cases=len(scenarios),
        max_development_to_runtime_endpoint_rounding_m=max_runtime_rounding_m,
        official_654_receipt_verified=True,
        source_sha256=nyu.fingerprints([Path(__file__).resolve(), folder/"run.json"]),
        run_output_sha256=receipt["output_sha256"], reversal_diagnostics=diagnostic,
    )
    nyu.dev_core.dump(OUTPUT/"DELIVERY_QA.json", published)
    print(f"Verified {len(rows):,} point pairs, {int(support.sum()):,} projected-depth checks, and 654-study receipts.")


if __name__ == "__main__":
    main()
