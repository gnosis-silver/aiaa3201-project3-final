"""Recompute dense stereo coverage tables from the published pixel masks on CPU."""

import argparse
from collections import defaultdict
import csv
from math import isclose
from pathlib import Path

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints


PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
COUNT_KEYS = ("coverage", "correct", "wrong", "bad4", "matched_correct", "matched_wrong",
              "image_budget_correct", "image_budget_wrong")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(row, values, absolute_tolerance=1e-12):
    for field, value in values.items():
        if value is None:
            assert not row[field], (field, row[field])
        else:
            assert isclose(float(row[field]), float(value), rel_tol=1e-10, abs_tol=absolute_tolerance), (field, row[field], value)


def compare_maps(folder, scene, regions, states, policies, scores):
    import cv2

    from stereo_surface_gate import EPIPOLAR_SPEC, PHOTO_SPEC, mobile_scene, scoring_regions, train_scene

    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    name = scene["scene"]
    group = scene["cohort"]
    left, _, ground_truth, valid, calib, _ = train_scene(name) if group == "trainQ" else mobile_scene(name, photo)
    cohort = scoring_regions(ground_truth, valid, cv2.cvtColor(left, cv2.COLOR_RGB2GRAY),
                             int(calib["ndisp"]), epipolar)
    assert np.array_equal(cohort["interior"], regions == 1)
    assert np.array_equal(cohort["depth_edge"], regions == 2)
    assert np.array_equal(cohort["outside_right"], regions == 3)
    disparity_path = folder / f"disparity-{scene['key']}.npz"
    with np.load(disparity_path, allow_pickle=False) as maps:
        full_error = np.abs(maps["full7"].astype(np.float64) - ground_truth)
        for policy, values in zip(policies, states, strict=True):
            predicted = maps[policy]
            assert predicted.shape == regions.shape
            np.testing.assert_array_equal(predicted > 0, values & 1 > 0)
            error = np.abs(predicted.astype(np.float64) - ground_truth)
            accepted = (values & 1 > 0) & cohort["common"]
            assert np.array_equal(accepted & (error <= 1.), values & 2 > 0)
            assert np.array_equal(accepted & (error > 4.), values & 4 > 0)
            for label in ("combined", "depth_edge", "interior"):
                region = cohort["common" if label == "combined" else label]
                if not region.any():
                    continue
                scored = accepted & region
                overlap = scored & (maps["full7"] > 0)
                equal(scores[group, name, label, policy], dict(
                    mae_px=error[scored].mean() if scored.any() else None,
                    same_locations_mae_px=error[overlap].mean() if overlap.any() else None,
                    full_same_locations_mae_px=full_error[overlap].mean() if overlap.any() else None),
                      absolute_tolerance=1e-5)


def audit_scores(folder, result, check_disparities):
    scores = {(r["cohort"], r["scene"], r["region"], r["policy"]): r for r in table(folder / "scene-scores.csv")}
    image = {(r["cohort"], r["scene"], r["policy"]): r for r in table(folder / "image-coverage.csv")}
    policies = result["score_policies"]
    checks, image_checks, checked_pixels = 0, 0, 0
    with np.load(folder / "score-masks.npz", allow_pickle=False) as package:
        for scene in result["scenes"]:
            key = scene["key"]
            region_ids = package[f"{key}/regions"]
            states = package[f"{key}/states"]
            assert region_ids.shape == tuple(scene["shape"])
            assert states.shape == (len(policies), *region_ids.shape) and set(np.unique(region_ids)) <= {0, 1, 2, 3}
            assert states.dtype == np.uint8 and (states < 128).all()
            group = scene["cohort"], scene["scene"]
            interior, edge, outside = (region_ids == v for v in (1, 2, 3))
            common = interior | edge
            masks = dict(combined=common, depth_edge=edge, interior=interior)
            full_output, full_right = (states[0] & flag != 0 for flag in (1, 2))
            assert policies[0] == "full7"
            for pos, policy in enumerate(policies):
                present, good, bad4, switches, combined, regional, blind = (
                    states[pos] & flag != 0 for flag in (1, 2, 4, 8, 16, 32, 64))
                assert not ((good | bad4 | combined | regional | blind) & ~present).any()
                assert not ((good | bad4 | combined | regional) & ~common).any()
                assert not (good & bad4).any()
                equal(image[*group, policy], dict(image_pixels=region_ids.size, emitted=present.sum(),
                                                 scored=(present & common).sum(), outside_right_reference=outside.sum(),
                                                 outside_right_outputs=(present & outside).sum(),
                                                 other_unscored_outputs=(present & (region_ids == 0)).sum()))
                image_checks += 1
                for name, region in masks.items():
                    if not region.any():
                        continue
                    mask = combined if name == "combined" else regional
                    scored = scores[*group, name, policy]
                    rejected = ~good & present
                    before_wrong = full_output & ~full_right
                    count_outputs = (present & region).sum()
                    matched = None if policy == "sgbm_native" else int((mask & region).sum())
                    if matched is not None:
                        nominal = min((region & (states[i] & 1 > 0)).sum()
                                      for i, other in enumerate(policies) if other != "sgbm_native")
                        assert matched == nominal
                    check_blind = policy in ("full7", "learned")
                    equal(scored, dict(pixels=region.sum(), coverage=count_outputs, correct=(good & region).sum(),
                                       wrong=(rejected & region).sum(), bad4=(bad4 & region).sum(),
                                       switched=(switches & region).sum(), gained_correct=(good & ~full_right & region).sum(),
                                       lost_correct=(full_right & ~good & region).sum(),
                                       removed_wrong=(before_wrong & ~rejected & region).sum(),
                                       added_wrong=(rejected & ~before_wrong & region).sum(), matched_outputs=matched,
                                       matched_correct=(mask & good & region).sum() if matched is not None else None,
                                       matched_wrong=(mask & rejected & region).sum() if matched is not None else None,
                                       image_budget_total=blind.sum() if check_blind else None,
                                       image_budget_retained=(blind & region).sum() if check_blind else None,
                                       image_budget_correct=(blind & good & region).sum() if check_blind else None,
                                       image_budget_wrong=(blind & rejected & region).sum() if check_blind else None,
                                       same_locations=(present & full_output & region).sum()))
                    checks += 1
            expected_budget = min(int((states[policies.index(p)] & 1 != 0).sum()) for p in ("full7", "learned"))
            assert int((states[policies.index("full7")] & 64 != 0).sum()) == expected_budget
            assert int((states[policies.index("learned")] & 64 != 0).sum()) == expected_budget
            checked_pixels += region_ids.size
            if check_disparities:
                compare_maps(folder, scene, region_ids, states, policies, scores)
    assert checks == len(scores) and image_checks == len(image) and checked_pixels == result["matched_pixels"]
    return list(scores.values()), checks, image_checks, checked_pixels


def audit_summary(rows, result, cfg):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["region"], row["policy"]].append(row)
    lookup = {(r["cohort"], r["region"], r["policy"]): r for r in result["summary"]}
    assert set(lookup) == set(groups)
    rng = np.random.default_rng(cfg["seed"])
    pairs = sorted({(cohort, region) for cohort, region, _ in groups})
    count = 0
    for cohort, region in pairs:
        full = groups[cohort, region, "full7"]
        weights = np.array([int(r["pixels"]) for r in full])
        sample = rng.integers(0, len(full), (cfg["bootstrap_repetitions"], len(full)))
        for policy in result["score_policies"]:
            entry = lookup[cohort, region, policy]
            compare = groups[cohort, region, policy]
            assert [r["scene"] for r in full] == [r["scene"] for r in compare]
            assert entry["pixels"] == weights.sum() and entry["scenes"] == len(full)
            for key in COUNT_KEYS:
                if not compare[0][key]:
                    assert key not in entry["measures"]
                    continue
                observed = np.asarray([int(r[key]) for r in compare]) / weights
                difference = observed - np.asarray([int(r[key]) for r in full]) / weights
                recorded = entry["measures"][key]
                equal(recorded, dict(mean=observed.mean(), delta=difference.mean(),
                                     scenes_better=np.count_nonzero(difference > 0), scenes_worse=np.count_nonzero(difference < 0)))
                np.testing.assert_allclose(recorded["interval"], np.quantile(difference[sample].mean(axis=1), [.025, .975]),
                                           atol=1e-15, rtol=0)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    parser.add_argument("--check-disparities", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = PILOTS / f"stereo-surface-dense-{args.attempt:03d}"
    path = folder / "run.json"
    receipt = document(path)
    assert receipt["status"] == "completed"
    expected = {name: sha for name, sha in receipt["output_sha256"].items()
                if "disparity-" not in Path(name).name or (ROOT / name).exists() or args.check_disparities}
    assert expected == fingerprints(ROOT / name for name in expected)
    result = document(folder / "result.json")
    origin = PILOTS / f"stereo-surface-gate-{result['settings']['gate_attempt']:03d}"
    assert result["gate_sha256"] == dev_core.legacy.sha(origin / "models.json")
    cfg = document(origin / "result.json")["settings"]
    scores, checks, image_checks, pixels = audit_scores(folder, result, args.check_disparities)
    statistical = audit_summary(scores, result, cfg)
    comparison = document(folder / "sample-check.json")
    samples = sum(r["points"] for r in comparison.values())
    differences = sum(sum(r["discrete_differences"].values()) for r in comparison.values())
    report = dict(status="verified", run_sha256=dev_core.legacy.sha(path), stereo_pairs=len(result["scenes"]),
                  image_pixels=pixels, scene_score_rows=checks, image_coverage_rows=image_checks,
                  statistical_measures=statistical, earlier_sample_points=samples, earlier_sample_discrete_differences=differences,
                  rechecked_reference_with_local_maps=args.check_disparities)
    if args.output:
        assert not args.output.exists()
        dev_core.dump(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
