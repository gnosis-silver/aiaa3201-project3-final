"""Check all NYU protocol accounting and directly rescore a fixed image subset."""

import argparse
from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from nyu_residual_verify import check_receipt
from nyu_scoring_protocol import DATA, METHODS, METRICS, OUT, REFERENCE_PATH, STAGE, TOTAL_FIELDS, baseline_rows, calibration, cv_tables, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from evaluate_nyu import evaluate_image


def close(actual, expected, tolerance=1e-11):
    if expected is None:
        assert actual is None
    else:
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-13)


def stored_number(row, field):
    return float(row[field]) if row[field] else None


def pixel_sum_check(actual, expected, field, n):
    if field in {"valid_pixels", "delta1_hits"}:
        assert actual == expected
    else:
        # Different array layouts and partitions give different summation orders.
        rtol = 2 * (n + 1) * np.finfo(np.float64).eps
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=rtol)


def image_checks(indexed, support, ids, base, strict, groups, folds, cfg):
    metrics = (*TOTAL_FIELDS, "valid_pixels")
    splits = {
        "full_image": ("course", "outside_crop"),
        "outside_crop": ("outside_filled_common", "outside_filled_only"),
        "course": ("filled_common", "filled_only"),
        "direct_all": ("direct_common", "direct_only"),
    }
    bands = tuple(f"band_{i}" for i in range(1, len(cfg["depth_bands_m"])))
    for i in ids:
        s = support[i]
        assert int(s["fold"]) == folds[i] and s["scene"] == groups[i]
        for method, old in zip(METHODS, (base[i], strict[i]), strict=True):
            values = indexed[i][method]
            for label, r in values.items():
                assert int(r["image_id"]) == i and r["scene"] == groups[i] and int(r["fold"]) == folds[i]
                n = int(r["valid_pixels"])
                assert n == int(s[label]) and 0 <= float(r["delta1_hits"]) <= n
                numerator = [float(r[key]) for key in TOTAL_FIELDS]
                expected = [numerator[0]/n, sqrt(numerator[1]/n), numerator[2]/n] if n else [None] * 3
                assert n or not any(numerator)
                for key, check in zip(METRICS, expected, strict=True):
                    close(stored_number(r, key), check)
            for parent, children in [*splits.items(), ("course", bands)]:
                for key in metrics:
                    total = fsum(float(values[d][key]) for d in children)
                    pixel_sum_check(float(values[parent][key]), total, key, int(values[parent]["valid_pixels"]))
            course = values["course"]
            assert int(course["valid_pixels"]) == int(old["valid_pixels"])
            for metric in METRICS:
                close(float(course[metric]), float(old[metric]), cfg["course_tolerance"])
        assert int(s["filled_common"]) == int(s["direct_common"])
        assert 0 <= int(s["common_gt_difference_over_threshold"]) <= int(s["filled_common"]) - int(s["common_same_reading"])


def masks_for_check(fill, sensor, cfg):
    h, w = fill.shape
    yy, xx = np.ogrid[:h, :w]
    in_crop = (yy >= 45) & (yy < 471) & (xx >= 41) & (xx < 601)
    all_filled = (fill >= .001) & (fill <= 10)
    all_direct = (sensor >= .001) & (sensor <= 10)
    valid = all_filled & in_crop
    common = all_direct & all_filled
    outer = ~in_crop & all_filled
    shared = in_crop & common
    claims = dict(course=(fill, valid), full_image=(fill, all_filled), outside_crop=(fill, outer),
                  outside_filled_common=(fill, outer & all_direct), outside_filled_only=(fill, outer & ~all_direct),
                  filled_common=(fill, shared), filled_only=(fill, valid & ~all_direct),
                  direct_common=(sensor, shared), direct_all=(sensor, all_direct & in_crop),
                  direct_only=(sensor, all_direct & ~all_filled & in_crop))
    for key, (lo, hi) in cfg["depth_masks"].items():
        claims[key] = fill, valid & (fill >= lo) & (fill <= hi)
    depth_bounds = cfg["depth_bands_m"]
    band = np.searchsorted(depth_bounds[1:-1], fill, side="right") + 1
    for k in range(1, len(depth_bounds)):
        claims[f"band_{k}"] = fill, valid & (band == k)
    return claims, shared


def direct_checks(ids, indexed, support, models, folds, cfg):
    subset = sorted({ids[j] for j in np.linspace(0, len(ids) - 1, 32, dtype=int)} | {451})
    dev_core.legacy.assert_development(subset)
    scored = 0
    with h5py.File(DATA, "r") as file:
        for image_id in subset:
            p = dev_core.legacy.pred(image_id)
            model = models[str(folds[image_id])]["risk_strict"]
            rgb = file["images"][image_id].transpose(2, 1, 0) if model.get("requires_rgb") else None
            q = calibration.apply(p, model, rgb)
            filled, sensor = (np.asarray(file[name][image_id], dtype=np.float32).T for name in ("depths", "rawDepths"))
            masks, shared = masks_for_check(filled, sensor, cfg)
            for method, estimates in zip(METHODS, (p, q), strict=True):
                ledger = indexed[image_id][method]
                assert masks.keys() == ledger.keys()
                official = evaluate_image(estimates, filled)
                for key in METRICS:
                    close(float(ledger["course"][key]), official[key])
                for name, (ref, mask) in masks.items():
                    outcome = ledger[name]
                    n = int(mask.sum())
                    assert int(outcome["valid_pixels"]) == n
                    true = ref[mask].astype(np.float64)
                    estimate = np.clip(estimates[mask], .001, 10).astype(np.float64)
                    error = np.abs(estimate - true)
                    checks = (np.sum(error / true), np.dot(error, error),
                              np.count_nonzero((estimate / true < 1.25) & (true / estimate < 1.25)))
                    for key, value in zip(TOTAL_FIELDS, checks, strict=True):
                        pixel_sum_check(float(outcome[key]), value, key, n)
                    scored += 1
            error_ref = np.abs(filled[shared].astype(float) - sensor[shared])
            baseline = support[image_id]
            close(error_ref.sum(), float(baseline["common_abs_value_diff_sum"]), 1e-8)
            assert (error_ref == 0).sum() == int(baseline["common_same_reading"])
            assert (error_ref > cfg["reference_difference_m"]).sum() == int(baseline["common_gt_difference_over_threshold"])
    return len(subset), scored


def metric_checks(records, weighting, listed):
    if not records:
        assert all(v is None for v in listed.values())
        return
    if weighting == "pooled_pixels":
        n = sum(int(r["valid_pixels"]) for r in records)
        a, b, c = [fsum(float(r[k]) for r in records) / n for k in TOTAL_FIELDS]
        for key, val in zip(METRICS, (a, sqrt(b), c), strict=True):
            close(val, listed[key])
        return
    partitions = defaultdict(list)
    for r in records:
        field = "scene" if weighting == "equal_scenes" else "image_id"
        partitions[r[field]].append(r)
    for key in METRICS:
        actual = fmean(fmean(float(r[key]) for r in group) for group in partitions.values())
        close(actual, listed[key])


def summary_checks(folder, index, support, result):
    csv_scores = {(r["domain"], r["weighting"]): r for r in rows(folder / "protocol-summary.csv")}
    for r in result["scores"]:
        domain, weighting = r["domain"], r["weighting"]
        values = [group["original"][domain] for group in index.values() if int(group["original"][domain]["valid_pixels"])]
        counts = dict(images=len(values), valid_pixels=sum(int(x["valid_pixels"]) for x in values),
                      scenes=len({x["scene"] for x in values}))
        differences = []
        for row in values:
            i = int(row["image_id"])
            a, b, c = (float(index[i][method][d]["AbsRel"]) for method, d in
                       (("corrected", domain), ("original", "course"), ("corrected", "course")))
            differences.append((float(row["AbsRel"]) - a, b - c))
        counts.update(improved_images=sum(d > 1e-10 for d, _ in differences), worsened_images=sum(d < -1e-10 for d, _ in differences),
                      tied_images=sum(abs(d) <= 1e-10 for d, _ in differences),
                      direction_flips_vs_course=sum(abs(d) > 1e-10 and abs(c) > 1e-10 and d * c < 0 for d, c in differences))
        tab = csv_scores.pop((domain, weighting))
        assert all(r[key] == int(tab[key]) == value for key, value in counts.items())
        for method in METHODS:
            dataset = [index[int(s["image_id"])][method][domain] for s in values]
            metric_checks(dataset, weighting, r[method])
            for key in METRICS:
                close(stored_number(tab, f"{method}_{key}"), r[method][key])
        gain = 100 * (r["original"]["AbsRel"] - r["corrected"]["AbsRel"]) if values else None
        close(stored_number(tab, "absrel_reduction_pp"), gain)
        close(r["absrel_reduction_pp"], gain)
    assert not csv_scores
    matched = [i for i, s in support.items() if int(s["filled_common"])]
    known = result["reference_path"]
    assert len(matched) == known["matched_images"]
    for name in REFERENCE_PATH:
        for method, levels in known["metrics"][name].items():
            controls = [index[i][method][name] for i in matched]
            for weighting, numbers in levels.items():
                metric_checks(controls, weighting, numbers)
    for field, value in result["support"].items():
        close(fsum(float(s[field]) for s in support.values()), value, 1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    output = OUT / f"{STAGE}-verification-{args.attempt:03d}.json"
    assert not output.exists()
    receipt = check_receipt(folder)
    for section in ("input_sha256", "source_sha256"):
        assert receipt[section] == fingerprints([ROOT / name for name in receipt[section]])
    result = document(folder / "result.json")
    ids, groups, folds, models, strict = cv_tables()
    base, _ = baseline_rows()
    assert len(ids) == result["development_images"] and len(set(groups.values())) == result["development_scenes"]
    ledger = defaultdict(lambda: defaultdict(dict))
    size = 0
    for entry in rows(folder / "per-image-scores.csv"):
        i, method, region = int(entry["image_id"]), entry["method"], entry["domain"]
        assert region not in ledger[i][method]
        ledger[i][method][region] = entry
        size += 1
    support = {int(r["image_id"]): r for r in rows(folder / "reference-support.csv")}
    assert set(ids) == support.keys() == ledger.keys() and size == result["score_rows"]
    cfg = result["settings"]
    image_checks(ledger, support, ids, base, strict, groups, folds, cfg)
    count, rescored = direct_checks(ids, ledger, support, models, folds, cfg)
    summary_checks(folder, ledger, support, result)
    dev_core.dump(output, dict(status="verified", images=len(ids), ledger_rows=size, original_ledger_replays=2 * len(ids),
                               direct_image_replays=count, direct_region_replays=rescored, summaries=len(result["scores"]),
                               receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                               verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {size} scoring rows, {count} direct array replays and {len(result['scores'])} aggregations.")


if __name__ == "__main__":
    main()
