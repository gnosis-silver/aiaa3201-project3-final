"""Check every card's reference, score and scene-paired summary against the inputs."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints
from nyu_resolution_card import ARMS, CLICK, DATA, OCCLUSION, OUT, PAIRS, SCALED, STAGE
from nyu_resolution_card import check_upstream, csv_rows, load_predictions, roster_and_caches
from nyu_cards import score_patch
from nyu_residual_verify import check_receipt
from protocol import CI, calibration, cv_tables


def index(rows, *columns):
    indexed = {tuple(r[c] for c in columns): r for r in rows}
    assert len(indexed) == len(rows)
    return indexed


def compare(value, expected):
    if expected is None:
        assert value == ""
    else:
        assert isclose(float(value), expected, rel_tol=0, abs_tol=1e-12), (value, expected)


def valid(values):
    return np.isfinite(values) & (values >= .001) & (values <= 10.)


def runs_between_background(front, back):
    marks = np.zeros_like(front)
    for i, (row, far) in enumerate(zip(front, back, strict=True)):
        changes = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        for start, stop in changes:
            if 0 < start and stop < len(row) and stop - start <= 6 and far[start - 1] and far[stop]:
                marks[i, start:stop] = True
    return marks


def labels(depth, plane, center, tie):
    if plane is None:
        z = depth[center]
        if not valid(z):
            return np.zeros_like(depth, bool), np.zeros_like(depth, bool)
        margin = .035 + .018 * z
        front, back = depth < z - margin, depth > z + margin
    else:
        front, back = depth.astype(float) < plane - tie, depth.astype(float) > plane + tie
    front &= valid(depth)
    back &= valid(depth)
    return runs_between_background(front, back) | runs_between_background(front.T, back.T).T, back


def check_cards(sites, caches, fixed, cfg, folder):
    scores = index(csv_rows(folder / "per-card.csv"), "id", "card", "operation", "arm", "reference")
    clicks = index(csv_rows(folder / "click-depth.csv"), "id", "card", "arm", "reference")
    orders = index(csv_rows(folder / "click-order.csv"), "id", "card", "arm")
    factors = index(csv_rows(folder / "factors.csv"), "id")
    assert len(factors) == len(caches)
    assert len(scores) == len(sites) * len(ARMS) * (1 + len(cfg["fixed_depths_m"])) * 2
    assert len(clicks) == len(sites) * len(ARMS) * 2 and len(orders) == len(sites) * len(ARMS)
    _, groups, folds, models, _ = cv_tables()
    center = (27, 40)
    with h5py.File(DATA, "r") as source:
        current_image = None
        for site in sites:
            image_id, x, y = (site[k] for k in ("id", "x", "y"))
            assert site["scene"] == groups[image_id] and site["fold"] == folds[image_id]
            if image_id != current_image:
                rgb = source["images"][image_id].transpose(2, 1, 0)
                default, large = load_predictions(caches[image_id])
                paired = float(np.exp(np.log(default[CI].astype(float) / large[CI].astype(float)).mean()))
                factor = factors[(str(image_id),)]
                compare(factor["fixed_factor"], fixed)
                compare(factor["paired_factor"], paired)
                model = models[str(folds[image_id])]["risk_strict"]
                corrected = calibration.apply(default, model, rgb if model.get("requires_rgb") else None)
                maps = (default, corrected, large, large * fixed, large * float(factor["paired_factor"]))
                current_image = image_id
            window = np.s_[y - 27:y + 28, x - 40:x + 41]
            fill, raw = (source[name][image_id].T[window] for name in ("depths", "rawDepths"))
            key = (str(image_id), str(site["card"]))
            before = [full[window] for full in maps]
            clipped = [np.minimum(np.maximum(p, .001), 10.) for p in before]
            for arm, original, patch in zip(ARMS, before, clipped, strict=True):
                base = (*key, arm)
                for name, ref in (("filled", fill), ("direct", raw)):
                    row = clicks[(*base, name)]
                    expected = float(ref[center]) if valid(ref[center]) else None
                    compare(row["valid_click"], int(expected is not None))
                    compare(row["reference_m"], expected)
                    compare(row["prediction_m"], patch[center])
                    err = abs(float(patch[center]) - expected) if expected is not None else None
                    compare(row["abs_error_m"], err)
                    compare(row["absrel"], err / expected if err is not None else None)

                row = orders[base]
                final_tie = patch == patch[center]
                n_ties = np.count_nonzero(final_tie & (original != original[center]))
                compare(row["ties_excluding_click"], np.count_nonzero(final_tie) - 1)
                compare(row["clipping_new_ties"], None if arm == "default_strict" else n_ties)
                front_to_tie = np.count_nonzero(final_tie & (original < original[center]))
                compare(row["clipping_front_to_tie"], None if arm == "default_strict" else front_to_tie)
                rounded = np.count_nonzero((original == original[center]) & (before[2] != before[2][center]))
                changed = np.count_nonzero((patch < patch[center]) ^ (clipped[2] < clipped[2][center]))
                compare(row["float32_scale_new_ties"], rounded if arm in SCALED else None)
                compare(row["click_mask_changes_vs_larger"], changed if arm in SCALED else None)

            for plane in (None, *cfg["fixed_depths_m"]):
                operation = "at_click" if plane is None else f"fixed_{plane:g}m"
                narrow, back = labels(fill, plane, center, cfg["fixed_reference_tie_m"])
                raw_narrow, raw_back = labels(raw, plane, center, cfg["fixed_reference_tie_m"])
                confirmed = narrow & raw_narrow, back & raw_back
                for arm, patch in zip(ARMS, clipped, strict=True):
                    occluded = patch < (patch[center] if plane is None else plane)
                    for ref, (thin, far) in (("filled", (narrow, back)), ("sensor_supported", confirmed)):
                        row = scores[(*key, operation, arm, ref)]
                        assert all(row[k] == str(v) for k, v in site.items())
                        n_thin, n_far = np.count_nonzero(thin), np.count_nonzero(far)
                        miss, false = int((~occluded[thin]).sum()), int(occluded[far].sum())
                        compare(row["narrow_pixels"], n_thin)
                        compare(row["background_pixels"], n_far)
                        compare(row["narrow_missed_pixels"], miss)
                        compare(row["background_false_pixels"], false)
                        min_pixels = cfg["minimum_category_pixels"]
                        thin_rate = miss / n_thin if n_thin >= min_pixels else None
                        far_rate = false / n_far if n_far >= min_pixels else None
                        both = min(n_thin, n_far) >= min_pixels
                        compare(row["narrow_miss"], thin_rate)
                        compare(row["false_occlusion"], far_rate)
                        compare(row["balanced_pixels"], n_thin + n_far if both else 0)
                        compare(row["balanced_error"], (thin_rate + far_rate) / 2 if both else None)
                    if plane is None:
                        historical = score_patch(patch, fill, *confirmed)
                        compare(scores[(*key, operation, arm, "filled")]["balanced_error"], historical["narrow_balanced_loss"])
                        raw_loss = historical["raw_supported_balanced_loss"]
                        compare(scores[(*key, operation, arm, "sensor_supported")]["balanced_error"], raw_loss)
    return len(scores), len(clicks), len(orders)


def check_summaries(folder, cfg):
    score, click = (csv_rows(folder / name) for name in ("per-card.csv", "click-depth.csv"))
    context_columns = ("cohort", "operation", "reference", "metric", "arm")
    methods = index(csv_rows(folder / "summary.csv"), *context_columns)
    pairs = index(csv_rows(folder / "paired.csv"), *context_columns, "control")
    means = {}
    for key, row in methods.items():
        cohort, operation, ref, metric, arm = key
        rows, pixel_key = (click, CLICK[metric]) if operation == "click_depth_error" else (score, OCCLUSION[metric])
        eligible = [r for r in rows if r["arm"] == arm and r["reference"] == ref and r[metric] != ""
                    and r.get("operation", "click_depth_error") == operation and (cohort == "all" or r["split"] == cohort)]
        by_scene = defaultdict(list)
        for r in eligible:
            by_scene[r["scene"]].append(float(r[metric]))
        means[key] = {name: fmean(values) for name, values in by_scene.items()}
        compare(row["cards"], len(eligible))
        compare(row["scenes"], len(by_scene))
        compare(row["pixels"], sum(int(r[pixel_key]) for r in eligible))
        compare(row["mean"], fmean(means[key].values()) if by_scene else None)
    assert len(methods) == 2 * len(ARMS) * (2 * len(CLICK) + 2 * (1 + len(cfg["fixed_depths_m"])) * len(OCCLUSION))
    expected = {(*k, control) for k, entries in means.items() if entries for a, control in PAIRS if a == k[-1]}
    assert pairs.keys() == expected
    for (*context, arm, control), row in pairs.items():
        test, baseline = means[(*context, arm)], means[(*context, control)]
        assert test.keys() == baseline.keys()
        delta = np.array([test[scene] - baseline[scene] for scene in sorted(test)])
        count = len(delta)
        compare(row["scenes"], count)
        compare(row["mean_delta"], fmean(delta))
        compare(row["improved"], np.count_nonzero(delta < -1e-12))
        compare(row["tied"], np.count_nonzero(abs(delta) <= 1e-12))
        compare(row["worsened"], np.count_nonzero(delta > 1e-12))
        if count >= 5:
            indices = np.random.default_rng(cfg["bootstrap_seed"]).integers(0, count, (cfg["bootstrap_repetitions"], count))
            lo, hi = np.quantile(delta[indices].mean(axis=1), (.025, .975))
        else:
            lo, hi = None, None
        compare(row["ci_low"], lo)
        compare(row["ci_high"], hi)
    return len(methods), len(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    receipt = check_receipt(folder)
    for name in ("input_sha256", "source_sha256"):
        assert receipt[name] == fingerprints([ROOT / entry for entry in receipt[name]])
    cfg = document(folder / "source_snapshot/nyu_resolution_card_spec.json")[STAGE]
    sites, caches, fixed = roster_and_caches()
    check_upstream(receipt["input_sha256"], caches)
    occlusion, click, order = check_cards(sites, caches, fixed, cfg, folder)
    summaries, pairs = check_summaries(folder, cfg)
    result = document(folder / "result.json")
    assert result["protocol"] == cfg and result["card_width_px"] == 81 and result["card_height_px"] == 55
    assert (result["score_rows"], result["click_rows"], result["order_rows"]) == (occlusion, click, order)
    assert (result["cards"], result["scenes"]) == (len(sites), len(caches))
    holdout = [r for r in sites if r["split"] == "holdout"]
    assert (result["holdout_cards"], result["holdout_scenes"]) == (len(holdout), len({r["scene"] for r in holdout}))
    assert result["frozen_factor"] == fixed
    dev_core.dump(OUT / f"{STAGE}-verification-{args.attempt:03d}.json",
                  dict(status="verified", occlusion_rows=occlusion, click_depth_rows=click, order_rows=order,
                       summaries=summaries, paired_summaries=pairs, input_hashes_checked=len(receipt["input_sha256"]),
                       receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                       verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {occlusion} occlusion rows, {click} depth rows, and {order} order rows.")


if __name__ == "__main__":
    main()
