"""Audit scene exclusion, image-only matching, and equal-coverage scores."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from stereo_ambiguity_verify import direct_curve
from stereo_surface_support_verify import direct_costs, local_reader
from stereo_surface_gate import COUNTS, EPIPOLAR_SPEC, FEATURES, IMAGE, OUT, PHOTO_SPEC, POLICIES, PREVIOUS, STAGE, SUPPORT, old_points, scene_names
from stereo_border_support import mobile_scene
from stereo_epipolar import scoring_regions
from stereo_photometry import train_scene


def flag(row, key):
    assert row[key] in ("True", "False")
    return row[key] == "True"


def match_state(row, label, prior):
    truth = float(row["reference"])
    d, back = (int(row[f"{label}_{key}"]) for key in ("winner", "reverse"))
    kept = d > 0 and back > 0 and abs(d - back) <= prior["lr_tolerance_px"]
    correct = kept and truth > 0 and abs(d - truth) <= prior["reference_tolerance_px"]
    assert flag(row, f"{label}_kept") == kept and flag(row, f"{label}_correct") == correct
    assert int(row[f"{label}_roundtrip"]) == (min(abs(d - back), 4) if d > 0 and back > 0 else 4)
    return d, kept, correct


def direct_check(two_images, mask, row, disparities, prior):
    y, x = int(row["y"]), int(row["x"])
    left, right = two_images
    rgb_mask, _ = mask(y, x, "rgb_side")
    np.testing.assert_allclose(float(row["mask_fraction"]), len(rgb_mask) / 49, atol=1e-12, rtol=0)
    centroid = np.mean(np.column_stack(np.divmod(rgb_mask, 7)) - 3, axis=0)
    np.testing.assert_allclose(float(row["mask_offset"]), np.linalg.norm(centroid), atol=1e-12, rtol=0)
    for label in ("full", "rgb"):
        d = int(row[f"{label}_winner"])
        rev = int(row[f"{label}_reverse"])
        if label == "full":
            curve = direct_curve(left, right, (y, x), disparities, -1, "zncc7", prior)
            if d > 0:
                backward = direct_curve(right, left, (y, x - d), disparities, 1, "zncc7", prior)
        else:
            curve = direct_costs(left, right, y, ((x, x - v) for v in disparities), mask, "rgb_side", prior)
            if d > 0:
                backward = direct_costs(left, right, y, ((x - d + v, x - d) for v in disparities), mask, "rgb_side", prior)
        if d < 0:
            assert not np.isfinite(curve).any() and rev == -1
        else:
            tolerance = 2e-7
            assert abs(curve[d - 1] - curve.min()) < tolerance
            assert abs(float(row[f"{label}_cost"]) - curve[d - 1]) < tolerance
            second = curve[abs(disparities - d) >= prior["candidate_separation_px"]].min(initial=np.inf)
            gap = second - curve[d - 1] if np.isfinite(second) else 0
            assert abs(float(row[f"{label}_gap"]) - gap) < tolerance
            assert rev > 0 and abs(backward[rev - 1] - backward.min()) < tolerance


def input_checks(ledger, parent, photo, epipolar, side, prior, cfg, folder):
    source = old_points(parent / "point-comparisons.csv")
    groups = defaultdict(list)
    for row in ledger:
        groups[row["cohort"], row["scene"], row["sample"]].append(row)
    grid_table = {(r["cohort"], r["scene"]): r for r in rows(folder / "grid-support.csv")}
    rng = np.random.default_rng(cfg["seed"])
    direct = 0
    for cohort, name in scene_names(photo):
        registered = source.pop((cohort, name))
        frozen = groups.pop((cohort, name, "fixed"))
        assert len(frozen) == len(registered)
        for row in frozen:
            before = registered.pop((row["region"], int(row["y"]), int(row["x"])))
            for label, key in (("full", "full7"), ("rgb", "rgb_side")):
                assert row[f"{label}_winner"] == before[key]["winner"] and row[f"{label}_reverse"] == before[key]["reverse"]
                assert float(row["reference"]) == float(before[key]["truth"])
        assert not registered
        first, second, gt, valid, calib, _ = train_scene(name) if cohort == "trainQ" else mobile_scene(name, photo)
        grid = groups.pop((cohort, name, "grid"))
        h, w = gt.shape
        flat = np.sort(rng.choice((h - 10) * (w - 10), cfg["grid_points_per_scene"], replace=False))
        yy, xx = np.divmod(flat, w - 10)
        yx = np.column_stack((yy + 5, xx + 5))
        np.testing.assert_array_equal(yx, [(int(r["y"]), int(r["x"])) for r in grid])
        gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (first, second)]
        limit = int(calib["ndisp"])
        support = scoring_regions(gt, valid, gray[0], limit, epipolar)
        taps = tuple(yx.T)
        np.testing.assert_array_equal([float(r["reference"]) for r in grid], np.where(support["common"][taps], gt[taps], -1))
        pixels = local_reader(gt, first.astype(np.float32) / 255, side)
        disparities = np.arange(1, min(limit, w - 6))
        pair = [im.astype(np.float64) / 255 for im in gray]
        for i in (0, len(grid) // 2, len(grid) - 1):
            direct_check(pair, pixels, grid[i], disparities, prior)
            direct += 2
        summary = grid_table.pop((cohort, name))
        labeled = [float(r["reference"]) > 0 for r in grid]
        for row, (y, x), scored in zip(grid, yx, labeled, strict=True):
            label = "depth_edge" if support["depth_edge"][y, x] else "non_edge"
            assert row["region"] == (label if scored else "unsupported")
        assert int(summary["image_points"]) == len(grid) and int(summary["shared_reference"]) == sum(labeled)
        assert int(summary["unknown_reference"]) == len(grid) - sum(labeled)
        assert int(summary["learned_switches"]) == sum(flag(r, "use_rgb_learned") for r in grid)
        assert int(summary["learned_switches_unknown"]) == sum(flag(r, "use_rgb_learned") for r, k in zip(grid, labeled) if not k)
    assert not groups and not source and not grid_table
    return direct


def audit_fits(ledger, cfg, fitted, prior):
    states = [[match_state(r, label, prior) for label in ("full", "rgb")] for r in ledger]
    target, active = [], []
    for r, (a, b) in zip(ledger, states, strict=True):
        changes = a[1] != b[1] or a[1] and b[1] and a[0] != b[0]
        assert flag(r, "opportunity") == changes
        assert not flag(r, "use_rgb_full7") and flag(r, "use_rgb_rgb_all") == changes
        shape = (float(r["mask_fraction"]) * 49 <= cfg["shape_max_pixels"] + 1e-9
                 and float(r["mask_offset"]) >= cfg["shape_min_offset_px"])
        assert flag(r, "use_rgb_shape_rule") == (changes and b[1] and shape)
        active.append(changes and r["sample"] == "fixed")
        target.append((2 * int(b[2]) - int(b[1])) - (2 * int(a[2]) - int(a[1])))

    scene = np.array([f"{r['cohort']}/{r['scene']}" for r in ledger])
    cohort = np.array([r["cohort"] for r in ledger])
    active, target = np.array(active), np.array(target)
    attributes = np.asarray([[float(flag(r, key)) if key.endswith("_kept") else float(r[key])
                              for key in FEATURES] for r in ledger])
    keys = set()
    decisions_checked = 0
    for model in fitted:
        method, fold = model["method"], model["fold"]
        assert (method, fold) not in keys
        keys.add((method, fold))
        assert model["features"] == list(IMAGE if method == "image_fit" else FEATURES)
        is_test = (cohort if method == "transfer" else scene) == fold
        is_train = ~is_test & active
        assert set(scene[is_test]) == set(model["heldout_scenes"])
        assert set(scene[is_train]) == set(model["fit_scenes"])
        assert not set(scene[is_test]) & set(scene[is_train])
        train_scenes = scene[is_train].tolist()
        counts = Counter(train_scenes)
        weights = np.asarray([1 / counts[s] for s in train_scenes], dtype=float)
        weights /= weights.sum()
        features = attributes[:, [FEATURES.index(key) for key in model["features"]]]
        train, test = features[is_train], features[is_test]
        mu = np.average(train, axis=0, weights=weights)
        scale = np.sqrt(np.average((train - mu) ** 2, axis=0, weights=weights)).clip(1e-6)
        np.testing.assert_allclose(mu, model["feature_mean"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(scale, model["feature_sd"], atol=1e-10, rtol=0)
        normal = np.column_stack((np.ones(len(train)), (train - mu) / scale))
        coeff = np.asarray(model["coefficients"])
        gradient = (normal.T * weights) @ (normal @ coeff - target[is_train])
        gradient[1:] += cfg["ridge_penalty"] * coeff[1:]
        np.testing.assert_allclose(gradient, 0, atol=1e-9, rtol=0)
        score = coeff[0] + ((test - mu) / scale) @ coeff[1:]
        for i, estimate in zip(np.flatnonzero(is_test), score, strict=True):
            row = ledger[i]
            assert abs(estimate - float(row[f"score_{method}"])) < 1e-8
            chosen = flag(row, "opportunity") and estimate >= cfg["minimum_predicted_gain"]
            assert flag(row, f"use_rgb_{method}") == chosen
            if method == "learned":
                assert flag(row, "use_rgb_keep_coverage") == (chosen and states[i][1][1])
            decisions_checked += 1
    assert keys == ({(p, s) for p in ("learned", "image_fit") for s in scene} | {("transfer", c) for c in cohort})
    return decisions_checked


def audit_scores(folder, result, ledger, cfg):
    registered = {(r["cohort"], r["scene"], r["sampling"], r["region"], r["policy"]): r
                  for r in rows(folder / "scene-scores.csv")}
    groups = defaultdict(list)
    for r in ledger:
        if float(r["reference"]) > 0:
            key = tuple(r[k] for k in ("cohort", "scene", "sample"))
            groups[(*key, "combined")].append(r)
            groups[(*key, r["region"])].append(r)
    summaries = defaultdict(dict)
    for key, batch in sorted(groups.items()):
        entries = {}
        for policy in POLICIES:
            recorded = registered.pop((*key, policy))
            right, wrong, kept, gained, lost, removed, added, switched = 0, 0, [], 0, 0, 0, 0, 0
            for r in batch:
                pick = flag(r, f"use_rgb_{policy}")
                label = "rgb" if pick or policy == "rgb_all" else "full"
                good = flag(r, f"{label}_correct")
                bad = flag(r, f"{label}_kept") and not good
                before = flag(r, "full_correct")
                before_bad = flag(r, "full_kept") and not before
                chosen = good or bad
                if chosen:
                    kept.append((float(r[f"{label}_gap"]), good))
                right += good
                wrong += bad
                gained += good and not before
                lost += before and not good
                removed += before_bad and not bad
                added += bad and not before_bad
                switched += pick
            quantities = dict(chosen_correct=right, chosen_wrong=wrong, lost_correct=lost, gained_correct=gained,
                              removed_wrong=removed, added_wrong=added, switched=switched)
            assert len(batch) == int(recorded["sample"])
            assert all(int(recorded[k]) == v for k, v in quantities.items())
            entries[policy] = kept, quantities, recorded
        budget = min(len(data[0]) for data in entries.values())
        for policy, (kept, quantities, recorded) in entries.items():
            n_correct = sum(q[1] for q in sorted(kept, key=lambda k: -k[0])[:budget])
            assert (int(recorded["budget"]), int(recorded["matched_correct"]), int(recorded["matched_wrong"])) == (
                budget, n_correct, budget - n_correct)
            scope = key[0], key[2], key[3], policy
            summaries[scope][key[1]] = dict(**quantities, sample=len(batch), budget=budget,
                                            matched_correct=n_correct, matched_wrong=budget - n_correct)
    assert not registered and len(summaries) == len(result["measures"])
    rng = np.random.default_rng(cfg["seed"])
    last, draw = None, None
    for row in result["measures"]:
        scope = tuple(row[k] for k in ("cohort", "sampling", "region", "policy"))
        scores = summaries[scope]
        baselines = summaries[(*scope[:3], "full7")]
        assert set(baselines) == set(scores) and len(scores) == row["scenes"]
        assert sum(v["sample"] for v in scores.values()) == row["sample"]
        if scope[:3] != last:
            draw = rng.integers(0, len(scores), (cfg["bootstrap_repetitions"], len(scores)))
            last = scope[:3]
        for name in COUNTS:
            assert abs(fmean(v[name] / v["sample"] for v in scores.values()) - row[name]) < 1e-12
        for metric in ("chosen_correct", "chosen_wrong", "matched_correct"):
            values = np.array([(v[metric] - baselines[s][metric]) / v["sample"] for s, v in scores.items()])
            differences = row["vs_full"][metric]
            assert abs(values.mean() - differences["mean"]) < 1e-12
            assert ((values > 0).sum(), (values < 0).sum()) == (differences["up"], differences["down"])
            np.testing.assert_allclose(np.quantile(values[draw].mean(axis=1), (.025, .975)), differences["interval"],
                                       atol=1e-12, rtol=0)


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
    cfg = result["settings"]
    parent = OUT / f"{SUPPORT}-{cfg['support_attempt']:03d}"
    side = document(parent / "result.json")["settings"]
    prior = document(OUT / f"{PREVIOUS}-{side['previous_attempt']:03d}" / "result.json")["settings"]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    ledger = rows(folder / "point-decisions.csv")
    assert len(ledger) == result["points"]
    fits = document(folder / "models.json")
    direct = input_checks(ledger, parent, photo, epipolar, side, prior, cfg, folder)
    choices = audit_fits(ledger, cfg, fits, prior)
    audit_scores(folder, result, ledger, cfg)
    dev_core.dump(output, dict(status="verified", points=len(ledger), fitted_models=len(fits), score_replays=choices,
                               direct_curves=direct, summary_groups=len(result["measures"]),
                               receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                               verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(ledger)} positions, {len(fits)} training splits, {choices} scores and {direct} direct curves.")


if __name__ == "__main__":
    main()
