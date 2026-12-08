"""Recompute selected masks and curves directly, and audit the paired stereo ledger."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import chain
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from stereo_surface_support import METHODS, METRICS, OUT, PHOTO_SPEC, PREVIOUS, STAGE, read_previous, scene_names, synthetic_scenes
from stereo_photometry import train_scene
from stereo_border_support import mobile_scene


def region_mask(eligible):
    stack = [(3, 3)] if eligible[3, 3] else []
    known = set(stack)
    while stack:
        row, col = stack.pop()
        for yy, xx in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= yy < 7 and 0 <= xx < 7 and eligible[yy, xx] and (yy, xx) not in known:
                known.add((yy, xx))
                stack.append((yy, xx))
    return sorted(r * 7 + c for r, c in known)


def local_reader(gt, rgb, cfg):
    smooth = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), cfg["rgb_prefilter_sigma"])
    nearest = sorted(range(49), key=lambda i: (i // 7 - 3) ** 2 + (i % 7 - 3) ** 2)

    @lru_cache(maxsize=None)
    def mask(y, x, method):
        if method.startswith("reference"):
            patch = gt[y - 3:y + 4, x - 3:x + 4]
            center = gt[y, x]
            with np.errstate(invalid="ignore"):
                eligible = (abs(patch - center) <= cfg["reference_window_tolerance_px"]) & np.isfinite(patch) & (patch > 0)
            if not np.isfinite(center) or center <= 0:
                eligible[:] = False
        else:
            patch = smooth[y - 3:y + 4, x - 3:x + 4]
            eligible = np.all(abs(patch - smooth[y, x]) <= cfg["rgb_channel_difference"], axis=2)
        component = region_mask(eligible)
        fallback = len(component) < cfg["min_support_pixels"]
        if fallback:
            component = list(range(49))
        active = sorted(nearest[:len(component)]) if method.endswith("center") else component
        return np.array(active), fallback

    return mask


def direct_costs(left, right, y, pairs, mask, method, prior):
    values = []
    for x_left, x_right in pairs:
        if not (3 <= x_left < left.shape[1] - 3 and 3 <= x_right < right.shape[1] - 3):
            values.append(np.inf)
            continue
        sample, _ = mask(y, x_left, method)
        a = left[y - 3:y + 4, x_left - 3:x_left + 4].ravel()[sample]
        b = right[y - 3:y + 4, x_right - 3:x_right + 4].ravel()[sample]
        a, b = a - a.mean(), b - b.mean()
        va, vb = np.mean(a ** 2), np.mean(b ** 2)
        if min(va, vb) <= prior["minimum_patch_variance"]:
            values.append(np.inf)
        else:
            values.append(1. - np.clip(np.mean(a * b) / np.sqrt(va * vb), -1, 1))
    return np.asarray(values)


def check_direct(group, y, x, images, gt, disparities, mask, prior, cfg):
    left, right = images
    reference, ref_fallback = mask(y, x, "reference_side")
    color, rgb_fallback = mask(y, x, "rgb_side")
    ratio = len(np.intersect1d(reference, color)) / len(np.union1d(reference, color))
    g = gt[y - 3:y + 4, x - 3:x + 4].ravel()
    steps = np.flatnonzero(np.isfinite(g) & (g > 0) & (abs(g - gt[y, x]) > cfg["separated_disparity_px"]))
    for method in METHODS[2:]:
        row = group[method]
        selected, _ = mask(y, x, method)
        assert int(row["pixels"]) == len(selected)
        assert int(row["separated_pixels"]) == len(steps)
        assert int(row["separated_pixels_in_rgb"]) == len(np.intersect1d(steps, color))
        assert (row["reference_fallback"], row["rgb_fallback"]) == (str(ref_fallback), str(rgb_fallback))
        assert abs(float(row["mask_iou"]) - ratio) < 1e-12
        values = direct_costs(left, right, y, ((x, x - d) for d in disparities), mask, method, prior)
        tolerance = 2e-7
        d, reverse = int(row["winner"]), int(row["reverse"])
        if d > 0:
            assert abs(values[d - 1] - values.min()) < tolerance
            inverse = direct_costs(left, right, y, ((x - d + v, x - d) for v in disparities), mask, method, prior)
            assert reverse > 0 and abs(inverse[reverse - 1] - inverse.min()) < tolerance
        else:
            assert not np.isfinite(values).any() and reverse == -1
        known = values[abs(disparities - gt[y, x]) <= prior["reference_tolerance_px"]].min(initial=np.inf)
        rank = int(row["reference_rank"])
        if np.isfinite(known):
            assert 1 + (values < known - tolerance).sum() <= rank <= 1 + (values < known + tolerance).sum()
        else:
            assert rank == 0


def measures(row, base, prior):
    d, rev = int(row["winner"]), int(row["reverse"])
    error = abs(d - float(row["truth"]))
    exists = d > 0
    correct = exists and error <= prior["reference_tolerance_px"]
    kept = exists and rev > 0 and abs(d - rev) <= prior["lr_tolerance_px"]
    correct_kept, wrong_kept = correct and kept, not correct and kept
    base_correct, base_wrong = base["correct_kept"] == "True", base["wrong_kept"] == "True"
    values = dict(correct=correct, wrong=exists and not correct, correct_kept=correct_kept, wrong_kept=wrong_kept,
                  exact_wrong=wrong_kept and d == rev, bad4_kept=kept and error > 4,
                  repaired_wrong=correct_kept and base_wrong, lost_correct=base_correct and not correct_kept,
                  gained_correct=correct_kept and not base_correct, added_wrong=wrong_kept and not base_wrong)
    assert all(str(value) == row[key] for key, value in values.items())
    has_top5 = row["has_top5"] == "True"
    assert not has_top5 or (int(row["reference_rank"]) > 0 and d > 0)
    return dict(**values, has_top5=has_top5, sample=1, pixels=int(row["pixels"]))


def verify_summary(folder, result, groups):
    scene = {(row["cohort"], row["scene"], row["region"], row["method"]): row for row in rows(folder / "scene-counts.csv")}
    assert set(groups) == set(scene)
    names = (*METRICS, "sample", "pixels")
    totals = {}
    for key, entries in groups.items():
        counts = {name: sum(r[name] for r in entries) for name in names}
        assert all(int(scene[key][k]) == v for k, v in counts.items())
        totals[key] = counts
    assert len(result["summary"]) == len(rows(folder / "cohort-summary.csv"))
    for row in result["summary"]:
        group = (row["cohort"], row["region"], row["method"])
        available = [v for (cohort, scene, region, method), v in totals.items() if group == (cohort, region, method)
                     and (not row["condition"] or row["condition"] == scene)]
        assert len(available) == row["scenes"]
        assert all(sum(v[k] for v in available) == row[k] for k in names)
        for name in (*METRICS, "pixels"):
            assert abs(fmean(r[name] / r["sample"] for r in available) - row[f"{name}_per_point"]) < 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    verify_path = OUT / f"{STAGE}-verification-{args.attempt:03d}.json"
    assert not verify_path.exists()
    receipt = check_receipt(folder)
    for section in ("input_sha256", "source_sha256"):
        assert receipt[section] == fingerprints([ROOT / name for name in receipt[section]])
    result = document(folder / "result.json")
    cfg = result["settings"]
    previous = OUT / f"{PREVIOUS}-{cfg['previous_attempt']:03d}"
    prior = document(previous / "result.json")["settings"]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    points = defaultdict(dict)
    for row in rows(folder / "point-comparisons.csv"):
        key = row["cohort"], row["scene"], row["region"], int(row["y"]), int(row["x"])
        assert row["method"] not in points[key]
        points[key][row["method"]] = row
    assert len(points) == result["points"]
    original = read_previous(previous)
    totals = defaultdict(list)
    checked = 0
    real = ((cohort, scene) for cohort, scene in scene_names(photo))
    synth = dict(synthetic_scenes(prior))
    for cohort, scene in chain(real, (("synthetic", scene) for scene in cfg["synthetic_cases"])):
        if cohort == "synthetic":
            left, right, gt, limit, _ = synth[scene]
            rgb = np.repeat(left[..., None], 3, axis=2)
        else:
            assets = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
            left_rgb, right_rgb, gt, _, calibration, _ = assets
            limit = int(calibration["ndisp"])
            rgb = left_rgb.astype(np.float32) / 255
            left, right = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float) / 255 for im in (left_rgb, right_rgb)]
        disparities = np.arange(1, min(limit, left.shape[1] - 6))
        refmask = local_reader(gt, rgb, cfg)
        regions = defaultdict(list)
        for point, region, before, smaller in original[cohort, scene]:
            regions[region].append((point, before, smaller))
        for region, entries in regions.items():
            check_indices = {0, len(entries) // 2, len(entries) - 1}
            for i, ((y, x), before, smaller) in enumerate(entries):
                group = points.pop((cohort, scene, region, y, x))
                assert set(group) == set(METHODS)
                base = group["full7"]
                for old, new in ((before, base), (smaller, group["full5"])):
                    assert all(old[f] == new[f] for f in ("winner", "reverse", "reference_rank"))
                    assert (int(old["candidate_rank"]) > 0) == (new["has_top5"] == "True")
                for first, second in (("reference_side", "reference_center"), ("rgb_side", "rgb_center")):
                    assert group[first]["pixels"] == group[second]["pixels"]
                    assert cfg["min_support_pixels"] <= int(group[first]["pixels"]) <= 49
                for method, row in group.items():
                    assert float(row["truth"]) == gt[y, x]
                    values = measures(row, base, prior)
                    totals[cohort, scene, region, method].append(values)
                    if region == "depth_edge" and int(row["separated_pixels"]) >= cfg["min_separated_pixels"]:
                        totals[cohort, scene, "clear_step", method].append(values)
                if i in check_indices:
                    check_direct(group, y, x, (left, right), gt, disparities, refmask, prior, cfg)
                    checked += len(METHODS) - 2
        print(f"Verified {cohort} {scene}", flush=True)
    assert not points and result["rows"] == result["points"] * len(METHODS)
    verify_summary(folder, result, totals)
    dev_core.dump(verify_path, dict(status="verified", points=result["points"], rows=result["rows"],
                                   matched_area_checks=result["points"] * 2, direct_curve_checks=checked,
                                   previous_replays=result["points"] * 2, summary_groups=len(result["summary"]),
                                   receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                                   verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {result['rows']} rows, {checked} direct curves, and {len(result['summary'])} summaries.")


if __name__ == "__main__":
    main()
