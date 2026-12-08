"""Measure fixed-row stereo under controlled right-view vertical misalignment."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import TEAM, view_support
from stereo_border_support import MOBILE, legacy, mobile_scene
from stereo_photometry import SPEC as PHOTO_SPEC, box, moments, tally, train_paths, train_scene


STAGE = "stereo-epipolar"
SPEC = Path(__file__).with_name("stereo_epipolar_spec.json")
SG_TYPES = ("same_row", "estimated_global", "estimated_linear", "known_shift")
LOCAL_TYPES = ("one_row", "five_rows", "after_global", "after_linear")


def remap_y(image, shift):
    rows, columns = np.indices(image.shape, dtype=np.float32)
    return cv2.remap(image, columns, rows - np.asarray(shift, dtype=np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT101)


def fit_vertical(anchor, changed, width, limit, cfg):
    left_keypoints, left_descriptors = anchor
    right_keypoints, right_descriptors = changed
    if left_descriptors is None or right_descriptors is None:
        return np.zeros(2), np.zeros(2), 0, 0., False
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def trusted(queries, destinations):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(queries, destinations, k=2)
                if len(pair) == 2 and pair[0].distance < cfg["descriptor_ratio"] * pair[1].distance}

    forward = trusted(left_descriptors, right_descriptors)
    reverse = trusted(right_descriptors, left_descriptors)
    right, delta_y = [], []
    for a, b in forward.items():
        if reverse.get(b) != a:
            continue
        lx, ly = left_keypoints[a].pt
        rx, ry = right_keypoints[b].pt
        if 0 < lx - rx < limit and abs(ry - ly) <= cfg["maximum_keypoint_offset_px"]:
            right.append(rx)
            delta_y.append(ry - ly)
    if len(right) < cfg["minimum_matches"]:
        return np.zeros(2), np.zeros(2), len(right), 0., False
    dx = 2 * np.asarray(right) / (width - 1) - 1
    dy = np.asarray(delta_y)
    location = np.array([np.median(dy), 0.])
    width_fraction = np.diff(np.quantile(dx, [.1, .9]))[0] / 2
    if width_fraction < cfg["minimum_feature_width_fraction"]:
        return location, location.copy(), len(dy), float(width_fraction), False
    design = np.column_stack((np.ones_like(dx), dx))
    fitted = location.copy()
    for _ in range(cfg["feature_fit_iterations"]):
        residual = np.abs(design @ fitted - dy)
        weights = np.sqrt(np.minimum(cfg["fit_huber_px"] / np.maximum(residual, 1e-9), 1.))
        fitted = np.linalg.lstsq(design * weights[:, None], dy * weights, rcond=None)[0]
    fitted = np.clip(fitted, -cfg["maximum_keypoint_offset_px"] / 2,
                     cfg["maximum_keypoint_offset_px"] / 2)
    return location, fitted, len(dy), float(width_fraction), True


def repeated_texture(gray, cfg):
    image = gray.astype(np.float64) / 255
    window = 11
    mean, variance = moments(image, window)
    repeated = np.zeros(image.shape, dtype=bool)
    for offset in cfg["repeat_offsets_px"]:
        a, b = image[:, offset:], image[:, :-offset]
        covariance = box(a * b, window) - mean[:, offset:] * mean[:, :-offset]
        eligible = np.minimum(variance[:, offset:], variance[:, :-offset]) >= cfg["repeat_texture_std"] ** 2
        denominator = np.sqrt(variance[:, offset:] * variance[:, :-offset])
        corr = np.divide(covariance, denominator, out=np.zeros_like(covariance), where=eligible)
        width = window // 2
        tested = eligible & (corr >= cfg["repeat_correlation"])
        tested[:, :width] = tested[:, -width:] = False
        repeated[:, offset:] |= tested
        repeated[:, :-offset] |= tested
    return repeated


def scoring_regions(gt, reference_mask, left, limit, cfg):
    valid, groups = view_support(gt, reference_mask)
    height, width = left.shape
    y, x = np.ogrid[:height, :width]
    margin = cfg["patch_window"] // 2 + cfg["vertical_search_px"]
    inside = (y >= margin) & (y < height - margin) & (x >= margin) & (x < width - margin)
    clean = np.where(valid, gt, 0.)
    right_x = x - clean
    centered = (right_x >= margin) & (right_x < width - margin)
    score = groups["inside_nonoccluded"] & inside & centered & (np.rint(clean) >= 1) & (np.rint(clean) < limit)
    assert score.any()
    boundary = np.zeros(left.shape, dtype=bool)
    threshold = cfg["disparity_boundary_px"]
    for axis in (0, 1):
        values, keep = np.moveaxis(clean, axis, 0), np.moveaxis(valid, axis, 0)
        edge = keep[:-1] & keep[1:] & (abs(values[1:] - values[:-1]) >= threshold)
        result = np.moveaxis(boundary, axis, 0)
        result[:-1] |= edge
        result[1:] |= edge
    near = cv2.dilate(boundary.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    repeat = repeated_texture(left, cfg)
    return {"common": score, "depth_edge": score & near, "interior": score & ~near,
            "repeat_texture": score & repeat, "outside_right": groups["outside_right"] & inside}


def local_winners(left, right, limit, row_radius, window):
    """Stream a fixed patch cost over integer disparity and allowed vertical shifts."""
    left, right = (img.astype(np.float64) / 255 for img in (left, right))
    h, w = left.shape
    r = window // 2
    means = [moments(image, window) for image in (left, right)]
    best = np.full((2, h, w), np.inf)
    disparity = np.full((2, h, w), -1, np.int16)
    shift = np.zeros((2, h, w), np.int8)
    offsets = sorted(range(-row_radius, row_radius + 1), key=lambda n: (abs(n), n))
    for dy in offsets:
        start, stop = max(r, r - dy), min(h - r, h - r - dy)
        ay, by = slice(start, stop), slice(start + dy, stop + dy)
        a = left[start - r:stop + r]
        b = right[start + dy - r:stop + dy + r]
        for d in range(1, min(limit, w - 2 * r)):
            l = (ay, slice(d + r, w - r))
            m = (by, slice(r, w - d - r))
            covariance = box(a[:, d:] * b[:, :w-d], window)[r:-r, r:-r] - means[0][0][l] * means[1][0][m]
            lv, rv = means[0][1][l], means[1][1][m]
            supported = (lv > 1e-12) & (rv > 1e-12)
            scale = np.sqrt(lv * rv)
            score = 1. - np.clip(np.divide(covariance, scale, out=np.zeros_like(scale), where=supported), -1., 1.)
            for side, section in enumerate((l, m)):
                key = (side, *section)
                take = supported & (score < best[key])
                np.copyto(best[key], score, where=take)
                np.copyto(disparity[key], np.int16(d), where=take)
                np.copyto(shift[key], np.int8(dy), where=take)
    return disparity, shift


def local_match(left, right, limit, row_radius, window):
    (a, b), (forward_y, reverse_y) = local_winners(left, right, limit, row_radius, window)
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    target_y, target_x = yy + forward_y, xx - a
    valid = a > 0
    assert ((target_y >= 0) & (target_y < a.shape[0]) & (target_x >= 0) & (target_x < a.shape[1]))[valid].all()
    ly, lx = target_y.clip(0, a.shape[0] - 1), target_x.clip(0, a.shape[1] - 1)
    back = b[ly, lx]
    retained = valid & (back > 0) & (np.abs(a - back) <= 1) & (forward_y == reverse_y[ly, lx])
    return a, retained


def test_geometry(cfg):
    rng = np.random.default_rng(32011228)
    left, right = rng.integers(10, 240, size=(2, 52, 91), dtype=np.uint8)
    disparity, shift = 9, 2
    right[:, :-disparity] = left[:, disparity:]
    moved = remap_y(right, shift)
    np.testing.assert_array_equal(remap_y(moved, -shift)[4:-4], right[4:-4])
    guesses, retained = local_match(left, moved, 24, 2, cfg["patch_window"])
    common = np.s_[7:-7, 22:-8]
    assert (guesses[common] == disparity).all() and retained[common].all()
    unshifted, _ = local_match(left, right, 24, 0, cfg["patch_window"])
    assert (unshifted[common] == disparity).all()
    return dict(expected_disparity=disparity, expected_vertical_shift=shift, fixed_sample_points=guesses[common].size)


def case(cohort, scene, cfg, photo):
    load = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
    left_color, right_color, gt, mask, calib, _ = load
    left, right = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (left_color, right_color)]
    width = left.shape[1]
    x = np.linspace(-1., 1., width)
    limit = max(16, 16 * ((int(calib["ndisp"]) + 15) // 16))
    guard = cfg["vertical_guard_px"]
    crop = slice(guard, -guard)
    fixed = scoring_regions(gt[crop], mask[crop], left[crop], limit, cfg)
    sift = cv2.SIFT_create(nfeatures=cfg["features"])
    anchor = sift.detectAndCompute(left, None)
    evaluator = gt[crop]
    rows, fits = [], []
    base, base_kept, _, _ = legacy(left[crop], right[crop], calib, "none", 1., 2)
    for condition, (offset, slope) in cfg["conditions"].items():
        known = offset + slope * x
        changed = remap_y(right, known)
        global_fit, linear_fit, matches, spread, full = fit_vertical(
            anchor, sift.detectAndCompute(changed, None), width, limit, cfg,
        )
        global_shift = global_fit[0] + global_fit[1] * x
        local_shift = linear_fit[0] + linear_fit[1] * x
        aligned = remap_y(changed, -global_shift)
        linear_aligned = remap_y(changed, -local_shift)
        true_aligned = remap_y(changed, -known)
        max_pixel_change = int(np.max(abs(true_aligned[crop].astype(np.int16) - right[crop])))
        if slope == 0 and float(offset).is_integer():
            assert max_pixel_change == 0
        ident = dict(cohort=cohort, scene=scene, condition=condition)
        fits.append(dict(**ident, matches=matches, keypoint_width_fraction=spread, used_linear=full,
                         true_offset_px=offset, true_slope_px=slope, global_offset_px=global_fit[0],
                         linear_offset_px=linear_fit[0], linear_slope_px=linear_fit[1],
                         global_profile_error_px=np.mean(abs(global_shift - known)),
                         linear_profile_error_px=np.mean(abs(local_shift - known)), integer_restore_max_error=max_pixel_change))
        for method, image in zip(SG_TYPES, (changed, aligned, linear_aligned, true_aligned), strict=True):
            if method == "known_shift" and max_pixel_change == 0:
                winner, kept = base, base_kept
            else:
                winner, kept, _, _ = legacy(left[crop], image[crop], calib, "none", 1., 2)
            for label, subset in fixed.items():
                if subset.any():
                    rows.append(dict(**ident, family="SGBM", method=method, region=label,
                                     vertical_candidates=1, **tally(winner, kept > 0, evaluator, subset, 1.)))
        if scene in cfg["local_scenes"] and condition in cfg["local_conditions"]:
            pictures = (changed, changed, aligned, linear_aligned)
            for method, image in zip(LOCAL_TYPES, pictures, strict=True):
                radius = cfg["vertical_search_px"] if method == "five_rows" else 0
                winner, kept = local_match(left[crop], image[crop], limit, radius, cfg["patch_window"])
                for label, subset in fixed.items():
                    if subset.any():
                        rows.append(dict(**ident, family="ZNCC", method=method, region=label,
                                         vertical_candidates=1 + 2 * radius, **tally(winner, kept, evaluator, subset, 1.)))
    return rows, fits


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("cohort", "family", "condition", "method", "region"))
        groups[key].append(row)
    result = []
    for key, samples in groups.items():
        populations = [r["reference"] for r in samples]
        averaged = {n: np.mean([r[n] / r["reference"] for r in samples])
                    for n in ("kept_correct", "kept_wrong", "winner_correct", "rejected_correct", "missing_winner")}
        result.append(dict(zip(("cohort", "family", "condition", "method", "region"), key, strict=True),
                           scenes=len(samples), reference_pixels=sum(populations), **averaged))
    return result


def plot(folder, scores):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), layout="constrained", sharey=True)
    condition_labels = {"original": "Original", "half_pixel": "+0.5 px", "one_pixel": "+1 px",
                        "two_pixels": "+2 px", "spatially_varying": "Varies by column"}
    methods = (SG_TYPES, LOCAL_TYPES)
    display = (("Raw", "Global", "Column-linear", "Known shift"), ("One row", "Five rows", "After global", "After column-linear"))
    for row, cohort in zip(axes, ("trainQ", "mobile2021"), strict=True):
        for axis, family, arms, labels in zip(row, ("SGBM", "ZNCC"), methods, display, strict=True):
            controls = [r for r in scores if (r["cohort"], r["family"], r["region"]) == (cohort, family, "common")]
            for arm, label, color in zip(arms, labels, ("#5d6b72", "#bb643c", "#338588", "#394a8c"), strict=True):
                values = {r["condition"]: r["kept_correct"] * 100 for r in controls if r["method"] == arm}
                condition = [c for c in condition_labels if c in values]
                axis.plot([condition_labels[c] for c in condition], [values[c] for c in condition], "o-",
                          label=label, color=color, markersize=4)
            axis.set_title(f"{cohort} · {family}")
            axis.set_ylim(0., 100.)
            axis.grid(alpha=.2)
    for panel in axes[:, 0]:
        panel.set_ylabel("Correct and retained (% of reference)")
    for panel in axes[0]:
        panel.legend(frameon=False, fontsize=8, ncols=2)
    fig.savefig(folder / "epipolar-alignment.png", dpi=160)
    plt.close(fig)


def main():
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    inputs = [p for scene in photo["trainq_scenes"] for p in train_paths(scene)]
    inputs += [MOBILE / scene / name for scene in photo["mobile_scenes"]
               for name in ("im0.png", "im1.png", "disp0.pfm", "disp1.pfm", "calib.txt")]
    dependencies = [PHOTO_SPEC, *[Path(sys.modules[k].__file__) for k in
                                 ("stereo_photometry", "stereo_border_support", "stereo", "stereo_pilots")]]
    team_sources = [TEAM / "src/aiaa3201_depth" / file for file in ("part1_stereo.py", "common.py")]
    hashes = {p.name: dev_core.legacy.sha(p) for p in team_sources}
    cv2.setNumThreads(2)
    cv2.setRNGSeed(32011228)
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        test = test_geometry(cfg)
        rows, fits = [], []
        for cohort, scenes in (("trainQ", photo["trainq_scenes"]), ("mobile2021", photo["mobile_scenes"])):
            for scene in scenes:
                audited, feature_fits = case(cohort, scene, cfg, photo)
                rows.extend(audited)
                fits.extend(feature_fits)
                print(f"{cohort} {scene}: {len(audited)} fixed-region comparisons", flush=True)
        assert hashes == {p.name: dev_core.legacy.sha(p) for p in team_sources}
        report = summarize(rows)
        dev_core.csvout(folder / "scene-scores.csv", rows)
        dev_core.csvout(folder / "image-geometry-fits.csv", fits)
        dev_core.csvout(folder / "cohort-means.csv", report)
        plot(folder, report)
        dev_core.dump(folder / "result.json", dict(scope=cfg["protocol"], team_source_sha256=hashes,
                      synthetic_verification=test, register_count=len(fits), rows=len(rows), summary=report))


if __name__ == "__main__":
    main()
