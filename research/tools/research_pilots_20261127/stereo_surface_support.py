"""Test same-surface stereo windows against equal-area centered patches."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pilot_io import ROOT, dev_core, document, run
from stereo_ambiguity import OUT, PHOTO_SPEC, candidates, scene_names, scores, synthetic_scenes
from stereo_border_support import mobile_scene
from stereo_photometry import train_scene


STAGE = "stereo-surface-support"
SPEC = Path(__file__).with_name("stereo_surface_support_spec.json")
PREVIOUS = "stereo-ambiguity"
WINDOW = 7
RADIUS = WINDOW // 2
AREA = WINDOW ** 2
FULL_MASK = np.uint64((1 << AREA) - 1)
CENTER = np.uint64(1 << (AREA // 2))
NOT_LEFT = FULL_MASK ^ np.uint64(sum(1 << (r * WINDOW) for r in range(WINDOW)))
NOT_RIGHT = FULL_MASK ^ np.uint64(sum(1 << (r * WINDOW + WINDOW - 1) for r in range(WINDOW)))
dy, dx = np.indices((WINDOW, WINDOW)) - RADIUS
NEAREST = np.argsort((dy ** 2 + dx ** 2).ravel(), kind="stable")
CENTERED = np.r_[np.uint64(0), np.bitwise_or.accumulate(np.left_shift(np.uint64(1), NEAREST.astype(np.uint64)))]
METHODS = ("full7", "full5", "reference_side", "reference_center", "rgb_side", "rgb_center")
REAL_REGIONS = ("depth_edge", "other_interior")
METRICS = ("correct", "wrong", "correct_kept", "wrong_kept", "exact_wrong", "bad4_kept", "has_top5",
           "repaired_wrong", "lost_correct", "gained_correct", "added_wrong")


def read_previous(folder):
    """Load previous 5x5 and 7x7 predictions at the same coordinates."""
    indexed = defaultdict(dict)
    with (folder / "point-scores.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] not in {"zncc7", "zncc5"}:
                continue
            if row["cohort"] != "synthetic" and row["region"] not in REAL_REGIONS:
                continue
            point = int(row["y"]), int(row["x"])
            key = row["cohort"], row["scene"], row["region"], point
            assert row["method"] not in indexed[key]
            indexed[key][row["method"]] = row
    groups = defaultdict(list)
    for (cohort, scene, region, point), versions in indexed.items():
        assert versions.keys() == {"zncc7", "zncc5"}
        prior = versions["zncc7"]
        assert prior["truth"] == versions["zncc5"]["truth"]
        groups[cohort, scene].append((point, region, prior, versions["zncc5"]))
    return groups


def pack(pixels):
    shape = pixels.shape[:-2]
    data = np.zeros((*shape, 8), dtype=np.uint8)
    data[..., :7] = np.packbits(pixels.reshape(*shape, AREA), axis=-1, bitorder="little")
    return data.view("<u8")[..., 0]


def unpack(bits):
    data = np.ascontiguousarray(bits[..., None], dtype="<u8").view(np.uint8)
    return np.unpackbits(data, axis=-1, count=AREA, bitorder="little")


def component(pixels):
    """Grow the center component by shifting the 7x7 occupancy one pixel."""
    allowed = pack(pixels)
    current = allowed & CENTER
    while True:
        horizontal = ((current & NOT_RIGHT) << 1) | ((current & NOT_LEFT) >> 1)
        vertical = (current << WINDOW) | (current >> WINDOW)
        candidate = (current | horizontal | vertical) & allowed
        if np.array_equal(candidate, current):
            return current
        current = candidate


def mask_maps(gt, rgb, cfg):
    """Store one mask per left center. Undefined or tiny supports use all pixels."""
    depth = np.where(np.isfinite(gt) & (gt > 0), gt, -1.)
    rgb = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), cfg["rgb_prefilter_sigma"])
    depth_windows = sliding_window_view(depth, (WINDOW, WINDOW))
    color_windows = sliding_window_view(rgb, (WINDOW, WINDOW), axis=(0, 1))
    shape = depth_windows.shape[:2]
    reference, image = (np.empty(shape, np.uint64) for _ in range(2))
    for start in range(0, shape[0], 24):
        stop = min(start + 24, shape[0])
        view = depth_windows[start:stop]
        center = view[..., RADIUS, RADIUS, None, None]
        local = (view > 0) & (center > 0) & (abs(view - center) <= cfg["reference_window_tolerance_px"])
        color = color_windows[start:stop]
        core = color[..., RADIUS, RADIUS, None, None]
        same_color = (abs(color - core).max(axis=2) <= cfg["rgb_channel_difference"])
        reference[start:stop] = component(local)
        image[start:stop] = component(same_color)
    reference_count, image_count = np.bitwise_count(reference), np.bitwise_count(image)
    ref_small = reference_count < cfg["min_support_pixels"]
    rgb_small = image_count < cfg["min_support_pixels"]
    reference[ref_small] = FULL_MASK
    image[rgb_small] = FULL_MASK
    masks = {"reference_side": reference, "reference_center": CENTERED[np.bitwise_count(reference)],
             "rgb_side": image, "rgb_center": CENTERED[np.bitwise_count(image)]}
    return masks, ref_small, rgb_small


def weighted_zncc(a, b, weights, count, minimum):
    values = []
    variances = []
    for patches in (a, b):
        mean = np.einsum("...k,...k->...", patches, weights) / count
        moment = np.einsum("...k,...k,...k->...", patches, patches, weights) / count
        values.append(mean)
        variances.append(np.maximum(moment - mean * mean, 0))
    covariance = np.einsum("...k,...k,...k->...", a, b, weights) / count - values[0] * values[1]
    valid = (variances[0] > minimum) & (variances[1] > minimum)
    scale = np.sqrt(variances[0] * variances[1])
    corr = np.divide(covariance, scale, out=np.zeros_like(covariance), where=valid)
    return np.where(valid, 1 - corr.clip(-1, 1), np.inf)


def masked_cost_curves(windows, packed, points, disparities, direction, prior):
    """Evaluate the same cost for a left-right pair whichever side queries it."""
    left, right = windows
    rightmost = left.shape[1] + RADIUS - 1
    result = np.full((len(points), len(disparities)), np.inf, dtype=np.float64)
    batch = prior["batch_points"]
    for start in range(0, len(points), batch):
        stop = min(start + batch, len(points))
        y, x = points[start:stop].T
        target = x[:, None] + direction * disparities
        allowed = (target >= RADIUS) & (target <= rightmost)
        target = target.clip(RADIUS, rightmost)
        lx, rx = (x[:, None], target) if direction < 0 else (target, x[:, None])
        yy = y[:, None] - RADIUS
        lx, rx = lx - RADIUS, rx - RADIUS
        a = left[yy, lx].reshape(*lx.shape, AREA)
        b = right[yy, rx].reshape(*rx.shape, AREA)
        bits = packed[yy, lx]
        weights = unpack(bits)
        values = weighted_zncc(a, b, weights, np.bitwise_count(bits), prior["minimum_patch_variance"])
        result[start:stop] = np.where(allowed, np.round(values, prior["cost_precision_decimals"]), np.inf)
    return result


def estimate(windows, packed, points, truth, disparities, prior):
    costs = masked_cost_curves(windows, packed, points, disparities, -1, prior)
    hypotheses, _, rank, _ = candidates(costs, disparities, truth, prior)
    winner = hypotheses[:, 0]
    supported = winner > 0
    at_right = points[supported].copy()
    at_right[:, 1] -= winner[supported]
    inverse = masked_cost_curves(windows, packed, at_right, disparities, 1, prior)
    reverse = np.full(len(points), -1)
    reverse[supported] = np.where(np.isfinite(inverse.min(axis=1)), disparities[inverse.argmin(axis=1)], -1)
    correct_candidate = (hypotheses > 0) & (abs(hypotheses - truth[:, None]) <= prior["reference_tolerance_px"])
    return dict(winner=winner, reverse=reverse, reference_rank=rank, has_top5=correct_candidate.any(axis=1))


def replay_previous(left, right, gt, points, disparities, expected, method, prior):
    _, found = scores(left, right, gt, points, disparities, method, prior)
    for key in ("winner", "reverse", "reference_rank", "candidate_rank"):
        np.testing.assert_array_equal(found[key], [int(r[key]) for r in expected])
    return {key: found[key] for key in ("winner", "reverse", "reference_rank")} | {
        "has_top5": found["candidate_rank"] > 0}


def status(prediction, truth, prior):
    d, rev = prediction["winner"], prediction["reverse"]
    present = d > 0
    error = abs(d - truth)
    correct = present & (error <= prior["reference_tolerance_px"])
    kept = present & (rev > 0) & (abs(rev - d) <= prior["lr_tolerance_px"])
    return dict(**prediction, correct=correct, wrong=present & ~correct,
                correct_kept=correct & kept, wrong_kept=~correct & kept,
                exact_wrong=~correct & kept & (d == rev), bad4_kept=kept & (error > 4))


def evaluate(cohort, scene, images, gt, limit, expected, cfg, prior):
    points = np.array([v[0] for v in expected])
    y, x = points.T
    truth = gt[y, x]
    np.testing.assert_array_equal(truth, [float(v[2]["truth"]) for v in expected])
    if cohort == "synthetic":
        left, right = images
        left_rgb = np.repeat(left[..., None], 3, axis=2)
    else:
        left_rgb = images[0].astype(np.float32) / 255
        left, right = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255 for img in images]
    disparities = np.arange(1, min(limit, left.shape[1] - 2 * RADIUS))
    windows = tuple(sliding_window_view(img, (WINDOW, WINDOW)) for img in (left, right))
    masks, reference_small, rgb_small = mask_maps(gt, left_rgb, cfg)
    left_centers = y - RADIUS, x - RADIUS
    patch_gt = sliding_window_view(gt, (WINDOW, WINDOW))[left_centers]
    known = np.isfinite(patch_gt) & (patch_gt > 0)
    separated = known & (abs(patch_gt - truth[:, None, None]) > cfg["separated_disparity_px"])
    opposite = separated.sum(axis=(1, 2))
    reference_fallback, rgb_fallback = reference_small[left_centers], rgb_small[left_centers]
    ref, rgb = (masks[name][left_centers] for name in ("reference_side", "rgb_side"))
    overlap = np.bitwise_count(ref & rgb) / np.bitwise_count(ref | rgb)
    opposite_in_rgb = np.bitwise_count(pack(separated) & rgb)
    outcomes = {}
    for method, index in (("full7", 2), ("full5", 3)):
        previous = f"zncc{method[-1]}"
        values = replay_previous(left, right, gt, points, disparities, [v[index] for v in expected], previous, prior)
        outcomes[method] = (status(values, truth, prior), np.full(len(points), int(method[-1]) ** 2))
    for method, mask in masks.items():
        values = estimate(windows, mask, points, truth, disparities, prior)
        outcomes[method] = (status(values, truth, prior), np.bitwise_count(mask[left_centers]))
    ledger = []
    base = outcomes["full7"][0]
    for method, (data, size) in outcomes.items():
        paired = dict(repaired_wrong=data["correct_kept"] & base["wrong_kept"],
                      lost_correct=~data["correct_kept"] & base["correct_kept"],
                      gained_correct=data["correct_kept"] & ~base["correct_kept"],
                      added_wrong=data["wrong_kept"] & ~base["wrong_kept"])
        fields = dict(**data, **paired, pixels=size)
        for i, (point, region, _, _) in enumerate(expected):
            ledger.append(dict(cohort=cohort, scene=scene, region=region, y=point[0], x=point[1], truth=truth[i],
                               method=method, separated_pixels=opposite[i], reference_fallback=reference_fallback[i],
                               rgb_fallback=rgb_fallback[i], mask_iou=overlap[i],
                               separated_pixels_in_rgb=opposite_in_rgb[i], **{key: ts[i] for key, ts in fields.items()}))
    return ledger


def summarize(ledger, cfg):
    groups = defaultdict(list)
    for row in ledger:
        key = row["cohort"], row["scene"], row["region"], row["method"]
        groups[key].append(row)
        if row["region"] == "depth_edge" and row["separated_pixels"] >= cfg["min_separated_pixels"]:
            groups[row["cohort"], row["scene"], "clear_step", row["method"]].append(row)
    by_scene, by_cohort = [], defaultdict(list)
    for (cohort, scene, region, method), records in sorted(groups.items()):
        counts = Counter({label: sum(int(r[label]) for r in records) for label in METRICS})
        counts.update(sample=len(records), pixels=sum(int(r["pixels"]) for r in records))
        entry = dict(cohort=cohort, condition=scene if cohort == "synthetic" else "", region=region, method=method)
        by_scene.append(dict(**entry, scene=scene, **counts))
        by_cohort[tuple(entry.values())].append(counts)
    summary = []
    for (cohort, condition, region, method), members in sorted(by_cohort.items()):
        combined = {label: sum(r[label] for r in members) for label in (*METRICS, "sample", "pixels")}
        normalized = {f"{label}_per_point": np.mean([r[label] / r["sample"] for r in members])
                      for label in (*METRICS, "pixels")}
        summary.append(dict(cohort=cohort, condition=condition, region=region, method=method, scenes=len(members),
                            **combined, **normalized))
    return by_scene, summary


def plot(folder, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Full 7x7", "Full 5x5", "Reference side", "Same area (ref.)", "RGB side", "Same area (RGB)")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex=True, sharey=True, layout="constrained")
    for ax, (cohort, region) in zip(axes.flat, (
        ("trainQ", "depth_edge"), ("mobile2021", "depth_edge"),
        ("trainQ", "other_interior"), ("mobile2021", "other_interior"),
    ), strict=True):
        query = {r["method"]: r for r in summary if r["cohort"] == cohort and r["region"] == region}
        axis = np.arange(len(labels))
        good = [100 * query[name]["correct_kept_per_point"] for name in METHODS]
        wrong = [100 * query[name]["wrong_kept_per_point"] for name in METHODS]
        ax.bar(axis - .18, good, .34, color="#21796e", label="Correct after LR check")
        ax.bar(axis + .18, wrong, .34, color="#ab6445", label="Wrong after LR check")
        ax.set_title(f"{'trainQ' if cohort == 'trainQ' else 'Mobile 2021 quarter size'} | "
                     f"{'Depth edges' if region == 'depth_edge' else 'Other interior points'}")
        ax.set_xticks(axis, labels, rotation=22, ha="right")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.22)
        ax.set_ylabel("Per 100 reference points")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(folder / "surface-support-comparison.png", dpi=160)
    plt.close(fig)


def main():
    settings = document(SPEC)[STAGE]
    attempt = settings["previous_attempt"]
    previous = OUT / f"{PREVIOUS}-{attempt:03d}"
    receipt = document(previous / "run.json")
    verification = OUT / f"{PREVIOUS}-verification-{attempt:03d}.json"
    verify = document(verification)
    assert receipt["status"] == "completed" and verify["status"] == "verified"
    assert verify["receipt_sha256"] == dev_core.legacy.sha(previous / "run.json")
    prior_file = previous / "result.json"
    prior = document(prior_file)["settings"]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    inputs = [previous / "run.json", verification, previous / "point-scores.csv", prior_file]
    original_inputs = {key: value for key, value in receipt["input_sha256"].items()
                       if key.startswith("sources/datasets/")}
    inputs.extend(ROOT / key for key in original_inputs)
    dependencies = [PHOTO_SPEC, *(Path(sys.modules[name].__file__) for name in
                    ("stereo_ambiguity", "stereo_photometry", "stereo_border_support", "stereo", "stereo_develop", "stereo_experiment"))]
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        active = document(folder / "run.json")["input_sha256"]
        assert all(active[key] == value for key, value in original_inputs.items())
        for path in (previous / "point-scores.csv", prior_file):
            key = path.relative_to(ROOT).as_posix()
            assert active[key] == receipt["output_sha256"][key]
        cv2.setNumThreads(2)
        positions = read_previous(previous)
        ledger = []
        for cohort, scene in scene_names(photo):
            loaded = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
            left, right, truth, _, calibration, _ = loaded
            expected = positions.pop((cohort, scene))
            data = evaluate(cohort, scene, (left, right), truth, int(calibration["ndisp"]), expected, cfg, prior)
            ledger.extend(data)
            print(f"{cohort} {scene}: {len(expected)} fixed real points", flush=True)
        for scene, (left, right, truth, limit, _) in synthetic_scenes(prior):
            if scene in cfg["synthetic_cases"]:
                expected = positions.pop(("synthetic", scene))
                ledger.extend(evaluate("synthetic", scene, (left, right), truth, limit, expected, cfg, prior))
                print(f"synthetic {scene}: {len(expected)} known geometry points", flush=True)
        assert all(cohort == "synthetic" for cohort, _ in positions)
        by_scene, summary = summarize(ledger, cfg)
        plot(folder, summary)
        dev_core.csvout(folder / "point-comparisons.csv", ledger)
        dev_core.csvout(folder / "scene-counts.csv", by_scene)
        dev_core.csvout(folder / "cohort-summary.csv", summary)
        dev_core.dump(folder / "result.json", dict(settings=cfg, points=len(ledger) // len(METHODS), rows=len(ledger),
                                                   real_scenes=sum(1 for _ in scene_names(photo)), summary=summary))


if __name__ == "__main__":
    main()
