"""Separate stereo matching cost, window size, and left-right rejection under right-view lighting changes."""

from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo_border_support import DATASET, MOBILE, view_support, mobile_scene
from stereo_experiment import parse_middlebury_calibration, read_pfm


STAGE = "stereo-photometry"
SPEC = Path(__file__).with_name("stereo_photometry_spec.json")
COSTS = ("mad", "zncc")
SYNTHETIC = ("original", "affine", "gamma", "shade", "clipped")
CONDITIONS = (*SYNTHETIC, "real_variant")


def box(image, window):
    return cv2.boxFilter(image, cv2.CV_64F, (window, window), borderType=cv2.BORDER_CONSTANT)


def moments(image, window):
    mean = box(image, window)
    variance = np.maximum(box(image * image, window) - mean * mean, 0)
    return mean, variance


def update_winners(best, runner_up, disparity, candidate_cost, candidate_disparity):
    replaces_best = candidate_cost < best
    np.minimum(runner_up, np.where(replaces_best, best, candidate_cost), out=runner_up)
    np.minimum(best, candidate_cost, out=best)
    np.copyto(disparity, np.int16(candidate_disparity), where=replaces_best)


def search(left, right, limit, cfg):
    """Pool identical pairs of real patches in each direction of the epipolar search."""
    height, width = left.shape
    windows = cfg["windows"]
    radius = max(windows) // 2
    rows = slice(radius, height - radius)
    best = np.full((len(windows), len(COSTS), 2, height, width), np.inf)
    runner_up = np.full_like(best, np.inf)
    disparity = np.full(best.shape, -1, np.int16)
    stats = [(moments(left, window), moments(right, window)) for window in windows]

    for d in range(1, min(limit, width - 2 * radius)):
        left_slice = np.s_[rows, d + radius:width - radius]
        right_slice = np.s_[rows, radius:width - d - radius]
        left_aligned = left[:, d:]
        right_aligned = right[:, :width - d]
        difference = np.abs(left_aligned - right_aligned)
        product = left_aligned * right_aligned
        for slot, window in enumerate(windows):
            (left_mean, left_var), (right_mean, right_var) = stats[slot]
            left_variance, right_variance = left_var[left_slice], right_var[right_slice]
            admitted = (left_variance > cfg["minimum_patch_variance"]) & (
                right_variance > cfg["minimum_patch_variance"]
            )
            covariance = box(product, window)[right_slice] - left_mean[left_slice] * right_mean[right_slice]
            scale = np.sqrt(left_variance * right_variance)
            correlation = np.divide(covariance, scale, out=np.zeros_like(scale), where=admitted)
            mad = box(difference, window)[right_slice]
            zncc = np.where(admitted, 1 - np.clip(correlation, -1, 1), np.inf)
            for index, value in enumerate((mad, zncc)):
                for side, section in enumerate((left_slice, right_slice)):
                    key = (slot, index, side, *section)
                    update_winners(best[key], runner_up[key], disparity[key], value, d)

    gap = np.subtract(runner_up, best, out=np.zeros_like(best),
                      where=np.isfinite(best) & np.isfinite(runner_up))
    return {
        (cost, window): (disparity[slot, index], gap[slot, index])
        for slot, window in enumerate(windows)
        for index, cost in enumerate(COSTS)
    }


def left_right(result, tolerance):
    (left, right), (gap_left, gap_right) = result
    rows, columns = np.ogrid[:left.shape[0], :left.shape[1]]
    raw_target = columns - left
    targets = raw_target.clip(0, left.shape[1] - 1)
    backward = right[rows, targets]
    assert ((raw_target >= 0) & (raw_target < left.shape[1]))[left > 0].all()
    kept = (left > 0) & (backward > 0) & (abs(left - backward) <= tolerance)
    confidence = np.minimum(gap_left, gap_right[rows, targets])
    return left, kept, confidence


def exposures(right, cfg):
    _, width = right.shape
    y = np.linspace(0, 1, right.shape[0])[:, None]
    x = np.linspace(0, 1, width)
    step = (1 + np.tanh((x + .25 * y - .62) / .035)) / 2
    minimum = cfg["shade_minimum_gain"]
    gain = cfg["affine_gain"] * right + cfg["affine_offset"]
    return {
        "original": right,
        "affine": gain,
        "gamma": right ** cfg["gamma_power"],
        "shade": right * (minimum + (1 - minimum) * step),
        "clipped": np.minimum(gain, 1),
    }


def reference_domains(gt, mask, limit, right, cfg):
    radius = max(cfg["windows"]) // 2
    _, visibility = view_support(gt, mask)
    visible = visibility["inside_nonoccluded"]
    rows, columns = np.ogrid[:gt.shape[0], :gt.shape[1]]
    disparity = np.rint(np.where(visible, gt, 0)).astype(int)
    reference_x = columns - np.where(visible, gt, 0)
    full_right = (reference_x >= radius) & (reference_x <= gt.shape[1] - radius - 1)
    full_left = (columns >= radius) & (columns <= gt.shape[1] - radius - 1)
    full_height = (rows >= radius) & (rows <= gt.shape[0] - radius - 1)
    support = visible & full_right & full_left & full_height & (disparity > 0) & (disparity < limit)
    reached = cfg["affine_gain"] * right + cfg["affine_offset"] > 1
    fraction = box(reached.astype(np.float64), max(cfg["windows"]))
    seen = fraction[rows, np.rint(reference_x).astype(int).clip(0, gt.shape[1] - 1)]
    masks = {
        "all_common": support,
        "no_clipped_samples": support & (seen < .5 / max(cfg["windows"])**2),
        "at_least_quarter_clipped": support & (seen >= cfg["clipped_patch_fraction"]),
    }
    return masks, {"nonoccluded_in_frame": int(visible.sum()), "all_common": int(support.sum())}


def tally(prediction, kept, gt, region, tolerance):
    error = np.abs(prediction - gt)
    raw = (prediction > 0) & region
    accepted = kept & region
    correct = error <= tolerance
    count = int(region.sum())
    n_raw, n_kept = int(raw.sum()), int(accepted.sum())
    raw_good, kept_good = int((raw & correct).sum()), int((accepted & correct).sum())
    assert n_kept <= n_raw and kept_good <= raw_good and (n_kept - kept_good) <= (n_raw - raw_good)
    return dict(reference=count, missing_winner=count - n_raw, winner_correct=raw_good,
                winner_wrong=n_raw - raw_good, kept_correct=kept_good, kept_wrong=n_kept - kept_good,
                rejected_correct=raw_good - kept_good, rejected_wrong=(n_raw - raw_good) - (n_kept - kept_good),
                kept_bad4=int((accepted & (error > 4)).sum()),
                kept_within_half=int((accepted & (error <= .5)).sum()),
                kept_mae=float(error[accepted].mean(dtype=np.float64)) if n_kept else None)


def matched_budget(results, support, gt, tie_order, tolerance, identity):
    budget = min(int((kept & support).sum()) for _, kept, _ in results.values())
    comparisons = []
    for (cost, window), (d, kept, margin) in results.items():
        supported = tie_order[(kept & support).ravel()[tie_order]]
        positions = supported[np.argsort(-margin.ravel()[supported], kind="stable")[:budget]]
        errors = np.abs(d.ravel()[positions] - gt.ravel()[positions])
        comparisons.append(dict(**identity, cost=cost, window=window, reference=int(support.sum()),
                                budget=budget, correct=int((errors <= tolerance).sum()),
                                mae=float(errors.mean(dtype=np.float64)) if budget else None))
    return comparisons


def paired_states(before, after, gt, mask, tolerance, identity):
    rows = []
    for (cost, window), (d, kept, _) in before.items():
        other_d, other_kept, _ = after[cost, window]
        good = (d > 0) & (abs(d - gt) <= tolerance)
        other_good = (other_d > 0) & (abs(other_d - gt) <= tolerance)
        lost = mask & good & kept & ~(other_good & other_kept)
        lost_no_winner = int((lost & (other_d <= 0)).sum())
        lost_wrong_winner = int((lost & (other_d > 0) & ~other_good).sum())
        lost_rejection = int((lost & other_good & ~other_kept).sum())
        gained = int((mask & other_good & other_kept & ~(good & kept)).sum())
        assert lost_no_winner + lost_wrong_winner + lost_rejection == lost.sum()
        rows.append(dict(**identity, cost=cost, window=window, reference=int(mask.sum()),
                         correct_before=int((mask & good & kept).sum()),
                         correct_after=int((mask & other_good & other_kept).sum()), gained=gained,
                         lost_no_winner=lost_no_winner, lost_wrong_winner=lost_wrong_winner,
                         lost_rejection=lost_rejection))
    return rows


def train_paths(scene):
    return tuple(DATASET / kind / scene / filename for kind, filename in (
        ("data", "im0.png"), ("data", "im1.png"), ("data", "calib.txt"),
        ("gt", "disp0GT.pfm"), ("gt", "mask0nocc.png"),
    ))


def train_scene(scene):
    left, right, calibration, depth, valid = train_paths(scene)
    rgb = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in (left, right)]
    gt = read_pfm(depth).squeeze()
    mask = cv2.imread(str(valid), cv2.IMREAD_GRAYSCALE)
    assert rgb[0].shape == rgb[1].shape and rgb[0].shape[:2] == gt.shape == mask.shape
    return *rgb, gt, mask, parse_middlebury_calibration(calibration), True


def photo_fit(before, after, scene):
    """Summarize the observed right images using held-out pixels of a global affine fit."""
    source, target = before[::2, ::2].ravel(), after[::2, ::2].ravel()
    variance = float(np.var(source))
    gain = float(np.mean((source - source.mean()) * (target - target.mean())) / variance)
    offset = float(target.mean() - gain * source.mean())
    source, target = before[1::2, 1::2], after[1::2, 1::2]
    return dict(scene=scene, gain=gain, offset=offset,
                held_out_mae=float(abs(target - (gain * source + offset)).mean()),
                raw_change_mae=float(abs(target - source).mean()),
                alternate_near_white_fraction=float((after >= 254 / 255).mean()))


def case(cohort, scene, cfg):
    if cohort == "trainQ":
        left, right, gt, mask, calib, _ = train_scene(scene)
    else:
        left, right, gt, mask, calib, _ = mobile_scene(scene, cfg)
    a, b = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255 for im in (left, right)]
    ndisp = int(calib["ndisp"])
    limit = max(16, 16 * ((ndisp + 15) // 16))
    domains, review = reference_domains(gt, mask, limit, b, cfg)
    support = domains["all_common"]
    assert support.any()
    tie_order = np.random.default_rng(cfg["seed"]).permutation(gt.size)
    tolerance = cfg["correct_tolerance_px"]
    conditions = exposures(b, cfg)
    alternate_scene = cfg["real_pairs"].get(scene)
    photographic_fit, alternate_rgb = None, None
    if alternate_scene:
        other_left, alternate_rgb, other_gt, other_mask, other_calib, _ = train_scene(alternate_scene)
        assert np.array_equal(left, other_left) and np.array_equal(gt, other_gt, equal_nan=True)
        assert np.array_equal(mask, other_mask) and calib == other_calib
        alternate_gray = cv2.cvtColor(alternate_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255
        assert not np.array_equal(b, alternate_gray)
        conditions["real_variant"] = alternate_gray
        photographic_fit = photo_fit(b, alternate_gray, scene)

    totals, budgets, changes, controls = [], [], [], []
    original, affine, example = None, None, None
    for label, right_gray in conditions.items():
        estimates = {key: left_right(value, cfg["lr_tolerance_px"])
                     for key, value in search(a, right_gray, limit, cfg).items()}
        identity = dict(cohort=cohort, scene=scene, condition=label, disparity_limit_exclusive=limit)
        budgets.extend(matched_budget(estimates, support, gt, tie_order, tolerance, identity))
        for (cost, window), (d, kept, _) in estimates.items():
            for region, domain in domains.items():
                if region != "all_common" and label not in ("affine", "clipped"):
                    continue
                if domain.any():
                    totals.append(dict(**identity, cost=cost, window=window, domain=region,
                                       **tally(d, kept, gt, domain, tolerance)))
        selection = dict(cohort=cohort, scene=scene, condition=label)
        if label == "original":
            original = estimates
        elif label == "affine":
            affine = estimates
            for window in cfg["windows"]:
                first, last = original["zncc", window][0], affine["zncc", window][0]
                controls.append(dict(window=window, reference=int(support.sum()),
                                     exact=int((support & (first == last)).sum()),
                                     within_one=int((support & (abs(first - last) <= 1)).sum())))
        elif label == "clipped":
            for region, domain in domains.items():
                if domain.any():
                    changes.extend(paired_states(affine, estimates, gt, domain, tolerance,
                                                dict(**selection, comparison="affine_to_clipped", domain=region)))
            del affine
        elif label == "real_variant":
            changes.extend(paired_states(original, estimates, gt, support, tolerance,
                                         dict(**selection, comparison="original_to_real", domain="all_common")))
            status = {}
            for cost in COSTS:
                d, kept, _ = estimates[cost, max(cfg["windows"])]
                right_match = abs(d - gt) <= tolerance
                state = np.zeros(gt.shape, np.uint8)
                state[support] = 1
                state[support & kept & ~right_match] = 2
                state[support & kept & right_match] = 3
                status[cost] = state
            example = left, right, alternate_rgb, status
    return totals, budgets, changes, dict(cohort=cohort, scene=scene, **review, affine_zncc=controls), photographic_fit, example


def summaries(totals, budgets):
    grouped = defaultdict(list)
    for row in totals:
        if row["domain"] == "all_common":
            grouped[row["cohort"], row["condition"], row["cost"], row["window"]].append(row)
    budget_groups = defaultdict(list)
    for row in budgets:
        budget_groups[row["cohort"], row["condition"], row["cost"], row["window"]].append(row)
    overview = []
    for (cohort, condition, cost, window), records in grouped.items():
        def rate(field):
            return float(np.mean([r[field] / r["reference"] for r in records]))

        matched = budget_groups[cohort, condition, cost, window]
        available = [r for r in matched if r["budget"]]
        overview.append(dict(cohort=cohort, condition=condition, cost=cost, window=window, scenes=len(records),
                             winner_correct=rate("winner_correct"), kept_correct=rate("kept_correct"),
                             kept_wrong=rate("kept_wrong"), rejected_correct=rate("rejected_correct"),
                             missing_winner=rate("missing_winner"),
                             matched_budget_coverage=float(np.mean([r["budget"] / r["reference"] for r in matched])),
                             matched_budget_accuracy=float(np.mean([r["correct"] / r["budget"] for r in available]))
                             if available else None))
    return overview


def plots(folder, overview, examples):
    labels = ("Original", "Gain + offset", "Gamma", "Shadow", "Clipping")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0), constrained_layout=True, sharey=True)
    for ax, cohort in zip(axes, ("trainQ", "mobile2021"), strict=True):
        for cost, color in zip(COSTS, ("#b35a2e", "#207b84"), strict=True):
            for window, style in ((5, "--"), (7, "-")):
                scores = {r["condition"]: r["kept_correct"] for r in overview
                          if r["cohort"] == cohort and r["cost"] == cost and r["window"] == window}
                ax.plot(labels, [100 * scores[condition] for condition in SYNTHETIC],
                        c=color, ls=style, marker="o", ms=4, label=f"{cost.upper()} {window}×{window}")
        ax.set_title("Middlebury trainQ · 12 scenes" if cohort == "trainQ" else "Middlebury 2021 · 11 scenes")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.22)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Correct and retained (% of reference)")
    axes[1].legend(frameon=False, ncol=2, loc="lower right")
    fig.savefig(folder / "right-light-controls.png", dpi=160)
    plt.close(fig)

    palette = ["#282c31", "#adabb9", "#d07446", "#5db99e"]
    fig, axes = plt.subplots(len(examples), 5, figsize=(14, 6), constrained_layout=True)
    for row, (scene, (left, right, alternate, status)) in enumerate(examples.items()):
        images = (left, right, alternate, status["mad"], status["zncc"])
        headings = (f"{scene} · left", "Original right", "Alternate right", "MAD 7×7", "ZNCC 7×7")
        for ax, image, heading in zip(axes[row], images, headings, strict=True):
            ax.imshow(image, cmap=ListedColormap(palette), vmin=0, vmax=3, interpolation="nearest")
            ax.set_title(heading, fontsize=10)
            ax.axis("off")
    legend = [Patch(color=color, label=label) for color, label in zip(palette, (
        "Outside scoring support", "Rejected or missing", "Accepted, error > 1 px", "Accepted, error ≤ 1 px"
    ), strict=True)]
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(folder / "real-right-light-pairs.png", dpi=150)
    plt.close(fig)


def verify_search(cfg):
    """Compare whole-patch costs to direct enumeration and check pure gain invariance."""
    rng = np.random.default_rng(cfg["seed"])
    left = rng.uniform(.15, .85, size=(35, 63))
    right = rng.uniform(.15, .85, size=left.shape)
    right[:, :-8] = left[:, 8:]
    expected_shift, limit = 8, 20
    results = search(left, right, limit, cfg)
    scaled = search(left, exposures(right, cfg)["affine"], limit, cfg)
    for (cost, window), (d, margins) in results.items():
        assert np.all(d[0, 7:-7, 20:-7] == expected_shift)
        assert np.all(d[1, 7:-7, 12:-15] == expected_shift)
        if cost == "zncc":
            assert np.array_equal(d, scaled[cost, window][0])
        radius = window // 2
        for x in (11, 22, 52):
            ranges = np.arange(1, min(limit, x - 3 + 1))
            anchor = left[17 - radius:18 + radius, x - radius:x + radius + 1].ravel()
            blocks = np.stack([right[17 - radius:18 + radius, x - v - radius:x - v + radius + 1].ravel()
                               for v in ranges])
            direct = (np.mean(abs(blocks - anchor), axis=1) if cost == "mad" else
                      1 - np.array([np.corrcoef(anchor, block)[0, 1] for block in blocks]))
            order = np.argsort(direct, kind="stable")
            assert d[0, 17, x] == ranges[order[0]]
            assert abs(margins[0, 17, x] - (direct[order[1]] - direct[order[0]])) < 1e-10
    return dict(translation_px=expected_shift, direct_cost_checks=12, bidirectional=True,
                zncc_is_invariant_to_unclipped_affine=True)


def main():
    cfg = document(SPEC)[STAGE]
    train = [*cfg["trainq_scenes"], *cfg["real_pairs"].values()]
    inputs = [path for scene in train for path in train_paths(scene)]
    inputs += [MOBILE / scene / name for scene in cfg["mobile_scenes"]
               for name in ("im0.png", "im1.png", "disp0.pfm", "disp1.pfm", "calib.txt")]
    deps = (Path(__file__).with_name("stereo_border_support.py"), Path(__file__).with_name("stereo.py"),
            ROOT / "tools/research_20261118/stereo_experiment.py")
    totals, budgets, transitions, audits, photos, examples = [], [], [], [], [], {}
    cv2.setNumThreads(1)
    with run(STAGE, Path(__file__), inputs, deps, SPEC) as (folder, cfg):
        checks = verify_search(cfg)
        for cohort, scenes in (("trainQ", cfg["trainq_scenes"]), ("mobile2021", cfg["mobile_scenes"])):
            for scene in scenes:
                scores, fixed_counts, changes, audit, photo, example = case(cohort, scene, cfg)
                totals.extend(scores)
                budgets.extend(fixed_counts)
                transitions.extend(changes)
                audits.append(audit)
                if example is not None:
                    photos.append(photo)
                    examples[scene] = example
                print(f"{cohort} {scene}: {audit['all_common']:,} reference pixels", flush=True)
        overview = summaries(totals, budgets)
        for name, records in (("per-scene", totals), ("equal-coverage", budgets),
                              ("paired-transitions", transitions), ("cohort-means", overview)):
            dev_core.csvout(folder / f"{name}.csv", records)
        plots(folder, overview, examples)
        dev_core.dump(folder / "result.json", dict(scope=cfg["protocol"], cv2_version=cv2.__version__,
                      numpy_version=np.__version__, search_checks=checks, scenes=audits,
                      real_affine_fits=photos, summary=overview))


if __name__ == "__main__":
    main()
