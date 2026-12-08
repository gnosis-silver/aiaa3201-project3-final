"""Choose between full and RGB stereo windows on complete held-out scenes."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pilot_io import ROOT, dev_core, document, run
from nyu_card_allocation import fit_predictions, scene_weights
from stereo_ambiguity import EPIPOLAR_SPEC, PHOTO_SPEC, cost_curves, patches, scene_names
from stereo_border_support import mobile_scene
from stereo_epipolar import scoring_regions
from stereo_photometry import train_scene
from stereo_surface_support import OUT, STAGE as SUPPORT, PREVIOUS, WINDOW, RADIUS, FULL_MASK, component, masked_cost_curves, unpack


STAGE = "stereo-surface-gate"
SPEC = Path(__file__).with_name("stereo_surface_gate_spec.json")
IMAGE = ("mask_fraction", "mask_offset", "color_jump", "local_contrast")
MATCH = ("full_gap", "rgb_gap", "full_cost", "rgb_cost", "disparity_delta",
         "full_roundtrip", "rgb_roundtrip", "full_kept", "rgb_kept")
FEATURES = IMAGE + MATCH
POLICIES = ("full7", "rgb_all", "shape_rule", "image_fit", "learned", "keep_coverage", "transfer")
COUNTS = ("budget", "chosen_correct", "chosen_wrong", "switched", "lost_correct", "gained_correct",
          "removed_wrong", "added_wrong", "matched_correct", "matched_wrong")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def old_points(path):
    scenes = defaultdict(dict)
    for row in csv_rows(path):
        if row["cohort"] == "synthetic" or row["method"] not in {"full7", "rgb_side"}:
            continue
        scene = scenes[row["cohort"], row["scene"]]
        label = row["region"], int(row["y"]), int(row["x"])
        record = scene.setdefault(label, {})
        assert row["method"] not in record
        record[row["method"]] = row
    return scenes


def spatial_sample(shape, count, rng):
    h, w = shape
    guard = RADIUS + 2
    core = h - 2 * guard, w - 2 * guard
    grid = np.sort(rng.choice(np.prod(core), count, replace=False))
    return np.column_stack(np.unravel_index(grid, core)) + guard


def rgb_support(rgb, cfg):
    smooth = cv2.GaussianBlur(rgb.astype(np.float32) / 255, (3, 3), cfg["rgb_prefilter_sigma"])
    view = sliding_window_view(smooth, (WINDOW, WINDOW), axis=(0, 1))
    masks = np.empty(view.shape[:2], dtype=np.uint64)
    for start in range(0, len(view), 24):
        section = view[start:start + 24]
        center = section[..., RADIUS, RADIUS, None, None]
        valid = (abs(section - center).max(axis=2) <= cfg["rgb_channel_difference"])
        masks[start:start + len(section)] = component(valid)
    masks[np.bitwise_count(masks) < cfg["min_support_pixels"]] = FULL_MASK
    return masks, view


def best_match(curve, points, disparities, options):
    forward = curve(points, -1)
    positions = np.arange(len(points))
    index = forward.argmin(axis=1)
    best = forward[positions, index]
    valid = np.isfinite(best)
    winner = np.where(valid, disparities[index], -1)
    exclusion = abs(disparities - disparities[index, None]) < options["candidate_separation_px"]
    second = np.where(exclusion, np.inf, forward).min(axis=1)
    gap = np.subtract(second, best, out=np.zeros_like(best), where=np.isfinite(second))
    target = points[valid].copy()
    target[:, 1] -= winner[valid]
    reverse = np.full(len(best), -1)
    backward = curve(target, 1)
    reverse[valid] = np.where(np.isfinite(backward.min(axis=1)), disparities[backward.argmin(axis=1)], -1)
    roundtrip = np.where((winner > 0) & (reverse > 0), abs(winner - reverse), 4).clip(0, 4)
    kept = (winner > 0) & (reverse > 0) & (roundtrip <= options["lr_tolerance_px"])
    return dict(winner=winner, reverse=reverse, gap=gap, cost=np.where(valid, best, 2.),
                roundtrip=roundtrip, kept=kept)


def image_matches(left_rgb, right_rgb, limit, points, side, prior):
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left_rgb, right_rgb)]
    left, right = [im.astype(np.float64) / 255. for im in gray]
    disparities = np.arange(1, min(limit, left.shape[1] - 2 * RADIUS))
    full = [patches(im, WINDOW, "zncc") for im in (left, right)]
    windows = full[0][0], full[1][0]
    packed, color = rgb_support(left_rgb, side)
    indices = tuple((points - RADIUS).T)
    rgb = color[indices]
    mask = unpack(packed[indices])
    n = mask.sum(axis=1)
    yx = (np.indices((WINDOW, WINDOW)).reshape(2, -1) - RADIUS).T
    features = dict(mask_fraction=n / WINDOW ** 2, mask_offset=np.linalg.norm((mask @ yx) / n[:, None], axis=1),
                    color_jump=np.maximum(abs(np.diff(rgb, axis=-1)).max(axis=(1, 2, 3)),
                                          abs(np.diff(rgb, axis=-2)).max(axis=(1, 2, 3))),
                    local_contrast=np.sqrt(full[0][1][1][tuple(points.T)]))

    def base(query, direction):
        source, target = full if direction < 0 else full[::-1]
        return cost_curves(source, target, query, disparities, direction, WINDOW, "zncc", prior)

    def rgb_window(query, direction):
        return masked_cost_curves(windows, packed, query, disparities, direction, prior)

    a, b = [best_match(curve, points, disparities, prior) for curve in (base, rgb_window)]
    available = (a["winner"] > 0) & (b["winner"] > 0)
    features["disparity_delta"] = np.where(available, abs(a["winner"] - b["winner"]), 0)
    for label, over in (("full", a), ("rgb", b)):
        features.update({f"{label}_{name}": value for name, value in over.items()})
    return gray[0], features


def scene_records(cohort, scene, old, photo, epipolar, side, prior, cfg, rng):
    data = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
    left, right, gt, nonoccluded, calibration, _ = data
    limit = int(calibration["ndisp"])
    frozen = np.array([r[1:] for r in old])
    grid = spatial_sample(left.shape[:2], cfg["grid_points_per_scene"], rng)
    points = np.concatenate((frozen, grid))
    left_gray, features = image_matches(left, right, limit, points, side, prior)
    # Ground truth labels for both samples are added after matching all their coordinates.
    support = scoring_regions(gt, nonoccluded, left_gray, limit, epipolar)
    valid = support["common"][tuple(points.T)]
    target = np.where(valid, gt[tuple(points.T)], -1)
    depth_edge = support["depth_edge"][tuple(points.T)]
    grid_region = np.where(valid, np.where(depth_edge, "depth_edge", "non_edge"), "unsupported")
    assert valid[:len(frozen)].all()
    assert np.array_equal(depth_edge[:len(frozen)], [r[0] == "depth_edge" for r in old])
    for i, sources in enumerate(old.values()):
        a, b = sources["full7"], sources["rgb_side"]
        assert float(a["truth"]) == float(b["truth"]) == target[i]
        for label, control in (("full", a), ("rgb", b)):
            for key in ("winner", "reverse"):
                assert features[f"{label}_{key}"][i] == int(control[key])
        assert int(round(features["mask_fraction"][i] * WINDOW ** 2)) == int(b["pixels"])
    region = [r[0] for r in old] + list(grid_region[len(frozen):])
    records = []
    for i, (y, x) in enumerate(points):
        records.append(dict(cohort=cohort, scene=scene, sample="fixed" if i < len(frozen) else "grid",
                            y=y, x=x, reference=target[i], region=region[i],
                            **{k: values[i] for k, values in features.items()}))
    return records


def decisions(records, prior, cfg):
    features = np.array([[r[name] for name in FEATURES] for r in records], dtype=float)
    fixed = np.array([r["sample"] == "fixed" for r in records])
    scene = np.array([f"{r['cohort']}/{r['scene']}" for r in records])
    cohort = np.array([r["cohort"] for r in records])
    reference = np.array([r["reference"] for r in records])
    a, b = [np.array([r[f"{label}_winner"] for r in records]) for label in ("full", "rgb")]
    av, bv = [np.array([r[f"{label}_kept"] for r in records], dtype=bool) for label in ("full", "rgb")]
    opportunity = (av != bv) | (av & bv & (a != b))
    ac = av & (abs(a - reference) <= prior["reference_tolerance_px"]) & (reference > 0)
    bc = bv & (abs(b - reference) <= prior["reference_tolerance_px"]) & (reference > 0)
    active = fixed & opportunity
    assert set(scene[active]) == set(scene)
    _, _, weights = scene_weights(scene[active])
    gains = 2. * (bc.astype(float) - ac) - (bv.astype(float) - av)
    scores, fits = {}, []
    for method, columns, grouping in (("image_fit", IMAGE, scene), ("learned", FEATURES, scene), ("transfer", FEATURES, cohort)):
        columns_x = features[:, [FEATURES.index(k) for k in columns]]
        expected, models = fit_predictions(columns_x[active], gains[active], grouping[active], scene[active],
                                           weights, cfg["ridge_penalty"])
        score = np.empty(len(records))
        for model in models:
            indices = grouping == model["fold"]
            validation = (columns_x[indices] - model["feature_mean"]) / model["feature_sd"]
            coeff = model["coefficients"]
            score[indices] = coeff[0] + validation @ coeff[1:]
            fits.append(dict(method=method, features=columns, **model))
        np.testing.assert_allclose(score[active], expected, atol=1e-9, rtol=0)
        scores[method] = score

    use = {name: opportunity & (score >= cfg["minimum_predicted_gain"]) for name, score in scores.items()}
    shape = (features[:, 0] * WINDOW ** 2 <= cfg["shape_max_pixels"] + 1e-9) & (features[:, 1] >= cfg["shape_min_offset_px"])
    use.update(full7=np.zeros(len(records), bool), rgb_all=opportunity,
               shape_rule=opportunity & bv & shape, keep_coverage=use["learned"] & bv)
    for i, row in enumerate(records):
        row.update({f"score_{name}": values[i] for name, values in scores.items()})
        row.update({f"use_rgb_{name}": array[i] for name, array in use.items()})
        row.update(full_correct=ac[i], rgb_correct=bc[i], opportunity=opportunity[i])
    return use, fits


def score_group(batch, use):
    base, measures = {}, {}
    for label in ("full", "rgb"):
        base[label] = {key: np.array([r[f"{label}_{key}"] for r in batch]) for key in ("correct", "kept", "gap", "roundtrip")}
    base_right = base["full"]["correct"]
    base_wrong = base["full"]["kept"] & ~base_right
    for name, pick in use.items():
        field = {key: np.where(pick, base["rgb"][key], base["full"][key]) for key in base["full"]}
        if name == "rgb_all":
            field = base["rgb"]
        right = field["correct"]
        wrong = field["kept"] & ~right
        measures[name] = dict(good=right, wrong=wrong, kept=field["kept"], gap=field["gap"],
                              switched=pick, lost_correct=base_right & ~right, gained_correct=right & ~base_right,
                              removed_wrong=base_wrong & ~wrong, added_wrong=wrong & ~base_wrong)
    budget = min(m["kept"].sum() for m in measures.values())
    rows = []
    for name, data in measures.items():
        eligible = np.flatnonzero(data["kept"])
        selected = eligible[np.argsort(-data["gap"][eligible], kind="stable")[:budget]]
        matched = data["good"][selected].sum()
        rows.append(dict(policy=name, sample=len(batch), budget=budget,
                         chosen_correct=data["good"].sum(), chosen_wrong=data["wrong"].sum(), switched=data["switched"].sum(),
                         **{k: data[k].sum() for k in ("lost_correct", "gained_correct", "removed_wrong", "added_wrong")},
                         matched_correct=matched, matched_wrong=budget - matched))
    return rows


def summarize(records, use, cfg):
    groups, grid = defaultdict(list), defaultdict(list)
    for i, row in enumerate(records):
        cohort, scene, sample, region = (row[k] for k in ("cohort", "scene", "sample", "region"))
        if sample == "grid":
            grid[cohort, scene].append(i)
        if row["reference"] > 0:
            groups[cohort, scene, sample, "combined"].append(i)
            groups[cohort, scene, sample, region].append(i)
    per_scene, counts = [], []
    for (cohort, scene, sample, region), indices in sorted(groups.items()):
        batch = [records[i] for i in indices]
        selections = {name: use[name][indices] for name in POLICIES}
        per_scene.extend(dict(cohort=cohort, scene=scene, sampling=sample, region=region, **r)
                         for r in score_group(batch, selections))
    for (cohort, scene), indices in sorted(grid.items()):
        known = sum(records[i]["reference"] > 0 for i in indices)
        counts.append(dict(cohort=cohort, scene=scene, image_points=len(indices), shared_reference=known,
                           unknown_reference=len(indices) - known,
                           learned_switches=int(use["learned"][indices].sum()),
                           learned_switches_unknown=sum(use["learned"][i] for i in indices if records[i]["reference"] <= 0)))
    groups_summary = defaultdict(dict)
    for row in per_scene:
        key = row["cohort"], row["sampling"], row["region"]
        groups_summary[key].setdefault(row["policy"], []).append(row)
    summary = []
    rng = np.random.default_rng(cfg["seed"])
    for (cohort, sample, region), policies in sorted(groups_summary.items()):
        control = policies["full7"]
        draw = rng.integers(0, len(control), (cfg["bootstrap_repetitions"], len(control)))
        for name, entries in policies.items():
            normalized = {key: np.array([r[key] / r["sample"] for r in entries]) for key in COUNTS}
            result = {key: float(values.mean()) for key, values in normalized.items()}
            differences = {}
            for key in ("chosen_correct", "chosen_wrong", "matched_correct"):
                paired = normalized[key] - [r[key] / r["sample"] for r in control]
                differences[key] = dict(mean=paired.mean(), interval=np.quantile(paired[draw].mean(axis=1), (.025, .975)),
                                        up=int((paired > 0).sum()), down=int((paired < 0).sum()))
            summary.append(dict(cohort=cohort, sampling=sample, region=region, policy=name, scenes=len(entries),
                                sample=sum(r["sample"] for r in entries), **result, vs_full=differences))
    return per_scene, summary, counts


def plot(folder, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("rgb_all", "shape_rule", "image_fit", "learned", "keep_coverage", "transfer")
    titles = ("All RGB", "Mask rule", "Image fit", "Learned", "Preserve outputs", "Other dataset")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7), layout="constrained", sharex=True, sharey=True)
    samples = ("fixed", "grid")
    for i, cohort in enumerate(("trainQ", "mobile2021")):
        for j, sample in enumerate(samples):
            ax = axes[i, j]
            key = "other_interior" if sample == "fixed" else "non_edge"
            for column, (region, label, color) in enumerate((("depth_edge", "Depth edges", "#29766c"), (key, "Interior", "#b16241"))):
                rows = {r["policy"]: r for r in summary if (r["cohort"], r["sampling"], r["region"]) == (cohort, sample, region)}
                shifts = [100 * rows[name]["vs_full"]["chosen_correct"]["mean"] for name in names]
                ax.bar(np.arange(len(names)) + (.32 * column - .16), shifts, .32, label=label, color=color)
            ax.axhline(0, color="#34383d", lw=.8)
            ax.grid(axis="y", alpha=.2)
            ax.set_title(f"{cohort} | {'fixed sample' if sample == 'fixed' else 'image-coordinate sample'}")
            ax.set_xticks(range(len(titles)), titles, rotation=20, ha="right")
            ax.set_ylabel("Correct outputs vs full 7x7 (pp)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "window-selection.png", dpi=165)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    attempt = cfg["support_attempt"]
    parent = OUT / f"{SUPPORT}-{attempt:03d}"
    parent_receipt = document(parent / "run.json")
    verified = OUT / f"{SUPPORT}-verification-{attempt:03d}.json"
    assert document(verified)["receipt_sha256"] == dev_core.legacy.sha(parent / "run.json")
    side = document(parent / "result.json")["settings"]
    prior_path = OUT / f"{PREVIOUS}-{side['previous_attempt']:03d}" / "result.json"
    prior = document(prior_path)["settings"]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    images = {key: value for key, value in parent_receipt["input_sha256"].items() if key.startswith("sources/datasets/")}
    anchor = parent / "point-comparisons.csv"
    inputs = [parent / "run.json", parent / "result.json", verified, anchor, prior_path, *(ROOT / key for key in images)]
    helpers = ("stereo_surface_support", "stereo_ambiguity", "stereo_photometry", "stereo_border_support",
               "stereo_epipolar", "stereo", "nyu_card_allocation", "stereo_experiment", "stereo_develop")
    dependencies = [PHOTO_SPEC, EPIPOLAR_SPEC, *(Path(sys.modules[name].__file__) for name in helpers)]
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")
        assert parent_receipt["status"] == "completed" and document(verified)["status"] == "verified"
        for path in (anchor, parent / "result.json"):
            name = path.relative_to(ROOT).as_posix()
            assert receipt["input_sha256"][name] == parent_receipt["output_sha256"][name]
        assert all(receipt["input_sha256"][key] == value for key, value in images.items())
        cv2.setNumThreads(2)
        rng = np.random.default_rng(cfg["seed"])
        frozen = old_points(anchor)
        records = []
        for cohort, scene in scene_names(photo):
            sample = scene_records(cohort, scene, frozen.pop((cohort, scene)), photo, epipolar, side, prior, cfg, rng)
            records.extend(sample)
            print(f"{cohort} {scene}: {len(sample)} image-only decisions ready", flush=True)
        assert not frozen
        use, fits = decisions(records, prior, cfg)
        by_scene, summary, counts = summarize(records, use, cfg)
        plot(folder, summary)
        dev_core.csvout(folder / "point-decisions.csv", records)
        dev_core.csvout(folder / "scene-scores.csv", by_scene)
        dev_core.csvout(folder / "grid-support.csv", counts)
        dev_core.dump(folder / "models.json", fits)
        dev_core.dump(folder / "result.json", dict(settings=cfg, points=len(records), scenes=len(counts),
                                                   measures=summary))


if __name__ == "__main__":
    main()
