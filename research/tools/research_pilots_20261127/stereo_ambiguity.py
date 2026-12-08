"""Read disparity cost curves and trace reciprocally accepted wrong matches."""

from collections import defaultdict
from itertools import chain
from pathlib import Path
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pilot_io import ROOT, dev_core, document, run
from stereo_border_support import MOBILE, mobile_scene
from stereo_epipolar import SPEC as EPIPOLAR_SPEC, scoring_regions
from stereo_photometry import SPEC as PHOTO_SPEC, moments, train_paths, train_scene


STAGE = "stereo-ambiguity"
SPEC = Path(__file__).with_name("stereo_ambiguity_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
REGIONS = ("weak_texture", "repeated_texture", "depth_edge", "other_interior")


def scene_names(photo):
    for cohort, names in (("trainQ", photo["trainq_scenes"]), ("mobile2021", photo["mobile_scenes"])):
        for scene in names:
            yield cohort, scene


def real_scene(cohort, scene, photo, epipolar, cfg):
    if cohort == "trainQ":
        left, right, gt, support, calibration, _ = train_scene(scene)
    else:
        left, right, gt, support, calibration, _ = mobile_scene(scene, photo)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (left, right)]
    limit = calibration["ndisp"]
    assert float(limit).is_integer() and limit > 1
    limit = int(limit)
    common = scoring_regions(gt, support, gray[0], limit, epipolar)
    domain, depth_edge = common["common"], common["depth_edge"]
    images = [image.astype(np.float64) / 255 for image in gray]
    _, variance = moments(images[0], 7)
    low = (variance < cfg["weak_texture_std"] ** 2) & domain & ~depth_edge
    repeat = common["repeat_texture"] & domain & ~depth_edge & ~low
    other = domain & ~(depth_edge | low | repeat)
    regions = dict(zip(REGIONS, (low, repeat, depth_edge, other), strict=True))
    assert sum(mask.sum() for mask in regions.values()) == domain.sum()
    return *images, gt, limit, regions


def sample_regions(regions, rng, cap):
    chosen, availability = {}, {}
    for name, mask in regions.items():
        flat = np.flatnonzero(mask)
        availability[name] = len(flat)
        selected = flat if len(flat) <= cap else np.sort(rng.choice(flat, cap, replace=False))
        chosen[name] = np.column_stack(np.unravel_index(selected, mask.shape))
    return chosen, availability


def synthetic_scenes(cfg):
    settings = cfg["synthetic"]
    height, width = settings["shape"]
    rng = np.random.default_rng(settings["seed"])
    noise = rng.normal(0, settings["noise_std"], size=(2, height, width))
    unique = rng.uniform(-1, 1, size=(height, width))
    period = settings["period_px"]
    stripes = rng.uniform(-1, 1, size=(height, period))[:, np.arange(width) % period]
    border = height // 2
    base = np.full(height, settings["base_disparity"], dtype=int)
    step = np.where(np.arange(height) < border, settings["other_disparity"], base)
    stepped_image = .5 + np.where(np.arange(height) < border, .39, .034)[:, None] * unique
    start, stop, stride = settings["interior_columns"]
    interior = np.zeros((height, width), dtype=bool)
    interior[12:-12:4, start:stop:stride] = True
    edge = {}
    for label, offset in (("at_edge", 0), ("one_row_from_edge", 1), ("two_rows_from_edge", 2), ("same_surface", 8)):
        mask = np.zeros_like(interior)
        mask[border + offset, start:stop:stride] = True
        edge[label] = mask

    for name, latent, disparity, noise_on, masks in (
        ("textured_noise", .5 + .26 * unique, base, True, {"interior": interior}),
        ("weak_noise", .5 + .003 * unique, base, True, {"interior": interior}),
        ("flat_exact", np.full_like(unique, .5), base, False, {"interior": interior}),
        ("periodic_exact", .5 + .26 * stripes, base, False, {"interior": interior}),
        ("periodic_noise", .5 + .26 * stripes, base, True, {"interior": interior}),
        ("periodic_with_marks", .5 + .26 * stripes + .15 * unique, base, True, {"interior": interior}),
        ("one_depth", stepped_image, base, True, edge),
        ("depth_step", stepped_image, step, True, edge),
    ):
        x = np.minimum(np.arange(width)[None, :] + disparity[:, None], width - 1)
        other = np.take_along_axis(latent, x, axis=1)
        left = latent + noise[0] if noise_on else latent
        right = other + noise[1] if noise_on else other
        labels = np.broadcast_to(disparity[:, None], latent.shape)
        yield name, (left, right, labels, settings["disparity_limit"], masks)


def patches(image, window, metric):
    view = sliding_window_view(image, (window, window))
    return view, moments(image, window) if metric == "zncc" else None


def cost_curves(source, target, points, disparities, direction, window, metric, cfg):
    """Evaluate the existing local costs where both unpadded patches are in frame."""
    radius = window // 2
    guard = max(size for _, size in cfg["methods"].values()) // 2
    width = target[0].shape[1] + 2 * radius
    last_x = width - guard - 1
    result = np.full((len(points), len(disparities)), np.inf, dtype=np.float64)
    batch = cfg["batch_points"]
    for begin in range(0, len(points), batch):
        end = min(begin + batch, len(points))
        y, x = points[begin:end].T
        proposed_x = x[:, None] + direction * disparities
        allowed = (proposed_x >= guard) & (proposed_x <= last_x)
        tx = proposed_x.clip(guard, last_x)
        a = source[0][y - radius, x - radius].reshape(len(x), -1)
        b = target[0][y[:, None] - radius, tx - radius].reshape(len(x), len(disparities), -1)
        if metric == "zncc":
            (a_mean, a_var), (b_mean, b_var) = source[1], target[1]
            va, vb = a_var[y, x, None], b_var[y[:, None], tx]
            covariance = np.einsum("nk,ndk->nd", a, b) / a.shape[-1] - a_mean[y, x, None] * b_mean[y[:, None], tx]
            allowed &= (va > cfg["minimum_patch_variance"]) & (vb > cfg["minimum_patch_variance"])
            denom = np.sqrt(va * vb)
            corr = np.divide(covariance, denom, out=np.zeros_like(covariance), where=allowed)
            values = 1 - corr.clip(-1, 1)
        else:
            values = np.abs(a[:, None] - b).mean(axis=2)
        result[begin:end] = np.where(allowed, np.round(values, cfg["cost_precision_decimals"]), np.inf)
    return result


def candidates(costs, disparities, truth, cfg):
    reference = abs(disparities - truth[:, None]) <= cfg["reference_tolerance_px"]
    reference_cost = np.min(np.where(reference, costs, np.inf), axis=1)
    rank = np.where(np.isfinite(reference_cost), 1 + (costs < reference_cost[:, None]).sum(axis=1), 0)
    available = costs.copy()
    indices = np.arange(len(costs))
    alternatives = []
    pick_costs = []
    separation = cfg["candidate_separation_px"]
    for _ in range(cfg["candidate_count"]):
        best = available.argmin(axis=1)
        value = available[indices, best]
        alternatives.append(np.where(np.isfinite(value), disparities[best], -1))
        pick_costs.append(value)
        available[abs(disparities - disparities[best, None]) < separation] = np.inf
    return np.column_stack(alternatives), np.column_stack(pick_costs), rank, reference_cost


def scores(left, right, gt, points, disparities, method, cfg):
    metric, window = cfg["methods"][method]
    left_patches, right_patches = (patches(image, window, metric) for image in (left, right))
    y, x = points.T
    truth = gt[y, x]
    costs = cost_curves(left_patches, right_patches, points, disparities, -1, window, metric, cfg)
    alternatives, best_costs, raw_rank, ref_cost = candidates(costs, disparities, truth, cfg)
    prediction = alternatives[:, 0]
    has_winner = prediction > 0
    reverse_points = np.column_stack((y[has_winner], x[has_winner] - prediction[has_winner]))
    backward = cost_curves(right_patches, left_patches, reverse_points, disparities, 1, window, metric, cfg)
    reverse = np.full(len(y), -1)
    reverse[has_winner] = np.where(np.isfinite(backward.min(axis=1)), disparities[backward.argmin(axis=1)], -1)
    ranked_good = (alternatives > 0) & (abs(alternatives - truth[:, None]) <= cfg["reference_tolerance_px"])
    retained_rank = np.where(ranked_good.any(axis=1), 1 + ranked_good.argmax(axis=1), 0)
    gap = np.subtract(best_costs[:, 1], best_costs[:, 0], out=np.full(len(y), np.inf),
                      where=np.isfinite(best_costs[:, 1]))
    r = window // 2
    local_gt = sliding_window_view(gt, (window, window))[y - r, x - r]
    threshold = cfg["reference_tolerance_px"]
    is_other_surface = (abs(local_gt - truth[:, None, None]) > 2 * threshold) & np.isfinite(local_gt) & (local_gt > 0)
    hits_other_depth = has_winner & ((abs(local_gt - prediction[:, None, None]) <= threshold) & is_other_surface).any(axis=(1, 2))
    lr_pass = (reverse > 0) & (abs(prediction - reverse) <= cfg["lr_tolerance_px"])
    return costs, dict(truth=truth, winner=prediction, reverse=reverse, lr_pass=lr_pass,
                       lr_exact=(reverse > 0) & (reverse == prediction),
                       correct=has_winner & (abs(prediction - truth) <= threshold),
                       reference_rank=raw_rank, candidate_rank=retained_rank,
                       best_cost=best_costs[:, 0], reference_cost=ref_cost, alternative_gap=gap,
                       near_tie=gap <= cfg["near_tie"][metric], other_depth_in_patch=hits_other_depth,
                       **{f"candidate_{i + 1}": v for i, v in enumerate(alternatives.T)})


def evaluate(cohort, scene, inputs, rng, cfg):
    left, right, gt, limit, masks = inputs
    guard = max(win for _, win in cfg["methods"].values()) // 2
    disparities = np.arange(1, min(limit, left.shape[1] - 2 * guard))
    points, availability = sample_regions(masks, rng, cfg["sample_per_region"])
    coords = np.concatenate(list(points.values()))
    names = np.repeat(list(points), [len(point) for point in points.values()])
    assert len(coords) and len(np.unique(coords, axis=0)) == len(coords)
    y, x = coords.T
    assert ((y >= guard) & (y < left.shape[0] - guard) & (x >= guard) & (x < left.shape[1] - guard)).all()
    avail = [dict(cohort=cohort, scene=scene, region=name, available=count, sample=len(points[name]),
                  height=left.shape[0], width=left.shape[1], limit=limit) for name, count in availability.items()]
    curves, ledger = {}, []
    outputs = {}
    requested = cfg["synthetic_examples"] if cohort == "synthetic" else cfg["real_examples"] if cohort == "trainQ" else {}
    for method in cfg["methods"]:
        curve, values = scores(left, right, gt, coords, disparities, method, cfg)
        if scene in requested and method.startswith("zncc"):
            curves[method] = curve
            outputs[method] = values
        for i, (py, px, name) in enumerate(zip(y, x, names, strict=True)):
            ledger.append(dict(cohort=cohort, scene=scene, region=name, method=method, y=py, x=px,
                               **{k: values_array[i] for k, values_array in values.items()}))
    example = None
    if outputs:
        region = requested[scene]
        primary = outputs["zncc7"]
        choices = np.flatnonzero(names == region)
        if len(choices):
            wrong = ~primary["correct"] & (primary["winner"] > 0)
            priority = 4 * wrong + 2 * (wrong & primary["lr_exact"])
            trait = primary["other_depth_in_patch"] if region in {"depth_edge", "two_rows_from_edge"} else primary["near_tie"]
            priority += trait
            order = choices[priority[choices] == priority[choices].max()]
            index = order[len(order) // 2]
            methods = {name: {key: values[key][index] for key in ("winner", "reverse", "lr_pass", "reference_rank", "candidate_rank")}
                       for name, values in outputs.items()}
            example = dict(cohort=cohort, scene=scene, region=region, y=int(y[index]), x=int(x[index]),
                           truth=float(primary["truth"][index]), methods=methods, disparities=disparities,
                           curves={name: values[index] for name, values in curves.items()})
    return ledger, avail, example


def count(rows):
    results = defaultdict(int)
    for row in rows:
        raw = row["winner"] > 0
        wrong = raw and not row["correct"]
        passed_wrong = wrong and row["lr_pass"]
        ranked = 0 < row["candidate_rank"]
        results["sample"] += 1
        results["missing"] += not raw
        results["correct"] += row["correct"]
        results["wrong"] += wrong
        results["correct_pass"] += row["correct"] and row["lr_pass"]
        results["wrong_pass"] += passed_wrong
        results["wrong_exact"] += wrong and row["lr_exact"]
        results["wrong_reference_missing"] += wrong and row["reference_rank"] == 0
        results["wrong_top2"] += wrong and ranked and row["candidate_rank"] <= 2
        results["wrong_top5"] += wrong and ranked
        results["wrong_pass_top5"] += passed_wrong and ranked
        results["wrong_near_tie"] += wrong and row["near_tie"]
        results["wrong_pass_near_tie"] += passed_wrong and row["near_tie"]
        results["wrong_other_depth"] += wrong and row["other_depth_in_patch"]
        results["wrong_pass_other_depth"] += passed_wrong and row["other_depth_in_patch"]
    return dict(results)


RATIOS = {
    "correct_rate": ("correct", "sample"),
    "missing_rate": ("missing", "sample"),
    "correct_pass_rate": ("correct_pass", "sample"),
    "wrong_pass_fraction": ("wrong_pass", "wrong"),
    "exact_of_wrong_pass": ("wrong_exact", "wrong_pass"),
    "reference_missing_of_wrong": ("wrong_reference_missing", "wrong"),
    "top2_of_wrong": ("wrong_top2", "wrong"),
    "top5_of_wrong": ("wrong_top5", "wrong"),
    "top5_of_wrong_pass": ("wrong_pass_top5", "wrong_pass"),
    "near_tie_of_wrong_pass": ("wrong_pass_near_tie", "wrong_pass"),
    "other_depth_of_wrong_pass": ("wrong_pass_other_depth", "wrong_pass"),
}


def summarize(ledger):
    groups = defaultdict(list)
    for row in ledger:
        key = tuple(row[k] for k in ("cohort", "scene", "region", "method"))
        groups[key].append(row)
    scenes, cohorts = [], defaultdict(list)
    for (cohort, scene, region, method), records in sorted(groups.items()):
        counts = count(records)
        scenes.append(dict(cohort=cohort, scene=scene, region=region, method=method, **counts))
        condition = scene if cohort == "synthetic" else ""
        cohorts[cohort, condition, region, method].append(counts)
    summary = []
    for (cohort, condition, region, method), members in sorted(cohorts.items()):
        totals = {field: sum(int(r[field]) for r in members) for field in members[0]}
        metrics = {}
        for name, (numerator, denominator) in RATIOS.items():
            values = [r[numerator] / r[denominator] for r in members if r[denominator]]
            metrics[name] = float(np.mean(values)) if values else None
            metrics[f"{name}_scenes"] = len(values)
        summary.append(dict(cohort=cohort, condition=condition, region=region, method=method, scenes=len(members),
                            **totals, **metrics))
    return scenes, summary


def figure(folder, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [x for cohort in ("synthetic", "trainQ") for x in examples if x["cohort"] == cohort]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), layout="constrained")
    for ax, example in zip(axes.flat, panels):
        for method, color in (("zncc7", "#2a7974"), ("zncc5", "#a96837")):
            values = example["curves"][method]
            d = example["disparities"]
            ax.plot(d, np.where(np.isfinite(values), values, np.nan), color=color, lw=1.2, label=method)
            winner = example["methods"][method]["winner"]
            if winner > 0:
                ax.plot(winner, values[d == winner], "o", color=color, ms=5)
        truth = example["truth"]
        ax.axvspan(truth - 1, truth + 1, facecolor="#4079b5", alpha=.22, label="Reference ±1 px")
        ax.set_title(f"{example['scene'].replace('_', ' ')} at ({example['x']}, {example['y']})", fontsize=10)
        ax.set(xlabel="Disparity (px)", ylabel="Matching cost")
        ax.grid(axis="y", alpha=.2)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_axis_off()
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "example-cost-curves.png", dpi=165)
    plt.close(fig)


def main():
    photo, epipolar = document(PHOTO_SPEC)["stereo-photometry"], document(EPIPOLAR_SPEC)["stereo-epipolar"]
    inputs = [item for scene in photo["trainq_scenes"] for item in train_paths(scene)]
    inputs.extend(MOBILE / scene / name for scene in photo["mobile_scenes"]
                  for name in ("im0.png", "im1.png", "disp0.pfm", "disp1.pfm", "calib.txt"))
    dependencies = [PHOTO_SPEC, EPIPOLAR_SPEC, *(Path(sys.modules[name].__file__) for name in
                    ("stereo_photometry", "stereo_border_support", "stereo_epipolar", "stereo", "stereo_experiment", "stereo_develop"))]
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        cfg = dict(cfg, minimum_patch_variance=photo["minimum_patch_variance"])
        rng = np.random.default_rng(cfg["sample_seed"])
        ledger, availability, examples = [], [], []
        real = ((cohort, scene, real_scene(cohort, scene, photo, epipolar, cfg)) for cohort, scene in scene_names(photo))
        synthetic = (("synthetic", scene, data) for scene, data in synthetic_scenes(cfg))
        for cohort, scene, data in chain(real, synthetic):
            scene_rng = np.random.default_rng(cfg["sample_seed"]) if cohort == "synthetic" else rng
            records, support, example = evaluate(cohort, scene, data, scene_rng, cfg)
            ledger.extend(records)
            availability.extend(support)
            if example is not None:
                examples.append(example)
            print(f"{cohort} {scene}: {len(records) // len(cfg['methods'])} matched reference points", flush=True)
        scenes, summary = summarize(ledger)
        figure(folder, examples)
        curves = {}
        for i, example in enumerate(examples):
            curves[f"{i}/d"] = example.pop("disparities")
            for method, curve in example.pop("curves").items():
                curves[f"{i}/{method}"] = curve
        np.savez_compressed(folder / "example-cost-curves.npz", **curves)
        dev_core.dump(folder / "examples.json", examples)
        dev_core.csvout(folder / "point-scores.csv", ledger)
        dev_core.csvout(folder / "reference-samples.csv", availability)
        dev_core.csvout(folder / "scene-counts.csv", scenes)
        dev_core.csvout(folder / "cohort-summary.csv", summary)
        dev_core.dump(folder / "result.json", dict(protocol=cfg["protocol"], real_scenes=sum(len(photo[k]) for k in
                      ("trainq_scenes", "mobile_scenes")), rows=len(ledger), points=len(ledger) // len(cfg["methods"]),
                      settings=cfg, summary=summary))


if __name__ == "__main__":
    main()
