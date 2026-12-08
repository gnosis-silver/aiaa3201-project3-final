"""Compare small spatial residual heads on unseen scenes with direct depth support."""

from collections import defaultdict
import csv
from pathlib import Path
import sys
import warnings

from nyu_residual_audit import (
    LOCAL_SPEC, OLD_FOLD, OUTPUT, blocks, conflicts, grid, patch_tables, quantiles, read_image,
)
from pilot_io import dev_core, document, run
from protocol import DATA, DEVELOPMENT, OLD_INPUTS, calibration, cv_tables, fingerprints

import cv2
import h5py
import numpy as np


FEATURE_GROUPS = {
    "position": ("x", "y", "x2", "y2", "xy", "log_depth_times_y"),
    "local_depth": ("log_depth_std", "mean_log_depth_gradient", "signed_x_gradient", "signed_y_gradient",
                    "log_depth_minus_64px_context", "log_depth_minus_128px_context"),
    "rgb": ("luminance", "luminance_std", "saturation", "red_minus_green", "blue_minus_green",
            "mean_luminance_gradient", "luminance_minus_64px_context"),
}
METHODS = ("strict", "distance", *FEATURE_GROUPS)
REFERENCE_METHODS = ("strict", "reference_scene", "reference_patch")
COMPARISONS = (
    ("distance", "strict"), ("position", "strict"), ("local_depth", "strict"), ("rgb", "strict"),
    ("position", "distance"), ("local_depth", "position"), ("rgb", "local_depth"), ("rgb", "distance"),
)


def depth_features(depth, xy, patch_size, config):
    depth_tiles = blocks(depth, xy, patch_size)
    log_depth = np.log(depth)
    log_median = np.log(np.median(depth_tiles, axis=(1, 2)))
    knots = np.log(config["distance_knots_m"])
    center_xy = xy + (patch_size - 1) / 2
    x, y = (2 * center_xy / np.array(depth.shape[::-1]) - 1).T
    x_index, y_index = (xy + patch_size // 2).T
    grad_y, grad_x = np.gradient(log_depth)
    tiles = blocks(log_depth, xy, patch_size)
    local_mean = tiles.mean(axis=(1, 2))
    context = [local_mean - cv2.blur(log_depth, (width, width))[y_index, x_index] for width in (64, 128)]
    features = [log_median, np.maximum(log_median[:, None] - knots, 0),
                x, y, x * x, y * y, x * y, log_median * y, tiles.std(axis=(1, 2)),
                blocks(np.hypot(grad_x, grad_y), xy, patch_size).mean(axis=(1, 2)),
                blocks(grad_x, xy, patch_size).mean(axis=(1, 2)), blocks(grad_y, xy, patch_size).mean(axis=(1, 2)),
                *context]
    return np.column_stack(features)


def rgb_features(rgb, xy, patch_size):
    image = rgb.astype(np.float32) / 255
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray_tiles = blocks(gray, xy, patch_size)
    brightness = gray_tiles.mean(axis=(1, 2))
    x_index, y_index = (xy + patch_size // 2).T
    grad_y, grad_x = np.gradient(gray)
    colors = blocks(image, xy, patch_size).mean(axis=(1, 2))
    return np.column_stack((
        brightness, gray_tiles.std(axis=(1, 2)),
        blocks(np.ptp(image, axis=2), xy, patch_size).mean(axis=(1, 2)),
        colors[:, 0] - colors[:, 1], colors[:, 2] - colors[:, 1],
        blocks(np.hypot(grad_x, grad_y), xy, patch_size).mean(axis=(1, 2)),
        brightness - cv2.blur(gray, (64, 64))[y_index, x_index],
    ))


def medians(values, mask):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(np.where(mask, values, np.nan), axis=(1, 2))


def fit_heads(scene_data, config):
    x = np.concatenate([item["features"] for item in scene_data])
    target = np.concatenate([item["target"] for item in scene_data])
    weights = np.concatenate([np.full(len(item["target"]), 1 / (len(scene_data) * len(item["target"])))
                              for item in scene_data])
    assert np.isfinite(x).all() and np.isfinite(target).all() and np.isclose(weights.sum(), 1)
    mean = weights @ x
    std = np.maximum(np.sqrt(weights @ ((x - mean) ** 2)), 1e-6)
    design = np.column_stack((np.ones(len(x)), (x - mean) / std))
    names = ["log_depth", *(f"log_depth_hinge_{k:g}m" for k in config["distance_knots_m"])]
    heads = {}
    for method in METHODS[1:]:
        names.extend(FEATURE_GROUPS.get(method, ()))
        width = len(names) + 1
        features = design[:, :width]
        penalty = np.diag([0.] + [config["ridge_penalty"]] * (width - 1))
        beta = np.zeros(width)
        for _ in range(config["huber_iterations"]):
            error = np.maximum(np.abs(target - features @ beta), config["huber_delta"])
            robust = weights * config["huber_delta"] / error
            beta = np.linalg.solve(features.T @ (features * robust[:, None]) + penalty, features.T @ (robust * target))
        head = dict(features=list(names), mean=mean[:width - 1], std=std[:width - 1], beta=beta)
        if method == "distance":
            # A positive slope here also stays positive where the residual is clipped.
            head["minimum_log_depth_slope_before_gain_clipping"] = float(np.min(1 + np.cumsum(beta[1:] / head["std"])))
        heads[method] = head
    assert width == x.shape[1] + 1
    return heads


def learned_gains(heads, features, limit):
    gains = {"strict": np.zeros(len(features))}
    for method, head in heads.items():
        width = len(head["features"])
        normalized = (features[:, :width] - head["mean"]) / head["std"]
        value = head["beta"][0] + normalized @ head["beta"][1:]
        gains[method] = np.clip(value, -limit, limit)
    return gains


def gain_adjusted(tiles, gain):
    return np.clip(tiles * np.exp(gain), .001, 10.)


def fit_folds(data, training, grid_xy, patch_size, models, config):
    scene_data = {fold: [] for fold in models}
    for index, row in enumerate(training, start=1):
        rgb, prediction, _, sensor = read_image(data, row["id"])
        views = []
        for xy in grid_xy:
            direct = blocks(sensor, xy, patch_size)
            mask = dev_core.valid_gt(direct)
            ref, span = quantiles(direct, mask)
            selected = ((mask.mean(axis=(1, 2)) >= config["training_raw_support_fraction"])
                        & (span <= config["training_raw_quantile_span"]))
            selected_xy, mask = xy[selected], mask[selected]
            if len(selected_xy):
                views.append((selected_xy, mask, ref[selected], rgb_features(rgb, selected_xy, patch_size)))
        for fold, model in models.items():
            if fold == row["fold"] or not views:
                continue
            strict = calibration.apply(prediction, model["risk_strict"], rgb)
            features, targets = [], []
            for xy, mask, reference, color in views:
                features.append(np.column_stack((depth_features(strict, xy, patch_size, config), color)))
                estimate = medians(blocks(strict, xy, patch_size), mask)
                targets.append(np.log(reference / estimate))
            scene_data[fold].append(dict(id=row["id"], features=np.concatenate(features), target=np.concatenate(targets)))
        if index % 20 == 0:
            print(f"Prepared fitting patches from {index} of {len(training)} scene groups", flush=True)
    return {fold: dict(scenes=[item["id"] for item in items], patches=sum(len(item["target"]) for item in items),
                       heads=fit_heads(items, config)) for fold, items in scene_data.items()}


def reference_control(tiles, direct, mask, eligible, xy, limit):
    # Neither gain uses a scored sensor pixel. Swap checkerboard halves to score all observed pixels once.
    n = tiles.shape[1]
    parity = (xy.sum(axis=1)[:, None, None] + np.add.outer(np.arange(n), np.arange(n))) % 2
    log_ratio = np.log(np.where(mask, direct, 1.) / tiles)
    errors = {method: np.zeros_like(tiles, dtype=np.float64) for method in REFERENCE_METHODS}
    covered = np.zeros_like(mask)
    for half in (0, 1):
        fit = mask & (parity == half)
        test = mask & (parity != half) & fit.any(axis=(1, 2))[:, None, None]
        assert not (fit & test).any() and not (test & covered).any()
        overall = np.clip(np.median(log_ratio[fit]), -limit, limit)
        local = np.clip(np.nan_to_num(medians(log_ratio, fit)), -limit, limit)
        for method, shift in zip(REFERENCE_METHODS, (0., overall, local[:, None, None]), strict=True):
            estimate = gain_adjusted(tiles, shift)
            errors[method][test] = np.abs(estimate[test] / direct[test] - 1)
        covered |= test
    flat = covered & eligible[:, None, None]
    return [dict(method=method, score_pixels=int(covered.sum()), flat_pixels=int(flat.sum()),
                 direct_absrel=float(error[covered].mean()), flat_pixel_absrel=float(error[flat].mean()) if flat.any() else None)
            for method, error in errors.items()]


def score_phase(row, phase, xy, rgb, raw, strict, filled, sensor, heads, audit, config):
    size, threshold = audit["patch_size"], audit["error_thresholds"][0]
    table, _, _, _ = patch_tables((raw, strict), filled, sensor, xy, audit)
    baseline, ref, selected = table["strict", "raw_confirmed"]
    direct = blocks(sensor, xy, size)
    mask = dev_core.valid_gt(direct) & dev_core.valid_gt(blocks(filled, xy, size))
    eligible_pixel = mask & selected[:, None, None]
    tiles = blocks(strict, xy, size)
    features = np.column_stack((depth_features(strict, xy, size, config), rgb_features(rgb, xy, size)))
    near, far, inverted, _, _ = conflicts(baseline, ref, selected, audit, threshold)
    base_error = np.abs(baseline / ref - 1)
    ident = {key: row[key] for key in ("id", "scene", "fold")} | {"phase": phase}
    scenes, pairs = [], []
    details = dict(xy=xy, selected=selected, reference=ref, near=near, far=far, inverted=inverted)
    for method, gain in learned_gains(heads, features, config["log_clip"]).items():
        estimate = gain_adjusted(tiles, gain[:, None, None])
        center = baseline if method == "strict" else medians(estimate, mask)
        details[f"median_{method}"] = center
        details[f"log_gain_{method}"] = gain
        error = np.abs(center / ref - 1)
        scenes.append(dict(**ident, method=method, patches=int(selected.sum()), direct_pixels=int(mask.sum()),
                           flat_pixels=int(eligible_pixel.sum()),
                           patch_absrel=float(np.mean(error[selected])) if selected.any() else None,
                           direct_absrel=float(np.abs(estimate[mask] / direct[mask] - 1).mean()),
                           flat_pixel_absrel=float(np.abs(estimate[eligible_pixel] / direct[eligible_pixel] - 1).mean())
                           if eligible_pixel.any() else None,
                           damaged_patches=int(np.sum((error[selected] - base_error[selected]) > config["harm_threshold_absrel"])),
                           bounded_patches=int(np.count_nonzero(np.abs(gain[selected]) >= config["log_clip"]))))
        for name, active in (("opposite", np.ones(len(near), dtype=bool)), ("inverted", inverted)):
            if not active.any():
                continue
            n, f = near[active], far[active]
            pairs.append(dict(**ident, method=method, pair_set=name, pairs=len(n),
                              absrel=float(np.mean((error[n] + error[f]) / 2)),
                              good_order=float(np.mean(center[n] < center[f])),
                              both_improved=float(np.mean((error[n] < base_error[n]) & (error[f] < base_error[f]))),
                              both_below_threshold=float(np.mean((error[n] < threshold) & (error[f] < threshold)))))
    controls = [dict(**ident, **entry) for entry in reference_control(tiles, direct, mask, selected, xy, config["log_clip"])]
    return scenes, pairs, controls, details


def summaries(rows, comparisons, metrics, config):
    by_method = defaultdict(dict)
    for row in rows:
        by_method[row["method"]][row["id"]] = row
    assert all(by_method[method].keys() == by_method[control].keys() for method, control in comparisons)
    rng = np.random.default_rng(config["bootstrap_seed"])
    results = {}
    for metric in metrics:
        values = {method: np.array([rows[i][metric] for i in sorted(rows)], dtype=np.float64)
                  for method, rows in by_method.items()}
        first = next(iter(values.values()))
        present = np.isfinite(first)
        assert all(np.array_equal(np.isfinite(v), present) for v in values.values())
        values = {method: v[present] for method, v in values.items()}
        count = int(present.sum())
        if not count:
            continue
        indices = rng.integers(0, count, size=(config["bootstrap_repetitions"], count))
        differences = {}
        for method, control in comparisons:
            change = values[method] - values[control]
            differences[f"{method}_minus_{control}"] = dict(
                mean=float(change.mean()), CI95=np.quantile(change[indices].mean(axis=1), [.025, .975]),
                improved=int((change < 0).sum()), worsened=int((change > 0).sum()),
                worsened_over_2pp=int((change > config["harm_threshold_absrel"]).sum()),
            )
        results[metric] = dict(scenes=count, mean={method: float(v.mean()) for method, v in values.items()},
                               differences=differences)
    return results


def plot(path, result):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1), constrained_layout=True)
    methods = METHODS[1:]
    for phase, offset in ((0, -.10), (1, .10)):
        stats = result["phases"][phase]
        for axis, metric in zip(axes[:2], ("patch_absrel", "direct_absrel"), strict=True):
            changes = [stats["learned"][metric]["differences"][f"{method}_minus_strict"] for method in methods]
            mean = np.array([item["mean"] for item in changes])
            bounds = np.array([item["CI95"] for item in changes]).T
            axis.errorbar(100 * mean, np.arange(len(methods)) + offset,
                          xerr=100 * np.abs(bounds - mean), fmt="o", capsize=3, label=f"Grid {phase + 1}")
        means = stats["sensor_control"]["flat_pixel_absrel"]["mean"]
        axes[2].plot(np.arange(len(means)), [100 * means[k] for k in REFERENCE_METHODS], "o-", label=f"Grid {phase + 1}")
    for axis, title in zip(axes[:2], ("Sensor-supported patch medians", "All direct pixels on grid"), strict=True):
        axis.axvline(0, lw=1, color="#777")
        axis.set(title=title, xlabel="AbsRel change vs. existing map (pp)",
                 yticks=np.arange(len(methods)), yticklabels=("Depth only", "Add position", "Add depth context", "Add RGB"))
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=.2)
    axes[2].set(title="Fit on complementary sensor pixels", ylabel="Held-out pixel AbsRel (%)",
                xticks=np.arange(len(REFERENCE_METHODS)),
                xticklabels=("Existing", "One gain\nper scene", "One gain\nper patch"))
    axes[0].legend(frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    spec = document(LOCAL_SPEC)
    audit, config = spec["nyu-residual-audit"], spec["nyu-residual-fit"]
    assert config["counterpart_ratio"] == audit["predicted_ratio_max"]
    audit_dir = OUTPUT / f"nyu-residual-audit-{config['audit_attempt']:03d}"
    roster, scene_counts = audit_dir / "roster.json", audit_dir / "scene-counts.csv"
    receipt_path = audit_dir / "run.json"
    receipt = document(receipt_path)
    assert receipt["status"] == "completed"
    assert all(receipt["output_sha256"][key] == value for key, value in fingerprints([roster, scene_counts]).items())
    members = document(roster)
    training = [row for row in members if row["role"] == "prior-fit-pool"]
    scoring = [row for row in members if row["role"] == "audit-and-score"]
    ids, groups, folds, models, _ = cv_tables()
    models = {fold: models[str(fold)] for fold in sorted(set(folds.values()))}
    assert len(training) == config["fit_scene_pool"] and len(scoring) == audit["evaluation_scenes"]
    assert len(ids) == len(folds) == len(groups)
    assert len({row["scene"] for row in members}) == len(members)
    assert all((row["scene"], row["fold"]) == (groups[row["id"]], folds[row["id"]]) for row in members)
    assert set(models) == {row["fold"] for row in scoring}
    cache = [DEVELOPMENT / "raw_predictions" / f"{row['id']:04}.npy" for row in members]
    inputs = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, OLD_FOLD / "outer_models.json", OLD_FOLD / "risk_strict.csv",
              receipt_path, roster, scene_counts, *cache]
    sources = [Path(sys.modules[name].__file__) for name in
               ("nyu_residual_audit", "protocol", "calibration_models", "camera_overlap", "dev_core", "evaluate_nyu")]
    sources.append(Path(dev_core.legacy.__file__))
    with scene_counts.open(encoding="utf-8", newline="") as file:
        reference_counts = {(int(r["id"]), int(r["phase"])): (int(r["eligible_patches"]), int(r["pairs"]), int(r["inverted_pairs"]))
                            for r in csv.DictReader(file) if r["method"] == "strict" and r["domain"] == "raw_confirmed"
                            and float(r["threshold"]) == audit["error_thresholds"][0]}
    grid_xy = [grid(start, audit["patch_size"])[0] for start in audit["origins_xy"]]
    with run("nyu-residual-fit", Path(__file__), inputs, sources, LOCAL_SPEC) as (folder, config):
        scores, pairs, controls, details = [], [], [], {}
        with h5py.File(DATA, "r") as data:
            fitted = fit_folds(data, training, grid_xy, audit["patch_size"], models, config)
            for fold, entry in fitted.items():
                assert set(entry["scenes"]) <= {row["id"] for row in training if row["fold"] != fold}
            dev_core.dump(folder / "heads.json", fitted)
            print("Fitted the four feature sets separately for each held-out fold", flush=True)
            for index, row in enumerate(scoring, start=1):
                rgb, raw, filled, sensor = read_image(data, row["id"])
                fold = row["fold"]
                strict = calibration.apply(raw, models[fold]["risk_strict"], rgb)
                for phase, xy in enumerate(grid_xy):
                    scene_rows, pair_rows, control_rows, arrays = score_phase(
                        row, phase, xy, rgb, raw, strict, filled, sensor, fitted[fold]["heads"], audit, config)
                    assert reference_counts[row["id"], phase] == (
                        int(arrays["selected"].sum()), len(arrays["near"]), int(arrays["inverted"].sum()))
                    scores.extend(scene_rows)
                    pairs.extend(pair_rows)
                    controls.extend(control_rows)
                    details.update({f"{row['id']}_{phase}_{name}": value for name, value in arrays.items()})
                if index % 20 == 0:
                    print(f"Scored {index} of {len(scoring)} held-out scenes", flush=True)
        for name, rows in (("per-scene", scores), ("pairs-by-scene", pairs), ("sensor-control", controls)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        np.savez_compressed(folder / "patch-scores.npz", **details)
        phases = []
        for phase in range(len(grid_xy)):
            learned, paired, anchored = ([row for row in table if row["phase"] == phase] for table in (scores, pairs, controls))
            pair_out = {}
            for key in ("opposite", "inverted"):
                subset = [row for row in paired if row["pair_set"] == key]
                if subset:
                    pair_out[key] = summaries(subset, COMPARISONS, ("absrel", "good_order", "both_improved", "both_below_threshold"), config)
            diag = {method: dict(damaged_patches=sum(row["damaged_patches"] for row in learned if row["method"] == method),
                                 bounded_patches=sum(row["bounded_patches"] for row in learned if row["method"] == method))
                    for method in METHODS}
            phases.append(dict(
                learned=summaries(learned, COMPARISONS, ("patch_absrel", "direct_absrel", "flat_pixel_absrel"), config),
                pairs=pair_out, patch_counts=diag,
                sensor_control=summaries(anchored, (("reference_patch", "reference_scene"), ("reference_patch", "strict"),
                                                     ("reference_scene", "strict")), ("direct_absrel", "flat_pixel_absrel"), config),
            ))
        result = dict(evaluation_scenes=len(scoring), phases=phases, audit_attempt=config["audit_attempt"],
                      fit_scenes_by_fold={fold: len(entry["scenes"]) for fold, entry in fitted.items()},
                      matching_audit_scene_grids=len(reference_counts),
                      effect_direction="Method minus control. Scene bootstrap conditions on the fitted heads.",
                      score_scope="Development scenes only. The paired direct sensor grid is the same for every learned output. "
                                  "Both grid origins overlap and are separate sensitivity checks. The sensor control is privileged.")
        plot(folder / "residual-heads.png", result)
        dev_core.dump(folder / "result.json", result)


if __name__ == "__main__":
    main()
