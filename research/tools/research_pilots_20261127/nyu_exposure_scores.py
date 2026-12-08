"""Define controlled RGB exposures and score fixed NYUv2 geometry under them."""

from collections import defaultdict

import numpy as np

from pilot_io import dev_core
from protocol import CI
from nyu_precision_resolution import boundary_scores, geometry_change, reference_edges


AUTO = ("original", "dark", "bright_clip", "dark_recovered", "bright_recovered", "original_blind", "dark_blind", "bright_blind")
FIXED = ("original", "dark", "bright_clip")
CONDITIONS = (*AUTO, *(f"fixed_{key}" for key in FIXED))
METHODS = ("raw", "strict003")
AREAS = ("course", "direct", "near", "middle", "far", "clip_area", "outside_clip_area")
RECOVERY_PAIRS = (("original", "bright_clip"), ("original", "bright_recovered"),
                  ("bright_clip", "bright_recovered"), ("bright_clip", "bright_blind"),
                  ("fixed_original", "fixed_bright_clip"))
LUMA = np.array([.2126, .7152, .0722])


def srgb_table():
    x = np.arange(256, dtype=np.float64) / 255
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


LINEAR = srgb_table()


def encode(linear):
    x = np.clip(linear, 0., 1.)
    rgb = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    return np.rint(255 * rgb).astype(np.uint8)


def brightness(rgb):
    return float(np.median(np.einsum("...c,c->...", LINEAR[rgb], LUMA)))


def exposure_views(rgb, target, cfg):
    x = LINEAR[rgb]
    dark_gain, bright_gain = cfg["gain_down"], cfg["gain_up"]
    original = {"original": rgb, "dark": encode(x * dark_gain), "bright_clip": encode(x * bright_gain)}
    restored = {"dark_recovered": encode(LINEAR[original["dark"]] / dark_gain),
                "bright_recovered": encode(LINEAR[original["bright_clip"]] / bright_gain)}
    gains = {key: float(np.clip(target / max(1e-6, brightness(image)), *cfg["blind_gain_range"]))
             for key, image in original.items()}
    blind = {key: encode(LINEAR[image] * gains[key]) for key, image in original.items()}
    output = {**original, **restored, "original_blind": blind["original"], "dark_blind": blind["dark"],
              "bright_blind": blind["bright_clip"]}
    assert tuple(output) == AUTO and np.array_equal(encode(x), rgb)
    affected = np.any(x * bright_gain > 1, axis=-1)
    bright_delta = np.max(np.abs(restored["bright_recovered"].astype(np.int16) - rgb.astype(np.int16)), axis=-1)
    dark_delta = np.abs(restored["dark_recovered"].astype(np.int16) - rgb.astype(np.int16))
    assert dark_delta.max() <= 1 and np.max(bright_delta[~affected], initial=0) <= 1
    photo = dict(clip_fraction=float(affected[CI].mean()), dark_restore_rgb_mae=float(dark_delta[CI].mean()),
                 bright_restore_rgb_max_outside_clip=int(np.max(bright_delta[CI][~affected[CI]], initial=0)),
                 bright_restore_changed_outside_clip=int((bright_delta[CI][~affected[CI]] > 0).sum()),
                 original_luminance=brightness(rgb), **{f"blind_gain_{key}": gain for key, gain in gains.items()})
    return output, affected, photo


def regions(filled, sensor, affected):
    course, direct = dev_core.valid_gt(filled), dev_core.valid_gt(sensor)
    return {"course": (filled, course), "direct": (sensor, direct), "near": (sensor, direct & (sensor < 2.)),
            "middle": (sensor, direct & (sensor >= 2.) & (sensor < 4.)), "far": (sensor, direct & (sensor >= 4.)),
            "clip_area": (sensor, direct & affected), "outside_clip_area": (sensor, direct & ~affected)}


def measure(prediction, masks, minimum):
    scores = {}
    for label, (reference, keep) in masks.items():
        total = int(keep.sum())
        n = total if total >= minimum else 0
        scores[f"{label}_pixels"] = total
        if not n:
            scores.update({f"{label}_{metric}": None for metric in ("absrel", "signed", "rmse", "delta1")})
            continue
        ref = reference[keep].astype(np.float64)
        z = prediction[keep].astype(np.float64)
        residual = (z - ref) / ref
        scores.update({f"{label}_absrel": float(np.mean(np.abs(residual))), f"{label}_signed": float(residual.mean()),
                       f"{label}_rmse": float(np.sqrt(np.mean((z - ref) ** 2))),
                       f"{label}_delta1": float((np.maximum(ref / z, z / ref) < 1.25).mean())})
    return scores


def image_scores(case, estimates, filled, sensor, affected, cameras, cfg):
    masks = regions(filled, sensor, affected)
    valid, targets, backed, band = reference_edges(filled, sensor, cfg)
    scores, changes = [], []
    for method in METHODS:
        predictions = {key: np.clip(estimate[method], .001, 10) for key, estimate in estimates.items()}
        for condition, pred in predictions.items():
            row = dict(**case, method=method, condition=condition)
            edges = boundary_scores(pred, targets, backed, valid, cfg)
            recall = (edges["found_sensor_confirmed_edges"] / edges["sensor_confirmed_edges"]
                      if edges["sensor_confirmed_edges"] >= cfg["minimum_confirmed_edges"] else None)
            scores.append(dict(**row, **measure(pred, masks, cfg["minimum_region_pixels"]), **edges, confirmed_recall=recall))
            base_name = "fixed_original" if condition.startswith("fixed_") else "original"
            if condition == base_name:
                continue
            base = predictions[base_name]
            change = geometry_change(base, pred, valid, band)
            outside = masks["outside_clip_area"][1]
            onset = np.log(pred[outside].astype(np.float64)) - np.log(base[outside].astype(np.float64))
            if condition in cameras:
                focal = np.sqrt(np.prod(cameras[condition].diagonal()[:2].astype(float)))
                original_focal = np.sqrt(np.prod(cameras["original"].diagonal()[:2].astype(float)))
                focal_log = float(np.log(focal / original_focal))
            else:
                focal_log = None
            changes.append(dict(**row, baseline=base_name, **change, focal_change_log=focal_log,
                                outside_clip_log_mse=float(np.mean(onset ** 2)) if len(onset) >= cfg["minimum_region_pixels"] else None))
    return scores, changes


def average(rows, name):
    values = [row[name] for row in rows if row[name] is not None]
    return float(np.mean(values)) if values else None


def recovery_contrasts(grouped, cfg):
    rng = np.random.default_rng(cfg["inference_seed"] + 1)
    comparisons = []
    for method in METHODS:
        for baseline, condition in RECOVERY_PAIRS:
            before, after = (grouped[method, key] for key in (baseline, condition))
            assert [r["image_id"] for r in before] == [r["image_id"] for r in after]
            for metric in ("course_absrel", "confirmed_recall"):
                values = np.array([b[metric] - a[metric] for a, b in zip(before, after, strict=True)
                                   if a[metric] is not None and b[metric] is not None])
                samples = rng.integers(len(values), size=(cfg["bootstrap_repetitions"], len(values)))
                low, high = np.quantile(values[samples].mean(axis=1), [.025, .975])
                comparisons.append(dict(method=method, baseline=baseline, condition=condition, metric=metric,
                                        scenes=len(values), delta=values.mean(), ci_low=low, ci_high=high))
    return comparisons


def summaries(scores, changes, photo, cfg):
    grouped = defaultdict(list)
    by_change = defaultdict(list)
    for row in scores:
        grouped[row["method"], row["condition"]].append(row)
    for row in changes:
        by_change[row["method"], row["condition"]].append(row)
    rng = np.random.default_rng(cfg["inference_seed"])
    report, comparisons, interactions = [], [], []
    metrics = [f"{area}_{score}" for area in AREAS for score in ("absrel", "signed", "rmse", "delta1")]
    for method in METHODS:
        for condition in CONDITIONS:
            rows = grouped[method, condition]
            row = dict(method=method, condition=condition, scenes=len(rows), **{key: average(rows, key) for key in metrics},
                       **{f"{area}_scenes": sum(r[f"{area}_absrel"] is not None for r in rows) for area in AREAS},
                       confirmed_recall=average(rows, "confirmed_recall"),
                       confirmed_edge_scenes=sum(r["confirmed_recall"] is not None for r in rows),
                       precision=sum(r["correct_predicted_edges"] for r in rows) / sum(r["predicted_edges"] for r in rows))
            report.append(row)
            compared = by_change[method, condition]
            if not compared:
                continue
            baseline = compared[0]["baseline"]
            before = grouped[method, baseline]
            assert [r["image_id"] for r in rows] == [r["image_id"] for r in before]
            delta = np.asarray([r["course_absrel"] - s["course_absrel"] for r, s in zip(rows, before, strict=True)])
            boot = rng.integers(len(rows), size=(cfg["bootstrap_repetitions"], len(rows)))
            lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
            comparison = dict(method=method, condition=condition, baseline=baseline, delta_absrel=float(delta.mean()),
                              ci_low=float(lo), ci_high=float(hi), worse_scenes=int((delta > 0).sum()),
                              better_scenes=int((delta < 0).sum()), median_scale_pct=100 * float(np.median(np.expm1([r["scale_log"] for r in compared]))))
            for target, key in (("rms_log_change", "total_log_mse"), ("rms_log_after_scale", "residual_log_mse"),
                                ("rms_log_outside_clip", "outside_clip_log_mse")):
                value = average(compared, key)
                comparison[target] = float(np.sqrt(value)) if value is not None else None
            focal = [r["focal_change_log"] for r in compared if r["focal_change_log"] is not None]
            comparison["median_focal_pct"] = 100 * float(np.median(np.expm1(focal))) if focal else None
            comparisons.append(comparison)
    for condition in (*AUTO[1:], *(f"fixed_{key}" for key in FIXED[1:])):
        baseline = "fixed_original" if condition.startswith("fixed_") else "original"
        raw_a, raw_b = grouped["raw", condition], grouped["raw", baseline]
        strict_a, strict_b = grouped["strict003", condition], grouped["strict003", baseline]
        values = []
        for a, b, c, d in zip(strict_a, strict_b, raw_a, raw_b, strict=True):
            assert len({r["image_id"] for r in (a, b, c, d)}) == 1
            values.append(a["course_absrel"] - b["course_absrel"] - c["course_absrel"] + d["course_absrel"])
        paired = np.asarray(values)
        boot = rng.integers(len(values), size=(cfg["bootstrap_repetitions"], len(values)))
        lo, hi = np.quantile(paired[boot].mean(axis=1), [.025, .975])
        interactions.append(dict(condition=condition, baseline=baseline, delta_of_deltas=float(paired.mean()), ci_low=float(lo), ci_high=float(hi)))
    clipping = [row["clip_fraction"] for row in photo]
    return dict(summary=report, comparisons=comparisons, correction_interactions=interactions,
                recovery_pairs=recovery_contrasts(grouped, cfg),
                clip_fraction_p10_median_p90=np.quantile(clipping, [.1, .5, .9]).tolist())
