"""Separate two-parameter capacity from prediction on held-out NYU scenes."""
from __future__ import annotations

import csv

import numpy as np
from scipy.optimize import minimize

from nyu_experiments import plane_measure
from protocol import CI, OLD, OUTPUT, ROOT, SEED, calibration, cv_tables, dev_core, document, event, mean_by

TARGET_PIXELS = 1536
GRID_PIXELS = 4096
HALF_MIN_SLOPE = .15


def depth_features(depth):
    image = depth[CI]
    tiles = [block for stripe in np.array_split(image, 3, axis=0)
             for block in np.array_split(stripe, 2, axis=1)]
    log_quantiles = np.log(np.stack([np.quantile(tile, (.25, .50, .75)) for tile in tiles], axis=1))
    centered = log_quantiles[1] - np.log(np.median(image))
    return np.r_[calibration.features(depth)[:12], centered, log_quantiles[2] - log_quantiles[0]]


def bounds(model):
    hard = float(model["coefficient_shrink"]) * model["half"][0]
    base = model["base"]
    assert model["mid"] == [0., 0.] and model["half"][0] == model["half"][1]
    wide = .25
    while calibration.monotone_bound(base, wide) < HALF_MIN_SLOPE:
        wide *= .95
    assert wide > hard and calibration.monotone_bound(base, wide) >= HALF_MIN_SLOPE - 1e-8
    return hard, wide


def make_grid(bound):
    points = np.linspace(-bound, bound, 13)
    return np.stack(np.meshgrid(points, points), axis=-1).reshape(-1, 2)


def choose_coefficients(base, basis, g, current, prior, sample, limits):
    sample_basis = basis[:, sample].astype(np.float64)
    sample_base = base[sample]
    sample_truth = g[sample]
    inverse = 1. / g
    results = {}
    previous = [current, prior]
    for label, limit in zip(("bounded", "wider"), limits, strict=True):
        grid = np.vstack((make_grid(limit), previous))
        pred = np.clip(sample_base + grid @ sample_basis, .001, 10.)
        losses = np.mean(np.abs(pred - sample_truth) / sample_truth, axis=1)
        shortlist = np.argsort(losses)[:4]
        domain = [(-limit, limit)] * 2

        def loss_fn(coeff):
            q = sample_base + coeff @ sample_basis
            error = np.clip(q, .001, 10.) - sample_truth
            term = np.hypot(error / sample_truth, .0002)
            derivative = (error / np.square(sample_truth) / term) * (q > .001) * (q < 10.)
            return float(term.mean()), (sample_basis @ derivative) / len(sample_truth)

        fit = minimize(loss_fn, grid[shortlist[0]], jac=True, bounds=domain,
                       method="L-BFGS-B", options={"gtol": 1e-6, "ftol": 1e-10, "maxiter": 45})
        candidates = np.vstack((grid[shortlist], previous, fit.x))
        true_loss = np.mean(np.abs(np.clip(base + candidates @ basis, .001, 10.) - g) * inverse, axis=1)
        best = candidates[np.argmin(true_loss)]
        # Check one-coordinate intervals on the full scoring mask. This is a
        # slice through the optimum, so coupling can only make the region larger.
        span = []
        if label == "bounded":
            best_loss = float(true_loss.min())
            for axis in (0, 1):
                one_axis = np.tile(best, (13, 1))
                one_axis[:, axis] = np.linspace(-limit, limit, 13)
                nearby = [best[axis]]
                for setting in one_axis:
                    p = np.clip(base + setting[0] * basis[0] + setting[1] * basis[1], .001, 10.)
                    if float(np.mean(np.abs(p - g) * inverse)) <= best_loss + .002:
                        nearby.append(setting[axis])
                span.append(float(np.ptp(nearby)))
        results[label] = (best, float(true_loss.min()), span)
        previous.append(best)
    assert results["wider"][1] <= results["bounded"][1] + 1e-10
    return results


def fit_models(samples, folds, chosen):
    calibration.FEATURE_SETS["regional"] = list(range(samples["x"].shape[1]))
    spec = {}
    for fold in sorted(set(folds)):
        outer = chosen[str(fold)]["risk_strict"]
        limits = bounds(outer)
        train = folds != fold
        p, gt, x = (samples[k][train] for k in ("p", "gt", "x"))
        base = calibration.curve_raw(p, outer["base"])
        n, f = calibration.bases(p, outer["base"])
        ctx = calibration.context(p, gt, base, x, np.flatnonzero(train))
        spec[fold] = {}
        for name, limit in zip(("bounded", "wider"), limits, strict=True):
            ratio = limit / calibration.FAMILY_BOUNDS["joint"][1][0]
            ctx.update(near_basis=n * ratio, far_basis=f * ratio)
            for family in (None, "layout", "regional"):
                model, info = calibration.fit(ctx, "joint", family,
                                              regularization=.001, harm_weight=.75, maxiter=160)
                if family is None:
                    model["coefficients"] = (np.asarray(model["coefficients"]) * ratio).tolist()
                else:
                    model["half"] = (np.asarray(model["half"]) * ratio).tolist()
                assert np.isfinite(info["objective"]) and info["objective"] <= info["initial_objective"] + 1e-8
                tag = f"{family or 'common'}_{name}"
                spec[fold][tag] = dict(model=model, optimizer=info)
        event("calibration_training", fold=int(fold), trained=int(train.sum()), test=int((~train).sum()))
    return spec


def evaluate(path, args):
    ids, groups, fold_of, models, old = cv_tables()
    folds = np.asarray([fold_of[i] for i in ids])
    previous = ROOT / "outputs/part3/directions-20261118/oracle-001/per_image.csv"
    with previous.open(newline="", encoding="utf-8") as stream:
        prior = {int(row["id"]): np.array([float(row["near_coefficient"]), float(row["far_coefficient"])])
                 for row in csv.DictReader(stream)}
    selected = document(OUTPUT / "prepare-002/samples.json")
    screen = document(OUTPUT / "plane-audit-001/rgb_review.json")
    rejected = {int(key) for key in screen["excluded"]}
    plane_boxes = {row["id"]: row["box"] for row in selected["plane_expansion"]
                   if row["category"] == "slanted" and row["id"] not in rejected}

    rng = np.random.default_rng(SEED + 112)
    samples = dict(p=[], gt=[], x=[])
    for image_id, _, gt, depth in dev_core.nyu_rows(ids):
        mask = dev_core.valid_gt(gt[CI])
        n = int(mask.sum())
        sample = rng.choice(n, TARGET_PIXELS, replace=n < TARGET_PIXELS)
        samples["p"].append(depth[CI][mask][sample])
        samples["gt"].append(gt[CI][mask][sample])
        samples["x"].append(depth_features(depth))
    samples = {key: np.stack(value) for key, value in samples.items()}
    fitted = fit_models(samples, folds, models)
    dev_core.dump(path / "fitted_models.json", fitted)

    rows, oracle, planes = [], [], []
    for i, (image_id, _, gt, depth) in enumerate(dev_core.nyu_rows(ids)):
        fold = int(folds[i])
        cfg = models[str(fold)]["risk_strict"]
        limit = bounds(cfg)
        reference = gt[CI]
        valid = dev_core.valid_gt(reference)
        p, g = depth[CI][valid], reference[valid].astype(np.float64)
        curve = calibration.curve_raw(p, cfg["base"]).astype(np.float64)
        basis = np.stack(calibration.bases(p, cfg["base"])).astype(np.float64)
        current = calibration.coefficient(cfg, samples["x"][i])
        sample = rng.choice(len(g), min(GRID_PIXELS, len(g)), replace=False)
        checks = choose_coefficients(curve, basis, g, current, prior[image_id], sample, limit)
        oracle.append(dict(id=image_id, scene=groups[image_id], fold=fold, bounded_limit=limit[0], wider_limit=limit[1],
                           min_wider_slope=calibration.monotone_bound(cfg["base"], limit[1]),
                           bounded_absrel=checks["bounded"][1], wider_absrel=checks["wider"][1],
                           near_span_within_point002=checks["bounded"][2][0],
                           far_span_within_point002=checks["bounded"][2][1],
                           near_bounded=checks["bounded"][0][0], far_bounded=checks["bounded"][0][1]))
        coefficients = {tag: calibration.coefficient(info["model"], samples["x"][i])
                        for tag, info in fitted[fold].items()}
        coefficients.update(strict=current, oracle_bounded=checks["bounded"][0], oracle_wider=checks["wider"][0])
        current_array = curve + current[0] * basis[0] + current[1] * basis[1]
        current_loss = float(np.mean(np.abs(np.clip(current_array, .001, 10.) - g) / g))
        assert abs(current_loss - float(old[image_id]["AbsRel"])) < 2e-7
        methods = {"raw": p, **{name: curve + c[0] * basis[0] + c[1] * basis[1]
                                 for name, c in coefficients.items()}}
        far = g >= 4.
        for name, predict in methods.items():
            error = np.abs(np.clip(predict, .001, 10.) - g) / g
            loss = float(error.mean())
            rows.append(dict(id=image_id, scene=groups[image_id], fold=fold, method=name, AbsRel=loss,
                             far_AbsRel=float(error[far].mean()) if far.any() else None,
                             delta_from_strict=loss-current_loss))
        if image_id in plane_boxes:
            d = calibration.curve_raw(depth, cfg["base"])
            n, f = calibration.bases(depth, cfg["base"])
            for name, c in coefficients.items():
                if name.startswith("oracle"):
                    continue
                q = d + c[0] * n + c[1] * f
                planes.append(dict(id=image_id, method=name, **plane_measure(q, gt, plane_boxes[image_id])))
        if (i + 1) % 100 == 0 or i + 1 == len(ids):
            event("calibration_images", done=i+1, total=len(ids))

    dev_core.csvout(path / "per_image.csv", rows)
    dev_core.csvout(path / "oracle_range.csv", oracle)
    dev_core.csvout(path / "planes.csv", planes)
    summary = mean_by(rows, "method", ["AbsRel", "far_AbsRel", "delta_from_strict"])
    for name, values in summary.items():
        changes = np.asarray([r["delta_from_strict"] for r in rows if r["method"] == name])
        values.update(beats_strict=int(np.count_nonzero(changes < -1e-7)),
                      exceeds_strict_by_point02=int(np.count_nonzero(changes > .02)),
                      p95_delta_vs_strict=float(np.quantile(changes, .95)))
    valid_alternatives = [r for r in rows if not r["method"].startswith("oracle")]
    return dict(
        images=len(ids), holds_out_original_scene_folds=True, methods=summary,
        by_fold={fold: mean_by([r for r in valid_alternatives if r["fold"] == fold], "method", ["AbsRel", "far_AbsRel"])
                 for fold in sorted(set(folds))},
        training_convergence={fold: {name: info["optimizer"]["success"] for name, info in options.items()}
                              for fold, options in fitted.items()},
        near_flat_slice_median=float(np.median([r["near_span_within_point002"] for r in oracle])),
        far_flat_slice_median=float(np.median([r["far_span_within_point002"] for r in oracle])),
        wider_improves_oracle_by_point01=sum(r["bounded_absrel"]-r["wider_absrel"] > .01 for r in oracle),
        range_by_fold={fold: bounds(models[str(fold)]["risk_strict"]) for fold in sorted(set(folds))},
        plane_regions=len(plane_boxes), plane_results=mean_by(planes, "method", ["curvature", "intrinsic_curvature", "patch_AbsRel"]),
        oracle_fit="Sampled grid and bounded refinement; nested candidates evaluated on all valid pixels. The fitted losses are attainable retrospective scores, not exact optima or a deployable method.",
        stable_scope="Original 5 held-out NYU development folds. No additional model inference for the feature comparison.",
    )
