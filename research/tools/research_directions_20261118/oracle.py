"""Measure the best possible per-image monotone mapping under the AbsRel loss."""

from __future__ import annotations

from heapq import heappop, heappush, heapreplace

import numpy as np
from scipy.optimize import linprog, minimize

from protocol import CI, SEED, calibration, cv_tables, dev_core, event, mean_by

MIN_DEPTH, MAX_DEPTH = .001, 10.


def relative_isotonic(prediction, truth):
    """Weighted L1 isotonic fit with equal predictions constrained to tie.

    Keep the slope jumps of the optimal prefix cost as a max heap. Each
    observation contributes a jump of 2 / truth at its reference value. Taking
    the prefix minimum removes the corresponding positive terminal slope.
    """
    order = np.argsort(prediction, kind="stable")
    ordered = prediction[order]
    stops = np.r_[1 + np.flatnonzero(ordered[1:] > ordered[:-1]), len(order)].tolist()
    target = truth[order].astype(np.float64)
    targets, weights = target.tolist(), (1 / target).tolist()
    heap, minima = [], []
    start = 0
    for stop in stops:
        excess = 0.
        for i in range(start, stop):
            weight = weights[i]
            heappush(heap, (-targets[i], 2 * weight))
            excess += weight
        while heap[0][1] <= excess:
            excess -= heappop(heap)[1]
        priority, weight = heap[0]
        heapreplace(heap, (priority, weight - excess))
        minima.append(-heap[0][0])
        start = stop
    ordered_fit = np.repeat(np.minimum.accumulate(minima[::-1])[::-1], np.diff([0, *stops]))
    output = np.empty_like(truth, dtype=np.float64)
    output[order] = ordered_fit
    return output


def verify_isotonic():
    """Check objective optimality against a separate linear-program formulation."""
    rng = np.random.default_rng(SEED)
    for _ in range(16):
        groups = np.sort(rng.integers(0, 8, size=20))
        truth = rng.uniform(.6, 6., size=len(groups))
        fit = relative_isotonic(groups, truth)
        identity = np.eye(len(truth))
        delta = identity[:-1] - identity[1:]
        matrix = np.block([[identity, -identity], [-identity, -identity],
                           [delta, np.zeros_like(delta)]])
        exact = linprog(np.r_[np.zeros(len(truth)), 1 / truth], A_ub=matrix,
                        b_ub=np.r_[truth, -truth, np.zeros(len(truth) - 1)],
                        A_eq=np.c_[delta[groups[:-1] == groups[1:]],
                                   np.zeros_like(delta[groups[:-1] == groups[1:]])],
                        b_eq=np.zeros(np.count_nonzero(groups[:-1] == groups[1:])),
                        bounds=(0, None), method="highs")
        assert exact.success
        assert abs(float(np.sum(abs(fit - truth) / truth)) - exact.fun) < 1e-8
        assert np.all(np.diff(fit) >= 0) and np.all(np.diff(fit)[np.diff(groups) == 0] == 0)


def relative_error(prediction, truth):
    return float(np.abs(np.clip(prediction, MIN_DEPTH, MAX_DEPTH) - truth).dot(1. / truth) / len(truth))


def find_coefficients(base, near_far, truth, current, model, rng):
    """Fit the current two-coefficient family to reference labels for diagnosis."""
    lower = (np.asarray(model["mid"]) - model["half"]) * model["coefficient_shrink"]
    upper = (np.asarray(model["mid"]) + model["half"]) * model["coefficient_shrink"]
    sample = rng.choice(len(truth), min(3072, len(truth)), replace=False)
    p, basis, reference = base[sample], near_far[:, sample], truth[sample]
    grid = np.stack(np.meshgrid(*[np.linspace(a, b, 13) for a, b in zip(lower, upper)]), axis=-1).reshape(-1, 2)
    grid = np.vstack((grid, current))
    estimate = np.clip(p + grid @ basis, MIN_DEPTH, MAX_DEPTH)
    grid_loss = np.mean(abs(estimate - reference) / reference, axis=1)
    candidate = grid[int(np.argmin(grid_loss))]
    fit = minimize(lambda c: relative_error(p + c @ basis, reference), candidate,
                   method="Powell", bounds=list(zip(lower, upper)),
                   options={"maxiter": 28, "xtol": 2e-5})
    candidates = [current, candidate, fit.x]
    return min(candidates, key=lambda c: relative_error(base + c @ near_far, truth))


def pair_rows(image_id, pred, reference, rng):
    height, width = reference.shape
    output = []
    ref = reference.ravel()
    p = pred.ravel()
    grid = np.arange(height * width).reshape(reference.shape)
    valid = dev_core.valid_gt(ref)
    local = [("horizontal_4px", grid[:, :-4].ravel(), grid[:, 4:].ravel()),
             ("vertical_4px", grid[:-4].ravel(), grid[4:].ravel())]
    arbitrary = rng.integers(0, height * width, size=(2, 12000))
    for scope, a, b in [*local, ("random_in_image", *arbitrary)]:
        active = valid[a] & valid[b]
        a, b = a[active], b[active]
        delta = ref[b] - ref[a]
        depth = np.minimum(ref[a], ref[b])
        prediction_delta = p[b] - p[a]
        for threshold in (.15, .30):
            use = (abs(delta) >= threshold) & (abs(delta) >= .08 * depth)
            wrong = (np.sign(delta) * prediction_delta < 0) & use
            tie = (prediction_delta == 0) & use
            output.append(dict(id=image_id, scope=scope, min_gap_m=threshold,
                               pairs=int(use.sum()), inversions=int(wrong.sum()), ties=int(tie.sum())))
    return output


def evaluate(path, args):
    verify_isotonic()
    ids, groups, folds, models, prior = cv_tables()
    rng = np.random.default_rng(SEED + 3)
    metrics, pairs = [], []
    # Use the development reader's ID guard before any reference access.
    for count, (image_id, _, gt, depth) in enumerate(dev_core.nyu_rows(ids), 1):
        fold = folds[image_id]
        model = models[str(fold)]["risk_strict"]
        reference = gt[CI]
        mask = dev_core.valid_gt(reference)
        p = depth[CI][mask].astype(np.float64)
        t = reference[mask].astype(np.float64)
        p32 = p.astype(np.float32)
        features = calibration.features(depth)
        c = calibration.coefficient(model, features)
        near, far = calibration.bases(p32, model["base"])
        basis = np.stack((near, far)).astype(np.float64)
        base = calibration.curve_raw(p32, model["base"]).astype(np.float64)
        current = base + c @ basis
        oracle_c = find_coefficients(base, basis, t, c, model, rng)
        fit = relative_isotonic(p, t)
        assert np.all(fit > 0)
        row = dict(id=image_id, scene=groups[image_id], fold=fold, pixels=len(p),
                   raw=relative_error(p, t), strict=relative_error(current, t),
                   best_two=relative_error(base + oracle_c @ basis, t),
                   monotone=relative_error(fit, t), near_coefficient=oracle_c[0],
                   far_coefficient=oracle_c[1])
        assert row["monotone"] <= row["best_two"] + 2e-7 <= row["strict"] + 4e-7
        assert abs(row["strict"] - float(prior[image_id]["AbsRel"])) < 2e-7
        metrics.append(row)
        pairs.extend(pair_rows(image_id, depth[CI], reference, rng))
        if count % 50 == 0 or count == len(ids):
            event("oracle_images", done=count, total=len(ids))

    dev_core.csvout(path / "per_image.csv", metrics)
    dev_core.csvout(path / "point_pairs.csv", pairs)
    methods = ("raw", "strict", "best_two", "monotone")
    means = {method: float(np.mean([row[method] for row in metrics])) for method in methods}
    tails = {method: float(np.quantile([row[method] for row in metrics], .95)) for method in methods}
    gains = [row["strict"] - row["monotone"] for row in metrics]
    pair_summary = []
    for scope in sorted({r["scope"] for r in pairs}):
        for threshold in (.15, .30):
            rows = [r for r in pairs if r["scope"] == scope and r["min_gap_m"] == threshold]
            totaled = {key: sum(r[key] for r in rows) for key in ("pairs", "inversions", "ties")}
            pair_summary.append(dict(scope=scope, min_gap_m=threshold, **totaled,
                                     inversion_fraction=totaled["inversions"] / totaled["pairs"]))
    return dict(images=len(ids), metrics=means, p95_image= tails,
                by_fold=mean_by([{**row, "fold": str(row["fold"])} for row in metrics], "fold", methods),
                additional_monotone_gain_quantiles=np.quantile(gains, [.1, .5, .9]),
                image_fraction_gain_over_point01=float(np.mean(np.asarray(gains) > .01)),
                residual_fraction_of_raw=means["monotone"] / means["raw"],
                estimated_coeff_gap_fraction=(means["strict"] - means["best_two"]) /
                (means["strict"] - means["monotone"]),
                point_pairs=pair_summary, linear_program_checks=16,
                scope="Per-image use of reference labels is retrospective. Free monotone fit is exact for the evaluated AbsRel mask. The same-family coefficient fit uses grid and local refinement on a sample, with final choice on the full mask.")
