"""Measure how far-depth training weight changes the same few-label calibration fits."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from pilot_io import ROOT, dev_core, document, run
from nyu_label_budget import (
    CACHE, CACHE_RECEIPT, CURVE_SPEC, FAMILIES, METRICS, OLD_INPUTS,
    SPEC as BUDGET_SPEC, by_scene, score,
)
from nyu_label_far import ARMS, OUT
from depth_curve import BinnedAbsoluteLoss, fit_curve, fit_scale, interpolation_matrix


STAGE = "nyu-label-weight"
SPEC = Path(__file__).with_name("nyu_label_weight_spec.json")


def weighted_scale(p, g, weight):
    if weight == 0:
        return fit_scale(p, g)
    far = g >= 4
    counts = far.sum(axis=1)
    mass = (1 - weight) / p.size + weight * far / (np.maximum(counts[:, None], 1) * (counts > 0).sum())
    ratios = (g / p).ravel()
    loss_weights = (mass * (p / g)).ravel()
    order = np.argsort(ratios)
    median = order[np.searchsorted(np.cumsum(loss_weights[order]), loss_weights.sum() / 2)]
    return float(np.clip(ratios[median], .65, 1.35))


def fit_curves(p, g, weights, knots, tolerance, smooth, mse_weight):
    """Fit the same constrained curve with an explicit far AbsRel term."""
    original, info = fit_curve(p, g, knots, tolerance=tolerance, smooth=smooth, mse_weight=mse_weight)
    assert info["success"] and info["feasible"], info
    yield 0., original, info["iterations"], info["binned_far"], info["binned_raw_far"]

    overall = BinnedAbsoluteLoss(p, g)
    far = BinnedAbsoluteLoss(p, g, far=True)
    k = np.asarray(knots, dtype=np.float64)
    design = interpolation_matrix(overall.centers, k)
    slopes = np.diff(np.eye(len(k)), axis=0) / np.diff(k)[:, None]
    curvature = np.diff(slopes, axis=0)
    raw_far = far.evaluate(design @ k)[0]
    far_limit = raw_far * (1 + tolerance)
    constraints = [LinearConstraint(slopes, .35, 1.4), LinearConstraint(curvature, -.45, .45),
                   dict(type="ineq", fun=lambda y: far_limit - far.evaluate(design @ y)[0],
                        jac=lambda y: -design.T @ far.evaluate(design @ y)[1])]
    bounds = [(0., 0.), *[(.75 * x, 1.15 * x) for x in k[1:]]]

    def objective(y, weight):
        q = design @ y
        absolute, gradient = overall.evaluate(q)
        distant, far_gradient = far.evaluate(q)
        mse, mse_gradient = overall.mse(q)
        bend = curvature @ y
        value = (1 - weight) * absolute + weight * distant + smooth * np.mean(bend * bend) + mse_weight * mse
        jac = design.T @ ((1 - weight) * gradient + weight * far_gradient + mse_weight * mse_gradient)
        jac += 2 * smooth * curvature.T @ bend / len(bend)
        return value, jac

    for weight in weights[1:]:
        opt = minimize(objective, k, args=(weight,), method="SLSQP", jac=True, bounds=bounds,
                       constraints=constraints, options=dict(maxiter=180, ftol=2e-10))
        y = opt.x
        distant = far.evaluate(design @ y)[0]
        gradient = slopes @ y
        assert opt.success and distant <= far_limit + 2e-6, (weight, opt.message, distant, far_limit)
        assert np.min(gradient) >= .35 - 1e-6 and np.max(gradient) <= 1.4 + 1e-6
        assert np.max(abs(curvature @ y)) <= .45 + 1e-6
        yield weight, dict(kind="curve", knots=knots, values=y.tolist()), int(opt.nit), distant, raw_far


def read_index(paths, keys, keep=lambda row: True):
    rows = {}
    for path in paths:
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
        else:
            records = document(path)
        for row in records:
            if keep(row):
                key = tuple(row[k] for k in keys)
                assert key not in rows
                rows[key] = row
    return rows


def summarize(scores, threshold):
    cube = defaultdict(dict)
    for row in scores:
        key = tuple(row[k] for k in ("allocation", "family", "weight", "draw"))
        assert row["scene"] not in cube[key]
        cube[key][row["scene"]] = row
    draw_scores, groups = [], defaultdict(list)
    for (arm, family, weight, draw), scenes in sorted(cube.items()):
        zero = cube[arm, family, 0., draw]
        assert len(scenes) == 249 and scenes.keys() == zero.keys()
        assert all((v["far_absrel"] is None) == (zero[s]["far_absrel"] is None) for s, v in scenes.items())
        delta = np.array([v["absrel"] - zero[s]["absrel"] for s, v in scenes.items()])
        result = dict(allocation=arm, family=family, weight=weight, draw=draw,
                      **{k: float(np.mean([v[k] for v in scenes.values() if v[k] is not None])) for k in METRICS},
                      large_scene_regression=float(np.mean(delta > threshold)),
                      scene_delta_p90=float(np.quantile(delta, .9)))
        draw_scores.append(result)
        groups[arm, family, weight].append(result)
    metrics = (*METRICS, "large_scene_regression", "scene_delta_p90")
    out = []
    for (arm, family, weight), draws in groups.items():
        baseline = groups[arm, family, 0.]
        assert [row["draw"] for row in draws] == [row["draw"] for row in baseline]
        delta = np.array([[r[k] - z[k] for k in METRICS] for r, z in zip(draws, baseline, strict=True)])
        out.append(dict(allocation=arm, family=family, weight=weight, draws=len(draws),
                        **{k: float(np.mean([r[k] for r in draws])) for k in metrics},
                        mean_delta_from_unweighted=dict(zip(METRICS, delta.mean(axis=0), strict=True)),
                        overall_improved_draws=int(np.sum(delta[:, 0] < 0)),
                        far_improved_draws=int(np.sum(delta[:, 1] < 0)),
                        far_improved_overall_preserved_draws=int(np.sum((delta[:, 1] < 0) & (delta[:, 0] <= 0)))))
    return draw_scores, out


def plot(path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = next(r for r in summary if r["allocation"] == "raw")
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), layout="constrained", sharex=True)
    for panels, family, title in zip(axes, FAMILIES, ("Global scale", "Monotone curve"), strict=True):
        for ax, key, label in zip(panels, ("absrel", "far_absrel"), ("Overall", "At least 4 m"), strict=True):
            for arm, color, name in zip(ARMS, ("#275c83", "#999d62", "#a65938"),
                                        ("Original views", "Random replacements", "Far-heavy replacements"), strict=True):
                rows = [r for r in summary if r["allocation"] == arm and r["family"] == family]
                ax.plot([100 * r["weight"] for r in rows], [100 * r[key] for r in rows], "o-",
                        color=color, label=name, markersize=4)
            if key == "far_absrel":
                ax.axhline(100 * raw[key], linestyle="--", color="#555555", lw=1, label="Raw depth")
            ax.set(title=f"{title} · {label}", ylabel="Scene-average AbsRel (%)")
            ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Far-only share of the relative-error objective (%)")
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    setup = document(SPEC)[STAGE]
    budget = OUT / f"nyu-label-budget-{setup['budget_attempt']:03d}"
    changed = OUT / f"nyu-label-far-{setup['replacement_attempt']:03d}"
    budget_cfg = document(BUDGET_SPEC)["nyu-label-budget"]
    parameters = document(CURVE_SPEC)["camera-overlap"]["curve"]
    linked = {budget: ("selections.json", "fits.json", "result.json"),
              changed: ("selections.json", "fits.json", "draw-scores.csv")}
    refs = [CACHE, CACHE_RECEIPT, OLD_INPUTS]
    for folder, names in linked.items():
        refs.extend(folder / name for name in (*names, "run.json"))
    deps = [CURVE_SPEC, BUDGET_SPEC, *[Path(sys.modules[name].__file__)
            for name in ("depth_curve", "nyu_label_budget", "nyu_label_far", "protocol", "dev_core")]]
    with run(STAGE, Path(__file__), refs, deps, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")["input_sha256"]
        for source, names in linked.items():
            previous = document(source / "run.json")
            assert previous["status"] == "completed"
            for name in names:
                key = (source / name).relative_to(ROOT).as_posix()
                assert receipt[key] == previous["output_sha256"][key]
        assert receipt[CACHE.relative_to(ROOT).as_posix()] == document(CACHE_RECEIPT)["source_samples_sha256"]
        with np.load(CACHE, allow_pickle=False) as packet:
            p, g, ids, folds = (packet[k] for k in ("p", "g", "ids", "fold"))
        manifest = document(OLD_INPUTS)
        assert p.shape == g.shape == (795, 4096) and set(ids) == set(manifest["development_ids"])
        assert list(folds) == [manifest["fold_by_id"][str(i)] for i in ids]
        group = np.array([manifest["group_by_id"][str(i)] for i in ids])
        positions = {int(i): position for position, i in enumerate(ids)}
        nlabels, draws = cfg["labeled_images"], budget_cfg["repetitions"]
        px, threshold = budget_cfg["training_pixels_per_image"], budget_cfg["harm_threshold_absrel"]
        weights = cfg["weights"]
        assert weights == sorted(set(weights)) and weights[0] == 0 and 0 < cfg["primary_weight"] <= weights[-1] < 1
        assert cfg["primary_weight"] in weights
        originals = read_index([budget / "selections.json"], ("fold", "draw"), lambda r: r["budget"] == nlabels)
        variants = read_index([changed / "selections.json"], ("fold", "draw"))
        old_fits = read_index([budget / "fits.json", changed / "fits.json"], ("fold", "draw", "allocation"),
                              lambda r: r["budget"] == nlabels and r["allocation"] != "four_per_scene")
        past_draws = read_index([changed / "draw-scores.csv"], ("allocation", "family", "draw"))
        assert set(originals) == set(variants) == {(fold, draw) for fold in range(5) for draw in range(draws)}
        scores, fits, max_fit_gap = [], [], 0.
        for fold in range(5):
            held = np.flatnonzero(folds == fold)
            assert len(held) == 159 and set(group[held]).isdisjoint(group[folds != fold])
            partition = {scene: np.flatnonzero(group[held] == scene) for scene in sorted(set(group[held]))}
            far = g[held] >= 4
            count = far.sum(axis=1)
            raw = np.mean(abs(np.clip(p[held], .001, 10).astype(np.float32) / g[held] - 1), axis=1)
            header = dict(fold=fold, draw=0, allocation="raw", weight=0., family="identity")
            scores.extend(by_scene(score(p, g, held, dict(kind="identity"), raw, far, count, threshold), partition, header))
            for draw in range(draws):
                selected = variants[fold, draw]
                assert originals[fold, draw]["one_per_scene"] == selected["original"]["ids"]
                for arm in ARMS:
                    chosen = np.array([positions[i] for i in selected[arm]["ids"]])
                    assert len(chosen) == len(set(group[chosen])) == nlabels and (folds[chosen] != fold).all()
                    assert group[chosen].tolist() == [group[positions[i]] for i in selected["original"]["ids"]]
                    pp, gg = p[chosen, :px], g[chosen, :px]
                    num_far_images = int(np.any(gg >= 4, axis=1).sum())
                    assert num_far_images > 0
                    for weight, curve, iters, train_far, raw_far in fit_curves(pp, gg, weights, **parameters):
                        scale = weighted_scale(pp, gg, weight)
                        if weight == 0:
                            old = old_fits[fold, draw, "one_per_scene" if arm == "original" else arm]
                            gap = max(abs(scale - old["scale"]), float(np.max(abs(np.asarray(curve["values"]) - old["curve"]))))
                            max_fit_gap = max(max_fit_gap, gap)
                            assert gap <= 1e-9, (fold, draw, arm, gap)
                        head = dict(fold=fold, draw=draw, allocation=arm, weight=weight)
                        fits.append(dict(**head, scale=scale, curve=curve["values"], iterations=iters,
                                         train_far_binned=train_far, train_raw_far_binned=raw_far,
                                         train_far_images=num_far_images, train_far_share=float(np.mean(gg >= 4))))
                        for family, model in (("scale", dict(kind="scale", scale=scale)), ("curve", curve)):
                            values = score(p, g, held, model, raw, far, count, threshold)
                            scores.extend(by_scene(values, partition, dict(**head, family=family)))
            print(f"Fold {fold}: {len(partition)} held-out scenes, {draws * len(ARMS) * len(weights)} curve fits", flush=True)
        draw_scores, summary = summarize(scores, threshold)
        gaps = []
        for row in draw_scores:
            arm, family, weight, draw = (row[k] for k in ("allocation", "family", "weight", "draw"))
            if weight == 0 and arm != "raw":
                original = past_draws[arm, family, str(draw)]
                gaps.extend(abs(row[k] - float(original[k])) for k in METRICS)
        assert len(gaps) == len(past_draws) * len(METRICS) and max(gaps) <= 1e-12
        raw = next(r for r in summary if r["allocation"] == "raw")
        assert all(abs(raw[k] - document(budget / "result.json")["full_budget"]["identity"][k]) <= 1e-12 for k in METRICS)
        dev_core.dump(folder / "fits.json", fits)
        dev_core.csvout(folder / "scene-scores.csv", scores)
        dev_core.csvout(folder / "draw-scores.csv", draw_scores)
        plot(folder / "weight-tradeoff.png", summary)
        dev_core.dump(folder / "result.json", dict(protocol=cfg["protocol"], weights=weights, primary_weight=cfg["primary_weight"],
                      fit_count=len(fits), scoring_rows=len(scores), far_eligible_scenes=sum(
                          r["allocation"] == "raw" and r["far_absrel"] is not None for r in scores),
                      reproduced_fits=len(old_fits), max_unweighted_fit_gap=max_fit_gap,
                      reproduced_draws=len(past_draws), max_unweighted_draw_score_gap=max(gaps), summary=summary))


if __name__ == "__main__":
    main()
