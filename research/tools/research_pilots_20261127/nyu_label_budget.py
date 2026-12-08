"""Compare using the same number of NYUv2 labels on more scenes or more views per scene."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import OLD, OLD_INPUTS
from depth_curve import fit_curve, fit_scale, sample_apply


STAGE = "nyu-label-budget"
SPEC = Path(__file__).with_name("nyu_label_budget_spec.json")
CURVE_SPEC = Path(__file__).with_name("camera_overlap_spec.json")
CACHE = OLD_INPUTS.parent / "calibration-003/samples.npz"
CACHE_RECEIPT = OLD / "calibration-risk-003/result.json"
ALLOCATION = ("four_per_scene", "one_per_scene")
FAMILIES = ("scale", "curve")
METRICS = ("absrel", "far_absrel", "harm_rate")


def selection(group, training, budget, rng, views):
    members = defaultdict(list)
    for idx in training:
        members[group[idx]].append(idx)
    eligible = sorted(k for k, indexes in members.items() if len(indexes) >= views)
    distinct = rng.choice(eligible, budget, replace=False)
    n_shared = budget // views
    shared = [rng.choice(members[scene], views, replace=False) for scene in distinct[:n_shared]]
    anchors = np.array([block[0] for block in shared])
    spread = np.r_[anchors, [rng.choice(members[scene]) for scene in distinct[n_shared:]]]
    compact = np.concatenate(shared)
    assert len(set(spread) & set(compact)) == n_shared
    assert len(set(group[spread])) == budget and len(set(group[compact])) == n_shared
    assert len(spread) == len(set(spread)) == len(compact) == len(set(compact)) == budget
    return {"four_per_scene": compact, "one_per_scene": spread}, anchors


def score(p, g, holdout, model, baseline, far, counts, original):
    error = np.abs(sample_apply(p[holdout], model) / g[holdout] - 1)
    per_image = error.mean(axis=1)
    far_errors = np.divide((error * far).sum(axis=1), counts, out=np.full(len(holdout), np.nan), where=counts > 0)
    return np.stack((per_image, far_errors, per_image - baseline > original), axis=1)


def by_scene(scored, partition, header):
    scene_scores = []
    for scene, positions in partition.items():
        fields = {}
        for slot, metric in enumerate(METRICS):
            values = scored[positions, slot]
            present = np.isfinite(values)
            fields[metric] = float(values[present].mean()) if present.any() else None
        scene_scores.append(dict(**header, scene=scene, images=len(positions), **fields))
    return scene_scores


def figure(file, rows, control):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), layout="constrained", sharey=True)
    for ax, family in zip(axes, FAMILIES, strict=True):
        records = [r for r in rows if r["family"] == family]
        ax.axhline(100 * control["identity"]["absrel"], color="#7c868d", lw=1, ls="--", label="Raw depth")
        ax.axhline(100 * control[family]["absrel"], color="#646444", lw=1, ls=":", label="Full-training fit")
        for arm, offset, color, label in zip(ALLOCATION, (-.08, .08), ("#a8522d", "#216b7b"),
                                             ("Four views / scene", "One view / scene"), strict=True):
            selected = sorted((r for r in records if r["allocation"] == arm), key=lambda r: r["budget"])
            x = np.arange(len(selected))
            y = np.array([r["absrel"] for r in selected]) * 100
            bounds = np.array([r["p10_p90_draw_absrel"] for r in selected]).T * 100
            ax.errorbar(x + offset, y, yerr=[y - bounds[0], bounds[1] - y], marker="o", capsize=3,
                        color=color, label=label)
        ax.set(title="Multiplicative fit" if family == "scale" else "Monotone curve",
               xlabel="Number of labeled images", ylabel="Scene-average AbsRel (%)",
               xticks=x, xticklabels=[r["budget"] for r in selected])
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(file, dpi=165)
    plt.close(fig)


def run_draw(p, g, training, holdout, partition, parameters, header, cfg, raw):
    px = cfg["training_pixels_per_image"]
    train_p, train_g = p[training, :px], g[training, :px]
    fitted, info = fit_curve(train_p, train_g, **parameters)
    assert info["feasible"], info
    methods = {"scale": dict(kind="scale", scale=fit_scale(train_p, train_g)), "curve": fitted}
    far = g[holdout] >= 4
    counts = far.sum(axis=1)
    rows = []
    for family, model in methods.items():
        values = score(p, g, holdout, model, raw, far, counts, cfg["harm_threshold_absrel"])
        rows.extend(by_scene(values, partition, dict(**header, family=family)))
    return rows, dict(**header, scale=methods["scale"]["scale"], curve=methods["curve"]["values"],
                      optimizer_success=info["success"], optimizer_iterations=info["iterations"])


def aggregate(scores, budget_arms):
    cube = defaultdict(list)
    for row in scores:
        cube[row["budget"], row["allocation"], row["draw"], row["family"]].append(row)
    draw_scores = []
    for (budget, allocation, draw, family), rows in cube.items():
        assert len(rows) == len({r["scene"] for r in rows}) == 249
        draw_scores.append(dict(budget=budget, allocation=allocation, draw=draw, family=family,
                                **{k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in METRICS}))
    groups = defaultdict(list)
    for row in draw_scores:
        groups[row["budget"], row["allocation"], row["family"]].append(row)
    results, differences = [], []
    for (budget, allocation, family), rows in groups.items():
        if allocation not in budget_arms:
            continue
        span = np.quantile([r["absrel"] for r in rows], [.1, .9])
        results.append(dict(budget=budget, allocation=allocation, family=family,
                            **{k: float(np.mean([r[k] for r in rows])) for k in METRICS}, p10_p90_draw_absrel=span))
        if allocation == budget_arms[0]:
            paired = {r["draw"]: r for r in groups[budget, budget_arms[1], family]}
            diffs = np.array([[paired[r["draw"]][k] - r[k] for k in METRICS] for r in rows])
            differences.append(dict(budget=budget, family=family, more_scenes_lower_error_draws=int((diffs[:, 0] < 0).sum()),
                                    differences=dict(zip(METRICS, diffs.mean(axis=0), strict=True)),
                                    absrel_delta_p10_p90=np.quantile(diffs[:, 0], [.1, .9])))
    return draw_scores, results, differences


def main():
    cfg = document(SPEC)[STAGE]
    manifest = document(OLD_INPUTS)
    parameters = document(CURVE_SPEC)["camera-overlap"]["curve"]
    deps = [CURVE_SPEC, Path(sys.modules["depth_curve"].__file__)]
    with run(STAGE, Path(__file__), [OLD_INPUTS, CACHE, CACHE_RECEIPT], deps, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert bound[CACHE.relative_to(ROOT).as_posix()] == document(CACHE_RECEIPT)["source_samples_sha256"]
        with np.load(CACHE, allow_pickle=False) as packet:
            p, g, ids, folds = (packet[name] for name in ("p", "g", "ids", "fold"))
        assert p.shape == g.shape == (795, 4096)
        assert set(ids) == set(manifest["development_ids"]) and len(set(ids)) == 795
        assert list(folds) == [manifest["fold_by_id"][str(i)] for i in ids]
        group = np.array([manifest["group_by_id"][str(i)] for i in ids])
        assert len(set(group)) == 249
        assert np.isfinite(p).all() and np.isfinite(g).all() and p.min() > 0 and g.min() > 0
        rng = np.random.default_rng(cfg["seed"])
        choices, scores, fits = [], [], []
        for fold in range(5):
            train, val = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            assert set(group[train]).isdisjoint(group[val]) and len(val) == 159
            by_group = {scene: np.flatnonzero(group[val] == scene) for scene in sorted(set(group[val]))}
            raw = np.mean(abs(np.clip(p[val], .001, 10).astype(np.float32) / g[val] - 1), axis=1)
            header = dict(fold=fold, budget=0, draw=0, allocation="full_training")
            counts = (g[val] >= 4).sum(axis=1)
            raw_rows = score(p, g, val, dict(kind="identity"), raw, g[val] >= 4, counts, cfg["harm_threshold_absrel"])
            scores.extend(by_scene(raw_rows, by_group, dict(**header, family="identity")))
            rows, fit = run_draw(p, g, train, val, by_group, parameters, header, cfg, raw)
            scores.extend(rows)
            fits.append(fit)
            for budget in cfg["budgets"]:
                for draw in range(cfg["repetitions"]):
                    selected, anchors = selection(group, train, budget, rng, cfg["views_per_scene"])
                    choices.append(dict(fold=fold, budget=budget, draw=draw, anchor_ids=ids[anchors].tolist(),
                                        **{arm: ids[members].tolist() for arm, members in selected.items()}))
                    for arm, indices in selected.items():
                        header = dict(fold=fold, budget=budget, draw=draw, allocation=arm)
                        rows, fit = run_draw(p, g, indices, val, by_group, parameters, header, cfg, raw)
                        scores.extend(rows)
                        fits.append(fit)
            print(f"Fold {fold}: {len(by_group)} held-out scenes and {len(val)} images", flush=True)
        draws, results, paired = aggregate(scores, ALLOCATION)
        full = {r["family"]: {k: r[k] for k in METRICS} for r in draws if r["allocation"] == "full_training"}
        dev_core.dump(folder / "selections.json", choices)
        dev_core.dump(folder / "fits.json", fits)
        dev_core.csvout(folder / "scene-scores.csv", scores)
        dev_core.csvout(folder / "draw-scores.csv", draws)
        figure(folder / "label-budget.png", results, full)
        dev_core.dump(folder / "result.json", dict(scope=cfg["protocol"], folds=5, repeats=cfg["repetitions"],
                      development_images=len(ids), development_scenes=len(set(group)), optimizer_runs=len(fits),
                      optimizer_successes=sum(r["optimizer_success"] for r in fits),
                      full_budget=full, budgets=results, paired_effects=paired))


if __name__ == "__main__":
    main()
