"""Replay equal-area stereo tile choices, held-out fits and five-centimeter scores."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from stereo_local_scores import allowed, axis_depth, digest, doc, read_csv, write_csv


STAGE = "stereo-strip-budget"
SPEC = Path(__file__).with_name("stereo_budget_spec.json")
POLICIES = ("uniform", "risk", "learned_gain", "oracle_gain")
FEATURES = ("output_fraction", "lr_risk_per_site", "large_depth_step_fraction", "mean_photo_gap", "mean_gradient")
FIELDS = ("baseline_misses", "fixed", "broken", "net_gain", "replacements", "matching_ms", "padded_input_pixels")


def read_timings(path, setup, cfg):
    times, order = defaultdict(list), defaultdict(list)
    for row in read_csv(path):
        scene, repeat, tile = row["scene"], int(row["repeat"]), int(row["tile"])
        times[scene, tile].append(float(row["matching_ms"]))
        order[scene, repeat].append((int(row["order"]), tile))
    n = cfg["tiles"]
    assert order.keys() == {(scene["scene"], i) for scene in setup for i in range(1, cfg["timed_repetitions"]+1)}
    for visits in order.values():
        assert sorted(k for k, tile in visits) == list(range(1, n+2))
        assert sorted(tile for k, tile in visits) == list(range(-1, n))
    assert all(len(v) == cfg["timed_repetitions"] and all(t > 0 and np.isfinite(t) for t in v) for v in times.values())
    return {key: float(np.median(values)) for key, values in times.items()}


def scene_tiles(info, calibration, prior, new, timing, cfg):
    name = info["scene"]
    q, ref, vis, whole = (prior[key] for key in ("quarter", "reference", "visible", "shared_crop"))
    candidate, risk, photo, gradient = (new[key] for key in ("tiled_native", "lr_risk_cm", "photo", "gradient"))
    assert all(v.shape == q.shape for v in (ref, vis, whole, candidate, risk, photo, gradient))
    f, d = (calibration[k] for k in ("focal_baseline_quarter_m_px", "doffs_quarter_px"))
    base = allowed(q, d)
    grade = base & vis
    updated = base & allowed(candidate, d)
    full = base & allowed(whole, d)
    blended = np.where(updated, candidate, q)
    np.testing.assert_array_equal(allowed(blended, d), base)
    truth = axis_depth(ref, f, d)
    depth = axis_depth(q, f, d)
    tolerance = cfg["tolerance_cm"]
    baseline = grade & (abs(depth - truth) * 100 <= tolerance)
    rematched = grade & (abs(axis_depth(blended, f, d) - truth)*100 <= tolerance)
    full_good = grade & (abs(axis_depth(np.where(full, whole, q), f, d) - truth)*100 <= tolerance)
    shift_cm = (depth - axis_depth(q + cfg["sensitivity_quarter_px"], f, d)) * 100
    rows = []
    for tile in info["tiles"]:
        slot = tile["tile"]
        y = slice(tile["quarter_start"], tile["quarter_stop"])
        old = base[y]
        fixes = np.count_nonzero((rematched & ~baseline)[y])
        breaks = np.count_nonzero((baseline & ~rematched)[y])
        old_points = int(old.sum())
        risk_mass = float(np.minimum(risk[y][old].astype(float) / tolerance, 1.).sum())
        rows.append(dict(scene=name, **tile, sites=old.size, outputs=old_points, visible_outputs=int(grade[y].sum()),
                         baseline_good=int(baseline[y].sum()), baseline_misses=int((grade & ~baseline)[y].sum()),
                         fixed=int(fixes), broken=int(breaks), net_gain=int(fixes-breaks), replacements=int(updated[y].sum()),
                         matching_ms=timing[name, slot], risk_mass=risk_mass,
                         output_fraction=old_points / old.size, lr_risk_per_site=risk_mass / old.size,
                         large_depth_step_fraction=float(np.count_nonzero(old & (shift_cm[y] > tolerance)) / max(old_points, 1)),
                         mean_photo_gap=float(photo[y][old].astype(float).sum()/max(old_points, 1)),
                         mean_gradient=float(gradient[y][old].astype(float).sum()/max(old_points, 1))))
    same = updated & full
    full_row = dict(scene=name, outputs=int(base.sum()), visible_outputs=int(grade.sum()), baseline_good=int(baseline.sum()),
                    shared_height_good=int(full_good.sum()), all_tiles_good=int(rematched.sum()),
                    shared_height_replacements=int(full.sum()), all_tiles_replacements=int(updated.sum()),
                    common_native_values=int(same.sum()), identical_native_values=int((same & (candidate == whole)).sum()),
                    shared_height_ms=timing[name, -1], all_tiles_ms=sum(row["matching_ms"] for row in rows),
                    shared_height_pixels=info["full_padded_input_pixels"], all_tiles_pixels=sum(row["padded_input_pixels"] for row in rows))
    assert sum(row["net_gain"] for row in rows) == full_row["all_tiles_good"] - full_row["baseline_good"]
    return rows, full_row


def fit_gain(tiles, held, cfg):
    train = [name for name in tiles if name != held and any(r["visible_outputs"] for r in tiles[name])]

    def x_by_scene(name):
        features = np.array([[r[k] for k in FEATURES] for r in tiles[name]])
        return features - features.mean(axis=0)

    def y_by_scene(name):
        values = np.array([r["net_gain"] / r["sites"] for r in tiles[name]])
        return values - values.mean()

    x = np.concatenate([x_by_scene(scene) for scene in train])
    y = np.concatenate([y_by_scene(scene) for scene in train])
    scale = x.std(axis=0).clip(min=cfg["feature_scale_floor"])
    x /= scale
    coefficients = np.linalg.solve(x.T @ x + cfg["ridge_penalty"] * np.eye(x.shape[1]), x.T @ y)
    predicted = ((x_by_scene(held)/scale) @ coefficients).tolist()
    return predicted, dict(scene=held, trained_on=train, scale=scale.tolist(), coefficients=coefficients.tolist(),
                           predicted_gain_per_site_centered=predicted)


def choose(scores, budget):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return tuple(sorted(order[:budget]))


def decisions(tiles, results, cfg):
    output, fits = [], []
    for scene, table in tiles.items():
        predicted, fit = fit_gain(tiles, scene, cfg)
        fits.append(fit)
        for row, score in zip(table, predicted, strict=True):
            row["learned_gain_per_site"] = score
        for budget in cfg["tile_budgets"]:
            by_risk = choose([r["risk_mass"] for r in table], budget)
            by_gain = choose(predicted, budget)
            oracle = choose([r["net_gain"] for r in table], budget)
            cases = (list(combinations(range(len(table)), budget)), [by_risk], [by_gain], [oracle])
            for name, subsets in zip(POLICIES, cases, strict=True):
                stats = {key: float(np.mean([sum(table[i][key] for i in subset) for subset in subsets])) for key in FIELDS}
                output.append(dict(scene=scene, tile_budget=budget, policy=name, selections=len(subsets),
                                   picked=" ".join(map(str, subsets[0])) if len(subsets) == 1 else "",
                                   visible_outputs=results[scene]["visible_outputs"], final_good=results[scene]["baseline_good"] + stats["net_gain"], **stats))
    return output, fits


def summarize(decision, scene, cfg):
    total = {key: sum(v[key] for v in scene) for key in scene[0] if key != "scene"}
    group = defaultdict(list)
    for row in decision:
        group[row["tile_budget"], row["policy"]].append(row)
    result, uncertainty = [], []
    for (budget, policy), items in group.items():
        stat = {k: sum(row[k] for row in items) for k in (*FIELDS, "final_good")}
        result.append(dict(tile_budget=budget, policy=policy, fraction_of_full_height_time=stat["matching_ms"]/total["shared_height_ms"],
                           fraction_of_full_height_area=stat["padded_input_pixels"]/total["shared_height_pixels"],
                           rate_within_5cm=stat["final_good"]/total["visible_outputs"], **stat))
        for against in ({"risk": ("uniform",), "learned_gain": ("uniform", "risk")}.get(policy, ())):
            control = group[budget, against]
            assert [x["scene"] for x in items] == [x["scene"] for x in control]
            delta = [(row["net_gain"] - base["net_gain"]) / row["visible_outputs"]
                     for row, base in zip(items, control, strict=True) if row["visible_outputs"]]
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            sampled = rng.choice(delta, (cfg["bootstrap_repetitions"], len(delta))).mean(axis=1)
            lower, upper = np.quantile(sampled, [.025, .975]).tolist()
            uncertainty.append(dict(tile_budget=budget, policy=policy, control=against, scored_scenes=len(delta),
                                    mean_scene_difference=float(np.mean(delta)), ci95_low=lower, ci95_high=upper,
                                    better_scenes=sum(v > 0 for v in delta), worse_scenes=sum(v < 0 for v in delta)))
    return total, result, uncertainty


def plot(path, totals, tiles, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = cfg["tile_budgets"]
    names = ("Uniform", "Coarse risk", "Learned gain", "Known-gain ceiling")
    colors = ("#81919b", "#ab6746", "#2b7e72", "#526998")
    records = {(x["tile_budget"], x["policy"]): x for x in totals}
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.4), layout="constrained")
    x = np.arange(len(POLICIES))
    for j, budget in enumerate(keys):
        gain = [records[budget, p]["net_gain"] for p in POLICIES]
        bars = ax[0, j].bar(x, gain, color=colors, width=.63)
        ax[0, j].bar_label(bars, labels=[str(round(v)) for v in gain], padding=3)
        ax[0, j].set(title=f"{budget} of {cfg['tiles']} tiles per scene", ylabel="Net points within 5 cm", xticks=x, xticklabels=names)
        ax[0, j].set_ylim(min(0., min(gain)*1.12), max(gain)*1.14)
    first = keys[0]
    cost = [100*records[first, p]["fraction_of_full_height_time"] for p in POLICIES]
    area = 100*records[first, "uniform"]["fraction_of_full_height_area"]
    bars = ax[1, 0].bar(x, cost, color=colors, width=.63)
    ax[1, 0].bar_label(bars, fmt="%.1f%%", padding=3)
    ax[1, 0].set(title=f"Matching cost at {first} tiles", ylabel="Full-height crop time = 100%", xticks=x, xticklabels=names, ylim=(0, 110))
    ax[1, 0].axhline(area, linestyle="--", color="#4e555d", linewidth=.9, label=f"Padded area {area:.1f}%")
    ax[1, 0].legend(frameon=False, fontsize=8)
    before = np.array([t["baseline_misses"] for t in tiles if t["visible_outputs"]])
    after = np.array([t["net_gain"] for t in tiles if t["visible_outputs"]])
    ax[1, 1].scatter(before, after, s=32, color="#2b7e72", alpha=.78)
    ax[1, 1].axhline(0, color="#4e555d", linewidth=.8)
    ax[1, 1].set(title="An error can be hard to repair", xlabel="Original misses in a tile", ylabel="Net additional points within 5 cm")
    for chart in ax.flat:
        chart.spines[["top", "right"]].set_visible(False)
        chart.tick_params(axis="x", labelsize=8.5)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def write_scores(folder, previous, output, cfg):
    meta = doc(folder / "setup.json")["scenes"]
    info = {r["scene"]: r for r in doc(previous / "scenes.json")["scenes"]}
    old_scores = {r["scene"]: r for r in read_csv(previous / "by-scene.csv")
                  if (r["domain"], r["band"], r["variant"]) == ("quarter_support", "all", "shared_crop")}
    timing = read_timings(folder / "timings.csv", meta, cfg)
    tiles, full = {}, {}
    with np.load(folder / "tiles.npz", allow_pickle=False) as new, np.load(previous / "matches.npz", allow_pickle=False) as old:
        for scene in meta:
            name = scene["scene"]
            parent = {k: old[f"{name}__{k}"] for k in ("quarter", "reference", "visible", "shared_crop")}
            current = {k: new[f"{name}__{k}"] for k in ("tiled_native", "lr_risk_cm", "photo", "gradient")}
            tiles[name], full[name] = scene_tiles(scene, info[name], parent, current, timing, cfg)
            prior = old_scores[name]
            for field, key in (("outputs", "outputs"), ("visible_outputs", "visible_outputs"), ("shared_height_good", "good_5cm"),
                               ("shared_height_replacements", "replacements")):
                assert full[name][field] == int(prior[key])
    selected, fits = decisions(tiles, full, cfg)
    per_tile = [row for fields in tiles.values() for row in fields]
    totals, budget, paired = summarize(selected, list(full.values()), cfg)
    for name, table in (("by-tile", per_tile), ("per-scene", list(full.values())), ("selection", selected), ("budget-summary", budget), ("paired", paired)):
        write_csv(output / f"{name}.csv", table)
    result = dict(recordings=len(meta), tiles=len(per_tile), scored_scenes=sum(bool(row["visible_outputs"]) for row in full.values()),
                  measured_runs=len(timing)*cfg["timed_repetitions"], whole_and_all_tiles=totals, budget=budget, paired=paired)
    for name, data in (("result", result), ("held-out-fits", dict(features=list(FEATURES), fits=fits))):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot(output / "strip-budget.png", budget, per_tile, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = doc(args.run / "run.json")
    assert meta["stage"] == STAGE and meta["status"] == "completed"
    prefix = doc(args.run / "setup.json")["prior_run"]
    for key, value in meta["output_sha256"].items():
        assert digest(args.run / Path(key).name) == value, key
    for name in ("by-scene.csv", "matches.npz", "scenes.json", "run.json"):
        assert digest(args.previous / name) == meta["input_sha256"][f"{prefix}/{name}"], name
    for code in (SPEC, Path(__file__).resolve(), SPEC.with_name("stereo_local_scores.py")):
        assert digest(code) == meta["source_sha256"][code.relative_to(SPEC.resolve().parents[2]).as_posix()], code
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.previous, args.output, doc(SPEC)[STAGE])


if __name__ == "__main__":
    main()
