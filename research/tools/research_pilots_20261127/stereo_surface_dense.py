"""Evaluate the frozen stereo window-selection rules on complete disparity maps."""

from collections import defaultdict
from inspect import getfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from pilot_io import ROOT, dev_core, document, run
from stereo import build_matcher, match, usable
from stereo_dense_match import predict_grid
from stereo_surface_gate import (
    EPIPOLAR_SPEC, FEATURES, OUT, PHOTO_SPEC, POLICIES, PREVIOUS, RADIUS,
    STAGE as GATE, SUPPORT, WINDOW, csv_rows, image_matches, mobile_scene, scene_names,
    scoring_regions, train_scene,
)


STAGE = "stereo-surface-dense"
SPEC = Path(__file__).with_name("stereo_surface_dense_spec.json")
SGBM = "sgbm_native"
REGIONS = ("combined", "depth_edge", "interior")
FLAGS = {"present": 1, "correct": 2, "bad4": 4, "switched": 8,
         "combined_budget": 16, "region_budget": 32, "image_budget": 64}
KEYS = ("coverage", "correct", "wrong", "bad4", "matched_correct", "matched_wrong",
        "image_budget_correct", "image_budget_wrong")


def scope(root, ordinal):
    folder = root / f"{GATE}-{ordinal:03d}"
    record = document(folder / "run.json")
    prior = root / f"{GATE}-verification-{ordinal:03d}.json"
    good = document(prior)
    assert record["status"] == "completed" and good["status"] == "verified"
    assert good["receipt_sha256"] == dev_core.legacy.sha(folder / "run.json")
    return folder, record, prior


def scene_choices(grids, models, fixed, cohort, scene):
    array = np.stack([grids[name] for name in FEATURES], axis=-1)
    full, rgb = (grids[f"{name}_winner"] for name in ("full", "rgb"))
    av, bv = (grids[f"{name}_kept"] for name in ("full", "rgb"))
    opportunity = (av != bv) | (av & bv & (full != rgb))
    expected = {}
    for name in ("image_fit", "learned", "transfer"):
        fold = cohort if name == "transfer" else f"{cohort}/{scene}"
        fit = models[name, fold]
        scene_id = f"{cohort}/{scene}"
        assert scene_id in fit["heldout_scenes"] and scene_id not in fit["fit_scenes"]
        if name == "transfer":
            assert all(not key.startswith(cohort + "/") for key in fit["fit_scenes"])
        columns = [FEATURES.index(key) for key in fit["features"]]
        coef = np.asarray(fit["coefficients"])
        normalized = (array[..., columns] - fit["feature_mean"]) / fit["feature_sd"]
        expected[name] = coef[0] + normalized @ coef[1:]
    use = {name: opportunity & (score >= fixed["minimum_predicted_gain"]) for name, score in expected.items()}
    small = grids["mask_fraction"] * WINDOW ** 2 <= fixed["shape_max_pixels"] + 1e-9
    offset = grids["mask_offset"] >= fixed["shape_min_offset_px"]
    use.update(full7=np.zeros(full.shape, dtype=bool), rgb_all=opportunity,
               shape_rule=opportunity & bv & small & offset, keep_coverage=use["learned"] & bv)
    maps, gaps = {}, {}
    for name in POLICIES:
        pick = use[name] if name != "rgb_all" else np.ones(full.shape, dtype=bool)
        winner = np.where(pick, rgb, full)
        maps[name] = np.where(np.where(pick, bv, av), winner, -1).astype(np.int16)
        gaps[name] = np.where(pick, grids["rgb_gap"], grids["full_gap"])
    return maps, gaps, use, expected


def scalar_values(values):
    return np.array([float(value) if value not in ("True", "False") else value == "True" for value in values])


def check_old_sample(grids, use, scores, rows):
    y, x = np.array([(int(r["y"]) - RADIUS, int(r["x"]) - RADIUS) for r in rows]).T
    fields = dict(grids, **{f"use_rgb_{name}": mask for name, mask in use.items()},
                  **{f"score_{name}": score for name, score in scores.items()})
    drift, error = {}, {}
    for key, values in fields.items():
        want = scalar_values([r[key] for r in rows])
        got = values[y, x].astype(float)
        if values.dtype.kind in "f":
            error[key] = float(abs(got - want).max())
        else:
            drift[key] = int((got != want).sum())
    return dict(points=len(rows), discrete_differences=drift, floating_max_absolute_error=error)


def synthetic_check(side, prior, cfg):
    rng = np.random.default_rng(3103201)
    left = rng.integers(0, 256, (29, 65, 3), dtype=np.uint8)
    left[:9] = 23
    shift, limit = 7, 18
    right = np.zeros_like(left)
    right[:, :-shift] = left[:, shift:]
    y, x = np.mgrid[RADIUS:len(left) - RADIUS, RADIUS:left.shape[1] - RADIUS]
    points = np.column_stack((y.ravel(), x.ravel()))
    _, reference = image_matches(left, right, limit, points, side, prior)
    _, got, _ = predict_grid(left, right, limit, side, prior, 5, 9, cfg["device"])
    for name, values in reference.items():
        np.testing.assert_allclose(got[name].ravel(), values, atol=3e-8, rtol=0, err_msg=name)
    probe = got["full_winner"][10:15, 20:45]
    assert (probe == shift).all()
    return dict(points=len(points), known_disparity=shift, shift_supported_pixels=probe.size)


def keep_best(eligible, score, budget):
    indices = np.flatnonzero(eligible)
    if len(indices) == budget:
        return eligible.copy()
    ranking = np.argsort(-score.ravel()[indices], kind="stable")
    kept = np.zeros(eligible.size, dtype=bool)
    kept[indices[ranking[:budget]]] = True
    return kept.reshape(eligible.shape)


def score_maps(maps, gaps, choices, reference, support, prior, cohort, scene):
    regions = np.zeros(reference.shape, dtype=np.uint8)
    regions[support["interior"]] = 1
    regions[support["depth_edge"]] = 2
    regions[support["outside_right"]] = 3
    assert np.array_equal(support["common"], (regions == 1) | (regions == 2))
    groups = dict(combined=support["common"], depth_edge=regions == 2, interior=regions == 1)
    present = {name: array > 0 for name, array in maps.items()}
    image_budget = min(int(present[name].sum()) for name in ("full7", "learned"))
    statuses, rows, locations = {}, [], []
    common = groups["combined"]
    original_err = abs(maps["full7"] - reference)
    original_good = present["full7"] & (original_err <= prior["reference_tolerance_px"])
    original_bad = present["full7"] & ~original_good
    for name, prediction in maps.items():
        output = present[name]
        error = np.subtract(prediction, reference, out=np.full(reference.shape, np.inf), where=common)
        error = abs(error)
        right = output & (error <= prior["reference_tolerance_px"])
        wrong = output & common & ~right
        bad4 = output & common & (error > 4.)
        switched = choices.get(name, np.zeros(reference.shape, dtype=bool))
        flags = output.astype(np.uint8) * FLAGS["present"]
        for keep, kind in ((right, "correct"), (bad4, "bad4"), (switched, "switched")):
            flags[keep] |= FLAGS[kind]
        blind = None
        if name in ("full7", "learned"):
            blind = keep_best(output, gaps[name], image_budget)
            flags[blind] |= FLAGS["image_budget"]
        for region, mask in groups.items():
            if not mask.any():
                continue
            use = output & mask
            same_locations = present["full7"] & use
            matched = None
            budget = None
            if name != SGBM:
                budget = min(int((present[k] & mask).sum()) for k in POLICIES)
                matched = keep_best(use, gaps[name], budget)
                flags[matched] |= FLAGS["combined_budget" if region == "combined" else "region_budget"]
            rows.append(dict(cohort=cohort, scene=scene, region=region, policy=name,
                             pixels=int(mask.sum()), coverage=int(use.sum()),
                             correct=int((right & mask).sum()), wrong=int((wrong & mask).sum()),
                             bad4=int((bad4 & mask).sum()), switched=int((switched & mask).sum()),
                             gained_correct=int((right & ~original_good & mask).sum()),
                             lost_correct=int((original_good & ~right & mask).sum()),
                             removed_wrong=int((original_bad & ~wrong & mask).sum()),
                             added_wrong=int((wrong & ~original_bad & mask).sum()),
                             matched_outputs=budget, matched_correct=int((matched & right).sum()) if matched is not None else None,
                             matched_wrong=int((matched & wrong).sum()) if matched is not None else None,
                             image_budget_total=image_budget if blind is not None else None,
                             image_budget_retained=int((blind & mask).sum()) if blind is not None else None,
                             image_budget_correct=int((blind & right & mask).sum()) if blind is not None else None,
                             image_budget_wrong=int((blind & wrong & mask).sum()) if blind is not None else None,
                             mae_px=float(error[use].mean()) if use.any() else None,
                             same_locations=int(same_locations.sum()),
                             same_locations_mae_px=float(error[same_locations].mean()) if same_locations.any() else None,
                             full_same_locations_mae_px=float(original_err[same_locations].mean()) if same_locations.any() else None))
        statuses[name] = flags
        locations.append(dict(cohort=cohort, scene=scene, policy=name, image_pixels=reference.size,
                              emitted=int(output.sum()), scored=int((output & common).sum()),
                              outside_right_reference=int((regions == 3).sum()),
                              outside_right_outputs=int((output & (regions == 3)).sum()),
                              other_unscored_outputs=int((output & (regions == 0)).sum())))
    return rows, locations, dict(regions=regions, states=np.stack(list(statuses.values())))


def summary(scored, settings):
    groups = defaultdict(dict)
    for row in scored:
        groups[row["cohort"], row["region"]].setdefault(row["policy"], []).append(row)
    rng = np.random.default_rng(settings["seed"])
    result = []
    for (cohort, region), by_method in sorted(groups.items()):
        full = by_method["full7"]
        n = len(full)
        resampled = rng.integers(0, n, (settings["bootstrap_repetitions"], n))
        for policy, rows in by_method.items():
            assert [r["scene"] for r in rows] == [r["scene"] for r in full]
            statistics = {}
            for key in KEYS:
                if rows[0][key] is None:
                    continue
                observed = np.array([r[key] / r["pixels"] for r in rows])
                difference = observed - [r[key] / r["pixels"] for r in full]
                statistics[key] = dict(mean=float(observed.mean()), delta=float(difference.mean()),
                                       interval=np.quantile(difference[resampled].mean(axis=1), (.025, .975)),
                                       scenes_better=int((difference > 0).sum()), scenes_worse=int((difference < 0).sum()))
            result.append(dict(cohort=cohort, region=region, policy=policy, scenes=n,
                               pixels=sum(r["pixels"] for r in rows), measures=statistics))
    return result


def render_summary(folder, aggregated, timings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compare = ("rgb_all", "learned", "transfer")
    labels = ("All RGB windows", "Learned switch", "Fit on other dataset")
    lookup = {(r["cohort"], r["region"], r["policy"]): r["measures"] for r in aggregated}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained", sharex=True)
    for row, cohort in enumerate(("trainQ", "mobile2021")):
        for col, (key, title) in enumerate((("correct", "Native output"), ("matched_correct", "Same output count per region"))):
            axis = axes[row, col]
            for offset, (region, label, color) in enumerate((("depth_edge", "Depth edges", "#287766"),
                                                              ("interior", "Interior", "#a96b4b"))):
                values = [lookup[cohort, region, policy][key] for policy in compare]
                mean = np.array([100 * v["delta"] for v in values])
                low, high = np.array([np.array(v["interval"]) * 100 for v in values]).T
                x = np.arange(len(labels)) + .29 * (offset - .5)
                axis.bar(x, mean, .29, color=color, label=label)
                axis.vlines(x, low, high, color="#22252c", linewidth=1.15)
            axis.axhline(0, linewidth=.8, color="#22252c")
            axis.set(title=f"{cohort} | {title}", ylabel="Correct outputs vs full 7x7 (pp)")
            axis.set_xticks(range(len(labels)), labels, rotation=10)
            axis.grid(axis="y", alpha=.2)
    axes[0, 0].legend(fontsize=9, frameon=False)
    axes[0, 0].set_title("trainQ | Native output")
    figure_runtime = f"Median runtime: full 7×7 {1000 * np.median([r['full_only_s'] for r in timings]):.0f} ms, " \
                     f"both windows and selection {1000 * np.median([r['selected_s'] for r in timings]):.0f} ms"
    fig.suptitle("Complete stereo maps\n" + figure_runtime, fontsize=13)
    fig.savefig(folder / "dense-window-summary.png", dpi=155)
    plt.close(fig)


def render_maps(folder, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    outcome = ListedColormap(["#e7e8ed", "#257463", "#bd4d39"])
    plot, axes = plt.subplots(len(examples), 4, figsize=(12, 6.7), layout="constrained", squeeze=False)
    for col, title in enumerate(("Left camera", "Full 7×7 window", "Learned switch", "Change in correct output")):
        axes[0, col].set_title(title)
    for line, (name, (rgb, reference, maps, data)) in enumerate(examples.items()):
        axes[line, 0].imshow(rgb)
        axes[line, 0].text(.02, .98, name, color="white", transform=axes[line, 0].transAxes, va="top",
                           bbox={"facecolor": "#1b2638", "alpha": .75, "pad": 3, "edgecolor": "none"})
        valid = (data["regions"] > 0) & (data["regions"] < 3)
        lo, hi = np.quantile(reference[valid], (.02, .98))
        for axis, method in zip(axes[line, 1:3], ("full7", "learned"), strict=True):
            axis.imshow(np.ma.masked_less(maps[method], 1), cmap="magma", vmin=lo, vmax=hi)
        first, last = (data["states"][POLICIES.index(method)] & FLAGS["correct"] != 0 for method in ("full7", "learned"))
        highlights = np.where(last & ~first, 1, np.where(first & ~last, 2, 0))
        axes[line, 3].imshow(highlights, cmap=outcome, vmin=0, vmax=2, interpolation="nearest")
        for axis in axes[line]:
            axis.set_axis_off()
    plot.legend(handles=[Patch(color="#257463", label="Correct output gained"),
                         Patch(color="#bd4d39", label="Correct output lost")],
                loc="outside lower center", ncol=2, frameon=False)
    plot.savefig(folder / "dense-disparity-examples.png", dpi=155)
    plt.close(plot)


def main():
    setup = document(SPEC)[STAGE]
    folder, base, verification = scope(OUT, setup["gate_attempt"])
    measured_assets = {key: value for key, value in base["input_sha256"].items() if key.startswith("sources/datasets/")}
    inputs = [folder / "run.json", verification, folder / "models.json", folder / "point-decisions.csv",
              *(ROOT / path for path in base["input_sha256"])]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    helpers = [Path(__file__).with_name(name) for name in (
        "stereo_dense_match.py", "stereo_surface_gate.py", "stereo_surface_support.py", "stereo_ambiguity.py",
        "stereo_photometry.py", "stereo_border_support.py", "stereo_epipolar.py", "stereo.py")]
    gate = document(folder / "result.json")["settings"]
    inputs.append(folder / "result.json")
    source_dir = OUT / f"{SUPPORT}-{gate['support_attempt']:03d}"
    side = document(source_dir / "result.json")["settings"]
    prior = document(OUT / f"{PREVIOUS}-{side['previous_attempt']:03d}/result.json")["settings"]
    models = {(row["method"], row["fold"]): row for row in document(folder / "models.json")}
    points = defaultdict(list)
    for row in csv_rows(folder / "point-decisions.csv"):
        points[row["cohort"], row["scene"]].append(row)
    assert len(models) == 48
    reported_sgbm = Path(getfile(build_matcher))
    with run(STAGE, Path(__file__), inputs, (PHOTO_SPEC, EPIPOLAR_SPEC, *helpers), SPEC) as (out, cfg):
        received = document(out / "run.json")["input_sha256"]
        assert all(received[name] == digest for name, digest in measured_assets.items())
        parent_assets = base["output_sha256"].keys() & received.keys()
        assert all(received[name] == base["output_sha256"][name] for name in parent_assets)
        cv2.setNumThreads(cfg["cpu_threads"])
        torch.set_num_threads(cfg["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        check = synthetic_check(side, prior, cfg)
        rows, unscored, times, audit, evidence, examples, roster = [], [], [], {}, {}, {}, []
        for index, (cohort, scene) in enumerate(scene_names(photo)):
            left, right, gt, mask, calib, _ = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
            limit = int(calib["ndisp"])
            args = (left, right, limit, side, prior, cfg["row_batch"], cfg["column_batch"], cfg["device"])
            runs = {}
            for both in (True, False) if index % 2 else (False, True):
                started = perf_counter()
                gray, fields, breakdown = predict_grid(*args, both=both)
                outputs = scene_choices(fields, models, gate, cohort, scene) if both else None
                runs[both] = (gray, fields, breakdown, outputs, perf_counter() - started)
            _, vanilla, _, _, baseline = runs[False]
            gray, fields, breakdown, (maps, gaps, choices, expected), dense = runs[True]
            for name in vanilla:
                np.testing.assert_array_equal(vanilla[name], fields[name], err_msg=name)
            key = f"{cohort}__{scene}"
            audit[key] = check_old_sample(fields, choices, expected, points.pop((cohort, scene)))
            audit[key]["same_full_baseline"] = True
            margin = (RADIUS, RADIUS)
            maps = {name: np.pad(arr, margin, constant_values=-1) for name, arr in maps.items()}
            gaps = {name: np.pad(arr, margin, constant_values=0) for name, arr in gaps.items()}
            choices = {name: np.pad(arr, margin, constant_values=False) for name, arr in choices.items()}
            started = perf_counter()
            right_gray = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
            native, sgbm_parameters = match(gray, right_gray, calib, "none")
            sgbm_seconds = perf_counter() - started
            maps[SGBM] = np.where(usable(native, calib), native, -1)
            support = scoring_regions(gt, mask, gray, limit, epipolar)
            scores, missing, data = score_maps(maps, gaps, choices, gt, support, prior, cohort, scene)
            for name, arr in data.items():
                evidence[f"{key}/{name}"] = arr
            if cfg["examples"].get(cohort) == scene:
                examples[key] = (left, gt, maps, data)
            np.savez_compressed(out / f"disparity-{key}.npz", **maps)
            rows.extend(scores)
            unscored.extend(missing)
            times.append(dict(cohort=cohort, scene=scene, height=len(gray), width=gray.shape[1],
                              full_only_s=baseline, selected_s=dense, overhead_ratio=dense / baseline,
                              native_sgbm_s=sgbm_seconds, native_sgbm_num_disparities=sgbm_parameters["numDisparities"],
                              **breakdown))
            roster.append(dict(cohort=cohort, scene=scene, key=key, shape=gt.shape, disparity_limit=limit))
            print(f"{cohort} {scene}: {gt.size:,} pixels, full {baseline:.3f}s, switch {dense:.3f}s, "
                  f"sample mismatches {sum(audit[key]['discrete_differences'].values())}", flush=True)
        assert not points
        aggregated = summary(rows, gate)
        dev_core.csvout(out / "scene-scores.csv", rows)
        dev_core.csvout(out / "image-coverage.csv", unscored)
        dev_core.csvout(out / "runtime.csv", times)
        dev_core.dump(out / "sample-check.json", audit)
        np.savez_compressed(out / "score-masks.npz", **evidence)
        render_summary(out, aggregated, times)
        render_maps(out, examples)
        dev_core.dump(out / "result.json", dict(
            scenes=roster, settings=cfg, gate_sha256=base["output_sha256"][(folder / "models.json").relative_to(ROOT).as_posix()],
            score_policies=[*POLICIES, SGBM], score_mask_flags=FLAGS,
            summary=aggregated, synthetic_check=check, matched_images=len(evidence) // 2,
            matched_pixels=sum(np.prod(r["shape"]) for r in roster),
            sgbm_source_sha256=dev_core.legacy.sha(reported_sgbm), opencv=cv2.__version__, torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if cfg["device"] == "cuda" else "CPU",
            runtime_scope="Image-only matching plus selector for the dense arms. SGBM is the native CPU operating point.",
        ))


if __name__ == "__main__":
    main()
