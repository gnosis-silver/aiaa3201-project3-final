"""Compare saved and recomputed stereo candidates on the same reference coordinates."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import build_matcher, family, usable
from stereo_experiment import candidate_cost, gray
from stereo_local_scores import axis_depth
from stereo_surface_gate import EPIPOLAR_SPEC, PHOTO_SPEC, mobile_scene, scoring_regions, train_scene


STAGE = "stereo-candidate-ledger"
SPEC = Path(__file__).with_name("stereo_candidate_ledger_spec.json")
OUTPUTS = ROOT / "outputs/part3"
PILOTS = OUTPUTS / "research-pilots-20261127"
DENSE = PILOTS / "stereo-surface-dense-001"
BORDER = PILOTS / "stereo-border-001"
NATIVE = PILOTS / "stereo-local-resolution-002"
MONO = {"trainQ": OUTPUTS / "round7-20261119/train-predict-002/arrays",
        "mobile2021": OUTPUTS / "round7-20261119/mobile-predict-004/arrays"}
CANDIDATES = ("sgbm", "bm", "full_window", "same_side", "mono_fill", "real_window", "reflect_window", "native_crop")


def baseline_and_filters(left, right, calib, baseline):
    observations = {}
    for key, param, value in (("original", None, None), ("without_uniqueness", "setUniquenessRatio", 0),
                               ("without_speckle", "setSpeckleWindowSize", 0)):
        matcher, _ = build_matcher("sgbm", calib)
        if param:
            getattr(matcher, param)(value)
        d = matcher.compute(left, right).astype(np.float32) / 16
        observations[key] = np.where(usable(d, calib), d, -1)
    np.testing.assert_array_equal(observations["original"], baseline)
    return observations


def available_prediction(array, calib):
    return np.where(usable(array, calib), array, np.nan)


def make_candidates(cohort, scene, left, right, calib, registered, width, native):
    source = DENSE / f"disparity-{cohort}__{scene}.npz"
    with np.load(source, allow_pickle=False) as dense:
        values = [dense[name].astype(np.float32) for name in ("sgbm_native", "full7", "rgb_all")]
    base, full, side = values
    lg, rg = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (left, right)]
    bm, _ = build_matcher("bm", calib)
    bm_output = bm.compute(lg, rg).astype(np.float32) / 16
    with np.load(MONO[cohort] / f"{scene}.npz", allow_pickle=False) as saved:
        if "fill_current" in saved:
            filled, stereo_before = saved["fill_current"], saved["initial"]
        else:
            raise ValueError(f"Missing mono fill for {cohort}/{scene}")
    assert filled.shape == base.shape
    mono = np.where(~usable(stereo_before, calib), filled, -1)
    pf = "mobile" if cohort == "mobile2021" else cohort
    with np.load(BORDER / f"{pf}-{scene}.npz", allow_pickle=False) as stored:
        local, reflect = [stored[k] for k in ("paths_full_lr", "reflect_full_lr")]
        assert local.shape == reflect.shape == (base.shape[0], width)
        np.testing.assert_array_equal(stored["reference"], registered[:, :width])
    extend = lambda a: np.pad(a, ((0, 0), (0, base.shape[1] - a.shape[1])), constant_values=-1)
    local_native = native[f"{scene}__shared_crop"] if cohort == "mobile2021" else np.full_like(local, -1)
    sets = (base, bm_output, full, side, mono, extend(local), extend(reflect), extend(local_native))
    np.testing.assert_array_equal(np.shape(sets), (len(CANDIDATES), *base.shape))
    return np.stack([available_prediction(a, calib) for a in sets]), baseline_and_filters(lg, rg, calib, base)


def score_sets(candidates, reference, subsets, calib, tags, cfg):
    threshold, bad_cut = cfg["tolerances_disparity_px"]
    good = abs(candidates - reference[None]) <= threshold
    avail = np.isfinite(candidates)
    focal_baseline = calib["focal_px"] * calib["baseline"] / 1000
    offset = calib["doffs"]
    target_depth = axis_depth(reference, focal_baseline, offset)
    error_m = abs(axis_depth(candidates, focal_baseline, offset) - target_depth[None])
    hit_cm = np.isfinite(error_m) & (error_m <= cfg["depth_tolerance_m"])
    part, gains = [], []
    for region, points in subsets.items():
        if not points.any():
            continue
        coverage = avail[:, points]
        hits = good[:, points]
        count = int(points.sum())
        n_base = int(hits[0].sum())
        for j, method in enumerate(CANDIDATES):
            error = abs(candidates[j, points] - reference[points])
            present = int(coverage[j].sum())
            part.append(dict(**tags, region=region, candidate=method, points=count, output=present,
                             correct=int(hits[j].sum()), bad4=int((coverage[j] & (error > bad_cut)).sum()),
                             absent=count-present,
                             valid_mae_px=float(error[coverage[j]].mean()) if present else None,
                             hit_5cm=int(hit_cm[j, points].sum()),
                             newly_correct=int((hits[j] & ~hits[0]).sum()),
                             exclusive_correct=int((hits[j] & (hits.sum(axis=0) == 1)).sum())))
        for treatment, j in (("fill", ~coverage[0]), ("replace", coverage[0] & ~hits[0])):
            gained = hits[1:, j]
            jv = coverage[1:, j]
            gains.append(dict(**tags, region=region, action=treatment, points=int(j.sum()),
                              no_candidate=int((~jv.any(axis=0)).sum()),
                              only_incorrect=int((jv.any(axis=0) & ~gained.any(axis=0)).sum()),
                              any_correct=int(gained.any(axis=0).sum())))
        gains.append(dict(**tags, region=region, action="all", points=count,
                          no_candidate=int((~coverage.any(axis=0)).sum()),
                          only_incorrect=int((coverage.any(axis=0) & ~hits.any(axis=0)).sum()),
                          any_correct=int(hits.any(axis=0).sum()), baseline_correct=n_base))
    return part, gains, good


def compare_selectors(candidates, left, right, good, subsets, tags, cfg):
    left, right = gray(left), gray(right)
    _, x = np.indices(left.shape)
    runtime = np.isfinite(candidates) & (x[None] - candidates >= cfg["geometric_window_margin_px"])
    runtime &= (x[None] - candidates < left.shape[1] - cfg["geometric_window_margin_px"])
    has_base = np.isfinite(candidates[0])
    distance = np.abs(candidates - candidates[0])
    runtime[1:] &= (~has_base[None]) | (distance[1:] >= .5)
    costs = np.stack([candidate_cost(left, right, np.nan_to_num(a, nan=-1.)) for a in candidates])
    agree = np.stack([np.sum(np.abs(candidates - a[None]) <= cfg["vote_disparity_radius_px"], axis=0) - 1 for a in candidates])
    scores = {"photometric": costs, "agreement": costs - cfg["vote_cost_weight"] * agree}
    rows = []
    for action, shape in (("fill", ~has_base), ("replace", has_base)):
        choice_possible = runtime[1:].any(axis=0) & shape
        for name, score in scores.items():
            allowed = np.where(runtime[1:], score[1:], np.inf)
            best = np.argmin(allowed, axis=0) + 1
            best_score = np.take_along_axis(allowed, (best - 1)[None], axis=0)[0]
            priority = best_score if action == "fill" else best_score - scores[name][0]
            pool = np.flatnonzero(choice_possible)
            order = pool[np.argsort(priority.ravel()[pool], kind="stable")]
            for fraction in cfg["budget_fractions"]:
                used = order[:max(1, int(round(candidates[0].size * fraction)))]
                active = np.zeros_like(choice_possible)
                active.ravel()[used] = True
                selected_truth = np.take_along_axis(good, best[None], axis=0)[0]
                for region, mask in subsets.items():
                    enrolled = active & mask
                    baseline_correct = good[0] & enrolled
                    newly_correct = enrolled & selected_truth
                    possible = enrolled & (good[1:] & runtime[1:]).any(axis=0)
                    rows.append(dict(**tags, region=region, action=action, selector=name,
                                     image_budget=fraction, selected_image=len(used), selected_scored=int(enrolled.sum()),
                                     possible_correct=int(possible.sum()),
                                     fixed=int((newly_correct & ~baseline_correct).sum()),
                                     broken=int((~newly_correct & baseline_correct).sum()),
                                     still_wrong=int((enrolled & ~newly_correct).sum())))
    return rows


def filter_rows(values, gt, subsets, tags):
    rows = []
    base = values["original"]
    base_good = abs(base - gt) <= 1
    for name in ("without_uniqueness", "without_speckle"):
        unlocked = values[name]
        for region, domain in subsets.items():
            extra = domain & (unlocked > 0) & (base <= 0)
            removed = domain & (unlocked <= 0) & (base > 0)
            changed = domain & (unlocked > 0) & (base > 0) & (unlocked != base)
            rows.append(dict(**tags, filter=name, region=region, extra=int(extra.sum()),
                             extra_correct=int((extra & (abs(unlocked-gt) <= 1)).sum()),
                             lost=int(removed.sum()), lost_correct=int((removed & base_good).sum()),
                             changed_shared=int(changed.sum()),
                             changed_shared_correct_delta=int((changed & (abs(unlocked-gt) <= 1)).sum()) -
                                                          int((changed & base_good).sum())))
    return rows


def aggregate(rows, keys, fields):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in keys)].append(row)
    return [dict(**dict(zip(keys, group, strict=True)), scenes=len(bucket),
                 **{key: sum(r.get(key, 0) for r in bucket) for key in fields})
            for group, bucket in bins.items()]


def figure(folder, source):
    subset = [r for r in source if r["region"] == "common" and r["action"] in ("fill", "replace")]
    assert len(subset) == 4
    labels = [f"{r['cohort']} · {r['action']}" for r in subset]
    fig, ax = plt.subplots(figsize=(8.3, 4.1), constrained_layout=True)
    low = np.zeros(len(subset))
    for name, label, color in (("no_candidate", "No output", "#b5b7b3"),
                             ("only_incorrect", "Only incorrect candidates", "#ae654b"),
                             ("any_correct", "At least one correct", "#347e84")):
        portion = np.asarray([100 * r[name] / r["points"] for r in subset])
        ax.barh(labels, portion, left=low, label=label, color=color)
        low += portion
    ax.set(xlim=(0, 100), xlabel="Share of SGBM gaps or wrong matches (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, fontsize=8)
    fig.savefig(folder / "candidate-coverage.png", dpi=150)
    plt.close(fig)


def main():
    plans = {(prefix, p.stem.split("__", 1)[1]): p for p in DENSE.glob("disparity-*.npz")
             for prefix in [p.stem.split("__")[0].removeprefix("disparity-")]}
    assert [sum(k[0] == cohort for k in plans) for cohort in MONO] == [12, 11]
    input_data = [EPIPOLAR_SPEC, PHOTO_SPEC, NATIVE / "matches.npz", *(plans.values())]
    for cohort, scene in plans:
        input_data.extend([MONO[cohort] / f"{scene}.npz",
                           BORDER / f"{'mobile' if cohort == 'mobile2021' else cohort}-{scene}.npz"])
    paths = [Path(sys.modules[name].__file__) for name in ("stereo", "stereo_surface_gate", "stereo_experiment",
                                                          "stereo_photometry", "stereo_border_support", "stereo_epipolar",
                                                          "stereo_local_scores")]
    with run(STAGE, Path(__file__), input_data, paths, SPEC) as (folder, cfg):
        photo = document(PHOTO_SPEC)["stereo-photometry"]
        geometry = document(EPIPOLAR_SPEC)["stereo-epipolar"]
        records, limits, selected, filters = [], [], [], []
        with np.load(NATIVE / "matches.npz", allow_pickle=False) as native:
            for cohort, scene in sorted(plans):
                lf, rg, gt, visible, calib, _ = train_scene(scene) if cohort == "trainQ" else mobile_scene(scene, photo)
                parent = document(BORDER / "result.json")["scenes"]
                saved = next(r for r in parent if r["scene"] == scene and r["cohort"] == ("mobile" if cohort == "mobile2021" else "trainQ"))
                width = saved["left_width"]
                grayscale = cv2.cvtColor(lf, cv2.COLOR_RGB2GRAY)
                region = scoring_regions(gt, visible, grayscale, int(calib["ndisp"]), geometry)
                common = region["common"]
                strip = np.arange(gt.shape[1])[None] < width
                domains = dict(common=common, left_strip=common & strip,
                               edge=region["depth_edge"], interior=region["interior"])
                tags = dict(cohort=cohort, scene=scene, group=family(scene) if cohort == "trainQ" else scene)
                candidate, filter_maps = make_candidates(cohort, scene, lf, rg, calib, gt, width, native)
                a, b, good = score_sets(candidate, gt, domains, calib, tags, cfg)
                records.extend(a)
                limits.extend(b)
                selected.extend(compare_selectors(candidate, lf, rg, good, domains, tags, cfg))
                filters.extend(filter_rows(filter_maps, gt, domains, tags))
                print(f"{cohort} {scene}: {int(common.sum())} co-visible reference pixels", flush=True)
        result = []
        for label, table in (("by-candidate", records), ("candidate-limits", limits), ("selections", selected), ("filters", filters)):
            columns = list(dict.fromkeys(k for row in table for k in row))
            completed = [{k: row.get(k) for k in columns} for row in table]
            dev_core.csvout(folder / f"{label}.csv", completed)
        count_fields = ("points", "no_candidate", "only_incorrect", "any_correct", "baseline_correct")
        aggregate_limits = aggregate(limits, ("cohort", "region", "action"), count_fields)
        for row in aggregate_limits:
            assert row["points"] == sum(row[k] for k in count_fields[1:4])
        aggregate_select = aggregate(selected, ("cohort", "region", "action", "selector", "image_budget"),
                                     ("selected_image", "selected_scored", "possible_correct", "fixed", "broken", "still_wrong"))
        dev_core.dump(folder / "result.json", dict(limits=aggregate_limits, selectors=aggregate_select,
                      filter_effect=aggregate(filters, ("cohort", "region", "filter"),
                      ("extra","extra_correct","lost","lost_correct","changed_shared","changed_shared_correct_delta"))))
        figure(folder, aggregate_limits)


if __name__ == "__main__":
    main()
