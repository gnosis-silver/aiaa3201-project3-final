"""Measure one reading on common NYUv2 development pixels."""
from __future__ import annotations

from collections import defaultdict
import csv

import h5py
import numpy as np

from protocol import CI, DATA, DEVELOPMENT, ROOT, current_depth, cv_tables, dev_core, document, event, fingerprints
from sites import BASELINE_TABLE, DEPTH_RANGE, INSET, POLICIES, TARGET, config_paths

DISKS = INSET
NOISE = .05
OFFSETS = ((0, -8), (0, 8), (-8, 0), (8, 0))
CENTER = (0, 0, 0.)
CONDITIONS = {
    "ideal": (CENTER,),
    "noise_5cm": ((0, 0, -NOISE), (0, 0, NOISE)),
    "offset_8px": tuple((dx, dy, 0.) for dx, dy in OFFSETS),
    "combined": tuple((dx, dy, error) for dx, dy in OFFSETS for error in (-NOISE, NOISE)),
    "projected_sensor": (CENTER,),
}
BASES = ("unidepth", "existing_calibration")
ANCESTRY = ("AbsRel", "RMSE", "delta1")
FIELDS = ("AbsRel", "RMSE", "error", "false_include", "false_exclude", "near_threshold_error",
          "false_positive_rate", "false_negative_rate", "corrected_fraction", "new_error_fraction")


def score_mask(gt, coordinates):
    y, x = np.ogrid[CI[0], CI[1]]
    keep = dev_core.valid_gt(gt[CI])
    for p in coordinates.values():
        keep &= (x-p["x"])**2 + (y-p["y"])**2 > DISKS**2
    return keep


def scaled_reading(gt, x, y, ideal_noise, denominator):
    value = float(gt[y,x])
    if not DEPTH_RANGE[0] <= value <= DEPTH_RANGE[1]:
        return 1., None
    value += ideal_noise
    if not DEPTH_RANGE[0] <= value <= DEPTH_RANGE[1]:
        return 1., None
    return value/denominator, value


def score_values(pred, gt, near, near_limit, previous_wrong):
    classified = pred <= TARGET
    fp, fn = classified & ~near, ~classified & near
    wrong = fp | fn
    delta = abs(pred-gt)
    return dict(AbsRel=float(np.mean(delta/gt)), RMSE=float(np.sqrt(np.mean(delta*delta))), error=float(wrong.mean()),
                false_include=float(fp.mean()), false_exclude=float(fn.mean()),
                near_threshold_error=float(np.mean(wrong[near_limit])) if near_limit.any() else None,
                false_positive_rate=float(np.count_nonzero(fp)/np.count_nonzero(~near)) if not near.all() else None,
                false_negative_rate=float(np.count_nonzero(fn)/np.count_nonzero(near)) if near.any() else None,
                corrected_fraction=float(np.mean(previous_wrong & ~wrong)),
                new_error_fraction=float(np.mean(~previous_wrong & wrong)))


def best_cutoff(original, near):
    """Minimum pixel error for a threshold on an ordered prediction vector."""
    order = original.argsort(kind="stable")
    scores = original[order]
    increments = np.where(near[order], -1, 1)
    mistakes = np.r_[np.count_nonzero(near), np.count_nonzero(near)+np.cumsum(increments)]
    boundaries = np.r_[0, np.flatnonzero(scores[:-1] != scores[1:])+1, len(scores)]
    best_count = int(mistakes[boundaries].min())
    candidates = boundaries[mistakes[boundaries] == best_count]
    cutoffs = np.r_[float(scores[0])-1e-6, scores][candidates]
    best = int(np.argmin(abs(cutoffs-TARGET)))
    return dict(pixels=len(scores), best_threshold_m=float(cutoffs[best]), min_error=best_count/len(scores),
                original_error=float(np.mean((original <= TARGET) != near)))


def average_trial(scores):
    return {key: float(np.mean([row[key] for row in scores])) if scores[0][key] is not None else None for key in FIELDS}


def grouped_summary(records):
    kinds = defaultdict(list)
    for r in records:
        kinds[r["base"], r["condition"], r["policy"]].append(r)
    result = defaultdict(lambda: defaultdict(dict))
    for (base, condition, policy), rows in kinds.items():
        groups = defaultdict(list)
        for r in rows:
            groups[r["scene"]].append(r)
        fields = FIELDS+("usable_fraction", "mean_abs_scale_change")
        per_scene = {}
        for scene, block in groups.items():
            per_scene[scene] = {f: float(np.mean(known)) if (known := [r[f] for r in block if r[f] is not None])
                                else None for f in fields}
        family_mean = {f: float(np.mean(vals)) if (vals := [r[f] for r in per_scene.values() if r[f] is not None])
                       else None for f in fields}
        image_mean = {f: float(np.mean(vals)) if (vals := [r[f] for r in rows if r[f] is not None]) else None
                      for f in fields}
        result[base][condition][policy] = dict(scenes=len(groups), images=len(rows), scene_mean=family_mean,
                                              image_mean=image_mean)
    return result


def paired_summary(records, reference_policy, alternative):
    index = defaultdict(dict)
    for r in records:
        if r["policy"] in (reference_policy, alternative):
            index[r["base"], r["condition"], r["id"]][r["policy"]] = r
    groups = defaultdict(lambda: defaultdict(list))
    for (base, condition, _), a in index.items():
        if len(a) < 2:
            continue
        p, q = a[reference_policy], a[alternative]
        groups[base, condition][p["scene"]].append(paired_deltas(p, q))
    out = defaultdict(dict)
    rng = np.random.default_rng(32011119)
    for (base, condition), scenes in groups.items():
        evidence = {}
        for key in ("AbsRel", "RMSE", "error", "near_threshold_error"):
            means = np.array([np.mean(vals) for rows in scenes.values()
                              if (vals := [r[key] for r in rows if r[key] is not None])])
            if not len(means):
                continue
            n = len(means)
            bootstrap = rng.choice(means, size=(3000, n), replace=True).mean(axis=1)
            evidence[key] = dict(scenes=n, mean=float(means.mean()), better=int(np.count_nonzero(means < -1e-10)),
                                 worse=int(np.count_nonzero(means > 1e-10)), interval=np.quantile(bootstrap,[.025,.975]))
        out[base][condition] = evidence
    return out


def paired_deltas(reference, alternative):
    fields = ("AbsRel", "RMSE", "error", "near_threshold_error")
    return {name: alternative[name]-reference[name] if reference[name] is not None else None for name in fields}


def load_tables():
    ids, groups, folds, models, old = cv_tables()
    with BASELINE_TABLE.open(encoding="utf-8", newline="") as file:
        old_base = {int(r["sample_id_python"]): r for r in csv.DictReader(file)}
    assert set(old_base) == set(ids)
    return ids, groups, folds, models, old, old_base


def check_baseline(image_id, pred, strict, gt, old, old_base, maxima):
    for name, value, table in zip(BASES, (pred, strict), (old_base, old), strict=True):
        score = dev_core.legacy.evaluate_image(value, gt)
        for key in ANCESTRY:
            delta = abs(score[key]-float(table[image_id][key]))
            maxima[name][key] = max(maxima[name][key], delta)
            assert delta < 1e-7, (image_id, name, key, delta)


def mechanics():
    pred = np.array([1., 2., 2., 3., 5.])
    truth = np.array([True, True, False, False, False])
    result = best_cutoff(pred, truth)
    assert result["min_error"] == .2 and result["best_threshold_m"] == 2.
    gt = np.array([[1., 0., 2.]])
    assert scaled_reading(gt, 1, 0, 0., 2.) == (1., None)
    assert scaled_reading(gt, 2, 0, .05, 1.) == (2.05, 2.05)


def evaluate(run, selected):
    mechanics()
    assert document(selected/"run.json")["status"] == "completed"
    frozen = document(selected/"result.json")
    roster_path = selected/"sites.json"
    assert dev_core.legacy.sha(roster_path) == frozen["frozen_sites_sha256"]
    roster = {int(r["id"]):r for r in document(roster_path)}
    ids, groups, folds, models, old, old_base = load_tables()
    assert ids == sorted(roster) and len(roster) == 795
    dev_core.legacy.assert_development(ids)
    p_paths = [DEVELOPMENT/"raw_predictions"/f"{image_id:04}.npy" for image_id in ids]
    receipt = fingerprints([DATA, *config_paths(), *p_paths, selected/"result.json", selected/"run.json", roster_path])
    assert all(receipt[path] == digest for path, digest in frozen["input_sha256"].items())
    records, oracle, reading_rows, scene_rows = [], [], [], []
    parity = {name: {metric:0. for metric in ANCESTRY} for name in BASES}
    with h5py.File(DATA,"r") as data:
        for n, image_id in enumerate(ids, 1):
            rgb = data["images"][image_id].transpose(2,1,0)
            gt = data["depths"][image_id].T
            sensor = data["rawDepths"][image_id].T
            raw = dev_core.legacy.pred(image_id)
            adjusted, _ = current_depth(raw, image_id, folds, models, rgb)
            adjusted = np.clip(adjusted, *DEPTH_RANGE)
            check_baseline(image_id, raw, adjusted, gt, old, old_base, parity)
            coords = roster[image_id]["sites"]
            keep = score_mask(gt, coords)
            y = gt[CI][keep].astype(np.float64)
            near = y <= TARGET
            near_limit = abs(y-TARGET) <= .25
            ref_ok = {name: bool(dev_core.valid_gt(gt[p["y"],p["x"]])) for name, p in coords.items()}
            sensor_ok = {name: bool(dev_core.valid_gt(sensor[p["y"],p["x"]])) for name, p in coords.items()}
            pair_same = coords["stable"]["x"] == coords["threshold"]["x"] and coords["stable"]["y"] == coords["threshold"]["y"]
            flags = dict(both_classes=bool(near.any() and not near.all()),
                         threshold_in_reach=abs(coords["threshold"]["predicted_m"]-TARGET) <= .20,
                         complete_sensor=all(sensor_ok.values()), stable_threshold_same=pair_same)
            identity = dict(id=image_id, scene=groups[image_id], fold=folds[image_id], pixels=len(y))
            scene_rows.append(dict(**identity, **flags, reference_near_pixels=int(near.sum()),
                                   near_threshold_pixels=int(near_limit.sum()),
                                   threshold_predicted_m=coords["threshold"]["predicted_m"],
                                   stable_predicted_m=coords["stable"]["predicted_m"],
                                   **{f"{p}_ideal_available":support for p,support in ref_ok.items()},
                                   **{f"{p}_sensor_available":support for p,support in sensor_ok.items()}))
            unidepth = np.clip(raw, *DEPTH_RANGE)
            for name, depth in zip(BASES, (unidepth, adjusted), strict=True):
                predicted = depth[CI][keep].astype(np.float64)
                previous_wrong = (predicted <= TARGET) != near
                no_read = score_values(predicted, y, near, near_limit, previous_wrong)
                for condition in CONDITIONS:
                    records.append(dict(**identity, **flags, base=name, condition=condition, policy="no_read",
                                        usable_fraction=0., mean_abs_scale_change=0., **no_read))
                optimum = best_cutoff(predicted, near)
                assert optimum["min_error"] <= no_read["error"]+1e-12
                oracle.append(dict(**identity, base=name, **{k:v for k,v in optimum.items() if k != "pixels"}))
                for policy, p in coords.items():
                    x0, y0 = p["x"], p["y"]
                    denominator = float(depth[y0,x0])
                    if name == "unidepth":
                        assert denominator == p["predicted_m"]
                    scores = {}
                    for condition, perturb in CONDITIONS.items():
                        source = sensor if condition == "projected_sensor" else gt
                        trials, shifts = [], []
                        seen = 0
                        for dx, dy, noise in perturb:
                            spec = (condition == "projected_sensor", dx, dy, noise)
                            if spec not in scores:
                                factor, measurement = scaled_reading(source, x0+dx, y0+dy, noise, denominator)
                                q = np.clip(factor*predicted, *DEPTH_RANGE)
                                scores[spec] = score_values(q, y, near, near_limit, previous_wrong), factor, measurement
                                reading_rows.append(dict(**identity, policy=policy, base=name, reading_source="raw" if spec[0] else "filled",
                                                         dx=dx, dy=dy, noise_m=noise, predicted_m=denominator,
                                                         measurement_m=measurement, factor=factor))
                            metrics, factor, measurement = scores[spec]
                            trials.append(metrics)
                            shifts.append(abs(factor-1))
                            seen += measurement is not None
                        records.append(dict(**identity, **flags, base=name, condition=condition, policy=policy,
                                            usable_fraction=seen/len(perturb), mean_abs_scale_change=float(np.mean(shifts)),
                                            **average_trial(trials)))
            if n % 100 == 0:
                event("single_reading_scored", images=n)
    dev_core.csvout(run/"per_image.csv", records)
    dev_core.csvout(run/"readings.csv", reading_rows)
    dev_core.csvout(run/"scoring_masks.csv", scene_rows)
    dev_core.csvout(run/"threshold_oracle.csv", oracle)
    complete = [r for r in records if r["condition"] == "projected_sensor" and r["complete_sensor"]]
    groups_to_report = {"all":records, "mixed_images":[r for r in records if r["both_classes"]],
                        "predicted_threshold_reachable":[r for r in records if r["threshold_in_reach"]],
                        "complete_sensor":complete}
    oracle_means = {}
    for base in BASES:
        by_scene = defaultdict(list)
        for row in oracle:
            if row["base"] == base:
                by_scene[row["scene"]].append(row["min_error"])
        oracle_means[base] = float(np.mean([np.mean(values) for values in by_scene.values()]))
    return dict(images=len(ids), scenes=len(set(groups.values())), official_full_crop_parity=parity,
                cohorts={tag:grouped_summary(rows) for tag, rows in groups_to_report.items()},
                comparisons={tag:paired_summary(rows, "stable", "threshold") for tag, rows in groups_to_report.items()},
                threshold_vs_median=paired_summary(records, "median_depth", "threshold"),
                optimal_threshold_scene_mean_error=oracle_means,
                mask_counts=dict(scored_pixels=sum(r["pixels"] for r in scene_rows),
                                 all_policies_distinct=sum(len({(p["x"],p["y"]) for p in row["sites"].values()})==3
                                                           for row in roster.values()),
                                 stable_threshold_same=sum(r["stable_threshold_same"] for r in scene_rows),
                                 both_classes=sum(r["both_classes"] for r in scene_rows),
                                 threshold_in_reach=sum(r["threshold_in_reach"] for r in scene_rows),
                                 complete_sensor=sum(r["complete_sensor"] for r in scene_rows)),
                input_sha256=receipt)

