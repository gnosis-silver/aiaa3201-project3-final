"""Fit and score a partial global scale and matched deferral on NYUv2."""
from __future__ import annotations

from collections import defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

TOOLS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TOOLS/"research_20261118"), str(TOOLS/"research_round8_20261119")]

from protocol import CI, DATA, ROOT, calibration, cv_tables, dev_core, document, event, fingerprints, raw_mapping
from score import CONDITIONS as PRIOR_CONDITIONS, scaled_reading, score_mask, score_values
from sites import DEPTH_RANGE, TARGET

import h5py
import numpy as np

OUTPUT = ROOT/"outputs/part3/round9-20261119"
ROUND8 = ROOT/"outputs/part3/round8-20261119"
OLD_SCORES = ROUND8/"score-001"
BASE = "existing_calibration"
SITE = "median_depth"
ALPHAS = (0., .25, .5, .75, 1.)
CONDITIONS = {c: PRIOR_CONDITIONS[c] for c in ("ideal", "combined", "projected_sensor")}
COVERAGES = (90, 95)
METRICS = ("error", "false_include", "false_exclude", "AbsRel", "RMSE")
SELECTIVE_METRICS = ("error", "false_include", "false_exclude", "deferred_wrong", "deferred_correct",
                     "deferred_flips", "swapped_from_distance")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(observed, expected):
    assert isclose(float(observed), float(expected), abs_tol=1e-12, rel_tol=1e-12), (observed, expected)


def scene_means(rows, key):
    values = defaultdict(list)
    for row in rows:
        values[row["scene"]].append(float(row[key]))
    return {scene: fmean(samples) for scene, samples in sorted(values.items())}


def verify_round8():
    qa_path = ROUND8/"DELIVERY_QA.json"
    qa = document(qa_path)
    assert qa["status"] == "passed"
    previous_result = document(OLD_SCORES/"result.json")
    paths = [ROOT/name for name in previous_result["input_sha256"]]
    paths.extend(OLD_SCORES/name for name in ("result.json", "scoring_masks.csv", "per_image.csv", "readings.csv"))
    receipt = fingerprints([qa_path, *paths])
    for name, expected in previous_result["input_sha256"].items():
        assert receipt[name] == expected, name
    for path in paths[-4:]:
        name = path.relative_to(ROOT).as_posix()
        assert receipt[name] == qa["published_sha256"][name], name
    return receipt


def load_roster():
    ids, scenes, folds, models, _ = cv_tables()
    dev_core.legacy.assert_development(ids)
    sites = {r["id"]: r for r in document(ROUND8/"sites-001/sites.json")}
    masks = {int(r["id"]): r for r in csv_rows(OLD_SCORES/"scoring_masks.csv")}
    assert set(ids) == set(sites) == set(masks)
    assert len({scenes[i] for i in ids}) == len({(scenes[i], folds[i]) for i in ids}) == 249
    assert all(sites[i]["scene"] == scenes[i] == masks[i]["scene"] and sites[i]["fold"] == folds[i] == int(masks[i]["fold"])
               for i in ids)
    return ids, scenes, folds, {int(f): models[str(f)]["risk_strict"] for f in sorted(set(folds.values()))}, sites, masks


def fit(run):
    receipt = verify_round8()
    ids, scenes, folds, models, sites, masks = load_roster()
    trial_rows = defaultdict(list)
    needs_rgb = any(m.get("requires_rgb") for m in models.values())
    with h5py.File(DATA, "r") as data:
        for count, i in enumerate(ids, 1):
            depth = dev_core.legacy.pred(i)
            rgb = data["images"][i].transpose(2, 1, 0) if needs_rgb else None
            features = calibration.features(depth, rgb)
            truth = data["depths"][i].T
            points = sites[i]["sites"]
            keep = score_mask(truth, points)
            known = truth[CI][keep] <= TARGET
            assert int(masks[i]["pixels"]) == len(known)
            x, y = (points[SITE][k] for k in ("x", "y"))
            for fold, model in models.items():
                if folds[i] == fold:
                    continue
                calibrated = np.clip(raw_mapping(depth, model, features), *DEPTH_RANGE)
                ratio, reading = scaled_reading(truth, x, y, 0., float(calibrated[y, x]))
                predicted = calibrated[CI][keep].astype(np.float64)
                for alpha in ALPHAS[1:-1]:
                    near = predicted * ratio**alpha <= TARGET
                    trial_rows[fold, alpha].append(dict(id=i, scene=scenes[i], image_fold=folds[i], held_fold=fold,
                                                       alpha=alpha, pixels=len(near), measurement_m=reading, factor=ratio,
                                                       error=float(np.mean(near != known))))
            if count % 200 == 0:
                event("fit_inputs_scored", images=count)
    selected = {}
    for fold in models:
        fit_ids = [i for i in ids if folds[i] != fold]
        held_ids = [i for i in ids if folds[i] == fold]
        assert not ({scenes[i] for i in fit_ids} & {scenes[i] for i in held_ids})
        candidates = {}
        for alpha in ALPHAS[1:-1]:
            rows = trial_rows[fold, alpha]
            assert [r["id"] for r in rows] == fit_ids
            candidates[alpha] = fmean(scene_means(rows, "error").values())
        selected[fold] = dict(alpha=min(candidates, key=lambda a: (candidates[a], a)),
                              candidate_errors=candidates, train_images=len(fit_ids), held_images=len(held_ids),
                              train_scenes=len({scenes[i] for i in fit_ids}), held_scenes=len({scenes[i] for i in held_ids}))
    dev_core.csvout(run/"fit_candidates.csv", [r for v in trial_rows.values() for r in v])
    dev_core.dump(run/"selected_alpha.json", selected)
    return dict(input_sha256=receipt, images=len(ids), scenes=len(set(scenes.values())), fit_rows=sum(map(len, trial_rows.values())),
                frozen_alpha_sha256=dev_core.legacy.sha(run/"selected_alpha.json"))


def nearest(margin, count):
    """Row-major order resolves ties without a full pixel sort."""
    if not count:
        return np.empty(0, dtype=np.intp)
    boundary = np.partition(margin, count - 1)[count - 1]
    earlier = np.flatnonzero(margin < boundary)
    tied = np.flatnonzero(margin == boundary)[:count - len(earlier)]
    return np.concatenate((earlier, tied))


def selected_for_deferral(margin, count, flips=None):
    mask = np.zeros(len(margin), dtype=bool)
    if flips is None or not np.any(flips):
        mask[nearest(margin, count)] = True
        return mask
    changed = np.flatnonzero(flips)
    take = min(count, len(changed))
    mask[changed[nearest(margin[changed], take)]] = True
    if take < count:
        unchanged = np.flatnonzero(~flips)
        mask[unchanged[nearest(margin[unchanged], count - take)]] = True
    return mask


def deferral_scores(predicted, known_near, without_reading, allow_flip_priority):
    near = predicted <= TARGET
    flips = near != without_reading
    far_error = near & ~known_near
    near_error = known_near & ~near
    wrong = far_error | near_error
    margin = np.abs(np.log(predicted/TARGET))
    rows = {}
    for pct in COVERAGES:
        answered = len(near)*pct//100
        count = len(near) - answered
        distance = selected_for_deferral(margin, count)
        alternatives = [("distance", distance)]
        if allow_flip_priority:
            alternatives.append(("flip_first", selected_for_deferral(margin, count, flips)))
        for method, skipped in alternatives:
            assert np.count_nonzero(skipped) == count
            n_in = np.count_nonzero(far_error & ~skipped)
            n_out = np.count_nonzero(near_error & ~skipped)
            skipped_wrong = int(np.count_nonzero(skipped & wrong))
            rows[pct, method] = dict(answered=answered, deferred=count, error=(n_in+n_out)/answered,
                                     false_include=n_in/answered, false_exclude=n_out/answered,
                                     deferred_wrong=skipped_wrong, deferred_correct=count-skipped_wrong,
                                     deferred_flips=int(np.count_nonzero(skipped & flips)),
                                     swapped_from_distance=int(np.count_nonzero(distance & ~skipped)))
    return rows


def trial_scores(predicted, truth, near, near_limit, original_wrong, ratio, selected, zero, zero_deferral):
    whole, selective = {0.: zero}, {0.: zero_deferral}
    base = predicted <= TARGET
    for alpha in ALPHAS[1:]:
        updated = np.clip(predicted*ratio**alpha, *DEPTH_RANGE)
        whole[alpha] = score_values(updated, truth, near, near_limit, original_wrong)
        if alpha in (0., selected, 1.):
            selective[alpha] = deferral_scores(updated, near, base, allow_flip_priority=alpha != 0.)
    return whole, selective


def key_reading(i, source, dx, dy, noise):
    return i, source, int(dx), int(dy), float(noise)


def load_comparison():
    scores = {}
    for row in csv_rows(OLD_SCORES/"per_image.csv"):
        if row["base"] == BASE and row["condition"] in CONDITIONS and row["policy"] in ("no_read", SITE):
            scores[int(row["id"]), row["condition"], row["policy"]] = row
    reads = {}
    for row in csv_rows(OLD_SCORES/"readings.csv"):
        if row["base"] == BASE and row["policy"] == SITE:
            reads[key_reading(int(row["id"]), row["reading_source"], row["dx"], row["dy"], row["noise_m"])] = row
    return scores, reads


def check_read(row, measured, factor, denominator):
    close(row["predicted_m"], denominator)
    close(row["factor"], factor)
    if measured is None:
        assert row["measurement_m"] == ""
    else:
        close(row["measurement_m"], measured)


def score(run, fit_run):
    receipt = verify_round8()
    assert document(fit_run/"run.json")["status"] == "completed"
    fit_result = document(fit_run/"result.json")
    assert receipt == fit_result["input_sha256"]
    coefficients = fit_run/"selected_alpha.json"
    assert dev_core.legacy.sha(coefficients) == fit_result["frozen_alpha_sha256"]
    receipt.update(fingerprints([coefficients, fit_run/"fit_candidates.csv", fit_run/"result.json", fit_run/"run.json"]))
    selected = {int(f): entry["alpha"] for f, entry in document(coefficients).items()}
    assert set(selected.values()) <= set(ALPHAS[1:-1])
    ids, scenes, folds, models, sites, masks = load_roster()
    historical, old_readings = load_comparison()
    numeric, decisions = [], []
    with h5py.File(DATA, "r") as data:
        for count, i in enumerate(ids, 1):
            pred = dev_core.legacy.pred(i)
            fold = folds[i]
            rgb = data["images"][i].transpose(2, 1, 0) if models[fold].get("requires_rgb") else None
            features = calibration.features(pred, rgb)
            estimated = np.clip(raw_mapping(pred, models[fold], features), *DEPTH_RANGE)
            gt, sensor = data["depths"][i].T, data["rawDepths"][i].T
            points = sites[i]["sites"]
            keep = score_mask(gt, points)
            x, y = (points[SITE][k] for k in ("x", "y"))
            truth = gt[CI][keep].astype(np.float64)
            predicted = estimated[CI][keep].astype(np.float64)
            near = truth <= TARGET
            near_limit = abs(truth - TARGET) <= .25
            original_near = predicted <= TARGET
            original_wrong = original_near != near
            zero = score_values(predicted, truth, near, near_limit, original_wrong)
            zero_deferral = deferral_scores(predicted, near, original_near, allow_flip_priority=False)
            alpha = selected[fold]
            identity = dict(id=i, scene=scenes[i], fold=fold, pixels=len(truth))
            assert len(truth) == int(masks[i]["pixels"])
            assert np.count_nonzero(near) == int(masks[i]["reference_near_pixels"])
            cache = {}
            for condition, specs in CONDITIONS.items():
                prior_source = "raw" if condition == "projected_sensor" else "filled"
                source = sensor if prior_source == "raw" else gt
                trials = []
                availability = []
                for dx, dy, noise in specs:
                    denominator = float(estimated[y, x])
                    ratio, measured = scaled_reading(source, x+dx, y+dy, noise, denominator)
                    check_read(old_readings[key_reading(i, prior_source, dx, dy, noise)], measured, ratio, denominator)
                    if ratio not in cache:
                        cache[ratio] = trial_scores(predicted, truth, near, near_limit, original_wrong, ratio, alpha, zero, zero_deferral)
                    trials.append(cache[ratio])
                    availability.append(measured is not None)
                trial_meta = dict(**identity, condition=condition, trials=len(specs), available_trials=sum(availability))
                for strength, label in [*((a, str(a)) for a in ALPHAS), (alpha, "held_partial")]:
                    stats = {key: fmean(trial[0][strength][key] for trial in trials) for key in METRICS}
                    if label in ("0.0", "1.0"):
                        key = "no_read" if strength == 0. else SITE
                        for field, value in stats.items():
                            close(historical[i, condition, key][field], value)
                    numeric.append(dict(**trial_meta, policy=label, alpha=strength, **stats))
                for strength, label in ((0., "no_read"), (1., "full"), (alpha, "held_partial")):
                    for (pct, rule), first in trials[0][1][strength].items():
                        stats = {key: fmean(trial[1][strength][pct, rule][key] for trial in trials) for key in SELECTIVE_METRICS}
                        decisions.append(dict(**trial_meta, decision=label, alpha=strength, rule=rule, coverage_pct=pct,
                                              answered=first["answered"], deferred=first["deferred"], **stats))
            if count % 80 == 0:
                event("matched_conditions_scored", images=count)
    dev_core.csvout(run/"per_image_scale.csv", numeric)
    dev_core.csvout(run/"per_image_deferral.csv", decisions)
    return dict(input_sha256=receipt, images=len(ids), scenes=len(set(scenes.values())), selected_by_fold=selected,
                scale_rows=len(numeric), deferral_rows=len(decisions), historical_scores_verified=True)
