"""Rebuild selected pixel decisions and check all published round-nine totals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import file_digest
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from experiment import (ALPHAS, CI, CONDITIONS, COVERAGES, DATA, METRICS, OLD_SCORES, OUTPUT, ROOT,
                        SELECTIVE_METRICS, SITE, TARGET, calibration, close, csv_rows, cv_tables,
                        dev_core, document, raw_mapping)


@cache
def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def index(path, *fields):
    rows = csv_rows(path)
    mapped = {tuple(r[f] for f in fields): r for r in rows}
    assert len(rows) == len(mapped), path
    return mapped


def verify_receipts(fit, score, analysis):
    inputs, outputs = {}, {}
    for location in (fit, score, analysis):
        summary = document(location/"result.json")
        run = document(location/"run.json") if location != analysis else summary
        assert run["status"] == "completed"
        for name, expected in run["source_sha256"].items():
            snapshot = location/"source_snapshot"/name if location != analysis else ROOT/name
            assert digest(snapshot) == expected, name
        for container, key in ((summary, "input_sha256"), (run, "output_sha256")):
            target = inputs if key == "input_sha256" else outputs
            for path, expected in container[key].items():
                assert digest(ROOT/path) == expected, path
                target[path] = expected
        for name in ("run.json", "result.json"):
            path = location/name
            if path.is_file():
                outputs[path.relative_to(ROOT).as_posix()] = digest(path)
    alpha = fit/"selected_alpha.json"
    assert inputs[alpha.relative_to(ROOT).as_posix()] == document(fit/"result.json")["frozen_alpha_sha256"]
    formal = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    qa = document(formal/"QA.json")
    assert qa["sample_count"] == 654
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert digest(formal/filename) == qa[key]
    return dict(checksummed_input_files=len(inputs), published_sha256=outputs, official_654_receipt_verified=True)


def scene_metric(rows, field):
    values = defaultdict(list)
    for r in rows:
        values[r["scene"]].append(float(r[field]))
    return fmean(fmean(partition) for partition in values.values())


def verify_fit(fit, ids, scenes, folds):
    frozen = document(fit/"selected_alpha.json")
    table = index(fit/"fit_candidates.csv", "id", "held_fold", "alpha")
    assert len(table) == 9540
    for fold, choice in frozen.items():
        train = [i for i in ids if int(fold) != folds[i]]
        held = set(ids)-set(train)
        assert not {scenes[i] for i in train}.intersection(scenes[i] for i in held)
        assert len(train) == choice["train_images"] and len(held) == choice["held_images"]
        assert len({scenes[i] for i in train}) == choice["train_scenes"]
        assert len({scenes[i] for i in held}) == choice["held_scenes"]
        for alpha, expected in choice["candidate_errors"].items():
            rows = [table[str(i), fold, alpha] for i in train]
            assert all(r["scene"] == scenes[i] and int(r["image_fold"]) == folds[i] for i, r in zip(train, rows, strict=True))
            close(scene_metric(rows, "error"), expected)
        winner = min(choice["candidate_errors"], key=lambda a: (choice["candidate_errors"][a], float(a)))
        close(winner, choice["alpha"])
    return table


def check_pixel_totals(scales, deferrals, ids, scenes, folds, selected):
    assert len(scales) == len(ids)*len(CONDITIONS)*(len(ALPHAS)+1) == 14310
    assert len(deferrals) == len(ids)*len(CONDITIONS)*len(COVERAGES)*5 == 23850
    old = {(r["id"], r["condition"], r["policy"]): r for r in csv_rows(OLD_SCORES/"per_image.csv")
           if r["base"] == "existing_calibration" and r["condition"] in CONDITIONS and r["policy"] in (SITE, "no_read")}
    reading_points = defaultdict(list)
    for r in csv_rows(OLD_SCORES/"readings.csv"):
        if r["base"] == "existing_calibration" and r["policy"] == SITE:
            reading_points[r["id"]].append(r)
    counts = Counter()
    for i in map(str, ids):
        scene, fold = scenes[int(i)], str(folds[int(i)])
        for condition, specs in CONDITIONS.items():
            whole = {policy: scales[i, condition, policy] for policy in ("held_partial", *map(str, ALPHAS))}
            points = [r for r in reading_points[i] if (int(r["dx"]), int(r["dy"]), float(r["noise_m"])) in specs
                      and (r["reading_source"] == "raw") == (condition == "projected_sensor")]
            available = sum(r["measurement_m"] != "" for r in points)
            assert len(points) == len(specs)
            counts[condition] += available
            for policy, row in whole.items():
                assert row["scene"] == scene and row["fold"] == fold
                assert int(row["trials"]) == len(specs) and int(row["available_trials"]) == available
                close(row["error"], float(row["false_include"]) + float(row["false_exclude"]))
                if policy in ("0.0", "1.0"):
                    prior = old[i, condition, "no_read" if policy == "0.0" else SITE]
                    assert row["pixels"] == prior["pixels"]
                    for field in METRICS:
                        close(row[field], prior[field])
                if policy == "held_partial":
                    alpha = selected[fold]["alpha"]
                    close(row["alpha"], alpha)
                    for field in METRICS:
                        close(row[field], whole[str(alpha)][field])
                if not available:
                    for field in METRICS:
                        close(row[field], whole["0.0"][field])
            for pct in COVERAGES:
                for decision, policy in (("no_read", "0.0"), ("full", "1.0"), ("held_partial", "held_partial")):
                    original = whole[policy]
                    label = (i, condition, str(pct), decision)
                    rules = ("distance",) if decision == "no_read" else ("distance", "flip_first")
                    for method in rules:
                        row = deferrals[*label, method]
                        pixels = int(row["pixels"])
                        answered, deferred = int(row["answered"]), int(row["deferred"])
                        assert row["pixels"] == original["pixels"] and answered == pixels*pct//100
                        assert answered+deferred == pixels and row["scene"] == scene and row["fold"] == fold
                        assert row["trials"] == original["trials"] and row["available_trials"] == original["available_trials"]
                        close(row["alpha"], original["alpha"])
                        close(row["error"], float(row["false_include"]) + float(row["false_exclude"]))
                        close(deferred, float(row["deferred_wrong"]) + float(row["deferred_correct"]))
                        close(float(original["error"])*pixels, float(row["error"])*answered + float(row["deferred_wrong"]))
                        assert 0 <= float(row["deferred_flips"]) <= deferred
                        if method == "flip_first":
                            d = deferrals[*label, "distance"]
                            assert d["answered"] == row["answered"] and d["deferred"] == row["deferred"]
                            assert float(row["deferred_flips"]) >= float(d["deferred_flips"])
                            assert 0 <= float(row["swapped_from_distance"]) <= deferred
                        if not available:
                            baseline = deferrals[i, condition, str(pct), "no_read", "distance"]
                            for field in SELECTIVE_METRICS:
                                close(row[field], baseline[field])
    assert counts == {"ideal": 795, "combined": 6360, "projected_sensor": 730}
    assert sum(int(scales[str(i), "ideal", "0.0"]["pixels"]) for i in ids) == 187302466
    return counts


def count_errors(depth, truth, answer):
    out = depth[answer] <= TARGET
    near = truth[answer] <= TARGET
    return np.count_nonzero(out & ~near), np.count_nonzero(near & ~out)


def independently_score(prediction, truth, factor, alpha):
    adjusted = np.clip(prediction * (factor**alpha), .001, 10.)
    in_error, out_error = count_errors(adjusted, truth, slice(None))
    n = len(truth)
    numeric = dict(error=(in_error+out_error)/n, false_include=in_error/n, false_exclude=out_error/n,
                   AbsRel=np.mean(abs(adjusted-truth)/truth), RMSE=np.sqrt(np.mean((adjusted-truth)**2)))
    margin = abs(np.log(adjusted/TARGET))
    flips = (prediction <= TARGET) != (adjusted <= TARGET)
    ordinary = np.argsort(margin, kind="stable")
    prioritized = np.lexsort((np.arange(n), margin, ~flips))
    ranking = [("distance", ordinary)]
    if alpha:
        ranking.append(("flip_first", prioritized))
    deferred = {}
    for pct in COVERAGES:
        budget = n-n*pct//100
        reference = ordinary[:budget]
        for rule, order in ranking:
            discard = order[:budget]
            kept = order[budget:]
            accept_in, accept_out = count_errors(adjusted, truth, kept)
            skipped_wrong = in_error+out_error-accept_in-accept_out
            deferred[pct, rule] = dict(error=(accept_in+accept_out)/len(kept), false_include=accept_in/len(kept),
                                       false_exclude=accept_out/len(kept), deferred_wrong=skipped_wrong,
                                       deferred_correct=budget-skipped_wrong, deferred_flips=np.count_nonzero(flips[discard]),
                                       swapped_from_distance=len(np.setdiff1d(reference, discard, assume_unique=True)))
    return numeric, deferred


def pixel_check(ids, folds, models, chosen, fit, scales, deferrals, examples):
    points = {r["id"]: r["sites"] for r in document(OLD_SCORES.parent/"sites-001/sites.json")}
    picks = {next(i for i in ids if folds[i] == fold) for fold in {folds[i] for i in ids}}
    picks.update(e["id"] for e in examples.values())
    with h5py.File(DATA, "r") as data:
        for i in sorted(picks):
            image, fold = str(i), folds[i]
            raw = dev_core.legacy.pred(i)
            truth_full, projected = data["depths"][i].T, data["rawDepths"][i].T
            rgb = data["images"][i].transpose(2, 1, 0) if any(m["risk_strict"].get("requires_rgb") for m in models.values()) else None
            features = calibration.features(raw, rgb)
            vertical, horizontal = np.ogrid[CI[0], CI[1]]
            truth = truth_full[CI]
            available = np.isfinite(truth) & (truth >= .001) & (truth <= 10.)
            for p in points[i].values():
                available &= ((horizontal-p["x"])**2+(vertical-p["y"])**2) > 18**2
            truth = truth[available].astype(np.float64)
            x, y = (points[i][SITE][f] for f in ("x", "y"))
            for other, model in models.items():
                if other == "all" or other == str(fold):
                    continue
                fit_depth = np.clip(raw_mapping(raw, model["risk_strict"], features), .001, 10.)
                fit_factor = float(truth_full[y, x])/float(fit_depth[y, x])
                for alpha in ALPHAS[1:-1]:
                    row = fit[image, other, str(alpha)]
                    fit_near = fit_depth[CI][available].astype(np.float64) * fit_factor**alpha <= TARGET
                    close(row["error"], np.mean(fit_near != (truth <= TARGET)))
                    close(row["factor"], fit_factor)
            estimate = np.clip(raw_mapping(raw, models[str(fold)]["risk_strict"], features), .001, 10.)
            predicted = estimate[CI][available].astype(np.float64)
            assert len(predicted) == int(scales[image, "ideal", "0.0"]["pixels"])
            partial = chosen[str(fold)]["alpha"]
            for condition, specs in CONDITIONS.items():
                sample = projected if condition == "projected_sensor" else truth_full
                factors = []
                for dx, dy, noise in specs:
                    observed = float(sample[y+dy, x+dx])
                    factors.append((observed+noise)/float(estimate[y, x]) if .001 <= observed <= 10.
                                   and .001 <= observed+noise <= 10. else 1.)
                for label, policy, alpha in (("no_read", "0.0", 0.), ("full", "1.0", 1.), ("held_partial", "held_partial", partial)):
                    scores = [independently_score(predicted, truth, factor, alpha) for factor in dict.fromkeys(factors)]
                    score_by_factor = dict(zip(dict.fromkeys(factors), scores, strict=True))
                    row = scales[image, condition, policy]
                    for field in METRICS:
                        close(row[field], fmean(score_by_factor[s][0][field] for s in factors))
                    for pct, rule in scores[0][1]:
                        row = deferrals[image, condition, str(pct), label, rule]
                        for field in SELECTIVE_METRICS:
                            close(row[field], fmean(score_by_factor[s][1][pct, rule][field] for s in factors))
    return sorted(picks)


def check_summaries(analysis, scales, deferrals):
    published_scale = csv_rows(analysis/"scale_summary.csv")
    published_deferral = csv_rows(analysis/"deferral_summary.csv")
    assert len(published_scale) == 24 and len(published_deferral) == 40
    for entry in published_scale:
        rows = [r for r in scales.values() if r["condition"] == entry["condition"] and r["policy"] == entry["policy"]
                and (entry["cohort"] == "all" or r["available_trials"] == "1")]
        assert len(rows) == int(entry["images"]) and len({r["scene"] for r in rows}) == int(entry["scenes"])
        for field in METRICS:
            close(entry[field], scene_metric(rows, field))
        worsened = [float(r["error"]) - float(scales[r["id"], r["condition"], "0.0"]["error"]) for r in rows]
        assert sum(d > .10 for d in worsened) == int(entry["more_than_10pp"])
        assert sum(d > .05 for d in worsened) == int(entry["more_than_5pp"])
    for entry in published_deferral:
        rows = [r for r in deferrals.values() if all(r[k] == entry[k] for k in ("condition", "coverage_pct", "decision", "rule"))
                and (entry["cohort"] == "all" or r["available_trials"] == "1")]
        assert len(rows) == int(entry["images"]) and len({r["scene"] for r in rows}) == int(entry["scenes"])
        for field in ("error", "false_include", "false_exclude"):
            close(entry[field], scene_metric(rows, field))
    paired = csv_rows(analysis/"paired_intervals.csv")
    rng = np.random.default_rng(32011120)
    ids = sorted({r["id"] for r in scales.values()}, key=int)
    for entry in paired:
        condition, ref, alt, metric = (entry[k] for k in ("condition", "reference", "alternative", "metric"))
        changes = defaultdict(list)
        for i in ids:
            if entry["comparison"] == "scale":
                r, s = scales[i, condition, ref], scales[i, condition, alt]
            else:
                key = (i, condition, entry["coverage_pct"], entry["decision"])
                r, s = deferrals[*key, ref], deferrals[*key, alt]
            changes[r["scene"]].append(float(s[metric])-float(r[metric]))
        delta = np.array([fmean(changes[k]) for k in sorted(changes)])
        compare = rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1)
        lo, hi = np.percentile(compare, [2.5, 97.5])
        close(entry["mean"], delta.mean())
        close(entry["lower_95"], lo)
        close(entry["upper_95"], hi)
        assert len(delta) == int(entry["scenes"]) == 249
        assert np.count_nonzero(delta < -1e-10) == int(entry["scene_better"])
        assert np.count_nonzero(delta > 1e-10) == int(entry["scene_worse"])
    assert len(paired) == 36
    return len(published_scale), len(published_deferral), len(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("fit", 2), ("score", 2), ("analysis", 1)):
        parser.add_argument(f"--{name}-attempt", default=default, type=int)
    args = parser.parse_args()
    if min(args.fit_attempt, args.score_attempt, args.analysis_attempt) < 1:
        parser.error("attempt numbers must be positive")
    fit = OUTPUT/f"fit-{args.fit_attempt:03}"
    score = OUTPUT/f"score-{args.score_attempt:03}"
    analysis = OUTPUT/f"analysis-{args.analysis_attempt:03}"
    receipt = verify_receipts(fit, score, analysis)
    ids, scenes, folds, models, _ = cv_tables()
    assert len(ids) == 795 and len(set(scenes.values())) == 249
    selected = document(fit/"selected_alpha.json")
    fit_data = verify_fit(fit, ids, scenes, folds)
    scales = index(score/"per_image_scale.csv", "id", "condition", "policy")
    deferrals = index(score/"per_image_deferral.csv", "id", "condition", "coverage_pct", "decision", "rule")
    counts = check_pixel_totals(scales, deferrals, ids, scenes, folds, selected)
    examples = document(analysis/"examples.json")
    picks = pixel_check(ids, folds, models, selected, fit_data, scales, deferrals, examples)
    summaries = check_summaries(analysis, scales, deferrals)
    output_path = OUTPUT if (args.fit_attempt, args.score_attempt, args.analysis_attempt) == (2, 2, 1) else analysis
    dev_core.dump(output_path/"DELIVERY_QA.json", dict(status="passed", checked_utc=dev_core.stamp(),
                  selected_runs=[fit.name, score.name, analysis.name], fit_rows=len(fit_data), scale_rows=len(scales),
                  deferral_rows=len(deferrals), usable_readings=counts, sample_ids_rescored=picks,
                  summary_rows=dict(scale=summaries[0], deferral=summaries[1], scene_bootstrap=summaries[2]),
                  verifier_sha256=digest(Path(__file__)), **receipt))
    print(f"Verified {len(fit_data)} fit rows, {len(scales)} scale rows and {len(deferrals)} matched-coverage rows.")


if __name__ == "__main__":
    main()
