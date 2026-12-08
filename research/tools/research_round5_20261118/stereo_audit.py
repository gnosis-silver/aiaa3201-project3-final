"""Measure where independent stereo proposals can improve completion."""
from __future__ import annotations

from collections import defaultdict
import csv

import cv2
import numpy as np

from nyu_experiments import panel
from protocol import dev_core, document, event, fingerprints
from stereo_experiment import DATASET, candidate_cost, disparity_view, family, gray, read_pfm, usable
from stereo_inputs import CONFIRMED_PRECISION, FIXED, GRIDS, HISTORICAL_AUDIT, NATURAL_AUDIT, TOLERANCE


def load_arrays(path):
    with np.load(path, allow_pickle=False) as file:
        return {name: file[name] for name in file.files}


def read_table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_reference(scene):
    directory = DATASET/"gt"/scene
    gt = read_pfm(directory/"disp0GT.pfm").squeeze()
    mask = cv2.imread(str(directory/"mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == gt.shape and set(np.unique(mask)) <= {0, 128, 255}
    return gt, mask


def reference_groups(initial, gt, mask):
    holes = ~np.isfinite(initial) | (initial <= 0)
    scoring = holes & np.isfinite(gt) & (gt > 0)
    x_right = np.arange(gt.shape[1])-gt
    in_frame = (x_right >= 0) & (x_right <= gt.shape[1]-1)
    groups = {
        "outside_right": scoring & ~in_frame,
        "in_frame_not_shared": scoring & in_frame & (mask != 255),
        "shared": scoring & in_frame & (mask == 255),
    }
    assert np.array_equal(sum(groups.values()), scoring)
    return holes, scoring, groups


def record_counts(region, accept, gt, match, old):
    correct = accept & (abs(match-gt) <= TOLERANCE)
    near_a = abs(old["simple"]-match) <= TOLERANCE
    near_b = abs(old["residual"]-match) <= TOLERANCE
    nearest_error = np.minimum(abs(old["simple"]-gt), abs(old["residual"]-gt))
    current_error = abs(old["current"]-gt)
    return dict(reference_pixels=int(region.sum()),
                accepted=int(np.count_nonzero(region & accept)),
                accepted_correct=int(np.count_nonzero(region & correct)),
                accepted_correct_neither_near_match=int(np.count_nonzero(region & correct & ~(near_a | near_b))),
                accepted_correct_neither_near_truth=int(np.count_nonzero(region & correct & (nearest_error > TOLERANCE))),
                accepted_correct_current_wrong=int(np.count_nonzero(region & correct & (current_error > TOLERANCE))),
                current_wrong=int(np.count_nonzero(region & (current_error > TOLERANCE))),
                no_match_current_wrong=int(np.count_nonzero(region & ~accept & (current_error > TOLERANCE))))


def threshold_rows(scene, a, gt, score):
    rows = []
    for matcher, grid in GRIDS.items():
        delta = abs(a[f"{matcher}_match"]-gt)
        strength = a[f"{matcher}_strength"]
        for margin in grid:
            supported = score & (strength >= margin)
            rows.append(dict(scene=scene, family=family(scene), matcher=matcher, margin=margin,
                             total=int(score.sum()), accepted=int(supported.sum()),
                             correct=int(np.count_nonzero(supported & (delta <= TOLERANCE)))))
    return rows


def choose_margins(rows):
    families = sorted({r["family"] for r in rows})
    choices = []
    for target in families:
        training = [name for name in families if name != target]
        for matcher, grid in GRIDS.items():
            margins = []
            for margin in grid:
                per_family = defaultdict(lambda: [0, 0, 0])
                for r in rows:
                    if r["family"] in training and r["matcher"] == matcher and r["margin"] == margin:
                        values = per_family[r["family"]]
                        for i, key in enumerate(("total", "accepted", "correct")):
                            values[i] += r[key]
                coverages = [a/n for n, a, _ in per_family.values()]
                precisions = [c/a for _, a, c in per_family.values() if a]
                family_precision = float(np.mean(precisions)) if precisions else None
                margins.append(dict(margin=margin, precision=family_precision, coverage=float(np.mean(coverages)),
                                    supporting_families=len(precisions)))
            eligible = [r for r in margins if r["supporting_families"]*2 >= len(training)
                        and r["precision"] >= CONFIRMED_PRECISION]
            selected = max(eligible, key=lambda r: (r["coverage"], -r["margin"]), default=None)
            choices.append(dict(held_family=target, matcher=matcher, training_families=training,
                                selected=selected, grid=margins))
    return choices


def top_n(mask, priority, n):
    eligible = np.flatnonzero(mask)
    assert 0 <= n <= len(eligible)
    use = np.zeros_like(mask)
    order = np.argsort(-priority.ravel()[eligible], kind="stable")
    use.ravel()[eligible[order[:n]]] = True
    return use


def photo_alternative(scene, baseline, simple, residual):
    left, right = [gray(cv2.cvtColor(cv2.imread(str(DATASET/"data"/scene/f"im{i}.png")), cv2.COLOR_BGR2RGB))
                   for i in (0, 1)]
    costs = [np.where(estimate != baseline, candidate_cost(left, right, estimate), np.inf)
             for estimate in (simple, residual)]
    use_residual = costs[1] < costs[0]
    gain = candidate_cost(left, right, baseline)-np.minimum(*costs)
    return np.where(use_residual, residual, simple), gain


def method_maps(a, holes, old, historical, calib, choices, photo_proposals):
    result = dict(**old, historical_pair_choice=historical)
    fill_names = ("current", "simple", "residual")
    fills = np.stack([old[k] for k in fill_names])
    baseline = old["current"]
    photo_alternative_map, photo_alternative_gain = photo_proposals
    controls = []
    for matcher in FIXED:
        match = a[f"{matcher}_match"]
        distinct = holes & usable(match, calib) & (abs(match-baseline) > TOLERANCE)
        distances = abs(fills-match)
        nearest = np.take_along_axis(fills, distances.argmin(axis=0)[None], axis=0)[0]
        for policy, margin in (("fixed", FIXED[matcher]), ("held_family", choices[matcher])):
            suffix = f"{matcher}_{policy}"
            direct = distinct & (a[f"{matcher}_strength"] >= margin)
            photo = top_n(distinct, a[f"{matcher}_photo_gain"], int(direct.sum()))
            actual = direct & (nearest != baseline)
            assert np.all(np.isfinite(photo_alternative_gain[actual]))
            photo_old = top_n(holes & np.isfinite(photo_alternative_gain), photo_alternative_gain, int(actual.sum()))
            positive = photo_old & (photo_alternative_gain > 0)
            result[f"matched_photo_{suffix}"] = np.where(photo, match, baseline)
            result[f"restricted_{suffix}"] = np.where(direct, nearest, baseline)
            result[f"direct_{suffix}"] = np.where(direct, match, baseline)
            result[f"direct_same_sites_{suffix}"] = np.where(actual, match, baseline)
            result[f"photo_old_same_sites_{suffix}"] = np.where(actual, photo_alternative_map, baseline)
            result[f"photo_old_matched_{suffix}"] = np.where(photo_old, photo_alternative_map, baseline)
            result[f"photo_old_positive_{suffix}"] = np.where(positive, photo_alternative_map, baseline)
            controls.append(dict(matcher=matcher, policy=policy, margin=margin if np.isfinite(margin) else None,
                                 changed_pixels=int(direct.sum()), equal_photo_pixels=int(photo.sum()),
                                 photo_nonpositive=int(np.count_nonzero(photo & (a[f"{matcher}_photo_gain"] <= 0))),
                                 restricted_changes=int(actual.sum()), restricted_equal_photo=int(photo_old.sum()),
                                 restricted_positive_photo=int(positive.sum())))
    return result, controls


def errors(estimate, gt, mask):
    return np.abs(estimate[mask].astype(np.float64)-gt[mask])


def score_method(name, estimate, a, gt, score, holes, baseline_error, calib):
    assert np.array_equal(estimate[~holes], a["initial"][~holes]) and usable(estimate, calib).all()
    err = errors(estimate, gt, score)
    changed = estimate != a["current"]
    better = err+1e-6 < baseline_error
    worse = err-1e-6 > baseline_error
    bad = err > 3
    previous_bad = baseline_error > 3
    return dict(method=name, evaluated=int(score.sum()), coverage=1., mae=float(err.mean()),
                bad3=float(bad.mean()), new_bad3=int(np.count_nonzero(bad & ~previous_bad)),
                fixed_bad3=int(np.count_nonzero(~bad & previous_bad)), changed=int(changed.sum()),
                changed_scored=int(np.count_nonzero(changed & score)),
                improved_scored=int(better.sum()), worsened_scored=int(worse.sum()),
                delta_mae=float(np.mean(err-baseline_error)))


def paired_images(names, array_path):
    scene_a, scene_b = names
    a, b = [load_arrays(array_path/f"{s}.npz") for s in names]
    first, first_mask = load_reference(scene_a)
    second, second_mask = load_reference(scene_b)
    left = lambda scene: (DATASET/"data"/scene/"im0.png").read_bytes()
    assert left(scene_a) == left(scene_b) and np.array_equal(first, second)
    common = np.isfinite(first) & (first > 0) & (a["initial"] <= 0) & (b["initial"] <= 0)
    common &= (first_mask == 255) & (second_mask == 255)
    count = int(common.sum())
    assert count > 0
    rows = []
    for scene, arrays in zip(names, (a, b), strict=True):
        for matcher, margin in FIXED.items():
            accept = common & (arrays[f"{matcher}_strength"] >= margin)
            correct = accept & (abs(arrays[f"{matcher}_match"]-first) <= TOLERANCE)
            rows.append(dict(scene=scene, family=family(scene), matcher=matcher, common_pixels=count,
                             accepted=int(accept.sum()), correct=int(correct.sum()),
                             correct_coverage=float(correct.sum()/count)))
    return rows


def hole_components(scene, holes, gt, score, masks, a, proposals):
    _, labels, info, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    rows = []
    common = [name for name in proposals if name.startswith(("direct_correlation", "direct_difference",
                                                            "restricted_correlation", "restricted_difference"))]
    support = {m: a[f"{m}_strength"] >= margin for m, margin in FIXED.items()}
    baseline = a["current"]
    for label in np.unique(labels[score]):
        x, y, w, h, _ = info[label]
        rectangle = np.s_[y:y+h, x:x+w]
        local = (labels[rectangle] == label) & score[rectangle]
        cells = gt[rectangle]
        row = dict(scene=scene, family=family(scene), component=int(label), x=int(x), y=int(y),
                   width=int(w), height=int(h), pixels=int(local.sum()))
        for name, mask in masks.items():
            row[name] = int(np.count_nonzero(local & mask[rectangle]))
        target = cells[local]
        e0 = abs(baseline[rectangle][local]-target)
        row["current_mae"] = float(e0.mean())
        for name in FIXED:
            accepted = local & support[name][rectangle]
            err = abs(a[f"{name}_match"][rectangle]-cells)
            row[f"{name}_accepted"] = int(accepted.sum())
            row[f"{name}_correct"] = int(np.count_nonzero(accepted & (err <= TOLERANCE)))
        for name in common:
            estimate = proposals[name][rectangle][local]
            row[f"{name}_delta_mae"] = float((abs(estimate-target)-e0).mean())
        rows.append(row)
    assert sum(r["pixels"] for r in rows) == score.sum()
    return rows


def combined_counts(rows):
    names = ("reference_pixels", "accepted", "accepted_correct", "accepted_correct_neither_near_match",
             "accepted_correct_neither_near_truth", "accepted_correct_current_wrong", "current_wrong",
             "no_match_current_wrong")
    counts = {name: sum(r[name] for r in rows) for name in names}
    counts["correct_over_accepted"] = counts["accepted_correct"]/counts["accepted"] if counts["accepted"] else None
    counts["correct_over_scored"] = counts["accepted_correct"]/counts["reference_pixels"] if counts["reference_pixels"] else None
    return counts


def summarize_scores(rows):
    fields = ("mae", "bad3", "delta_mae")
    methods = defaultdict(lambda: defaultdict(list))
    for r in rows:
        methods[r["method"]][r["family"]].append(r)
    result = {}
    for method, grouped in methods.items():
        means = {f: {key: float(np.mean([r[key] for r in group])) for key in fields} for f, group in grouped.items()}
        deltas = [r["delta_mae"] for r in means.values()]
        result[method] = {key: float(np.mean([m[key] for m in means.values()])) for key in fields}
        result[method].update(improved_families=sum(d < -1e-6 for d in deltas), worse_families=sum(d > 1e-6 for d in deltas),
                              largest_regression=max(deltas), family_delta={f: a["delta_mae"] for f, a in means.items()})
    return result


def evidence_panel(run, scene, region, a, gt, score, estimate, method):
    left = cv2.cvtColor(cv2.imread(str(DATASET/"data"/scene/"im0.png")), cv2.COLOR_BGR2RGB)
    x, y, w, h = (region[key] for key in ("x", "y", "width", "height"))
    ys, xs = np.nonzero(score[y:y+h, x:x+w] & (estimate[y:y+h, x:x+w] != a["current"][y:y+h, x:x+w]))
    assert len(xs)
    xc, yc = x+int(np.median(xs)), y+int(np.median(ys))
    view = np.s_[max(yc-73, 0):yc+74, max(xc-110, 0):xc+111]
    truth = gt[view]
    lo, hi = np.quantile(truth[np.isfinite(truth)&(truth>0)], [.02, .98])
    overlay = left.copy()
    changed = score & (estimate != a["current"])
    a_err = abs(a["current"][changed]-gt[changed])
    b_err = abs(estimate[changed]-gt[changed])
    overlay[changed] = np.where((b_err < a_err)[:, None], (58, 227, 191), (239, 109, 113))
    maps = [disparity_view(np.where(np.isfinite(z[view]), z[view], lo), lo, hi)
            for z in (a["current"], estimate, gt)]
    maps[-1][~np.isfinite(truth)] = 0
    panel(run/f"{scene}_{method}.png", [left[view], overlay[view], *maps],
          ["Left RGB", "Teal helped / red harmed", "Existing fill", "Tested fill", "Reference"])


def evaluate(run, previous):
    from stereo_experiment import parse_middlebury_calibration

    receipt = previous/"result.json"
    assert document(previous/"run.json")["status"] == "completed"
    inputs = document(receipt)
    array_path = previous/"arrays"
    bindings = fingerprints([receipt, previous/"run.json", *sorted(array_path.glob("*.npz"))])
    assert all(bindings[key] == digest for key, digest in inputs["array_sha256"].items())
    scenes = inputs["scenes"]
    histogram = []
    for name in scenes:
        a = load_arrays(array_path/f"{name}.npz")
        gt, mask = load_reference(name)
        _, score, _ = reference_groups(a["initial"], gt, mask)
        histogram.extend(threshold_rows(name, a, gt, score))
    selections = choose_margins(histogram)
    dev_core.dump(run/"held_family_margins.json", selections)
    dev_core.csvout(run/"training_counts.csv", histogram)
    fixed_history = {r["scene"]: r for r in document(HISTORICAL_AUDIT/"result.json")["evidence"]}
    history_scores = {(r["scene"], r["method"]): float(r["hole_mae_px"])
                      for r in read_table(HISTORICAL_AUDIT/"per_scene.csv")}
    limits = document(NATURAL_AUDIT/"result.json")
    known_reversals = limits["surrogate_improves_continuous_worsens"]
    same_candidate = limits["same_candidate_gain_disagreement"]
    visibility, method_scores, component_scores, oracles, changed, evidence = [], [], [], [], [], {}
    for name in scenes:
        a = load_arrays(array_path/f"{name}.npz")
        gt, mask = load_reference(name)
        calib = parse_middlebury_calibration(DATASET/"data"/name/"calib.txt")
        holes, score, groups = reference_groups(a["initial"], gt, mask)
        assert np.array_equal(~holes, usable(a["initial"], calib))
        simple, residual, current = (a[k] for k in ("simple", "residual", "current"))
        old = dict(simple=simple, residual=residual, current=current)
        match = a["difference_match"]
        known = holes & (a["difference_strength"] >= FIXED["difference"])
        x, y = abs(simple-match) <= TOLERANCE, abs(residual-match) <= TOLERANCE
        historical = np.where(known & (x ^ y), np.where(y, residual, simple),
                              residual if bool(a["prior_uses_residual"]) else simple)
        past = fixed_history[name]
        old_counts = record_counts(score, known, gt, match, old)
        for measured, former in (("reference_pixels", "holes"), ("accepted", "right_supported"),
                                 ("accepted_correct", "right_supported_reference_correct"),
                                 ("accepted_correct_neither_near_match", "matched_reference_outside_two_candidates")):
            assert old_counts[measured] == past[former], (name, measured)
        by_family = {row["matcher"]: row["selected"]["margin"] if row["selected"] else np.inf
                     for row in selections if row["held_family"] == family(name)}
        photo_proposals = photo_alternative(name, current, simple, residual)
        proposals, controls = method_maps(a, holes, old, historical, calib, by_family, photo_proposals)
        identity = dict(scene=name, family=family(name), known_reversal=name in known_reversals)
        changed.extend(dict(**identity, **row) for row in controls)
        masks = {"all": score, **groups}
        for matcher, fixed_margin in FIXED.items():
            match = a[f"{matcher}_match"]
            for policy, margin in (("fixed", fixed_margin), ("held_family", by_family[matcher])):
                support = holes & (a[f"{matcher}_strength"] >= margin)
                for label, region in masks.items():
                    visibility.append(dict(**identity, matcher=matcher, policy=policy, region=label,
                                           **record_counts(region, support, gt, match, old)))
        reference_error = errors(current, gt, score)
        direct_oracles = {}
        for method, estimate in proposals.items():
            record = score_method(method, estimate, a, gt, score, holes, reference_error, calib)
            method_scores.append(dict(**identity, **record))
            if method.startswith("direct_"):
                candidate = errors(estimate, gt, score)
                direct_oracles[method] = float(np.minimum(candidate, reference_error).mean())
        for new, old_name in (("simple", "simple"), ("residual", "propagated"), ("current", "existing_continuous"),
                              ("historical_pair_choice", "right_verified")):
            assert abs(float(errors(proposals[new], gt, score).mean())-history_scores[name, old_name]) < 1e-5
        anterior = np.stack([errors(estimate, gt, score) for estimate in old.values()])
        oracles.append(dict(**identity, current_mae=float(reference_error.mean()),
                            two_value_oracle=float(anterior[:2].min(axis=0).mean()),
                            three_value_oracle=float(anterior.min(axis=0).mean()), **direct_oracles))
        local = hole_components(name, holes, gt, score, groups, a, proposals)
        component_scores.extend(local)
        noteworthy = [r for r in local if r["pixels"] >= 128]
        for method in ("direct_difference_fixed", "direct_correlation_fixed", "restricted_correlation_held_family"):
            key = f"{method}_delta_mae"
            best = min(noteworthy, key=lambda r: r[key])
            worst = max(noteworthy, key=lambda r: r[key])
            for label, row in (("gain", best), ("harm", worst)):
                previous_example = evidence.get((method, label))
                if previous_example is None or (row[key] < previous_example[key] if label == "gain"
                                                else row[key] > previous_example[key]):
                    evidence[method, label] = row
        event("stereo_audit_scene", scene=name, components=len(local))
    examples = []
    for (method, label), row in evidence.items():
        name = row["scene"]
        a = load_arrays(array_path/f"{name}.npz")
        gt, mask = load_reference(name)
        holes, score, _ = reference_groups(a["initial"], gt, mask)
        matcher = method.split("_")[1]
        if row[f"{method}_delta_mae"] != 0:
            if method.startswith("restricted_"):
                margin = next(item["selected"]["margin"] if item["selected"] else np.inf for item in selections
                              if item["matcher"] == matcher and item["held_family"] == family(name))
                fills = np.stack([a["current"], a["simple"], a["residual"]])
                match = a[f"{matcher}_match"]
                nearest = np.take_along_axis(fills, abs(fills-match).argmin(axis=0)[None], axis=0)[0]
            else:
                margin = FIXED[matcher]
                match = a[f"{matcher}_match"]
                nearest = match
            take = holes & (a[f"{matcher}_strength"] >= margin) & (abs(match-a["current"]) > TOLERANCE)
            estimate = np.where(take, nearest, a["current"])
            evidence_panel(run, name, row, a, gt, score, estimate, f"{method}_{label}")
            examples.append(dict(method=method, kind=label, **row))
    exposures = [r for names in (("Motorcycle", "MotorcycleE"), ("Piano", "PianoL"))
                 for r in paired_images(names, array_path)]
    dev_core.csvout(run/"paired_right_images.csv", exposures)
    dev_core.csvout(run/"per_scene_evidence.csv", visibility)
    dev_core.csvout(run/"per_scene_methods.csv", method_scores)
    dev_core.csvout(run/"per_component.csv", component_scores)
    dev_core.csvout(run/"candidate_oracles.csv", oracles)
    dev_core.csvout(run/"changed_pixel_controls.csv", changed)
    dev_core.csvout(run/"examples.csv", examples)
    breakdown = {}
    for matcher in FIXED:
        breakdown[matcher] = {policy: {region: combined_counts(
            [r for r in visibility if r["matcher"] == matcher and r["policy"] == policy and r["region"] == region])
            for region in ("all", "outside_right", "in_frame_not_shared", "shared")}
            for policy in ("fixed", "held_family")}
    all_scenes = summarize_scores(method_scores)
    targeted = {scene: {r["method"]: r for r in method_scores if r["scene"] == scene}
                for scene in sorted(set(known_reversals) | set(same_candidate))}
    return dict(scenes=len(scenes), scene_families=len({family(s) for s in scenes}), component_count=len(component_scores),
                known_continuous_reversals=known_reversals, fixed_candidate_reversals=same_candidate,
                match_evidence=breakdown, by_family=all_scenes, reversal_scenes=targeted,
                matched_image_pairs=exposures, input_sha256=bindings)
