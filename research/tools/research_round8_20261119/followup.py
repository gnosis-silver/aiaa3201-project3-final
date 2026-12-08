"""Diagnose decision costs and render paired threshold outcomes."""
from __future__ import annotations

from collections import defaultdict
import csv

import cv2
import h5py
import numpy as np

from nyu_experiments import panel
from protocol import CI, DATA, ROOT, current_depth, cv_tables, dev_core, document, fingerprints
from score import BASES, score_mask
from sites import DEPTH_RANGE, POLICIES, TARGET


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def decision_costs(primary):
    rows = []
    for label, models in primary["cohorts"].items():
        for model, conditions in models.items():
            for condition, policies in conditions.items():
                prior = policies["median_depth"]["scene_mean"]
                near = policies["threshold"]["scene_mean"]
                extra_far = near["false_include"]-prior["false_include"]
                fewer_near = prior["false_exclude"]-near["false_exclude"]
                assert extra_far > 0 and fewer_near > 0
                rows.append(dict(cohort=label, base=model, condition=condition, images=policies["threshold"]["images"],
                                 scenes=policies["threshold"]["scenes"], more_included_far=extra_far,
                                 fewer_excluded_near=fewer_near, break_even_miss_cost=extra_far/fewer_near,
                                 equal_cost_difference=extra_far-fewer_near,
                                 twice_miss_cost_difference=extra_far-2*fewer_near))
    return rows


def scene_cost_intervals(table):
    pairs = defaultdict(dict)
    for row in table:
        if row["policy"] in ("median_depth", "threshold"):
            pairs[row["base"], row["condition"], row["scene"], row["id"]][row["policy"]] = row
    scene_pairs = defaultdict(lambda: defaultdict(list))
    for (base, condition, scene, _), pair in pairs.items():
        a, b = pair["median_depth"], pair["threshold"]
        scene_pairs[base, condition][scene].append([float(b[key])-float(a[key])
                                                   for key in ("false_include", "false_exclude")])
    rng = np.random.default_rng(29019)
    result = []
    for (base, condition), grouped in scene_pairs.items():
        d = np.asarray([np.mean(values, axis=0) for values in grouped.values()])
        choices = rng.integers(0, len(d), size=(4000,len(d)))
        for relative_miss_cost in (1., 1.5, 2.):
            loss = d[:,0]+relative_miss_cost*d[:,1]
            bootstrap = loss[choices].mean(axis=1)
            lower, upper = np.quantile(bootstrap, [.025,.975])
            result.append(dict(base=base,condition=condition,relative_miss_cost=relative_miss_cost,
                               scenes=len(d), mean=float(loss.mean()), ci_lower=float(lower), ci_upper=float(upper)))
    return result


def risk_counts(table):
    no_read = {(r["base"],r["condition"],r["id"]):r for r in table if r["policy"] == "no_read"}
    groups = defaultdict(list)
    for r in table:
        if r["policy"] == "no_read":
            continue
        prior = no_read[r["base"], r["condition"], r["id"]]
        groups[r["base"],r["condition"],r["policy"]].append(
            [float(r["error"])-float(prior["error"]), float(r["AbsRel"])-float(prior["AbsRel"])])
    output = []
    for (base,condition,policy), delta in groups.items():
        diffs=np.asarray(delta)
        output.append(dict(base=base,condition=condition,policy=policy,images=len(delta),
                           decision_regression_over_5pp=int((diffs[:,0]>.05).sum()),
                           decision_regression_over_10pp=int((diffs[:,0]>.10).sum()),
                           absrel_regression_over_2pp=int((diffs[:,1]>.02).sum())))
    return output


def compare_cutoffs(run, mask_rows, oracles, readings):
    by_anchor = defaultdict(list)
    anchors = {}
    for r in readings:
        if r["reading_source"] == "filled" and r["dx"] == r["dy"] == "0" and float(r["noise_m"]) == 0:
            anchors[r["id"],r["base"],r["policy"]] = float(r["factor"])
    for row in oracles:
        if mask_rows[row["id"]]["both_classes"] == "False":
            continue
        for policy in ("no_read", *POLICIES):
            factor = 1. if policy == "no_read" else anchors[row["id"],row["base"],policy]
            effective = TARGET/factor
            best = float(row["best_threshold_m"])
            by_anchor[row["base"],policy].append(dict(id=int(row["id"]), scene=row["scene"], base=row["base"],
                                                     policy=policy, effective_cutoff_m=effective, best_cutoff_m=best,
                                                     abs_log_cutoff_error=abs(np.log(effective/best))))
    flat = [row for group in by_anchor.values() for row in group]
    dev_core.csvout(run/"cutoff_diagnostics.csv",flat)
    return {model:{policy: float(np.median([r["abs_log_cutoff_error"] for r in by_anchor[model,policy]]))
                   for policy in ("no_read",*POLICIES)} for model in BASES}


def color_decisions(rgb, keep, est, truth):
    out = rgb[CI].copy()
    decision = est <= TARGET
    actual = truth <= TARGET
    # Correct far stays in RGB. Use distinct colours for the two mistakes.
    for mask, color in ((decision & actual, (73, 206, 143)), (decision & ~actual, (228, 140, 52)),
                        (~decision & actual, (225, 69, 121))):
        select = keep & mask
        out[select] = np.uint8(.36*out[select]+.64*np.asarray(color))
    out[~keep] = np.uint8(out[~keep]*.53)
    return out


def card(run, item, data, coords, folds, models, orientation):
    image_id = int(item["id"])
    rgb = data["images"][image_id].transpose(2,1,0)
    truth = data["depths"][image_id].T
    original = dev_core.legacy.pred(image_id)
    estimate,_ = current_depth(original,image_id,folds,models,rgb)
    estimate = np.clip(estimate,*DEPTH_RANGE)
    mask = score_mask(truth, coords)
    order = ("stable", "median_depth","threshold")
    colors = ((250,220,75),(117,191,250),(180,147,242))
    marks = rgb.copy()
    for index, (key, color) in enumerate(zip(order, colors, strict=True), 1):
        p = coords[key]
        place = p["x"], p["y"]
        cv2.circle(marks, place, 12, (28,28,28), 4, cv2.LINE_AA)
        cv2.circle(marks, place, 12, color, 2, cv2.LINE_AA)
        cv2.putText(marks, str(index), (place[0]-5,place[1]+6), cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    views = [marks[CI], color_decisions(rgb,mask,estimate[CI],truth[CI])]
    for key in order:
        p = coords[key]
        factor = float(truth[p["y"],p["x"]]/estimate[p["y"],p["x"]])
        views.append(color_decisions(rgb,mask,np.clip(estimate[CI]*factor,*DEPTH_RANGE),truth[CI]))
    titles = ["RGB and three sites", "No reading", "1 Flattest", "2 Median-depth", "3 Near 2 m"]
    images = [cv2.resize(view,(308,234),interpolation=cv2.INTER_AREA) for view in views]
    filename = f"image_{image_id:04}_{orientation}.png"
    panel(run/filename,images,titles)
    return filename


def pick_examples(run, roster, per_image):
    by_image = defaultdict(dict)
    for row in per_image:
        if row["base"] == "existing_calibration" and row["condition"] == "ideal":
            by_image[int(row["id"])][row["policy"]] = row
    candidates = [a for a in by_image.values() if a["threshold"]["both_classes"] == "True"
                  and a["threshold"]["threshold_in_reach"] == "True"]
    # Examples illustrate the two costs with clear differences in both.
    improve = [a for a in candidates if float(a["threshold"]["false_exclude"])+.03 < float(a["median_depth"]["false_exclude"])
               and float(a["threshold"]["AbsRel"]) > float(a["median_depth"]["AbsRel"])]
    regress = [a for a in candidates if float(a["threshold"]["false_include"]) > float(a["median_depth"]["false_include"])+.06
               and float(a["threshold"]["error"]) > float(a["median_depth"]["error"])+.04]
    m = min(improve,key=lambda a: float(a["threshold"]["error"])-float(a["median_depth"]["error"]))
    r = max(regress,key=lambda a: float(a["threshold"]["error"])-float(a["median_depth"]["error"]))
    _,_,folds,models,_ = cv_tables()
    dev_core.legacy.assert_development([a["threshold"]["id"] for a in (m,r)])
    report = []
    with h5py.File(DATA,"r") as data:
        for name, a in (("more_near_found",m),("more_far_included",r)):
            item = a["threshold"]
            image_id = int(item["id"])
            filename = card(run,item,data,roster[image_id]["sites"],folds,models,name)
            report.append(dict(id=image_id, scene=item["scene"], file=filename, case=name,
                               stats={key:{metric:float(a[key][metric]) for metric in
                                      ("error","AbsRel","false_include","false_exclude")} for key in ("no_read",*POLICIES)}))
    return report


def verify_original_project():
    formal = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    notes = document(formal/"QA.json")
    assert notes["sample_count"] == 654
    for name, key in (("FROZEN_PLAN.json","plan_sha256"),("RESULTS.json","result_sha256")):
        assert dev_core.legacy.sha(formal/name) == notes[key]
    return True


def evaluate(run, frozen, scores):
    assert all(document(source/"run.json")["status"] == "completed" for source in (frozen,scores))
    site_path = frozen/"sites.json"
    per_image, points, measurements, oracle_path = [scores/name for name in
        ("per_image.csv","scoring_masks.csv","readings.csv","threshold_oracle.csv")]
    roots = [site_path,per_image,points,measurements,oracle_path,scores/"result.json",scores/"run.json",frozen/"run.json"]
    bindings = fingerprints(roots)
    primary = document(scores/"result.json")
    assert bindings[site_path.relative_to(ROOT).as_posix()] == primary["input_sha256"][site_path.relative_to(ROOT).as_posix()]
    masks = {r["id"]:r for r in read_csv(points)}
    readings, oracles = read_csv(measurements), read_csv(oracle_path)
    table = read_csv(per_image)
    roster = {r["id"]:r for r in document(site_path)}
    costs = decision_costs(primary)
    dev_core.csvout(run/"decision_cost.csv",costs)
    dev_core.csvout(run/"decision_cost_intervals.csv",scene_cost_intervals(table))
    dev_core.csvout(run/"regression_counts.csv",risk_counts(table))
    cutoffs = compare_cutoffs(run,masks,oracles,readings)
    examples = pick_examples(run,roster,table)
    dev_core.dump(run/"examples.json",examples)
    sensors = {key:sum(row[f"{key}_sensor_available"]=="True" for row in masks.values()) for key in POLICIES}
    return dict(input_sha256=bindings, image_count=len(masks), sensor_available_images=sensors,
                equivalent_cutoff_median_absolute_log_error=cutoffs, examples=examples,
                official_654_receipt_verified=verify_original_project())

