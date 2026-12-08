"""Audit stereo coverage and hold out physical scenes for a 5 cm error predictor."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from pilot_io import ROOT, dev_core, document, run
from stereo_border_control import image_pair, inputs_for
from stereo_border_support import BORDER_SPEC
from stereo_candidate_ledger import aggregate
from stereo_experiment import candidate_cost
from stereo_metric import depth, depth_risk

STAGE = "stereo-confidence"
SPEC = Path(__file__).with_name("stereo_confidence_spec.json")
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
BORDER = PILOTS / "stereo-border-001"
METRIC = PILOTS / "stereo-metric-001"
LEDGER = PILOTS / "stereo-candidate-ledger-001"
NAMES = ("uniform", "disparity_lr", "metric_lr", "near_only", "photometric", "heldout_combination")


def load_examples(row, calibration, selected, options):
    left, right, camera = image_pair(row, options)
    scale = options["mobile_scale"] if row["cohort"] == "mobile" else 1
    camera["focal_px"] /= scale
    assert abs(camera["focal_px"] - float(calibration["focal_working_px"])) < 1e-6
    field = f"{row['cohort']}-{row['scene']}-real_window"
    with np.load(BORDER / row["output"], allow_pickle=False) as saved:
        pool = selected[f"{field}_pool"]
        forward = saved["reflect_forward"]
        estimates = forward.ravel()[pool]
        visible = saved["visible"].ravel()[pool]
        reference = saved["reference"].ravel()[pool]
        locked = saved["reflect_full_lr"].ravel()[pool] > 0
        original = saved["reflect_full_forward"]
        after_lr = saved["reflect_full_lr"]
        original_visible = saved["visible"]
        original_ref = saved["reference"]
        original_present = original > 0
        after_present = after_lr > 0
        removed = original_visible & original_present & ~after_present
        assert np.array_equal(original[after_present], after_lr[after_present])
        lr_effect = dict(points=int(original_visible.sum()), before=int((original_visible & original_present).sum()),
                         after=int((original_visible & after_present).sum()), removed=int(removed.sum()),
                         removed_within_1px=int((removed & (abs(original-original_ref) <= 1)).sum()))
    lr = selected[f"{field}_lr"]
    backwards = selected[f"{field}_back"]
    padded = np.full(left.shape[:2], -1., np.float32)
    padded[:, :forward.shape[1]] = forward
    left_gray, right_gray = (a.astype(np.float32) / 255 for a in (left,right))
    photo = candidate_cost(left_gray, right_gray, padded)[:, :forward.shape[1]].ravel()[pool]
    meters = depth(estimates, camera)
    risk = depth_risk(estimates, lr, backwards, camera)
    loss = np.abs(meters - depth(reference, camera))
    texture = cv2.blur(left_gray**2, (7, 7)) - cv2.blur(left_gray, (7, 7))**2
    texture = np.sqrt(np.maximum(0., texture[:, :forward.shape[1]].ravel()[pool]))
    features = np.column_stack([np.log1p(lr), np.log1p(risk), np.log(meters), photo, texture])
    assert np.isfinite(features).all()
    return dict(cohort=row["cohort"], scene=row["scene"], family=row["family"], coordinates=pool,
                features=features, scoreable=visible, error=loss, locked=locked, lr_effect=lr_effect)


def train_model(training, cfg):
    features, labels = [], []
    rng = np.random.default_rng(cfg["seed"])
    for record in training:
        indices = np.flatnonzero(record["scoreable"])
        indices = rng.choice(indices, min(len(indices), cfg["training_points_per_image"]), replace=False)
        features.append(record["features"][indices])
        labels.append((record["error"][indices] <= cfg["tolerance_m"]).astype(float))
    x = np.concatenate(features)
    y = np.concatenate(labels)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-5)
    standardized = np.column_stack([np.ones(len(x)), (x-center)/scale])

    def objective(weights):
        linear = standardized @ weights
        residual = expit(linear)-y
        penalty = weights.copy()
        penalty[0] = 0
        loss = np.mean(np.logaddexp(0, linear)-y*linear) + .5*cfg["ridge"]*(penalty @ penalty)
        gradient = (standardized.T @ residual)/len(y) + cfg["ridge"]*penalty
        return loss, gradient

    model = minimize(objective, np.zeros(standardized.shape[1]), jac=True, method="L-BFGS-B")
    assert model.success, model.message
    return center, scale, model.x


def score(record, parameters, cfg):
    center, scale, weights = parameters
    features = record["features"]
    probability = expit(weights[0] + (features-center)/scale @ weights[1:])
    tags = {key: record[key] for key in ("cohort", "scene", "family")}
    verified = record["scoreable"]
    correct = record["error"] <= cfg["tolerance_m"]
    rng = np.random.default_rng(cfg["seed"])
    tie = rng.permutation(len(verified))
    ranks = (tie, features[:,0], features[:,1], features[:,2], features[:,3], -probability)
    rows, calibration = [], []
    for policy, values in zip(NAMES, ranks, strict=True):
        order = np.lexsort((tie, values))
        for fraction in cfg["fractions"]:
            count = max(1, int(round(fraction * record["locked"].sum())))
            chosen = order[:count]
            supported = verified[chosen]
            kept = int(supported.sum())
            hits = int((supported & correct[chosen]).sum())
            rows.append(dict(**tags, policy=policy, fraction=fraction, proposals=len(verified), scored_pool=int(verified.sum()),
                             accepted=len(chosen), supported=kept, correct=hits, wrong=kept-hits,
                             unverified=len(chosen)-kept, no_answer=int(verified.sum())-kept))
    for bin_index in range(10):
        members = verified & (np.minimum((10 * probability).astype(int), 9) == bin_index)
        calibration.append(dict(**tags, bin=bin_index/10, points=int(members.sum()),
                                estimated=float(probability[members].sum()), actual=int((members & correct).sum())))
    return rows, calibration


def group_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["region"] == "common":
            groups[row["cohort"], row["candidate"]].append(row)
    result = []
    for (cohort, candidate), group in sorted(groups.items()):
        reference = np.array([int(row["points"]) for row in group])
        correct = np.array([int(row["correct"]) for row in group])
        output = np.array([int(row["output"]) for row in group])
        bad = np.array([int(row["bad4"]) for row in group])
        mae = np.array([float(row["valid_mae_px"] or 0) for row in group])
        family = defaultdict(list)
        for row, value in zip(group, correct/reference, strict=True):
            family[row["group"]].append(value)
        result.append(dict(cohort=cohort, candidate=candidate, images=len(group), families=len(family),
                           reference=int(reference.sum()), within1=int(correct.sum()),
                           wrong_over1=int((output-correct).sum()), absent=int((reference-output).sum()),
                           bad4_valid_only=float(bad.sum()/output.sum()) if output.any() else None,
                           bad4_with_absent=float((bad+reference-output).sum()/reference.sum()),
                           valid_mae_px=float(np.average(mae, weights=output)) if output.any() else None,
                           correct_pixels=float(correct.sum()/reference.sum()),
                           correct_scene=float(np.mean(correct/reference)),
                           correct_family=float(np.mean([np.mean(p) for p in family.values()]))))
    return result


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def main():
    plan = document(BORDER / "result.json")["scenes"]
    data = [BORDER / "result.json", METRIC / "selection.npz", METRIC / "calibration.csv", LEDGER / "by-candidate.csv", BORDER_SPEC]
    for row in plan:
        data.extend([BORDER / row["output"], *inputs_for(row)])
    modules = ("stereo_border_control", "stereo_border_support", "stereo_experiment", "stereo_metric",
               "stereo_candidate_ledger", "stereo", "protocol")
    with run(STAGE, Path(__file__), data, [Path(sys.modules[m].__file__) for m in modules], SPEC) as (folder, cfg):
        conditions = { (r["cohort"],r["scene"]):r for r in read_csv(METRIC / "calibration.csv") }
        options = document(BORDER_SPEC)["stereo-border"]
        with np.load(METRIC / "selection.npz", allow_pickle=False) as selected:
            records = [load_examples(row, conditions[row["cohort"],row["scene"]], selected, options) for row in plan]
        rankings, curves, removal = [], [], []
        for record in records:
            if record["cohort"] == "trainQ":
                donors = [r for r in records if r["cohort"] == "trainQ" and r["family"] != record["family"]]
            else:
                donors = [r for r in records if r["cohort"] == "trainQ"]
            a, b = score(record, train_model(donors, cfg), cfg)
            rankings.extend(a)
            curves.extend(b)
            removal.append({**{k:record[k] for k in ("cohort","scene","family")}, **record["lr_effect"]})
        summary = aggregate(rankings, ("cohort","policy","fraction"), ("accepted","supported","correct","wrong","unverified","no_answer"))
        for row in summary:
            assert row["accepted"] == row["correct"] + row["wrong"] + row["unverified"]
        fixed = group_metrics(read_csv(LEDGER / "by-candidate.csv"))
        for row in fixed:
            assert row["reference"] == row["within1"] + row["wrong_over1"] + row["absent"]
        for name, rows in (("rankings",rankings),("probability-bins",curves),("left-right-removals",removal),("shared-reference",fixed)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        dev_core.dump(folder / "result.json", dict(selection=summary, shared_reference=fixed,
                      calibration=aggregate(curves,("cohort","bin"),("points","estimated","actual")),
                      left_right=aggregate(removal,("cohort",),("points","before","after","removed","removed_within_1px")),
                      scope="TrainQ physical-family holdout and a trainQ-only fit evaluated on separate Middlebury 2021 scenes. "
                            "Selection budgets include unverified output sites. The shared-reference ledger and the left-strip models use different domains. "
                            "The left/right check is the external post-filter, on archived reflected proposals with real window support."))


if __name__ == "__main__":
    main()
