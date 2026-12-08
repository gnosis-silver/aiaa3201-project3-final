"""Replay where to spend a fixed count of extra depth predictions on static cards."""

import csv
from pathlib import Path
import sys

from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import DATA, OLD_INPUTS

import cv2
import h5py
import numpy as np
from scipy.stats import spearmanr

sys.path.extend(str(TOOLS / name) for name in ("research_round4_20261118", "research_directions_20261118", "research_round3_20261118"))
from nyu_cards import METHODS, card_box, score_patch, strict_masks
from thin_cards import narrow_cross_section


STAGE = "nyu-card-allocation"
SPEC = Path(__file__).with_name("nyu_card_allocation_spec.json")
ROUND4 = ROOT / "outputs/part3/round4-20261118"
CARD_RUN = ROUND4 / "nyu-cards-001"
ROSTER = ROUND4 / "nyu-sites-001/frozen_clicks.json"
OLD_SCORES = CARD_RUN / "per_card.csv"
QA = ROUND4 / "DELIVERY_QA.json"
BASE, CROP = "full", "crop_spatially_anchored"
FEATURES = ("log_click_depth", "log_depth_spread", "threshold_neighborhood", "predicted_occluded_area",
            "predicted_narrow_area", "rgb_edge_area", "rgb_edge_without_depth_edge")
ERROR_METRICS = ("narrow_balanced_loss", "narrow_cross_section_miss", "false_occlusion", "click_AbsRel",
                 "raw_supported_balanced_loss", "raw_supported_narrow_miss", "raw_supported_false_occlusion")
PIXEL_COUNTS = ("narrow_fixed", "narrow_new_wrong", "background_fixed", "background_new_wrong")
POLICIES = ("random", "depth_margin", "predicted_risk", "predicted_gain", "reference_risk", "reference_gain")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def frozen_sites():
    roster = document(ROSTER)["roster"]
    development = document(OLD_INPUTS)
    dev_core.legacy.assert_development(list(roster))
    cards = []
    for key, group in sorted(roster.items(), key=lambda item: int(item[0])):
        assert development["group_by_id"][key] == group["scene"] and int(development["fold_by_id"][key]) == group["fold"]
        for n, place in enumerate(group["points"]):
            cards.append(dict(id=int(key), card=n, scene=group["scene"], fold=group["fold"], x=place["x"], y=place["y"]))
    assert len(cards) == 100 and len({r["scene"] for r in cards}) == 64
    assert {r["fold"] for r in cards} == set(range(5))
    return cards


def patch_path(site):
    return CARD_RUN / "patches" / f"{site['id']:04d}-{site['card']}.npz"


def pre_crop_features(rgb, prediction, cfg):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, *cfg["canny_gray_thresholds"]) > 0
    center = (prediction.shape[0] // 2, prediction.shape[1] // 2)
    log_depth = np.log(prediction.astype(np.float32))
    relative = log_depth - log_depth[center]
    margin = np.log1p(cfg["depth_margin_relative"])
    front, back = relative < -margin, relative > margin
    narrow = narrow_cross_section(front, back) | narrow_cross_section(front.T, back.T).T
    local = np.ones((3, 3), dtype=np.uint8)
    step = cv2.dilate(log_depth, local) - cv2.erode(log_depth, local)
    side = 2 * cfg["edge_distance_px"] + 1
    nearby = cv2.dilate(np.uint8(step > np.log1p(cfg["edge_jump_relative"])), np.ones((side, side), np.uint8)) > 0
    q10, q90 = np.quantile(log_depth, (.1, .9))
    return dict(zip(FEATURES, (log_depth[center], q90 - q10, np.mean(np.abs(relative) <= margin), np.mean(relative < 0),
                               narrow.mean(), edges.mean(), (edges & ~nearby).sum() / max(1, edges.sum())), strict=True))


def pixel_changes(before, after, narrow, background):
    y, x = (s // 2 for s in before.shape)
    former, latter = before < before[y, x], after < after[y, x]
    return dict(narrow_fixed=int((narrow & ~former & latter).sum()), narrow_new_wrong=int((narrow & former & ~latter).sum()),
                background_fixed=int((background & former & ~latter).sum()), background_new_wrong=int((background & ~former & latter).sum()))


def collect(sites, cfg):
    prior = {(int(r["id"]), int(r["card"]), r["method"]): r for r in csv_rows(OLD_SCORES)}
    assert len(prior) == len(sites) * len(METHODS)
    data = []
    with h5py.File(DATA, "r") as source:
        for site in sites:
            index, card, x, y = (site[k] for k in ("id", "card", "x", "y"))
            left, top, width, height = card_box(x, y)
            region = np.s_[top:top + height, left:left + width]
            rgb = source["images"][index].transpose(2, 1, 0)[region].copy()
            with np.load(patch_path(site), allow_pickle=False) as cache:
                filled, raw, proposals = (cache[k] for k in ("filled", "raw", "estimates"))
            assert proposals.shape == (len(METHODS), height, width) and np.isfinite(proposals).all() and (proposals > 0).all()
            before, after = (proposals[METHODS.index(k)] for k in (BASE, CROP))
            features = pre_crop_features(rgb, before, cfg)
            narrow, background = strict_masks(filled, (left, top, width, height))
            raw_narrow, raw_back = strict_masks(raw, (left, top, width, height))
            arms = {}
            for method, prediction in ((BASE, before), (CROP, after)):
                checked = score_patch(prediction, filled, narrow & raw_narrow, background & raw_back)
                old = prior[index, card, method]
                assert old["scene"] == site["scene"] and (int(old["x"]), int(old["y"])) == (x, y)
                for key in (*ERROR_METRICS, "narrow_cross_section_px", "bg_pixels", "click_depth_m", "reference_click_depth_m"):
                    assert old[key] == "" if checked[key] is None else abs(checked[key] - float(old[key])) < 1e-12
                arms.update({f"{method}_{key}": checked[key] for key in ERROR_METRICS})
                arms[f"{method}_depth_m"] = checked["click_depth_m"]
            crop = prior[index, card, CROP]
            data.append(dict(**site, **features, **arms, **pixel_changes(before, after, narrow, background),
                             narrow_pixels=int(narrow.sum()), background_pixels=int(background.sum()),
                             crop_processing_ms=float(crop["cached_processing_ms"]), crop_pixels=int(crop["cached_input_pixels"])))
    return data


def scene_weights(names):
    _, group, counts = np.unique(names, return_inverse=True, return_counts=True)
    return group, counts, 1. / counts[group]


def fit_predictions(features, targets, folds, scenes, weights, penalty):
    output = np.empty_like(targets)
    fits = []
    for fold in sorted(set(folds)):
        test = folds == fold
        assert not set(scenes[test]) & set(scenes[~test])
        x, y = features[~test], targets[~test]
        weight = weights[~test] / weights[~test].sum()
        mu = weight @ x
        sigma = np.maximum(np.sqrt(weight @ (x - mu) ** 2), 1e-6)
        basis = np.column_stack((np.ones(len(x)), (x - mu) / sigma))
        reg = np.diag([0.] + [penalty] * features.shape[1])
        weighted = basis.T * weight
        coeff = np.linalg.solve(weighted @ basis + reg, weighted @ y)
        validation = np.column_stack((np.ones(test.sum()), (features[test] - mu) / sigma))
        output[test] = validation @ coeff
        fits.append(dict(fold=fold, fit_scenes=sorted(set(scenes[~test])), heldout_scenes=sorted(set(scenes[test])),
                         feature_mean=mu, feature_sd=sigma, coefficients=coeff))
    return output, fits


def fold_quotas(folds, budget):
    counts = np.bincount(folds)
    total = len(folds)
    whole, remainder = np.divmod(budget * counts, total)
    leftover = budget - int(whole.sum())
    whole[np.argsort(-remainder, kind="stable")[:leftover]] += 1
    assert whole.sum() == budget and (whole <= counts).all()
    return whole


def allocate(priorities, weights, folds, slots):
    result = {"random": (slots / np.bincount(folds))[folds]}
    for policy, ranking in priorities.items():
        chosen = np.zeros(len(folds), dtype=float)
        for fold, count in enumerate(slots):
            part = np.flatnonzero(folds == fold)
            picks = part[np.argsort(-(ranking[part] * weights[part]), kind="stable")[:count]]
            chosen[picks] = 1.
        result[policy] = chosen
    assert tuple(result) == POLICIES
    for p in result.values():
        np.testing.assert_allclose(np.bincount(folds, weights=p), slots, atol=1e-12, rtol=0.)
    return result


def values_for(cards, method, key):
    return np.array([np.nan if r[f"{method}_{key}"] is None else r[f"{method}_{key}"] for r in cards])


def equal_scene(values, groups):
    valid = np.isfinite(values)
    weights = np.bincount(groups[valid], minlength=groups.max() + 1)
    summed = np.bincount(groups[valid], weights=values[valid], minlength=len(weights))
    return summed[weights > 0] / weights[weights > 0]


def by_policy(cards, p, groups, delta, estimates):
    result, per_scene = {}, None
    for name, (a, b) in estimates.items():
        scores = equal_scene(a + p * (b - a), groups)
        result[name] = float(scores.mean()) if len(scores) else None
        if name == "narrow_balanced_loss":
            per_scene = scores
    costs = {k: float(p @ [r[k] for r in cards]) for k in (*PIXEL_COUNTS, "crop_pixels", "crop_processing_ms")}
    counts = dict(improved_cards=float(p[delta > 1e-12].sum()), worsened_cards=float(p[delta < -1e-12].sum()),
                  tied_cards=float(p[np.abs(delta) <= 1e-12].sum()),
                  sensor_supported_calls=float(p[np.isfinite(estimates["raw_supported_balanced_loss"][0])].sum()))
    return dict(**result, **costs, **counts), per_scene


def paired_intervals(per_scene, cfg):
    n = len(per_scene["random"])
    random = np.random.default_rng(cfg["bootstrap_seed"])
    draws = random.integers(0, n, (cfg["bootstrap_repetitions"], n))
    pairs = (("predicted_gain", "random"), ("predicted_risk", "random"), ("depth_margin", "random"),
             ("predicted_gain", "predicted_risk"), ("reference_gain", "reference_risk"))
    comparison = []
    for a, b in pairs:
        delta = per_scene[a] - per_scene[b]
        interval = np.quantile(delta[draws].mean(axis=1), (.025, .975))
        comparison.append(dict(policy=a, control=b, loss_change=float(delta.mean()), scene_bootstrap_95=interval,
                               scenes_improved=int((delta < -1e-12).sum()), scenes_worsened=int((delta > 1e-12).sum())))
    return comparison


def plot(out, scores, budgets, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = {(r["policy"], r["budget"]): r for r in scores}
    names = ("Random expectation", "Depth-margin rule", "Estimated risk", "Estimated gain", "Known original risk", "Best possible gain")
    colors = ("#777f89", "#95646a", "#4a6b89", "#0f7a70", "#a98045", "#63518a")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained")
    for policy, name, color in zip(POLICIES, names, colors, strict=True):
        values = [100 * table[policy, n]["narrow_balanced_loss"] for n in budgets]
        left.plot(budgets, values, "o-", lw=1.4, ms=3, label=name, color=color)
    left.set(xlabel="Extra crop predictions (out of 100)", ylabel="Scene-equal occlusion error (%)",
             title="Where to allocate the same extra compute", xticks=budgets)
    left.legend(frameon=False, fontsize=7.3)
    saved = [table[p, primary]["narrow_fixed"] + table[p, primary]["background_fixed"] for p in POLICIES]
    created = [table[p, primary]["narrow_new_wrong"] + table[p, primary]["background_new_wrong"] for p in POLICIES]
    y = np.arange(len(POLICIES))
    right.barh(y - .18, saved, .34, color="#498475", label="Errors repaired")
    right.barh(y + .18, created, .34, color="#bb805e", label="New errors")
    right.set(title=f"Reference pixels changed with {primary} extra crops", xlabel="Pixels", yticks=y, yticklabels=names)
    right.invert_yaxis()
    right.legend(frameon=False, fontsize=8)
    left.grid(alpha=.2)
    right.grid(axis="x", alpha=.2)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    sites = frozen_sites()
    deps = [ROSTER, OLD_SCORES, CARD_RUN / "run.json", QA, OLD_INPUTS, DATA, dev_core.legacy.SPLITS, *(patch_path(r) for r in sites)]
    code = [Path(sys.modules[name].__file__) for name in ("nyu_cards", "thin_cards", "nyu_experiments", "dev_core", "protocol")]
    with run(STAGE, Path(__file__), deps, code, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        legacy = document(QA)
        assert legacy["status"] == "passed" and document(CARD_RUN / "run.json")["status"] == "completed"
        for f in (ROSTER, OLD_SCORES, OLD_INPUTS, DATA, dev_core.legacy.SPLITS):
            name = f.relative_to(ROOT).as_posix()
            ledger = {**legacy["verified_input_sha256"], **legacy["published_artifact_sha256"]}
            assert bound[name] == ledger[name]
        cards = collect(sites, cfg)
        assert len({r["crop_pixels"] for r in cards}) == 1
        features = np.array([[r[k] for k in FEATURES] for r in cards])
        folds = np.array([r["fold"] for r in cards])
        scenes = np.array([r["scene"] for r in cards])
        groups, _, weights = scene_weights(scenes)
        estimates = {k: (values_for(cards, BASE, k), values_for(cards, CROP, k)) for k in ERROR_METRICS}
        baseline, crop = estimates["narrow_balanced_loss"]
        gain = baseline - crop
        predictions, fitted = fit_predictions(features, np.column_stack((baseline, gain)), folds, scenes, weights, cfg["ridge_penalty"])
        priorities = dict(depth_margin=features[:, FEATURES.index("threshold_neighborhood")], predicted_risk=predictions[:, 0],
                          predicted_gain=predictions[:, 1], reference_risk=baseline, reference_gain=gain)
        for i, row in enumerate(cards):
            row.update(loss_reduction=float(gain[i]), predicted_risk=float(predictions[i, 0]), predicted_gain=float(predictions[i, 1]),
                       scene_weight=float(weights[i]))
        summary, allocation, quotas = [], [], {}
        primary_scenes = {}
        for budget in cfg["budgets"]:
            slots = fold_quotas(folds, budget)
            quotas[str(budget)] = slots
            masks = allocate(priorities, weights, folds, slots)
            for policy, p in masks.items():
                row, per_scene = by_policy(cards, p, groups, gain, estimates)
                summary.append(dict(budget=budget, policy=policy, **row))
                if budget == cfg["primary_budget"]:
                    primary_scenes[policy] = per_scene
                allocation.extend(dict(budget=budget, policy=policy, id=r["id"], card=r["card"], fold=r["fold"], probability=share)
                                  for r, share in zip(cards, p, strict=True) if share > 0.)
        def rho(a, b):
            return float(spearmanr(a, b).statistic)

        for name, rows in (("cards", cards), ("by-budget", summary), ("allocations", allocation)):
            dev_core.csvout(out / f"{name}.csv", rows)
        dev_core.dump(out / "held-out-models.json", dict(features=FEATURES, targets=("raw_loss", "loss_reduction"), folds=fitted))
        plot(out / "card-crop-allocation.png", summary, cfg["budgets"], cfg["primary_budget"])
        dev_core.dump(out / "result.json", dict(protocol=cfg["protocol"], cards=len(cards), scenes=len(set(scenes)),
                      per_crop_input_pixels=cards[0]["crop_pixels"], fold_sizes=np.bincount(folds), fold_budgets=quotas,
                      sensor_supported_cards=int(np.isfinite(estimates["raw_supported_balanced_loss"][0]).sum()),
                      crop_improved=int((gain > 1e-12).sum()), crop_worsened=int((gain < -1e-12).sum()),
                      policies=summary, primary_budget=cfg["primary_budget"], primary_paired=paired_intervals(primary_scenes, cfg),
                      spearman=dict(predicted_risk_vs_original_error=rho(predictions[:, 0], baseline),
                                    predicted_risk_vs_gain=rho(predictions[:, 0], gain), predicted_gain_vs_gain=rho(predictions[:, 1], gain),
                                    true_original_error_vs_gain=rho(baseline, gain))))
        print(f"Validated {len(cards)} prior card locations and completed all fixed-budget policies.")


if __name__ == "__main__":
    main()
