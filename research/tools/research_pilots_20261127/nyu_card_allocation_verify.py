"""Audit card geometry, held-scene predictions, and all fixed-call allocations."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints
from nyu_residual_verify import check_receipt
from nyu_card_allocation import (
    BASE, CARD_RUN, CROP, DATA, ERROR_METRICS, FEATURES, METHODS, OLD_INPUTS, PIXEL_COUNTS, POLICIES, ROSTER, STAGE,
    card_box, csv_rows, patch_path, pre_crop_features,
)


OUT = ROOT / "outputs/part3/research-pilots-20261127"


def near_and_far(z):
    y, x = (k // 2 for k in z.shape)
    center = z[y, x]
    valid = np.isfinite(z) & (z >= .001) & (z <= 10.) & (.001 <= center <= 10.)
    known = valid & (np.abs(z - center) > .035 + .018 * center)
    nearer, back = known & (z < center), known & (z > center)
    thin = np.zeros_like(nearer)
    for fg, bg, write in ((nearer, back, thin), (nearer.T, back.T, thin.T)):
        for i, row in enumerate(fg):
            changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for a, b in zip(changes[::2], changes[1::2], strict=True):
                if a > 0 and b < len(row) and b - a <= 6 and bg[i, a - 1] and bg[i, b]:
                    write[i, a:b] = True
    return thin, back


def close(former, latter, atol=1e-11):
    if former is None:
        assert latter is None or latter == ""
    else:
        assert abs(float(former) - float(latter)) < atol, (former, latter)


def validate_card(row, source, opt):
    index, x, y = (int(row[k]) for k in ("id", "x", "y"))
    a, b, w, h = card_box(x, y)
    at = np.s_[b:b + h, a:a + w]
    rgb = source["images"][index].transpose(2, 1, 0)[at].copy()
    with np.load(patch_path({"id": index, "card": int(row["card"])}), allow_pickle=False) as cache:
        filled, raw, p = (cache[k] for k in ("filled", "raw", "estimates"))
    np.testing.assert_array_equal(filled, source["depths"][index].T[at])
    np.testing.assert_array_equal(raw, source["rawDepths"][index].T[at])
    original, anchored = p[METHODS.index(BASE)], p[METHODS.index(CROP)]
    center = (h // 2, w // 2)
    for name, value in pre_crop_features(rgb, original, opt).items():
        close(value, row[name])
    narrow, back = near_and_far(filled)
    real_narrow, real_back = near_and_far(raw)
    supported_narrow, supported_back = narrow & real_narrow, back & real_back
    assert int(row["narrow_pixels"]) == narrow.sum() and int(row["background_pixels"]) == back.sum()
    wants = (original < original[center], anchored < anchored[center])
    for mode, values, answer in zip((BASE, CROP), (original, anchored), wants, strict=True):
        m, o = (~answer[narrow]).mean(), answer[back].mean()
        close(m, row[f"{mode}_narrow_cross_section_miss"])
        close(o, row[f"{mode}_false_occlusion"])
        close((m + o) / 2, row[f"{mode}_narrow_balanced_loss"])
        close(abs(float(values[center] / filled[center]) - 1), row[f"{mode}_click_AbsRel"])
        ok = supported_narrow.sum() >= 12 and supported_back.sum() >= 12
        nm = float(np.count_nonzero(~answer[supported_narrow]) / supported_narrow.sum()) if ok else None
        fp = float(np.count_nonzero(answer[supported_back]) / supported_back.sum()) if ok else None
        for key, metric in (("raw_supported_narrow_miss", nm), ("raw_supported_false_occlusion", fp),
                            ("raw_supported_balanced_loss", (nm + fp) / 2 if ok else None)):
            close(metric, row[f"{mode}_{key}"])
    for name, support, target in (("narrow", narrow, True), ("background", back, False)):
        before_wrong = (wants[0] != target) & support
        after_wrong = (wants[1] != target) & support
        assert int(row[f"{name}_fixed"]) == np.count_nonzero(before_wrong & ~after_wrong)
        assert int(row[f"{name}_new_wrong"]) == np.count_nonzero(~before_wrong & after_wrong)


def validate_models(cards, fits, opt):
    assert tuple(fits["features"]) == FEATURES and fits["targets"] == ["raw_loss", "loss_reduction"]
    for fit in fits["folds"]:
        fold = fit["fold"]
        training = [r for r in cards if int(r["fold"]) != fold]
        heldout = [r for r in cards if int(r["fold"]) == fold]
        groups = Counter(r["scene"] for r in training)
        assert set(groups) == set(fit["fit_scenes"])
        assert {r["scene"] for r in heldout} == set(fit["heldout_scenes"])
        assert not set(fit["fit_scenes"]) & set(fit["heldout_scenes"])
        weight = np.array([1. / (len(groups) * groups[r["scene"]]) for r in training])
        x = np.asarray([[float(r[k]) for k in FEATURES] for r in training])
        center = np.average(x, axis=0, weights=weight)
        spread = np.maximum(np.sqrt(np.average((x - center) ** 2, axis=0, weights=weight)), 1e-6)
        np.testing.assert_allclose(center, fit["feature_mean"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(spread, fit["feature_sd"], rtol=0, atol=1e-12)
        coeff = np.asarray(fit["coefficients"])
        z = np.c_[np.ones(len(x)), (x - center) / spread]
        y = np.asarray([[float(r[f"{BASE}_narrow_balanced_loss"]), float(r["loss_reduction"])] for r in training])
        gradient = z.T @ (weight[:, None] * (z @ coeff - y))
        gradient[1:] += opt["ridge_penalty"] * coeff[1:]
        np.testing.assert_allclose(gradient, 0., rtol=0, atol=1e-12)
        for r in heldout:
            features = np.asarray([float(r[k]) for k in FEATURES])
            score = coeff[0] + ((features - center) / spread) @ coeff[1:]
            np.testing.assert_allclose(score, (float(r["predicted_risk"]), float(r["predicted_gain"])), rtol=0, atol=1e-12)


def validate_budgets(cards, allocations, summaries, result, opt):
    key = lambda r: (r["id"], r["card"])
    folds = sorted({r["fold"] for r in cards})
    groups = {f: [r for r in cards if r["fold"] == f] for f in folds}
    scene_count = Counter(r["scene"] for r in cards)
    assert all(float(r["scene_weight"]) == 1. / scene_count[r["scene"]] for r in cards)
    priority = dict(depth_margin="threshold_neighborhood", predicted_risk="predicted_risk", predicted_gain="predicted_gain",
                    reference_risk=f"{BASE}_narrow_balanced_loss", reference_gain="loss_reduction")
    chosen_probabilities = defaultdict(dict)
    for row in allocations:
        section = chosen_probabilities[int(row["budget"]), row["policy"]]
        assert key(row) not in section
        section[key(row)] = float(row["probability"])
    readout = {(int(r["budget"]), r["policy"]): r for r in summaries}
    assert len(readout) == len(summaries) == len(opt["budgets"]) * len(POLICIES)
    primary = {}
    for row in result["policies"]:
        budget, policy = row["budget"], row["policy"]
        share = {f: Fraction(budget * len(items), len(cards)) for f, items in groups.items()}
        quota = {f: int(v) for f, v in share.items()}
        remaining = sorted(folds, key=lambda f: (quota[f] - share[f], int(f)))
        for f in remaining[:budget - sum(quota.values())]:
            quota[f] += 1
        assert list(quota.values()) == result["fold_budgets"][str(budget)]
        used = chosen_probabilities.pop((budget, policy), {})
        for f, items in groups.items():
            if policy == "random":
                expected = {key(r): quota[f] / len(items) for r in items} if quota[f] else {}
            else:
                ranking = sorted(items, key=lambda r: -(float(r[priority[policy]]) * float(r["scene_weight"])))
                expected = {key(r): 1. for r in ranking[:quota[f]]}
            actual = {key(r): used[key(r)] for r in items if key(r) in used}
            assert actual == expected and abs(sum(actual.values()) - quota[f]) < 1e-12
        metrics = defaultdict(lambda: defaultdict(list))
        totals = defaultdict(float)
        for r in cards:
            p = used.get(key(r), 0.)
            for m in ERROR_METRICS:
                before, after = r[f"{BASE}_{m}"], r[f"{CROP}_{m}"]
                if before and after:
                    metrics[m][r["scene"]].append((1. - p) * float(before) + p * float(after))
            for m in (*PIXEL_COUNTS, "crop_pixels", "crop_processing_ms"):
                totals[m] += p * float(r[m])
            gain = float(r["loss_reduction"])
            counts = {"improved_cards": gain > 1e-12, "worsened_cards": gain < -1e-12, "tied_cards": abs(gain) <= 1e-12,
                      "sensor_supported_calls": bool(r[f"{BASE}_raw_supported_balanced_loss"])}
            for name, keep in counts.items():
                totals[name] += p * keep
        for name, scenes in metrics.items():
            totals[name] = fmean(fmean(values) for values in scenes.values())
        if budget == opt["primary_budget"]:
            primary[policy] = np.array([fmean(values) for _, values in sorted(metrics["narrow_balanced_loss"].items())])
        for name, value in totals.items():
            close(value, row[name], atol=1e-7)
            close(value, readout[budget, policy][name], atol=1e-7)
    assert not chosen_probabilities and len(primary) == len(POLICIES)
    n = len(scene_count)
    draws = np.random.default_rng(opt["bootstrap_seed"]).integers(0, n, (opt["bootstrap_repetitions"], n))
    for r in result["primary_paired"]:
        deltas = primary[r["policy"]] - primary[r["control"]]
        close(deltas.mean(), r["loss_change"])
        np.testing.assert_allclose(np.quantile(deltas[draws].mean(axis=1), (.025, .975)), r["scene_bootstrap_95"], rtol=0, atol=1e-12)
        assert (deltas < -1e-12).sum() == r["scenes_improved"] and (deltas > 1e-12).sum() == r["scenes_worsened"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    delivery = folder.with_name(f"{STAGE}-verification-{args.attempt:03d}.json")
    assert not delivery.exists()
    receipt = check_receipt(folder)
    for key in ("input_sha256", "source_sha256"):
        assert receipt[key] == fingerprints([ROOT / path for path in receipt[key]]), key
    config = document(folder / "source_snapshot/nyu_card_allocation_spec.json")[STAGE]
    result = document(folder / "result.json")
    cards = csv_rows(folder / "cards.csv")
    assert len(cards) == result["cards"] == 100
    saved = document(ROSTER)["roster"]
    manifest = document(OLD_INPUTS)
    prior = {(r["id"], r["card"]): r for r in csv_rows(CARD_RUN / "per_card.csv") if r["method"] == CROP}
    ids = sorted({int(r["id"]) for r in cards})
    dev_core.legacy.assert_development(ids)
    assert len(ids) == result["scenes"] == 64
    with h5py.File(DATA, "r") as source:
        for row in cards:
            index, c = (row[k] for k in ("id", "card"))
            field = saved[index]["points"][int(c)]
            assert all(int(row[k]) == field[k] for k in ("x", "y"))
            assert int(row["fold"]) == saved[index]["fold"] == int(manifest["fold_by_id"][index])
            assert row["scene"] == manifest["group_by_id"][index]
            assert int(row["crop_pixels"]) == int(prior[index, c]["cached_input_pixels"]) == result["per_crop_input_pixels"]
            close(row["crop_processing_ms"], prior[index, c]["cached_processing_ms"])
            close(float(row[f"{BASE}_narrow_balanced_loss"]) - float(row[f"{CROP}_narrow_balanced_loss"]), row["loss_reduction"])
            validate_card(row, source, config)
    models = document(folder / "held-out-models.json")
    validate_models(cards, models, config)
    calls = csv_rows(folder / "allocations.csv")
    validate_budgets(cards, calls, csv_rows(folder / "by-budget.csv"), result, config)
    dev_core.dump(delivery, dict(status="verified", cards=len(cards), scenes=len(ids), masks_recomputed=2 * len(cards),
                                 folds_verified=len(models["folds"]), allocation_rows=len(calls), budget_policy_rows=len(result["policies"]),
                                 run_sha256=dev_core.legacy.sha(folder / "run.json"), verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(cards)} paired cards, {len(models['folds'])} held-out fits, and {len(result['policies'])} budget-policy scores.")


if __name__ == "__main__":
    main()
