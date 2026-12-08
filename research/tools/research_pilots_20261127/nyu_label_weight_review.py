"""Recompute the few-label weight scores and audit how the fitted curves move near and far points."""

import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
from statistics import fmean

import numpy as np

from pilot_io import ROOT, dev_core, document
from nyu_label_budget import CACHE, CURVE_SPEC, METRICS, OLD_INPUTS, SPEC as BUDGET_SPEC
from nyu_label_far import ARMS, OUT


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_error(p, g, fit, family, knots):
    p = p.astype(np.float32)
    if family == "scale":
        q = p * fit["scale"]
    else:
        y = fit["curve"]
        q = np.interp(p, knots, y)
        high = p > knots[-1]
        q[high] = y[-1] + (p[high] - knots[-1]) * (y[-1] - y[-2]) / (knots[-1] - knots[-2])
    return np.clip(q, .001, 10).astype(np.float32).astype(np.float64) / g - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    name = f"nyu-label-weight-{args.attempt:03d}"
    folder = OUT / name
    target = OUT / f"nyu-label-weight-delivery-{args.attempt:03d}.json"
    assert not target.exists(), target
    receipt = document(folder / "run.json")
    assert receipt["status"] == "completed"
    for key in ("input_sha256", "source_sha256", "output_sha256"):
        assert all(sha(ROOT / path) == recorded for path, recorded in receipt[key].items()), key
    result = document(folder / "result.json")
    cfg = document(folder / "source_snapshot/nyu_label_weight_spec.json")["nyu-label-weight"]
    old_cfg = document(BUDGET_SPEC)["nyu-label-budget"]
    px, threshold = old_cfg["training_pixels_per_image"], old_cfg["harm_threshold_absrel"]
    parameters = document(CURVE_SPEC)["camera-overlap"]["curve"]
    knots = np.array(parameters["knots"])
    replacements = OUT / f"nyu-label-far-{cfg['replacement_attempt']:03d}" / "selections.json"
    choices = {(r["fold"], r["draw"]): r for r in document(replacements)}
    with np.load(CACHE, allow_pickle=False) as source:
        p, g, ids, folds = (source[k] for k in ("p", "g", "ids", "fold"))
    groups = document(OLD_INPUTS)["group_by_id"]
    scene = np.array([groups[str(i)] for i in ids])
    id_index = {int(i): n for n, i in enumerate(ids)}
    raw = np.clip(p.astype(np.float32), .001, 10).astype(np.float64) / g - 1
    harm_reference = np.abs(np.clip(p, .001, 10).astype(np.float32) / g - 1).mean(axis=1)

    score_groups = defaultdict(dict)
    with (folder / "scene-scores.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = row["allocation"], row["family"], float(row["weight"]), int(row["draw"])
            assert row["scene"] not in score_groups[key]
            score_groups[key][row["scene"]] = tuple(float(row[k]) if row[k] else np.nan for k in METRICS)

    draw_groups = defaultdict(list)
    with (folder / "draw-scores.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            arm, family, weight, draw = row["allocation"], row["family"], float(row["weight"]), int(row["draw"])
            table, zero = score_groups[arm, family, weight, draw], score_groups[arm, family, 0., draw]
            assert table.keys() == zero.keys() == set(scene)
            for slot, metric in enumerate(METRICS):
                assert abs(fmean(v[slot] for v in table.values() if np.isfinite(v[slot])) - float(row[metric])) <= 1e-13
            deltas = np.array([score[0] - zero[s][0] for s, score in table.items()])
            assert abs(np.quantile(deltas, .9) - float(row["scene_delta_p90"])) <= 1e-13
            assert abs(np.mean(deltas > threshold) - float(row["large_scene_regression"])) <= 1e-13
            draw_groups[arm, family, weight].append(row)
    assert sum(len(rows) for rows in score_groups.values()) == result["scoring_rows"]
    for row in result["summary"]:
        key = row["allocation"], row["family"], row["weight"]
        draws, baseline = draw_groups[key], draw_groups[key[0], key[1], 0.]
        assert len(draws) == row["draws"]
        for metric in (*METRICS, "large_scene_regression", "scene_delta_p90"):
            assert abs(fmean(float(r[metric]) for r in draws) - row[metric]) <= 1e-13
        paired = [(float(r["absrel"]) - float(b["absrel"]), float(r["far_absrel"]) - float(b["far_absrel"]))
                  for r, b in zip(draws, baseline, strict=True)]
        assert sum(a < 0 for a, _ in paired) == row["overall_improved_draws"]
        assert sum(f < 0 for _, f in paired) == row["far_improved_draws"]
        assert sum(a <= 0 and f < 0 for a, f in paired) == row["far_improved_overall_preserved_draws"]

    far = g >= 4
    masks = {"below_2m": g < 2, "2_to_4m": (g >= 2) & ~far,
             "4_to_6m": far & (g < 6), "at_least_6m": g >= 6,
             "far_predicted_below_4m": far & (p < 4), "far_predicted_at_least_4m": far & (p >= 4)}
    depth_results = defaultdict(list)

    def note_regions(error, sl, label):
        for region, full in masks.items():
            selected = full[sl]
            for s in np.unique(scene[sl]):
                eligible = (scene[sl] == s) & selected.any(axis=1)
                if eligible.any():
                    z, subset = error[eligible], selected[eligible]
                    count = subset.sum(axis=1)
                    depth_results[label, region].append((fmean((abs(z) * subset).sum(axis=1) / count),
                                                         fmean((z * subset).sum(axis=1) / count)))

    note_regions(raw, slice(None), "raw")
    models = document(folder / "fits.json")
    verified_scores, max_scene_gap, max_training_gap = 0, 0., 0.
    for fit in models:
        fold, draw, arm, weight = (fit[k] for k in ("fold", "draw", "allocation", "weight"))
        picked = [id_index[i] for i in choices[fold, draw][arm]["ids"]]
        assert len(set(scene[picked])) == cfg["labeled_images"] and np.all(folds[picked] != fold)
        values = np.asarray(fit["curve"])
        slope = np.diff(values) / np.diff(knots)
        assert values[0] == 0 and np.all(values >= .75 * knots - 1e-7) and np.all(values <= 1.15 * knots + 1e-7)
        assert slope.min() >= .35 - 1e-6 and slope.max() <= 1.4 + 1e-6 and np.max(abs(np.diff(slope))) <= .45 + 1e-6
        training_pred, training_gt = p[picked, :px], g[picked, :px]
        binned = np.linspace(0, 20, 1601)[np.clip(np.rint(training_pred / .0125).astype(int), 0, 1600)]
        mask = training_gt >= 4
        supported = mask.any(axis=1)
        assert np.mean(mask) == fit["train_far_share"] and supported.sum() == fit["train_far_images"]
        relative = abs(np.clip(np.interp(binned, knots, values), .001, 10) / training_gt - 1)
        train_far = fmean((relative * mask).sum(axis=1)[supported] / mask.sum(axis=1)[supported])
        max_training_gap = max(max_training_gap, abs(train_far - fit["train_far_binned"]))
        assert train_far <= fit["train_raw_far_binned"] * (1 + parameters["tolerance"]) + 2e-6
        if draw == 0 or arm == "original":
            sl = np.flatnonzero(folds == fold)
            for family in (("scale", "curve") if draw == 0 else ("curve",)):
                error = relative_error(p[sl], g[sl], fit, family, knots)
                if draw == 0:
                    table = score_groups[arm, family, weight, draw]
                    for s in np.unique(scene[sl]):
                        chosen = scene[sl] == s
                        absolute = np.abs(error[chosen])
                        image = absolute.mean(axis=1)
                        mask = far[sl][chosen]
                        include = mask.any(axis=1)
                        distant = fmean((absolute * mask).sum(axis=1)[include] / mask.sum(axis=1)[include]) if include.any() else np.nan
                        values = (fmean(image), distant, fmean(image - harm_reference[sl][chosen] > threshold))
                        np.testing.assert_allclose(values, table[s], atol=1e-12, rtol=0.)
                        max_scene_gap = max(max_scene_gap, float(np.nanmax(np.abs(np.array(values) - table[s]))))
                        verified_scores += 1
                if family == "curve" and arm == "original":
                    note_regions(error, sl, float(weight))
    assert len(models) == result["fit_count"] and max_training_gap <= 1e-7
    depth = [{"weight": weight, "region": region, "scene_draws": len(values),
              "absrel": fmean(v[0] for v in values), "signed_relative_error": fmean(v[1] for v in values),
              "scenes": len(values) if weight == "raw" else len(values) // old_cfg["repetitions"]}
             for (weight, region), values in depth_results.items()]
    audit = dict(status="verified", run_sha256=sha(folder / "run.json"), review_source_sha256=sha(Path(__file__)),
                 record_rows=result["scoring_rows"], draw_rows=sum(map(len, draw_groups.values())),
                 checked_fit_constraints=len(models), independently_rescored_scenes=verified_scores,
                 max_training_far_error_gap=max_training_gap, max_scene_metric_gap=max_scene_gap,
                 heldout_far_points=int(far.sum()), heldout_far_predicted_below_4m=int((far & (p < 4)).sum()),
                 original_curve_depth_diagnostic=depth)
    dev_core.dump(target, audit)
    print(f"Verified {len(models)} fit constraints, {verified_scores} independently rescored scenes, and all draw aggregates.")


if __name__ == "__main__":
    main()
