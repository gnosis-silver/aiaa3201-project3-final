"""Independently check the fixed NYUv2 LoRA score and label package on CPU."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part3_development"))
from depth_curve import fit_curve


METHODS = ("raw", "few_scale", "few_curve", "strict003", "lora")
METRICS = ("absrel", "signed", "rmse", "delta1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path, keys):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {tuple(row[key] for key in keys): row for row in rows}
    assert len(rows) == len(indexed), path
    return indexed


def check_scores(row, scores):
    for key, score in zip(METRICS, scores, strict=True):
        if np.isnan(score):
            assert row[key] in (None, ""), (row, key)
        else:
            np.testing.assert_allclose(float(row[key]), score, atol=1e-12, rtol=0, err_msg=str(row))


def check_labels(source, plan, labels, samples, fits, cfg):
    curve_cfg = read_json(Path(__file__).with_name("camera_overlap_spec.json"))["camera-overlap"]["curve"]
    count, width = cfg["training_images_per_fold"], cfg["training_points_per_image"]
    assert labels["ids"].shape == (len(plan), count)
    assert all(labels[key].shape == (len(plan), count, width) for key in ("flat_indices", "truth", "raw"))
    for fold, item in enumerate(plan):
        ids, scenes = item["train_ids"], item["train_scenes"]
        assert item["fold"] == fold and len(ids) == len(set(ids)) == len(set(scenes)) == count
        assert set(scenes).isdisjoint(item["held_scenes"])
        np.testing.assert_array_equal(ids, labels["ids"][fold])
        raw = labels["raw"][fold].astype(float)
        truth = labels["truth"][fold].astype(float)
        counts = np.bincount(np.searchsorted(cfg["distance_boundaries_m"], truth.ravel(), side="right"), minlength=4)
        np.testing.assert_array_equal(counts, [item[key] for key in
                                      ("near_labels", "medium_labels", "four_to_six_labels", "six_plus_labels")])
        for i, (image, scene) in enumerate(zip(ids, scenes, strict=True)):
            held_fold, held_scene, held_raw, held_truth, _ = samples[image]
            assert held_fold != fold and held_scene == scene
            np.testing.assert_array_equal(raw[i], held_raw[:width])
            np.testing.assert_array_equal(truth[i], held_truth[:width])
            pixels = labels["flat_indices"][fold, i]
            assert len(np.unique(pixels)) == width and 0 <= pixels.min() <= pixels.max() < 426 * 560
        fit = fits[str(fold)]
        assert fit["training_points"] == raw.size and fit["prior_fit_max_diff"] <= 1e-8
        ratio = (truth / raw).ravel()
        weight = (raw / truth).ravel()
        order = ratio.argsort()
        index = np.searchsorted(weight[order].cumsum(), weight.sum() / 2)
        np.testing.assert_equal(fit["scale"]["scale"], np.clip(ratio[order[index]], .65, 1.35))
        curve, status = fit_curve(raw, truth, **curve_cfg)
        assert status["success"] and status["feasible"]
        np.testing.assert_allclose(curve["values"], fit["curve"]["values"], rtol=0, atol=1e-8)
        assert (source / f"adapter-fold-{fold}.safetensors").is_file()


def check_image_rows(source, plan, fits, cfg):
    rows = table(source / "per-image.csv", ("fold", "id", "scene", "method", "band"))
    samples, groups, image_error = {}, defaultdict(list), {}
    repeated = None
    for item in plan:
        fold = item["fold"]
        with np.load(source / f"evaluation-fold-{fold}.npz", allow_pickle=False) as data:
            ids, truth, raw, strict, lora = (data[key] for key in ("ids", "truth", "raw", "strict003", "lora"))
            if fold == cfg["repeat_fold"]:
                again = data["lora_repeat"]
                values = np.clip(np.stack((lora, again)).astype(float), .001, 10)
                errors = np.abs(values / truth - 1).mean(axis=-1)
                repeated = (float(np.abs(again - lora).max()), float(np.abs(errors[1] - errors[0]).max()))
        np.testing.assert_array_equal(ids, item["held_ids"])
        assert truth.shape == raw.shape == lora.shape == strict.shape == (len(ids), cfg["scoring_points_per_image"])
        control = fits[str(fold)]
        curve = control["curve"]
        x, y = curve["knots"], curve["values"]
        mapped = np.interp(raw, x, y)
        beyond = raw > x[-1]
        mapped[beyond] = y[-1] + (raw[beyond] - x[-1]) * ((y[-1] - y[-2]) / (x[-1] - x[-2]))
        scaled = raw * control["scale"]["scale"]
        predictions = [np.clip(v, .001, 10).astype(np.float32).astype(float)
                       for v in (raw, scaled, mapped, strict, lora)]
        lo, mid, high = cfg["distance_boundaries_m"]
        for i, (image, scene) in enumerate(zip(ids.tolist(), item["held_scenes"], strict=True)):
            assert image not in samples
            samples[image] = (fold, scene, raw[i], truth[i], lora[i])
            ref = truth[i].astype(float)
            bands = {"all": np.ones_like(ref, dtype=bool), "under_2": ref < lo,
                     "2_to_4": (ref >= lo) & (ref < mid), "4_plus": ref >= mid,
                     "4_to_6": (ref >= mid) & (ref < high), "6_plus": ref >= high}
            for method, composite in zip(METHODS, predictions, strict=True):
                z = composite[i]
                metric = np.stack((np.abs(z - ref) / ref, (z - ref) / ref,
                                   (z - ref) ** 2, np.maximum(z / ref, ref / z) < 1.25))
                for band, mask in bands.items():
                    support = int(mask.sum())
                    scores = metric[:, mask].mean(axis=1) if support else np.full(4, np.nan)
                    scores[2] = np.sqrt(scores[2])
                    row = rows.pop((str(fold), str(image), scene, method, band))
                    assert int(row["pixels"]) == support
                    check_scores(row, scores)
                    if support:
                        groups[fold, scene, method, band].append((support, scores))
                    if band == "all":
                        image_error[image, method] = scores[0]
    assert not rows and repeated is not None
    return groups, samples, image_error, repeated


def check_aggregates(source, groups, image_error, cfg):
    scene_rows = table(source / "by-scene.csv", ("fold", "scene", "method", "band"))
    fold_rows = table(source / "by-fold.csv", ("fold", "method", "band"))
    scores = read_json(source / "result.json")
    totals, by_fold = defaultdict(list), defaultdict(list)
    for (fold, scene, method, band), rows in scene_rows.items():
        members = groups.pop((int(fold), scene, method, band), [])
        assert len(members) == int(rows["images"])
        assert sum(count for count, values in members) == int(rows["pixels"])
        mean = np.mean([values for count, values in members], axis=0) if members else np.full(4, np.nan)
        check_scores(rows, mean)
        if members:
            totals[method, band].append((scene, int(rows["pixels"]), len(members), mean))
            by_fold[fold, method, band].append((len(members), mean))
    assert not groups and fold_rows.keys() == by_fold.keys()
    for key, row in fold_rows.items():
        assert int(row["scenes"]) == len(by_fold[key])
        assert int(row["images"]) == sum(images for images, values in by_fold[key])
        check_scores(row, np.mean([values for images, values in by_fold[key]], axis=0))
    ordered = {key: {scene: values[0] for scene, pixels, images, values in members} for key, members in totals.items()}
    for row in scores["summary"]:
        method, band = row["method"], row["band"]
        members = totals[method, band]
        assert row["scenes"] == len(members)
        assert row["images"] == sum(images for scene, pixels, images, values in members)
        assert row["pixels"] == sum(pixels for scene, pixels, images, values in members)
        check_scores(row, np.mean([values for scene, pixels, images, values in members], axis=0))
        if band == "all":
            movement = np.array([val - image_error[image, "raw"] for (image, name), val in image_error.items() if name == method])
            scene_movement = [val - ordered["raw", band][scene] for scene, val in ordered[method, band].items()]
            rule = cfg["major_regression_absrel"]
            assert row["large_regression_images"] == int((movement > rule).sum())
            assert row["large_regression_scenes"] == int((np.array(scene_movement) > rule).sum())
            assert row["better_images"] == int((movement < 0).sum()) and row["worse_images"] == int((movement > 0).sum())
            np.testing.assert_allclose(row["p95_image_change"], np.quantile(movement, .95), atol=1e-12, rtol=0)
    for row in scores["paired"]:
        a, b = (ordered[row[key], row["band"]] for key in ("baseline", "method"))
        values = np.array([b[k] - a[k] for k in sorted(a)])
        assert a.keys() == b.keys() and len(a) == row["scenes"]
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        sampled = rng.choice(values, size=(cfg["bootstrap_repetitions"], len(a))).mean(axis=1)
        np.testing.assert_allclose([row["mean_change"], row["ci95_low"], row["ci95_high"]],
                                   [values.mean(), *np.quantile(sampled, [.025, .975])], atol=1e-12, rtol=0)
        assert row["better_scenes"] == int((values < 0).sum()) and row["worse_scenes"] == int((values > 0).sum())
    return len(scene_rows), len(fold_rows), len(scores["paired"])


def scale_diagnostic(samples, cfg):
    """Counterfactual using the median LoRA/raw ratio on each scored image."""
    groups = defaultdict(list)
    multipliers, residuals = [], []
    near, far, distant = cfg["distance_boundaries_m"]
    for _, scene, raw, truth, lora in samples.values():
        raw, truth, lora = (array.astype(float) for array in (raw, truth, lora))
        ratio = lora / raw
        multiplier = np.median(ratio)
        multipliers.append(multiplier)
        residuals.append(np.sqrt(np.mean(np.log(ratio / multiplier)**2)))
        error = np.abs(np.clip(np.stack((raw, raw * multiplier, lora)), .001, 10) / truth - 1)
        masks = {"all": np.ones(len(truth), bool), "under_2": truth < near,
                 "4_plus": truth >= far, "6_plus": truth >= distant}
        for band, mask in masks.items():
            if mask.any():
                groups[band, scene].append(error[:, mask].mean(axis=1))
    bands = {}
    for band in ("all", "under_2", "4_plus", "6_plus"):
        scene_means = [np.mean(values, axis=0) for (name, _), values in groups.items() if name == band]
        bands[band] = dict(zip(("raw_absrel", "image_scale_absrel", "lora_absrel"),
                               np.mean(scene_means, axis=0).tolist(), strict=True))
    return dict(image_scale_p10_median_p90=np.quantile(multipliers, [.1, .5, .9]).tolist(),
                median_image_log_residual_rms=float(np.median(residuals)),
                by_true_depth=bands)


def verify(source):
    run_path = source / "run.json"
    run = read_json(run_path)
    assert run["status"] == "completed" and run["stage"] == "nyu-lora"
    for relative, expected in run["output_sha256"].items():
        assert sha256_file(source / Path(relative).name) == expected, relative
    cfg = read_json(Path(__file__).with_name("nyu_lora_spec.json"))["nyu-lora"]
    plan = read_json(source / "label-plan.json")
    fits = read_json(source / "output-fits.json")
    split_scenes = [set(fold["held_scenes"]) for fold in plan]
    assert len(plan) == 5 and len(set.union(*split_scenes)) == sum(map(len, split_scenes)) == 249
    assert all(len(fold["held_ids"]) == 159 for fold in plan)
    groups, samples, errors, repeat = check_image_rows(source, plan, fits, cfg)
    assert len(samples) == 795
    with np.load(source / "training-labels.npz", allow_pickle=False) as labels:
        check_labels(source, plan, labels, samples, fits, cfg)
    scenes, folds, pairs = check_aggregates(source, groups, errors, cfg)
    trained = read_json(source / "training-evidence.json")
    repeat_info = trained["repetition"]
    np.testing.assert_allclose(repeat, [repeat_info["max_sample_prediction_delta_m"], repeat_info["max_image_absrel_delta"]],
                               atol=1e-12, rtol=0)
    assert repeat[1] <= cfg["repeat_score_tolerance_absrel"]
    assert trained["frozen_weights_unchanged"] and all(row["cameras_exact"] == row["raw_exact"] == row["images"]
                                                       for row in trained["camera_identity"])
    assert all(row["updates"] == cfg["epochs"] * cfg["training_images_per_fold"] // cfg["images_per_update"]
               for row in trained["training"])
    return dict(status="passed", run_sha256=sha256_file(run_path), output_hashes=len(run["output_sha256"]),
                train_labels=5 * cfg["training_images_per_fold"] * cfg["training_points_per_image"], same_label_refits=5,
                held_scenes=249, held_images=len(samples), held_points=len(samples) * cfg["scoring_points_per_image"],
                image_scores=len(errors) * 6, scene_scores=scenes, fold_scores=folds, paired_intervals=pairs,
                repeat_max_image_absrel_delta=repeat[1], scale_diagnostic=scale_diagnostic(samples, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
