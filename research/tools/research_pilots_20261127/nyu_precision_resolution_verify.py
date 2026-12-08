"""Recompute precision/size results from archived maps and audit the paired run."""

import argparse
from collections import Counter
from math import ceil, sqrt
from pathlib import Path
from statistics import fmean, median

import h5py
import numpy as np
from scipy.ndimage import maximum_filter

from nyu_precision_resolution import CHECKPOINT, CONTRASTS, DATA, EDGE_COUNTS, MODES, OUT, SCORES, STAGE, baseline_rows
from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from protocol import array_digest, cv_tables, scene_sample
from evaluate_nyu import evaluate_image


def same(actual, expected, tolerance=1e-11):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def expected_shapes(cfg):
    bounds = document(CHECKPOINT / "config.json")["data"]["augmentations"]["shape_constraints"]
    min_pixels = bounds["pixels_min"]
    step = (bounds["pixels_max"] - min_pixels) / 10
    new_pixels = max(480 * 640, min_pixels + cfg["larger_resolution_level"] * step)
    factor = sqrt(new_pixels / (480 * 640))
    default = tuple(ceil(x / 14) * 14 for x in (480, 640))
    larger = tuple(ceil(int(x * factor) / 14) * 14 for x in (480, 640))
    return default, larger


def near_edge(mask, radius):
    return maximum_filter(mask, size=2 * radius + 1, mode="constant", cval=0)


def edge_audit(filled, sensor, predictions, cfg):
    radius = cfg["edge_tolerance_px"]
    threshold = np.log(cfg["edge_ratio"])
    valid = (filled >= .001) & (filled <= 10.)
    measured = valid & (sensor >= .001) & (sensor <= 10.)
    depth_log = np.log(np.where(valid, filled, 1.).astype(float))
    direct_log = np.log(np.where(measured, sensor, 1.).astype(float))
    estimates = {mode: np.log(np.where(valid, value, 1.).astype(float)) for mode, value in predictions.items()}
    counts = {name: np.zeros(len(EDGE_COUNTS), dtype=int) for name in predictions}
    has_boundary = np.zeros(filled.shape, dtype=bool)
    for axis in (0, 1):
        ref = np.diff(depth_log, axis=axis)
        raw = np.diff(direct_log, axis=axis)
        a, b = np.moveaxis(valid, axis, 0), np.moveaxis(measured, axis, 0)
        pair_valid = np.moveaxis(a[:-1] & a[1:], 0, axis)
        pair_measured = np.moveaxis(b[:-1] & b[1:], 0, axis)
        for sign in (-1, 1):
            truth = (sign * ref >= threshold) & pair_valid
            wanted = truth & near_edge((sign * raw >= threshold) & pair_measured, radius)
            support = np.moveaxis(wanted, axis, 0)
            expanded = np.moveaxis(has_boundary, axis, 0)
            expanded[:-1] |= support
            expanded[1:] |= support
            near_truth = near_edge(truth, radius)
            for name, values in estimates.items():
                marked = (sign * np.diff(values, axis=axis) >= threshold) & pair_valid
                enriched = near_edge(marked, radius)
                counts[name] += (truth.sum(), wanted.sum(), marked.sum(), np.count_nonzero(marked & near_truth),
                                 np.count_nonzero(truth & enriched), np.count_nonzero(wanted & enriched))
    return counts, valid, near_edge(has_boundary, radius) & valid


def check_contrast(row, first, second, metrics, arrays, valid, band, full_reference):
    assert (row["first"], row["second"]) == (first, second)
    a, b = (arrays[f"depth_{name}"][45:471, 41:601] for name in (first, second))
    a_camera, b_camera = (arrays[f"intrinsics_{name}"].astype(float) for name in (first, second))
    relative = np.log(b[valid].astype(float)) - np.log(a[valid].astype(float))
    center, change = float(relative.mean()), float(np.mean(relative * relative))
    squared = (relative - center) ** 2
    inside = band[valid]
    scaled = evaluate_image(arrays[f"depth_{first}"] * np.exp(center), full_reference)
    fx = sqrt(np.prod(np.diag(b_camera)[:2]) / np.prod(np.diag(a_camera)[:2]))
    evidence = dict(scale_log=center, total_log_mse=change, residual_log_mse=squared.mean(),
                    edge_pixels=int(inside.sum()), focal_change_log=np.log(fx),
                    scale_only_absrel_change=scaled["AbsRel"] - metrics[first]["AbsRel"],
                    **{key: metrics[second][key] - metrics[first][key] for key in SCORES})
    for name, select in (("edge", inside), ("interior", ~inside)):
        saved = row[f"{name}_residual_log_mse"]
        if select.any():
            same(float(saved), squared[select].mean())
        else:
            assert not saved
    for key, value in evidence.items():
        same(float(row[key]), value)
    same(change, center ** 2 + squared.mean())


def summary_checks(result, per_image, comparisons, runtime, cfg):
    for entry in result["modes"]:
        mode = entry["mode"]
        group = [r for r in per_image.values() if r["mode"] == mode]
        assert len(group) == entry["images"]
        for key in SCORES:
            same(entry[key], fmean(float(r[key]) for r in group))
        for key in EDGE_COUNTS:
            assert entry[key] == sum(int(r[key]) for r in group)
        for label, hit, total in (("edge_precision", "correct_predicted_edges", "predicted_edges"),
                                  ("edge_recall", "found_reference_edges", "reference_edges"),
                                  ("confirmed_recall", "found_sensor_confirmed_edges", "sensor_confirmed_edges")):
            same(entry[label], entry[hit] / entry[total])
        measure = [r for r in runtime.values() if r["mode"] == mode]
        same(entry["median_inference_ms"], median(float(r["inference_ms"]) for r in measure))
        same(entry["peak_allocated_mib"], max(int(r["peak_allocated_bytes"]) for r in measure) / 2**20)
        assert {(int(r["encoder_height"]), int(r["encoder_width"]), r["projection_dtype"]) for r in measure} == {
            (entry["encoder_height"], entry["encoder_width"], entry["projection_dtype"])}

    rng = np.random.default_rng(cfg["order_seed"])
    assert [r["contrast"] for r in result["contrasts"]] == list(CONTRASTS)
    for entry in result["contrasts"]:
        group = [r for r in comparisons.values() if r["contrast"] == entry["contrast"]]
        assert len(group) == cfg["scene_count"]
        a, b = CONTRASTS[entry["contrast"]]
        assert (entry["first"], entry["second"]) == (a, b)

        def mean(key):
            return fmean(float(r[key]) for r in group if r[key])

        for key in (*SCORES, "scale_only_absrel_change"):
            same(entry[key], mean(key))
        change = np.array([float(r["AbsRel"]) for r in group])
        draws = rng.integers(len(change), size=(cfg["bootstrap_repetitions"], len(change)))
        same(entry["absrel_ci95"], np.quantile(change[draws].mean(axis=1), (.025, .975)))
        assert entry["better_images"] == (change < -1e-12).sum() and entry["worse_images"] == (change > 1e-12).sum()
        total = mean("total_log_mse")
        scales = np.array([float(r["scale_log"]) for r in group])
        focal = np.array([float(r["focal_change_log"]) for r in group])
        scale_mse = fmean(scales ** 2)
        same(entry["rms_log_change"], sqrt(total))
        same(entry["rms_log_scale"], sqrt(scale_mse))
        same(entry["scale_fraction"], scale_mse / total)
        same(entry["rms_log_residual"], sqrt(mean("residual_log_mse")))
        same(entry["edge_rms_log_residual"], sqrt(mean("edge_residual_log_mse")))
        same(entry["interior_rms_log_residual"], sqrt(mean("interior_residual_log_mse")))
        same(entry["median_scale_percent"], median(np.expm1(scales)) * 100)
        same(entry["median_focal_percent"], median(np.expm1(focal)) * 100)
        same(entry["focal_scale_correlation"], np.corrcoef(scales, focal)[0, 1])
        assert entry["edge_images"] == sum(int(r["edge_pixels"]) > 0 for r in group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    output = OUT / f"{STAGE}-verification-{args.attempt:03d}.json"
    assert not output.exists()
    receipt = check_receipt(folder)
    for field in ("input_sha256", "source_sha256"):
        assert receipt[field] == fingerprints([ROOT / name for name in receipt[field]])
    result = document(folder / "result.json")
    cfg = result["settings"]
    assert result["tf32_matmul"] is False and result["tf32_cudnn"] is False
    ids, scenes, folds, _, _ = cv_tables()
    sample = document(folder / "sample.json")
    chosen = scene_sample(ids, scenes, folds, cfg["scene_count"])
    assert [r["image_id"] for r in sample] == chosen
    assert len({r["scene"] for r in sample}) == len(sample) == result["images"]
    assert set(Counter(folds[i] for i in chosen).values()) == {len(sample) // 5}
    baseline, _ = baseline_rows()
    per_image = {(int(r["image_id"]), r["mode"]): r for r in rows(folder / "per-image-scores.csv")}
    comparisons = {(int(r["image_id"]), r["contrast"]): r for r in rows(folder / "per-image-contrasts.csv")}
    runtime = {(int(r["image_id"]), r["mode"]): r for r in rows(folder / "runtime.csv")}
    replays = {int(r["image_id"]): r for r in rows(folder / "cache-replay.csv")}
    assert len(per_image) == len(comparisons) == len(runtime) == result["runs"] == len(chosen) * 4
    assert set(replays) == set(chosen)
    order = np.random.default_rng(cfg["order_seed"])
    default_shape, larger_shape = expected_shapes(cfg)
    exact = 0
    max_difference = 0.
    with h5py.File(DATA, "r") as file:
        for record in sample:
            i = record["image_id"]
            assert record["scene"] == scenes[i] and record["fold"] == folds[i]
            target = file["depths"][i].T
            rgb = file["images"][i].transpose(2, 1, 0)
            selector = np.s_[45:471, 41:601]
            with np.load(folder / f"{i:04}.npz", allow_pickle=False) as arrays:
                maps = {name: arrays[f"depth_{name}"] for name in MODES}
                assert all(a.shape == target.shape and np.isfinite(a).all() and (a > 0).all() for a in maps.values())
                truth, valid, band = edge_audit(target[selector], file["rawDepths"][i].T[selector],
                                                {name: value[selector] for name, value in maps.items()}, cfg)
                metrics = {}
                for ordinal, name in enumerate(order.permutation(MODES), 1):
                    current, timed = per_image[i, name], runtime[i, name]
                    assert all(r["scene"] == scenes[i] and int(r["fold"]) == folds[i] for r in (current, timed))
                    assert ordinal == int(timed["ordinal"]) and float(timed["inference_ms"]) > 0
                    assert int(timed["peak_allocated_bytes"]) > 0
                    expected = larger_shape if name.startswith("larger") else default_shape
                    assert tuple(int(timed[k]) for k in ("encoder_height", "encoder_width")) == expected
                    half = name.endswith("_amp")
                    assert timed["autocast"] == str(half)
                    assert timed["projection_dtype"] == ("torch.float16" if half else "torch.float32")
                    metrics[name] = evaluate_image(maps[name], target)
                    assert int(current["valid_pixels"]) == int(valid.sum()) == metrics[name]["valid_pixels"]
                    for key in SCORES:
                        same(float(current[key]), metrics[name][key])
                    assert [int(current[key]) for key in EDGE_COUNTS] == truth[name].tolist()
                cached = dev_core.legacy.pred(i)
                deviation = abs(cached - maps["default_amp"])
                exact += not deviation.any()
                max_difference = max(max_difference, deviation.max())
                original = replays[i]
                assert original["exact"] == str(not deviation.any())
                assert original["rgb_sha256"] == array_digest(rgb) and original["depth_sha256"] == array_digest(maps["default_amp"])
                same(float(original["max_error_m"]), deviation.max())
                same(float(original["mean_error_m"]), deviation.mean())
                same(float(original["absrel_change"]), metrics["default_amp"]["AbsRel"] - float(baseline[i]["AbsRel"]))
                for contrast, (first, second) in CONTRASTS.items():
                    check_contrast(comparisons[i, contrast], first, second, metrics, arrays, valid, band, target)
    assert exact == result["exact_replays"]
    same(result["cache_max_difference"], max_difference)
    summary_checks(result, per_image, comparisons, runtime, cfg)
    dev_core.dump(output, dict(status="verified", images=len(sample), array_metric_replays=len(per_image),
                               contrast_replays=len(comparisons), actual_encoder_calls=len(runtime), exact_cache_replays=exact,
                               receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                               verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(sample)} development scenes, {len(per_image)} scored arrays and {len(comparisons)} contrasts.")


if __name__ == "__main__":
    main()
