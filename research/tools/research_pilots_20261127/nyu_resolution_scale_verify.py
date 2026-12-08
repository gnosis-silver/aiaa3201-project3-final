"""Recompute scale fitting, depth, edge, and timing results on the held-out scenes."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pilot_io import ROOT, dev_core, document, fingerprints
from nyu_precision_resolution_verify import edge_audit, expected_shapes, same
from nyu_residual_verify import check_receipt, rows
from nyu_resolution_scale import ARMS, DATA, DEFAULT, EDGE_COUNTS, LARGE, OUT, PAIRS, PRECISION, SCORES, STAGE
from protocol import CI, array_digest, calibration, cv_tables, scene_sample
from evaluate_nyu import evaluate_image


def keyed(path, key):
    entries = rows(path)
    indexed = {key(r): r for r in entries}
    assert len(indexed) == len(entries)
    return indexed


def log_scale(a, b):
    return float(np.log(a[CI].astype(float) / b[CI].astype(float)).mean())


def check_design(prior, frozen, ids, scenes, folds):
    previous = document(prior / "sample.json")
    fitted = frozen["fit_scenes"]
    assert len(previous) == len(fitted) == 80
    for a, b in zip(previous, fitted, strict=True):
        assert all(a[k] == b[k] for k in ("image_id", "scene", "fold"))
        assert a["scene"] == scenes[a["image_id"]] and a["fold"] == folds[a["image_id"]]
        with np.load(prior / f"{a['image_id']:04}.npz", allow_pickle=False) as arrays:
            expected = log_scale(arrays[f"depth_{DEFAULT}"], arrays[f"depth_{LARGE}"])
        same(b["log_factor"], expected)
    train_ids = [r["image_id"] for r in fitted]
    train_scenes = {scenes[i] for i in train_ids}
    holdout = frozen["holdout"]
    assert not train_scenes & {r["scene"] for r in holdout}
    assert len(holdout) == len({r["scene"] for r in holdout}) == len(set(scenes.values()) - train_scenes)
    assert scene_sample(ids, scenes, folds, len(holdout), excluded=train_ids) == [r["image_id"] for r in holdout]
    return float(np.exp(median(r["log_factor"] for r in fitted)))


def verify_factors(a, b, fixed, candidate, cfg):
    pair = float(np.exp(log_scale(a, b)))
    radius = cfg["flat_window_px"] // 2
    contrast = np.log(cfg["flat_depth_ratio"])
    consensus = np.ones(a[CI].shape, bool)
    for array in (a, b):
        log = np.log(array[CI].astype(float))
        windows = sliding_window_view(np.pad(log, radius, mode="edge"), (2 * radius + 1,) * 2)
        consensus &= np.ptp(windows, axis=(-1, -2)) <= contrast
    support = float(consensus.mean())
    fallback = support < cfg["flat_min_fraction"]
    selected = pair if fallback else float(np.exp(np.log(a[CI][consensus].astype(float) / b[CI][consensus]).mean()))
    for field, value in (("fixed_factor", fixed), ("paired_factor", pair), ("flat_factor", selected), ("flat_fraction", support)):
        same(float(candidate[field]), value)
    assert candidate["flat_fallback"] == str(fallback)
    return b * float(candidate["fixed_factor"]), b * float(candidate["paired_factor"]), b * float(candidate["flat_factor"])


def metric_jumps(filled, direct, maps, edge_ratio):
    common = (filled >= .001) & (filled <= 10.) & (direct >= .001) & (direct <= 10.)
    a, b = (np.log(np.where(common, depth, 1.).astype(float)) for depth in (filled, direct))
    jump = np.log(edge_ratio)
    targets = []
    for low, high in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        fa, sa = a[high] - a[low], b[high] - b[low]
        confirmed = common[low] & common[high] & (((fa >= jump) & (sa >= jump)) | ((fa <= -jump) & (sa <= -jump)))
        observed = direct[high][confirmed].astype(float) - direct[low][confirmed].astype(float)
        targets.append((low, high, confirmed, observed))
    counts = {}
    for arm, array in maps.items():
        errors = [abs(array[high][mask].astype(float) - array[low][mask].astype(float) - measured)
                  for low, high, mask, measured in targets]
        counts[arm] = sum(len(x) for x in errors), sum(x.sum() for x in errors)
    return counts


def timing_checks(record, calls, costs, shapes, order):
    i = record["image_id"]
    timed = {}
    for ordinal, mode in enumerate(order, start=1):
        call = calls[i, mode]
        assert (int(call["encoder_height"]), int(call["encoder_width"])) == shapes[mode]
        assert call["autocast"] == "True" and call["projection_dtype"] == "torch.float16"
        assert int(call["ordinal"]) == ordinal and int(call["peak_allocated_bytes"]) > 0
        assert 0 < float(call["inference_ms"]) <= float(call["wall_ms"])
        timed[mode] = float(call["wall_ms"]), int(call["peak_allocated_bytes"])
    arms = dict(zip(ARMS, ((DEFAULT,), (LARGE,), (LARGE,), (DEFAULT, LARGE), (DEFAULT, LARGE), (DEFAULT,)), strict=True))
    for arm, inferences in arms.items():
        item = costs[i, arm]
        assert int(item["calls"]) == len(inferences) and item["scene"] == record["scene"] and int(item["fold"]) == record["fold"]
        overhead = float(item["adjust_ms"])
        assert overhead >= 0 and (arm not in ("default", "larger") or overhead == 0.)
        assert int(item["peak_allocated_bytes"]) == max(timed[m][1] for m in inferences)
        same(float(item["processing_ms"]), sum(timed[m][0] for m in inferences) + overhead)


def check_summary(result, holdout, score, cost, factors):
    images = [r["image_id"] for r in holdout]
    assert [r["arm"] for r in result["methods"]] == list(ARMS)
    for row in result["methods"]:
        arm = row["arm"]
        results = [score[i, arm] for i in images]
        timings = [cost[i, arm] for i in images]
        assert len(results) == row["images"] == len(images)
        for key in (*SCORES, "edge_band_absrel"):
            same(row[key], fmean(float(r[key]) for r in results if r[key]))
        for key in (*EDGE_COUNTS, "jump_pairs"):
            assert row[key] == sum(int(r[key]) for r in results)
        same(row["jump_mae_m"], sum(float(r["jump_abs_error_sum_m"]) for r in results) / row["jump_pairs"])
        for name, numerator, denominator in (("edge_precision", "correct_predicted_edges", "predicted_edges"),
                                             ("edge_recall", "found_reference_edges", "reference_edges"),
                                             ("confirmed_recall", "found_sensor_confirmed_edges", "sensor_confirmed_edges")):
            same(row[name], row[numerator] / row[denominator])
        same(row["median_processing_ms"], median(float(r["processing_ms"]) for r in timings))
        same(row["median_cpu_adjust_ms"], median(float(r["adjust_ms"]) for r in timings))
        same(row["peak_allocated_mib"], max(int(r["peak_allocated_bytes"]) for r in timings) / 2**20)
    cfg = result["settings"]
    assert [(r["arm"], r["baseline"]) for r in result["contrasts"]] == list(PAIRS)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for row in result["contrasts"]:
        aim, base = row["arm"], row["baseline"]
        diff = np.array([float(score[i, aim]["AbsRel"]) - float(score[i, base]["AbsRel"]) for i in images])
        draws = rng.integers(len(diff), size=(cfg["bootstrap_repetitions"], len(diff)))
        same(row["absrel_difference"], diff.mean())
        same(row["scene_ci95"], np.quantile(diff[draws].mean(axis=1), [.025, .975]))
        assert row["improved"] == (diff < -1e-10).sum() and row["worse"] == (diff > 1e-10).sum()
        assert row["worse_by_2pp"] == (diff > cfg["large_regression_absrel"]).sum()
    same(result["paired_factor_quantiles"], np.quantile([float(r["paired_factor"]) for r in factors.values()], [.1, .5, .9]))
    same(result["flat_fraction_median"], median(float(r["flat_fraction"]) for r in factors.values()))
    assert result["flat_fallbacks"] == sum(r["flat_fallback"] == "True" for r in factors.values())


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
    result, frozen = (document(folder / name) for name in ("result.json", "frozen-scale.json"))
    cfg, edge = result["settings"], result["edge_protocol"]
    assert result["tf32_matmul"] is False and result["tf32_cudnn"] is False
    prior = OUT / f"{PRECISION}-{cfg['precision_attempt']:03d}"
    ids, scenes, folds, models, strict = cv_tables()
    fixed = check_design(prior, frozen, ids, scenes, folds)
    same(result["fixed_factor"], fixed)
    same(frozen["factor"], fixed)
    holdout = frozen["holdout"]
    assert result["images"] == len(holdout) and result["design_images"] == len(frozen["fit_scenes"])
    assert result["fold_counts"] == dict(Counter(str(folds[r["image_id"]]) for r in holdout))
    default_shape, larger_shape = expected_shapes(document(prior / "result.json")["settings"])
    factors = keyed(folder / "per-image-factors.csv", lambda r: int(r["image_id"]))
    cache = keyed(folder / "cache-replay.csv", lambda r: int(r["image_id"]))
    calls = keyed(folder / "inference.csv", lambda r: (int(r["image_id"]), r["mode"]))
    cost = keyed(folder / "processing.csv", lambda r: (int(r["image_id"]), r["arm"]))
    scores = keyed(folder / "per-image-scores.csv", lambda r: (int(r["image_id"]), r["arm"]))
    assert len(calls) == 2 * len(holdout) == result["actual_inferences"]
    assert len(factors) == len(cache) == len(holdout) and len(cost) == len(scores) == len(ARMS) * len(holdout)
    rng = np.random.default_rng(cfg["inference_seed"])
    exact = 0
    with h5py.File(DATA, "r") as data:
        for item in holdout:
            i, fold = item["image_id"], item["fold"]
            assert (item["scene"], fold) == (scenes[i], folds[i])
            order = rng.permutation((DEFAULT, LARGE))
            timing_checks(item, calls, cost, {DEFAULT: default_shape, LARGE: larger_shape}, order)
            rgb = data["images"][i].transpose(2, 1, 0)
            gt, sensor = (data[name][i].T for name in ("depths", "rawDepths"))
            with np.load(folder / f"{i:04}.npz", allow_pickle=False) as maps:
                default, larger = maps["default"], maps["larger"]
            old = dev_core.legacy.pred(i)
            error = abs(old - default)
            same(float(cache[i]["max_error_m"]), error.max())
            same(float(cache[i]["mean_error_m"]), error.mean())
            same(float(cache[i]["absrel_change"]), evaluate_image(default, gt)["AbsRel"] - evaluate_image(old, gt)["AbsRel"])
            assert (cache[i]["exact"], cache[i]["rgb_sha256"]) == (str(not error.any()), array_digest(rgb))
            exact += not error.any()
            scaled = verify_factors(default, larger, fixed, factors[i], cfg)
            method = models[str(fold)]["risk_strict"]
            corrected = calibration.apply(default, method, rgb if method.get("requires_rgb") else None)
            predictions = dict(zip(ARMS, (default, larger, *scaled, corrected), strict=True))
            official = evaluate_image(corrected, gt)
            for key in SCORES:
                same(official[key], float(strict[i][key]), 1e-10)
            crop = {name: depth[CI] for name, depth in predictions.items()}
            edge_counts, valid, band = edge_audit(gt[CI], sensor[CI], crop, edge)
            jumps = metric_jumps(gt[CI], sensor[CI], crop, edge["edge_ratio"])
            for name, depth in predictions.items():
                recorded = scores[i, name]
                values = evaluate_image(depth, gt)
                assert values["valid_pixels"] == int(recorded["valid_pixels"]) == valid.sum()
                for key in SCORES:
                    same(float(recorded[key]), values[key])
                assert list(edge_counts[name]) == [int(recorded[k]) for k in EDGE_COUNTS]
                n, total = jumps[name]
                assert n == int(recorded["jump_pairs"]) and band.sum() == int(recorded["edge_band_pixels"])
                same(float(recorded["jump_abs_error_sum_m"]), total, 1e-8)
                if band.any():
                    predicted = np.clip(crop[name][band], .001, 10.).astype(float)
                    target = gt[CI][band].astype(float)
                    same(float(recorded["edge_band_absrel"]), np.mean(np.abs(predicted - target) / target))
                else:
                    assert not recorded["edge_band_absrel"]
    assert exact == result["exact_cache_replays"]
    check_summary(result, holdout, scores, cost, factors)
    dev_core.dump(output, dict(status="verified", frozen_scale_scenes=len(frozen["fit_scenes"]), heldout_scenes=len(holdout),
                               scored_maps=len(scores), inference_rows=len(calls), timing_rows=len(cost), exact_cache_replays=exact,
                               receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                               verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified the frozen scale, {len(holdout)} held-out scenes, {len(scores)} scored maps, and {len(calls)} inference calls.")


if __name__ == "__main__":
    main()
