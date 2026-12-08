"""Audit the fixed stereo point cohorts, cost examples, and left-right ledger."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import fmean

import numpy as np

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from stereo_ambiguity import EPIPOLAR_SPEC, OUT, PHOTO_SPEC, RATIOS, STAGE, real_scene, scene_names, synthetic_scenes
from stereo_photometry import left_right, search


def location(row):
    return int(row["y"]), int(row["x"])


def selected(mask, rng, cap):
    yx = np.argwhere(mask)
    if len(yx) > cap:
        yx = yx[np.sort(rng.choice(len(yx), cap, replace=False))]
    return yx


def ledger_checks(saved, cfg):
    y, x = location(saved)
    del y
    truth = float(saved["truth"])
    predicted, reverse = int(saved["winner"]), int(saved["reverse"])
    candidates = [int(saved[f"candidate_{i + 1}"]) for i in range(cfg["candidate_count"])]
    assert candidates[0] == predicted
    good_candidates = [i for i, d in enumerate(candidates, 1) if d > 0 and abs(d - truth) <= cfg["reference_tolerance_px"]]
    candidate_rank = min(good_candidates, default=0)
    assert candidate_rank == int(saved["candidate_rank"])
    real = [d for d in candidates if d > 0]
    assert len(real) == len(set(real)) and candidates[:len(real)] == real
    assert all(abs(d - e) >= cfg["candidate_separation_px"] for i, d in enumerate(real) for e in real[i + 1:])
    rank = int(saved["reference_rank"])
    assert rank >= 0 and (not candidate_rank or rank > 0)
    assert x - max(real, default=0) >= 0
    correct = predicted > 0 and abs(predicted - truth) <= cfg["reference_tolerance_px"]
    passed = predicted > 0 and reverse > 0 and abs(predicted - reverse) <= cfg["lr_tolerance_px"]
    exact = passed and reverse == predicted
    for label, expected in (("correct", correct), ("lr_pass", passed), ("lr_exact", exact)):
        assert saved[label] == str(expected)
    gap = float(saved["alternative_gap"]) if saved["alternative_gap"] else np.inf
    metric = cfg["methods"][saved["method"]][0]
    near_tie = gap <= cfg["near_tie"][metric]
    assert saved["near_tie"] == str(near_tie)
    other = saved["other_depth_in_patch"] == "True"
    wrong = predicted > 0 and not correct
    return dict(sample=1, missing=predicted < 0, correct=correct, wrong=wrong, correct_pass=correct and passed,
                wrong_pass=wrong and passed, wrong_exact=wrong and exact, wrong_reference_missing=wrong and rank == 0,
                wrong_top2=wrong and 0 < candidate_rank <= 2, wrong_top5=wrong and candidate_rank > 0,
                wrong_pass_top5=wrong and passed and candidate_rank > 0, wrong_near_tie=wrong and near_tie,
                wrong_pass_near_tie=wrong and passed and near_tie, wrong_other_depth=wrong and other,
                wrong_pass_other_depth=wrong and passed and other)


def direct_curve(source, target, point, disparities, direction, method, cfg):
    metric, window = cfg["methods"][method]
    guard = max(size for _, size in cfg["methods"].values()) // 2
    y, x = point
    radius = window // 2
    yy = slice(y - radius, y + radius + 1)
    a = source[yy, x - radius:x + radius + 1]
    a_centered = a - a.mean()
    values = []
    for d in disparities:
        nx = x + direction * d
        if not guard <= nx < target.shape[1] - guard:
            values.append(np.inf)
            continue
        b = target[yy, nx - radius:nx + radius + 1]
        if metric == "mad":
            values.append(abs(a - b).mean())
        else:
            b_centered = b - b.mean()
            va, vb = (a_centered ** 2).mean(), (b_centered ** 2).mean()
            values.append(1 - np.clip((a_centered * b_centered).mean() / np.sqrt(va * vb), -1, 1)
                          if min(va, vb) > cfg["minimum_patch_variance"] else np.inf)
    return np.asarray(values)


def check_curves(data, row, cfg):
    left, right, gt, limit = data[:4]
    y, x = location(row)
    truth = gt[y, x]
    assert float(row["truth"]) == truth
    guard = max(size for _, size in cfg["methods"].values()) // 2
    disparities = np.arange(1, min(limit, left.shape[1] - 2 * guard))
    method = row["method"]
    tolerance = 5e-8
    costs = direct_curve(left, right, (y, x), disparities, -1, method, cfg)
    near = abs(disparities - truth) <= cfg["reference_tolerance_px"]
    expected = costs[near].min(initial=np.inf)
    if np.isfinite(expected):
        assert abs(expected - float(row["reference_cost"])) <= tolerance
        rank = int(row["reference_rank"])
        assert (costs < expected - tolerance).sum() < rank <= (costs < expected + tolerance).sum() + 1
    else:
        assert int(row["reference_rank"]) == 0 and not row["reference_cost"]
    available = costs.copy()
    for i in range(1, cfg["candidate_count"] + 1):
        d = int(row[f"candidate_{i}"])
        lowest = available.min()
        if d < 0:
            assert not np.isfinite(lowest)
        else:
            assert abs(available[d - 1] - lowest) <= tolerance
            available[abs(disparities - d) < cfg["candidate_separation_px"]] = np.inf
    winner = int(row["winner"])
    if winner > 0:
        np.testing.assert_allclose(float(row["best_cost"]), costs[winner - 1], atol=tolerance, rtol=0)
        back = direct_curve(right, left, (y, x - winner), disparities, 1, method, cfg)
        reverse = int(row["reverse"])
        assert reverse > 0 and abs(back[reverse - 1] - back.min()) <= tolerance
    return disparities, costs


def replay_search(data, group, photo):
    left, right, _, limit, _ = data
    result = search(left, right, limit, photo)
    checked = 0
    for (metric, window), ((a, b), (a_gap, b_gap)) in result.items():
        method = f"{metric}{window}"
        if method not in group:
            continue
        _, passed, _ = left_right(((a, b), (a_gap, b_gap)), photo["lr_tolerance_px"])
        for row in chain.from_iterable(group[method]):
            y, x = location(row)
            if a_gap[y, x] > 1e-9:
                assert a[y, x] == int(row["winner"])
                checked += 1
                q = x - a[y, x]
                if b_gap[y, q] > 1e-9:
                    assert b[y, q] == int(row["reverse"])
                    assert bool(passed[y, x]) == (row["lr_pass"] == "True")
    return checked


def summaries(folder, cohorts, counts):
    scene_table = rows(folder / "scene-counts.csv")
    assert len(scene_table) == len(counts)
    for r in scene_table:
        key = tuple(r[k] for k in ("cohort", "scene", "region", "method"))
        assert all(int(r[k]) == v for k, v in counts[key].items())
    for r in cohorts:
        matching = [v for (cohort, scene, region, method), v in counts.items()
                    if (cohort, region, method) == (r["cohort"], r["region"], r["method"])
                    and (not r["condition"] or scene == r["condition"])]
        assert len(matching) == r["scenes"]
        assert all(sum(v[k] for v in matching) == r[k] for k in matching[0])
        for name, (numerator, denominator) in RATIOS.items():
            values = [v[numerator] / v[denominator] for v in matching if v[denominator]]
            assert len(values) == r[f"{name}_scenes"]
            if values:
                assert abs(fmean(values) - r[name]) < 1e-12
            else:
                assert r[name] is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    output = OUT / f"{STAGE}-verification-{args.attempt:03d}.json"
    assert not output.exists()
    run = check_receipt(folder)
    for field in ("input_sha256", "source_sha256"):
        assert run[field] == fingerprints([ROOT / item for item in run[field]])
    result = document(folder / "result.json")
    cfg = result["settings"]
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epi = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    reference = {(r["cohort"], r["scene"], r["region"]): r for r in rows(folder / "reference-samples.csv")}
    groups = defaultdict(list)
    for row in rows(folder / "point-scores.csv"):
        groups[row["cohort"], row["scene"], row["region"], row["method"]].append(row)
    assert sum(map(len, groups.values())) == result["rows"]
    examples = document(folder / "examples.json")
    case_counts, paired_by_region = {}, defaultdict(Counter)
    direct_checks, reference_checks, legacy_checks = 0, 0, 0
    synthetic = (("synthetic", name, data) for name, data in synthetic_scenes(cfg))
    real = ((cohort, scene, real_scene(cohort, scene, photo, epi, cfg)) for cohort, scene in scene_names(photo))
    rng = np.random.default_rng(cfg["sample_seed"])
    with np.load(folder / "example-cost-curves.npz", allow_pickle=False) as archived:
        for cohort, scene, data in chain(real, synthetic):
            current_rng = np.random.default_rng(cfg["sample_seed"]) if cohort == "synthetic" else rng
            scene_groups = defaultdict(list)
            for region, mask in data[4].items():
                yx = selected(mask, current_rng, cfg["sample_per_region"])
                expected = reference.pop((cohort, scene, region))
                assert len(yx) == int(expected["sample"]) and mask.sum() == int(expected["available"])
                if len(yx) == 0:
                    continue
                methods = {}
                for method in cfg["methods"]:
                    key = cohort, scene, region, method
                    batch = groups.pop(key)
                    methods[method] = batch
                    scene_groups[method].append(batch)
                    np.testing.assert_array_equal([location(row) for row in batch], yx)
                    np.testing.assert_array_equal([float(row["truth"]) for row in batch], data[2][tuple(yx.T)])
                    totals = Counter()
                    for row in batch:
                        totals.update(ledger_checks(row, cfg))
                    case_counts[key] = totals
                    for index in np.linspace(0, len(batch) - 1, min(3, len(batch)), dtype=int):
                        check_curves(data, batch[index], cfg)
                        direct_checks += 1
                reference_checks += len(yx)
                if cohort != "synthetic":
                    paired = paired_by_region[cohort, region]
                    for seven, five in zip(methods["zncc7"], methods["zncc5"], strict=True):
                        good7 = seven["correct"] == seven["lr_pass"] == "True"
                        good5 = five["correct"] == five["lr_pass"] == "True"
                        wrong7 = seven["correct"] == "False" and seven["lr_pass"] == "True"
                        has7 = int(seven["candidate_rank"]) > 0
                        has5 = int(five["candidate_rank"]) > 0
                        paired.update(sample=1, corrected_by_5=wrong7 and good5, lost_by_5=good7 and not good5,
                                      gained_by_5=good5 and not good7, correct_7_exact=good7 and seven["lr_exact"] == "True",
                                      raw_rank5_of_wrong_pass=wrong7 and 0 < int(seven["reference_rank"]) <= 5,
                                      first5_either_of_wrong_pass=wrong7 and (has7 or has5))
                for i, example in enumerate(examples):
                    if (example["cohort"], example["scene"], example["region"]) != (cohort, scene, region):
                        continue
                    for method in example["methods"]:
                        row = next(r for r in methods[method] if location(r) == (example["y"], example["x"]))
                        disparities, values = check_curves(data, row, cfg)
                        np.testing.assert_array_equal(disparities, archived[f"{i}/d"])
                        np.testing.assert_allclose(archived[f"{i}/{method}"], values, rtol=0, atol=5e-8)
                        direct_checks += 1
            if cohort == "trainQ" and scene == "Piano":
                legacy_checks = replay_search(data, scene_groups, photo)
    assert not reference and not groups and reference_checks == result["points"] and legacy_checks
    summaries(folder, result["summary"], case_counts)
    paired = [dict(cohort=key[0], region=key[1], **values) for key, values in sorted(paired_by_region.items())]
    dev_core.dump(output, dict(status="verified", points=reference_checks, rows=result["rows"], raw_curve_checks=direct_checks,
                              original_search_winners=legacy_checks, summary_groups=len(result["summary"]),
                              window_comparison=paired, receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                              verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {result['rows']} ledger rows, {direct_checks} direct curves, and {legacy_checks} original search winners.")


if __name__ == "__main__":
    main()
