"""Rebuild the SGBM repair statistics from published pixel evidence on CPU."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints


PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
FIELDS = ("edits", "repaired", "damaged", "new_bad4", "removed_bad4", "wrong_final", "utility")
MODES = ("photo", "agreement", "scene_holdout", "dataset_holdout")
GROUPS = ("common", "edge", "interior", "outside", "unknown")


def csv_index(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        dataset = list(csv.DictReader(stream))
    lookup = {tuple(r[k] for k in fields): r for r in dataset}
    assert len(lookup) == len(dataset)
    return lookup


def compare(row, **expected):
    for key, value in expected.items():
        assert row[key] == ("" if value is None else str(int(value))), (key, row[key], value)


def recover_counts(scene, regions, old, flags, table):
    cohort, name = scene["cohort"], scene["scene"]
    area_edge = regions == 2
    strip = np.arange(regions.shape[1]) < scene["strip"]
    subsets = {"common": (regions == 1) | area_edge, "edge": area_edge, "inner": regions == 1,
               "edge_left_strip": area_edge & strip, "edge_beyond_strip": area_edge & ~strip}
    status = {"wrong": (old & 3) == 1, "hole": (old & 1) == 0}
    for group, area in subsets.items():
        for issue, original in status.items():
            pix = flags[area & original]
            bin_count = np.bincount(pix, minlength=16)
            kind = np.arange(len(bin_count))
            compare(table.pop((cohort, name, group, issue)), pixels=bin_count.sum(),
                    has_candidate=bin_count[kind & 3 > 0].sum(), full_correct=bin_count[kind & 4 > 0].sum(),
                    rgb_correct=bin_count[kind & 8 > 0].sum(), either_correct=bin_count[kind & 12 > 0].sum(),
                    rgb_only_correct=bin_count[(kind & 12) == 8].sum())


def verify_selections(scene, regions, old, arrays, cfg, table, aggregated):
    key, cohort, name = (scene[k] for k in ("key", "cohort", "scene"))
    points = arrays[f"{key}/points"]
    outcomes = arrays[f"{key}/outcomes"]
    assert points.dtype == np.int32 and outcomes.shape == (len(points), 2)
    assert (np.diff(points) > 0).all()
    assert (points >= 0).all() and (points < regions.size).all()
    assert (points % regions.shape[1] >= scene["strip"]).all()
    assert ((outcomes & 1) > 0).any(axis=1).all() and (outcomes < 8).all()
    assert not ((outcomes & 2 > 0) & (outcomes & 4 > 0)).any()
    region_sizes = np.bincount(regions.ravel(), minlength=4)
    coverage_counts = {"common": region_sizes[1] + region_sizes[2], "edge": region_sizes[2],
                       "interior": region_sizes[1], "outside": region_sizes[3], "unknown": region_sizes[0]}
    base = old.ravel()[points]
    for action, use in (("fill", (base & 1) == 0), ("replace", (base & 1) > 0)):
        maximum = np.count_nonzero(use)
        amounts = {f"{n:.3f}": min(round(regions.size * n), maximum) for n in cfg["image_edit_fractions"]}
        amounts["positive"] = sum(int(table[cohort, name, action, "scene_holdout", "positive", label]["edits"])
                                  for label in GROUPS if label != "common")
        for mode in MODES:
            ranking = arrays[f"{key}/{action}/{mode}"]
            assert ranking.shape == (max(amounts.values()), 2)
            local, choice = ranking.T
            assert (local >= 0).all() and (local < len(points)).all()
            assert (choice >= 0).all() and (choice < 2).all()
            assert np.unique(local).size == len(local) and use[local].all()
            after = outcomes[local, choice]
            before = base[local]
            assert (after & 1 > 0).all()
            region_ids = regions.ravel()[points[local]]
            correct = (after & 2) > 0
            before_correct = (before & 2) > 0
            bad4 = (after & 4) > 0
            before_bad4 = (before & 4) > 0
            for label, count in amounts.items():
                category = region_ids[:count]
                flags = (np.isin(category, (1, 2)), category == 2, category == 1, category == 3, category == 0)
                for group, mask in zip(GROUPS, flags, strict=True):
                    old_good, new_good = before_correct[:count][mask], correct[:count][mask]
                    old_bad, new_bad = before_bad4[:count][mask], bad4[:count][mask]
                    recovered = (new_good & ~old_good).sum()
                    ruined = (old_good & ~new_good).sum()
                    scored = group in ("common", "edge", "interior")
                    row = table.pop((cohort, name, action, mode, label, group))
                    compare(row, region_pixels=coverage_counts[group], edits=len(old_good), repaired=recovered,
                            damaged=ruined, new_bad4=(new_bad & ~old_bad).sum(), removed_bad4=(old_bad & ~new_bad).sum(),
                            wrong_final=(~new_good).sum() if scored else None,
                            utility=2 * (recovered - ruined) - (len(old_good) if action == "fill" else 0) if scored else None)
                    if scored:
                        aggregated[cohort, action, mode, label, group].append(row)
    return len(points)


def verify_summary(result, grouped):
    rng = np.random.default_rng(result["settings"]["seed"])
    fields = ("cohort", "action", "policy", "budget", "group")
    keys = {tuple(r[k] for k in fields): r for r in result["summary"]}
    for key in sorted(grouped):
        rows = grouped[key]
        expected = keys.pop(key)
        for col in FIELDS:
            assert expected[col] == sum(int(r[col]) for r in rows)
        deltas = [100. * (int(r["repaired"]) - int(r["damaged"])) / int(r["region_pixels"]) for r in rows]
        choices = rng.integers(len(rows), size=(result["settings"]["bootstrap_repetitions"], len(rows)))
        mean = np.mean(deltas)
        interval = np.quantile(np.array(deltas)[choices].mean(axis=1), [0.025, 0.975])
        np.testing.assert_allclose([expected["net_correct_pp"], *expected["interval_pp"]],
                                   [mean, *interval], atol=1e-13, rtol=0)
    assert not keys
    return len(grouped)


def verify_fits(folder, result):
    fits = document(folder / "models.json")
    scenes = {r["key"]: r["cohort"] for r in result["scenes"]}
    assert len(fits) == result["fit_count"]
    expected = {(a, mode, fold) for a in ("fill", "replace")
                for mode, folds in (("scene_holdout", scenes), ("dataset_holdout", set(scenes.values()))) for fold in folds}
    for row in fits:
        fold = row["fold"]
        expected.remove((row["action"], row["policy"], fold))
        first, second = set(row["fit_scenes"]), set(row["heldout_scenes"])
        assert first.isdisjoint(second) and first | second == set(scenes)
        intended = {key for key in scenes if key == fold or scenes[key] == fold}
        assert second == intended and all(item > 0 for item in row["feature_sd"])
        assert len(row["coefficients"]) == len(row["features"]) + 1
    assert not expected
    return len(fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = PILOTS / f"stereo-sgbm-repair-{args.attempt:03d}"
    receipt_path = folder / "run.json"
    receipt = document(receipt_path)
    assert receipt["status"] == "completed"
    assert receipt["output_sha256"] == fingerprints(ROOT / name for name in receipt["output_sha256"])
    result = document(folder / "result.json")
    cfg = result["settings"]
    dense = PILOTS / f"stereo-surface-dense-{cfg['dense_attempt']:03d}"
    reference_file = dense / "score-masks.npz"
    assert dev_core.legacy.sha(reference_file) == receipt["input_sha256"][reference_file.relative_to(ROOT).as_posix()]
    indexes = document(dense / "result.json")["score_policies"]
    oracle = csv_index(folder / "candidate-recovery.csv", ("cohort", "scene", "group", "issue"))
    edits = csv_index(folder / "edit-scores.csv", ("cohort", "scene", "action", "policy", "budget", "group"))
    assert len(oracle) == result["oracle_rows"] and len(edits) == result["score_rows"]
    counts, summarized = 0, defaultdict(list)
    with np.load(folder / "edit-evidence.npz", allow_pickle=False) as data, np.load(reference_file, allow_pickle=False) as original:
        for scene in result["scenes"]:
            key = scene["key"]
            regions = original[f"{key}/regions"]
            parent = original[f"{key}/states"]
            prior = parent[indexes.index("sgbm_native")]
            flags = data[f"{key}/oracle"]
            for name, availability, correctness in (("full7", 1, 4), ("rgb_all", 2, 8)):
                original_method = parent[indexes.index(name)]
                assert np.array_equal((flags & availability) > 0, (original_method & 1) > 0)
                assert np.array_equal((flags & correctness) > 0, (original_method & 2) > 0)
            recover_counts(scene, regions, prior, flags, oracle)
            counts += verify_selections(scene, regions, prior, data, cfg, edits, summarized)
    assert not oracle and not edits and counts == result["candidate_points"]
    stats = verify_summary(result, summarized)
    report = dict(status="verified", run_sha256=dev_core.legacy.sha(receipt_path), scenes=len(result["scenes"]),
                  candidate_points=counts, candidate_recovery_rows=result["oracle_rows"], edit_rows=result["score_rows"],
                  summary_rows=stats, held_out_fits=verify_fits(folder, result))
    if args.output:
        assert not args.output.exists()
        dev_core.dump(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
