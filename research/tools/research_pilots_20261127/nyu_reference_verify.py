"""Independently rebuild the fixed-pixel NYUv2 reference scores and match weights."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from nyu_lora_verify import read_json, sha256_file


HERE = Path(__file__).resolve().parent
MODELS = ("raw", "few_scale", "few_curve", "strict003", "lora")
BANDS = ("all", "under_2", "2_to_4", "4_plus", "4_to_6", "6_plus")
TERMS = ("absrel", "signed")
PAIRS = {
    "support_change": ("all_filled", "common_filled"),
    "reference_value": ("common_filled", "common_sensor"),
    "filled_only_matched": ("matched_measured", "matched_filled_only"),
    "sensor_rebin": ("common_sensor", "sensor_native_bands"),
}


def load_scores(path, key, compressed=False):
    opener = gzip.open if compressed else Path.open
    with opener(path, "rt" if compressed else "r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {tuple(row[k] for k in key): row for row in rows}
    assert len(values) == len(rows)
    return values


def bounds(g, left, right, inclusive=False):
    return (g >= left) & ((g <= right) if inclusive else (g < right))


def match_scores(groups, available, error, minimum):
    common, filled_only = [], []
    total = np.zeros(2, dtype=int)
    for cell in np.unique(groups):
        selected = groups == cell
        a, b = selected & available, selected & ~available
        take = min(a.sum(), b.sum())
        if take >= minimum:
            total += (a.sum(), b.sum())
            common.append((take, error[a].mean(axis=0)))
            filled_only.append((take, error[b].mean(axis=0)))
    if not common:
        return 0, (0, 0), (None, None)
    weights, _ = zip(*common, strict=True)
    value = tuple(np.average(np.stack([terms for _, terms in side]), axis=0, weights=weights)
                  for side in (common, filled_only))
    return sum(weights), total, value


def check_images(folder, parent, cfg):
    bookkeeping = read_json(folder / "source.json")
    expected = load_scores(folder / "by-image.csv.gz", ("id", "band", "domain", "method"), compressed=True)
    support = load_scores(folder / "support.csv", ("id", "band"))
    image_count, score_count = 0, len(expected)
    scores, folds, migration = defaultdict(dict), {}, np.zeros((4, 4), dtype=np.int64)
    fits = read_json(parent / "output-fits.json")
    intervals = ((.001, 10), (.001, 2), (2, 4), (4, 10), (4, 6), (6, 10))
    for item in read_json(parent / "label-plan.json"):
        fold = item["fold"]
        with np.load(folder / f"sensor-fold-{fold}.npz", allow_pickle=False) as measured:
            sensor = measured["sensor"].astype(float)
            np.testing.assert_array_equal(measured["ids"], item["held_ids"])
        with np.load(parent / f"evaluation-fold-{fold}.npz", allow_pickle=False) as prediction:
            p, g, strict, lora = (prediction[key] for key in ("raw", "truth", "strict003", "lora"))
            np.testing.assert_array_equal(prediction["ids"], item["held_ids"])
        folds[fold] = (item["held_ids"], g, sensor)
        fit = fits[str(fold)]
        curve = fit["curve"]
        x, y = curve["knots"], curve["values"]
        mapped = np.interp(p, x, y)
        outside = p > x[-1]
        mapped[outside] = y[-1] + (p[outside] - x[-1]) * ((y[-1] - y[-2]) / (x[-1] - x[-2]))
        mapped = mapped.astype(np.float32)
        predictions = np.clip(np.stack((p, p * fit["scale"]["scale"], mapped, strict, lora), axis=-1), .001, 10).astype(float)
        for image, scene, f, s, z in zip(item["held_ids"], item["held_scenes"], g.astype(float), sensor, predictions, strict=True):
            available = np.isfinite(s) & bounds(s, .001, 10, True)
            with_sensor = np.where(available, s, f)
            errors = (z - f[:, None]) / f[:, None]
            native_errors = (z - with_sensor[:, None]) / with_sensor[:, None]
            terms = np.stack((abs(errors), errors), axis=1)
            direct_terms = np.stack((abs(native_errors), native_errors), axis=1)
            delta = with_sensor - f
            part = [bounds(f, a, b, b == 10) for a, b in intervals]
            member = [available & bounds(s, a, b, b == 10) for a, b in intervals]
            for i, first in enumerate((1, 2, 4, 5)):
                for j, second in enumerate((1, 2, 4, 5)):
                    migration[i, j] += int(np.count_nonzero(part[first] & member[second]))
            aligned_cell = np.searchsorted(np.arange(0, 10.01, cfg["matching_depth_step_m"]), f, side="right") - 1
            for i, band in enumerate(BANDS):
                region = part[i]
                shared, missing = region & available, region & ~available
                points, sizes, matched = match_scores(aligned_cell[region], available[region], terms[region], cfg["minimum_points_per_side"])
                record = support.pop((str(image), band))
                assert record["scene"] == scene and int(record["fold"]) == fold
                changed = (part[1] ^ member[1]) | (part[2] ^ member[2]) | (part[4] ^ member[4]) | (part[5] ^ member[5])
                counts = dict(filled_pixels=region.sum(), sensor_pixels=shared.sum(), filled_only_pixels=missing.sum(),
                              missing_nonpositive_or_nonfinite=np.count_nonzero(missing & ((s <= 0) | ~np.isfinite(s))),
                              out_of_range_positive=np.count_nonzero(missing & np.isfinite(s) & (s > 0)),
                              identical=np.count_nonzero(shared & (s == f)),
                              disagreement_over_5cm=np.count_nonzero(abs(delta[shared]) > cfg["reference_difference_m"]),
                              shifted_distance_band=np.count_nonzero(shared & changed), matched_points_per_side=points)
                assert all(int(record[key]) == n for key, n in counts.items())
                np.testing.assert_allclose([float(record["absolute_difference_m"]), float(record["sensor_minus_filled_m"])],
                                           [abs(delta[shared]).sum(), delta[shared].sum()], rtol=0, atol=1e-12)
                groups = {"all_filled": terms[region], "common_filled": terms[shared], "common_sensor": direct_terms[shared],
                          "filled_only": terms[missing], "sensor_native_bands": direct_terms[member[i]]}
                checks = [(domain, len(array), len(array), array.mean(axis=0)) for domain, array in groups.items() if len(array)]
                if points:
                    checks.extend((("matched_measured", sizes[0], points, matched[0]),
                                   ("matched_filled_only", sizes[1], points, matched[1])))
                for domain, count, weighted_count, expected_values in checks:
                    for model, values in zip(MODELS, expected_values.T, strict=True):
                        row = expected.pop((str(image), band, domain, model))
                        assert row["scene"] == scene and int(row["fold"]) == fold
                        assert int(row["pixels"]) == count and int(row["effective_pixels"]) == weighted_count
                        np.testing.assert_allclose([float(row[key]) for key in TERMS], values, rtol=0, atol=1e-12)
                        scores[band, domain, model][image] = (scene, count, weighted_count, float(row["absrel"]), float(row["signed"]))
            image_count += 1
    assert not expected and not support and image_count == bookkeeping["images"] == 795
    return scores, score_count, migration, folds


def scene_means(scenes, values):
    unique, index, counts = np.unique(scenes, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(index, weights=column) / counts for column in np.asarray(values).T])


def check_coverage(folder, result):
    support = load_scores(folder / "support.csv", ("id", "band"))
    for count in result["coverage"]:
        rows = [row for (_, band), row in support.items() if band == count["band"]]
        for name, field in (("sensor", "sensor_pixels"), ("matched", "matched_points_per_side")):
            included = [row for row in rows if int(row[field])]
            assert len(included) == count[f"{name}_images"]
            assert len({row["scene"] for row in included}) == count[f"{name}_scenes"]
        for key in rows[0].keys() & count.keys() - {"band"}:
            np.testing.assert_allclose(sum(float(row[key]) for row in rows), count[key], atol=1e-12, rtol=0)


def check_summary(result, scores, cfg, large):
    assert {(row["band"], row["domain"], row["method"]) for row in result["summary"]} == scores.keys()
    for row in result["summary"]:
        band, domain, model = (row[k] for k in ("band", "domain", "method"))
        data, base = (scores[band, domain, name] for name in (model, "raw"))
        ids = list(data)
        scenes, pixels, weighted, value, signed = (np.asarray(column) for column in zip(*(data[i] for i in ids), strict=True))
        change = value - [base[i][3] for i in ids]
        assert (row["scenes"], row["images"], row["points"], row["effective_points"]) == (len(set(scenes)), len(ids), sum(pixels), sum(weighted))
        means = scene_means(scenes, np.column_stack((value, signed, change))).mean(axis=0)
        np.testing.assert_allclose([row[k] for k in (*TERMS, "change_from_original")], means, atol=1e-12, rtol=0)
        assert (row["improved_images"], row["worse_images"], row["large_regression_images"]) == (
            (change < 0).sum(), (change > 0).sum(), (change > large).sum())
    for row in result["effects"]:
        b, m = row["band"], row["method"]
        left, right = PAIRS[row["contrast"]]
        a, base_a, c, base_c = (scores[b, domain, name] for domain, name in ((left, m), (left, "raw"), (right, m), (right, "raw")))
        ids = sorted(a.keys() & c.keys())
        scene = [a[i][0] for i in ids]
        aa, ac, ca, cc = (np.array([book[i][3] for i in ids]) for book in (a, base_a, c, base_c))
        ga, gc = aa - ac, ca - cc
        scene_scores = scene_means(scene, np.column_stack((aa, ca, ga, gc, gc - ga)))
        assert row["scenes"] == len(scene_scores) and row["images"] == len(ids)
        np.testing.assert_allclose([row[k] for k in ("absrel_before", "absrel_after", "method_change_before",
                                                      "method_change_after", "method_change_shift")],
                                   scene_scores.mean(axis=0), rtol=0, atol=1e-12)
        np.testing.assert_allclose(row["absrel_shift"], scene_scores[:, 1].mean() - scene_scores[:, 0].mean(), atol=1e-12, rtol=0)
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        bootstrap = rng.integers(len(scene_scores), size=(cfg["bootstrap_repetitions"], len(scene_scores)))
        q = np.quantile(scene_scores[bootstrap, 4].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([row["shift_ci95_low"], row["shift_ci95_high"]], q, rtol=0, atol=1e-12)
        assert (row["improved_to_worse"], row["worse_to_improved"]) == (((ga < 0) & (gc > 0)).sum(), ((ga > 0) & (gc < 0)).sum())
        assert (row["large_regression_before"], row["large_regression_after"]) == ((ga > large).sum(), (gc > large).sum())


def check_original_mat(path, source, folds, expected_sha):
    import h5py

    assert sha256_file(path) == expected_sha
    observed = {image: (fold, idx) for fold, (ids, _, _) in folds.items() for idx, image in enumerate(ids)}
    manifest = read_json(HERE.parents[1] / "outputs/part3/development-20261111/input_manifest.json")
    assert set(observed) == set(manifest["development_ids"])
    top, bottom, left, right = source["crop"]
    rng = np.random.default_rng(source["coordinate_seed"])
    coordinates = {k: np.empty_like(v[1], dtype=np.int32) for k, v in folds.items()}
    with h5py.File(path, "r") as file:
        for image in manifest["development_ids"]:
            fold, idx = observed[image]
            _, f, s = folds[fold]
            valid = file["depths"][image][left:right, top:bottom].astype(np.float32).T.ravel()
            eligible = np.nonzero(np.isfinite(valid) & bounds(valid, .001, 10, True))[0]
            flat = eligible[rng.choice(eligible.size, f.shape[1], replace=eligible.size < f.shape[1])]
            r, c = np.divmod(flat, right - left)
            np.testing.assert_array_equal(file["depths"][image][c + left, r + top].astype(np.float32), f[idx])
            np.testing.assert_array_equal(file["rawDepths"][image][c + left, r + top].astype(np.float32), s[idx])
            coordinates[fold][idx] = flat
    for fold, pixels in coordinates.items():
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == source["coordinate_sha256_by_fold"][str(fold)]
    return dict(images=len(observed), sample_pairs=len(observed) * source["points_per_image"], coordinate_hashes=len(folds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    run = read_json(args.run / "run.json")
    assert run["stage"] == "nyu-reference" and run["status"] == "completed"
    for relative, digest in run["output_sha256"].items():
        assert sha256_file(args.run / Path(relative).name) == digest
    source = read_json(args.run / "source.json")
    parent = args.predictions
    for name in ("label-plan.json", "run.json", "output-fits.json", *(f"evaluation-fold-{i}.npz" for i in range(5))):
        assert sha256_file(parent / name) == run["input_sha256"][f'{source["parent_run"]}/{name}']
    cfg = read_json(HERE / "nyu_reference_spec.json")["nyu-reference"]
    large = read_json(HERE / "nyu_lora_spec.json")["nyu-lora"]["major_regression_absrel"]
    observed, count, migration, folds = check_images(args.run, parent, cfg)
    result = read_json(args.run / "result.json")
    np.testing.assert_array_equal(migration, result["migration_filled_rows_sensor_columns"])
    assert int(migration.sum()) == result["coverage"][0]["sensor_pixels"]
    assert int(migration.sum() - np.trace(migration)) == result["coverage"][0]["shifted_distance_band"]
    assert count == result["image_score_rows"]
    check_coverage(args.run, result)
    check_summary(result, observed, cfg, large)
    report = dict(status="passed", run_sha256=sha256_file(args.run / "run.json"), output_hashes=len(run["output_sha256"]),
                  image_score_rows=count, support_rows=795 * len(BANDS), scene_averages=len(result["summary"]),
                  paired_effects=len(result["effects"]), migration_table_cells=migration.size)
    if args.data:
        report["source_alignment"] = check_original_mat(args.data, source, folds, run["input_sha256"][source["source_dataset"]])
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
