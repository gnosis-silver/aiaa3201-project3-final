"""Replay the fixed-pixel NYUv2 reference comparison without the dataset or a GPU."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from nyu_lora_scores import BANDS, METHODS, band_masks, doc, sample_apply, write_csv


STAGE = "nyu-reference"
SPEC = Path(__file__).with_name("nyu_reference_spec.json")
LORA_SPEC = SPEC.with_name("nyu_lora_spec.json")
DOMAINS = ("all_filled", "common_filled", "common_sensor", "filled_only", "matched_measured", "matched_filled_only",
           "sensor_native_bands")
COMPARISONS = {
    "support_change": ("all_filled", "common_filled"),
    "reference_value": ("common_filled", "common_sensor"),
    "filled_only_matched": ("matched_measured", "matched_filled_only"),
    "sensor_rebin": ("common_sensor", "sensor_native_bands"),
}


def verify_receipt(directory):
    receipt = doc(directory / "run.json")
    assert receipt["status"] == "completed"
    for relative, digest in receipt["output_sha256"].items():
        with (directory / Path(relative).name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, relative
    return receipt


def matching_weights(filled, direct, cfg):
    cell = np.floor(filled.astype(float) / cfg["matching_depth_step_m"]).astype(np.intp)
    size = cell.max() + 1
    measured_count = np.bincount(cell[direct], minlength=size)
    filled_count = np.bincount(cell[~direct], minlength=size)
    shared = np.minimum(measured_count, filled_count)
    shared[shared < cfg["minimum_points_per_side"]] = 0
    measured_weight = shared / np.maximum(measured_count, 1)
    filled_weight = shared / np.maximum(filled_count, 1)
    return np.where(direct, measured_weight[cell], 0), np.where(~direct, filled_weight[cell], 0)


def image_scores(fold, image, scene, filled, sensor, predictions, lora, cfg):
    valid = np.isfinite(sensor) & (sensor >= .001) & (sensor <= 10.)
    measured = np.where(valid, sensor, filled)
    bins = band_masks(filled, lora)
    sensor_bins = band_masks(measured, lora)
    edges = lora["distance_boundaries_m"]
    f_class, s_class = (np.searchsorted(edges, depth, side="right") for depth in (filled, measured))
    shifted = valid & (f_class != s_class)
    migration = np.bincount((4 * f_class + s_class)[valid], minlength=16).reshape(4, 4)
    label_delta = measured - filled
    filled_error = predictions / filled - 1
    measured_error = predictions / measured - 1
    dist_weights = matching_weights(filled, valid, cfg)
    ref_support, rows = [], []
    header = dict(fold=fold, id=image, scene=scene)
    for band, region, native in zip(BANDS, bins, sensor_bins, strict=True):
        have, missing = region & valid, region & ~valid
        shared = int(round(dist_weights[0][region].sum()))
        assert abs(dist_weights[1][region].sum() - shared) < 1e-9
        ref_support.append(dict(**header, band=band, filled_pixels=int(region.sum()), sensor_pixels=int(have.sum()),
                                filled_only_pixels=int(missing.sum()),
                                missing_nonpositive_or_nonfinite=int((missing & ((sensor <= 0) | ~np.isfinite(sensor))).sum()),
                                out_of_range_positive=int((missing & (sensor > 0) & np.isfinite(sensor)).sum()),
                                identical=int((have & (label_delta == 0)).sum()),
                                disagreement_over_5cm=int((have & (abs(label_delta) > cfg["reference_difference_m"])).sum()),
                                absolute_difference_m=float(abs(label_delta[have]).sum()),
                                sensor_minus_filled_m=float(label_delta[have].sum()), shifted_distance_band=int((region & shifted).sum()),
                                matched_points_per_side=shared))
        arms = ((region, filled_error, None), (have, filled_error, None), (have, measured_error, None),
                (missing, filled_error, None), (region & (dist_weights[0] > 0), filled_error, dist_weights[0]),
                (region & (dist_weights[1] > 0), filled_error, dist_weights[1]), (native & valid, measured_error, None))
        for domain, (mask, errors, weight) in zip(DOMAINS, arms, strict=True):
            count = int(mask.sum())
            if not count:
                continue
            values = errors[:, mask]
            if weight is None:
                effective = count
                absolute = np.abs(values).mean(axis=1)
                signed = values.mean(axis=1)
            else:
                effective = shared
                absolute = np.sum(np.abs(values) * weight[mask], axis=1) / effective
                signed = np.sum(values * weight[mask], axis=1) / effective
            for method, absrel, bias in zip(METHODS, absolute, signed, strict=True):
                rows.append(dict(**header, band=band, domain=domain, method=method, pixels=count,
                                 effective_pixels=effective, absrel=float(absrel), signed=float(bias)))
    return rows, ref_support, migration


def collect(sensor_dir, previous, lora, cfg):
    plan = doc(previous / "label-plan.json")
    fits = doc(previous / "output-fits.json")
    rows, supports, migration = [], [], np.zeros((4, 4), dtype=np.int64)
    ids = set()
    for item in plan:
        fold = item["fold"]
        with np.load(previous / f"evaluation-fold-{fold}.npz", allow_pickle=False) as data:
            images, filled, raw, strict, adapted = (data[key] for key in ("ids", "truth", "raw", "strict003", "lora"))
        with np.load(sensor_dir / f"sensor-fold-{fold}.npz", allow_pickle=False) as data:
            np.testing.assert_equal(images, data["ids"])
            sensor = data["sensor"]
        np.testing.assert_equal(images, item["held_ids"])
        assert ids.isdisjoint(images) and len(images) == 159
        ids.update(images.tolist())
        assert filled.shape == sensor.shape == (len(images), lora["scoring_points_per_image"])
        assert np.isfinite(filled).all() and (filled >= .001).all() and (filled <= 10.).all()
        controls = fits[str(fold)]
        predictions = [raw, sample_apply(raw, controls["scale"]), sample_apply(raw, controls["curve"]), strict, adapted]
        clipped = np.stack([np.clip(array, .001, 10.).astype(float) for array in predictions], axis=1)
        for image, scene, g, s, p in zip(images.tolist(), item["held_scenes"], filled.astype(float),
                                         sensor.astype(float), clipped, strict=True):
            scores, support, shifts = image_scores(fold, image, scene, g, s, p, lora, cfg)
            rows.extend(scores)
            supports.extend(support)
            migration += shifts
    assert len(ids) == 795 and len({row["scene"] for row in supports}) == 249
    return rows, supports, migration


def check_parent_scores(previous, by_image):
    with (previous / "per-image.csv").open(encoding="utf-8", newline="") as stream:
        parent = list(csv.DictReader(stream))
    max_delta = 0.
    for row in parent:
        key = row["band"], "all_filled", row["method"]
        score = by_image[key].get(int(row["id"]))
        if not int(row["pixels"]):
            assert score is None
            continue
        assert score["pixels"] == int(row["pixels"]) and score["scene"] == row["scene"]
        max_delta = max(max_delta, *(abs(score[k] - float(row[k])) for k in ("absrel", "signed")))
    assert len(parent) == 795 * len(BANDS) * len(METHODS) and max_delta < 1e-12
    return dict(rows=len(parent), max_abs_metric_delta=max_delta)


def means_by_scene(rows, values):
    grouped = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        grouped[row["scene"]].append(value)
    return np.array([np.mean(grouped[key], axis=0) for key in sorted(grouped)])


def summaries(by_image, limit):
    result = []
    for band in BANDS:
        for domain in DOMAINS:
            original = by_image[band, domain, "raw"]
            for method in METHODS:
                items = by_image[band, domain, method]
                assert items.keys() == original.keys()
                rows = list(items.values())
                delta = np.array([row["absrel"] - original[row["id"]]["absrel"] for row in rows])
                values = [(row["absrel"], row["signed"], change) for row, change in zip(rows, delta, strict=True)]
                scenes = means_by_scene(rows, values)
                absrel, signed, gain = scenes.mean(axis=0)
                result.append(dict(band=band, domain=domain, method=method, scenes=len(scenes), images=len(rows),
                                   points=sum(row["pixels"] for row in rows), effective_points=sum(row["effective_pixels"] for row in rows),
                                   absrel=float(absrel), signed=float(signed), change_from_original=float(gain),
                                   improved_images=int((delta < 0).sum()), worse_images=int((delta > 0).sum()),
                                   large_regression_images=int((delta > limit).sum())))
    return result


def paired_effects(by_image, cfg, limit):
    result = []
    for band in BANDS:
        for name, (first, second) in COMPARISONS.items():
            base_a, base_b = (by_image[band, region, "raw"] for region in (first, second))
            images = sorted(base_a.keys() & base_b.keys())
            rows = [base_a[image] for image in images]
            for method in METHODS:
                left, right = (by_image[band, region, method] for region in (first, second))
                a = np.array([(left[i]["absrel"], left[i]["absrel"] - base_a[i]["absrel"]) for i in images])
                b = np.array([(right[i]["absrel"], right[i]["absrel"] - base_b[i]["absrel"]) for i in images])
                scenes = means_by_scene(rows, np.column_stack((a, b)))
                start, gain_a, end, gain_b = scenes.mean(axis=0)
                diffs = scenes[:, 3] - scenes[:, 1]
                rng = np.random.default_rng(cfg["bootstrap_seed"])
                simulated = rng.choice(diffs, size=(cfg["bootstrap_repetitions"], len(diffs))).mean(axis=1)
                lo, hi = np.quantile(simulated, [.025, .975])
                result.append(dict(band=band, contrast=name, method=method, scenes=len(scenes), images=len(images),
                                   absrel_before=float(start), absrel_after=float(end), absrel_shift=float(end - start),
                                   method_change_before=float(gain_a), method_change_after=float(gain_b),
                                   method_change_shift=float(gain_b - gain_a), shift_ci95_low=float(lo), shift_ci95_high=float(hi),
                                   improved_to_worse=int(((a[:, 1] < 0) & (b[:, 1] > 0)).sum()),
                                   worse_to_improved=int(((a[:, 1] > 0) & (b[:, 1] < 0)).sum()),
                                   large_regression_before=int((a[:, 1] > limit).sum()),
                                   large_regression_after=int((b[:, 1] > limit).sum())))
    return result


def coverage(supports):
    per_band = []
    for band in BANDS:
        group = [row for row in supports if row["band"] == band]
        matched = [row for row in group if row["matched_points_per_side"]]
        measured = [row for row in group if row["sensor_pixels"]]
        counts = {key: sum(row[key] for row in group) for key in group[0] if key not in ("fold", "id", "scene", "band")}
        per_band.append(dict(band=band, **counts, sensor_images=len(measured), sensor_scenes=len({row["scene"] for row in measured}),
                             matched_images=len(matched), matched_scenes=len({row["scene"] for row in matched})))
    return per_band


def write_image_csv(path, rows):
    with path.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def plot(path, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    book = {(row["band"], row["domain"], row["method"]): row for row in result["summary"]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    labels = ("Raw", "Scale", "Curve", "strict003", "LoRA")
    x = np.arange(len(METHODS))
    width = .24
    domains = (("all_filled", "All · filled", "#aeb9c2"), ("common_filled", "Common · filled", "#518094"),
               ("common_sensor", "Common · sensor", "#b36a47"))
    for i, (domain, label, color) in enumerate(domains):
        total = [100 * book["all", domain, m]["absrel"] for m in METHODS]
        axes[0, 0].bar(x + (i - 1) * width, total, width, label=label, color=color)
    axes[0, 0].set(title="Overall error on the scoring pixels", ylabel="Scene-average AbsRel (%)", xticks=x, xticklabels=labels)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for idx, (band, title) in enumerate((("under_2", "Below 2 m"), ("6_plus", "6 m and farther"))):
        ax = axes[idx, 1]
        for j, (domain, label, color) in enumerate(domains[1:]):
            change = [100 * book[band, domain, m]["change_from_original"] for m in METHODS[1:]]
            ax.bar(x[1:] + (j - .5) * width, change, width, label=label, color=color)
        ax.axhline(0, linewidth=.8, color="#414951")
        ax.set(title=title, ylabel="Change from raw (pp)", xticks=x[1:], xticklabels=labels[1:])
        ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    for j, (domain, label, color) in enumerate((("matched_measured", "Measured area", "#518094"),
                                                ("matched_filled_only", "Filled-only area", "#b36a47"))):
        total = [100 * book["all", domain, m]["absrel"] for m in METHODS]
        ax.bar(x + (j - .5) * width, total, width, label=label, color=color)
    ax.set(title="Same image and distance, scored with filled depth", ylabel="Scene-average AbsRel (%)", xticks=x, xticklabels=labels)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def write_scores(sensor_dir, previous, output, cfg):
    lora = doc(LORA_SPEC)["nyu-lora"]
    rows, supports, migration = collect(sensor_dir, previous, lora, cfg)
    by_image = defaultdict(dict)
    for row in rows:
        by_image[row["band"], row["domain"], row["method"]][row["id"]] = row
    limit = lora["major_regression_absrel"]
    summary = summaries(by_image, limit)
    paired = paired_effects(by_image, cfg, limit)
    result = dict(parent_replay=check_parent_scores(previous, by_image), development_images=795, development_scenes=249,
                  image_score_rows=len(rows), coverage=coverage(supports), summary=summary, effects=paired,
                  migration_bands=["under_2", "2_to_4", "4_to_6", "6_plus"],
                  migration_filled_rows_sensor_columns=migration.tolist())
    write_image_csv(output / "by-image.csv.gz", rows)
    for name, values in (("support", supports), ("reference-summary", summary), ("reference-effects", paired)):
        write_csv(output / f"{name}.csv", values)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(output / "reference-comparison.png", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = verify_receipt(args.run)
    previous = verify_receipt(args.predictions)
    assert receipt["stage"] == STAGE and previous["stage"] == "nyu-lora"
    for source in (SPEC, LORA_SPEC, Path(__file__).resolve(), LORA_SPEC.with_name("nyu_lora_scores.py"),
                   Path(str(__file__)).resolve().parents[1] / "part3_development/depth_curve.py"):
        key = source.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"][key], key
    parent_path = doc(args.run / "source.json")["parent_run"]
    assert hashlib.sha256((args.predictions / "run.json").read_bytes()).hexdigest() == receipt["input_sha256"][f"{parent_path}/run.json"]
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.predictions, args.output, doc(SPEC)[STAGE])


if __name__ == "__main__":
    main()
