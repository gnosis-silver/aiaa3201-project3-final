"""Measure how NYUv2 scores change while predictions and their calibration stay fixed."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables
from evaluate_nyu import MIN_DEPTH_M, MAX_DEPTH_M


STAGE = "nyu-scoring-protocol"
SPEC = Path(__file__).with_name("nyu_scoring_protocol_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
CV = OLD / "calibration-risk-003"
EVALUATION = ROOT / "tools/part2/evaluate_nyu.py"
COURSE_PDF = ROOT / "sources/inbox/latest-2026-11-02/Project-3-monocular-metric-depth-video-consistency.pdf"
METHODS = ("original", "corrected")
METRICS = ("AbsRel", "RMSE", "delta1")
TOTAL_FIELDS = ("sum_absrel", "sum_sq_error", "delta1_hits")
WEIGHTINGS = ("equal_images", "pooled_pixels", "equal_scenes")
REFERENCE_PATH = ("course", "filled_common", "direct_common", "direct_all")


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def baseline_rows():
    path = DEVELOPMENT / "per_image_metrics.csv"
    records = {int(r["sample_id_python"]): r for r in rows(path)}
    run_info = document(DEVELOPMENT / "run.json")
    assert run_info["status"] == "passed" and run_info["arguments"]["split"] == "development"
    assert run_info["completed_count"] == len(records) == 795
    return records, run_info


def input_paths(ids):
    predictions = {i: DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in ids}
    files = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, DEVELOPMENT / "per_image_metrics.csv", DEVELOPMENT / "run.json",
             CV / "outer_models.json", CV / "risk_strict.csv", CV / "run.json", COURSE_PDF, *predictions.values()]
    return predictions, files


def maps(file, image_id, model):
    original = dev_core.legacy.pred(image_id)
    rgb = file["images"][image_id].transpose(2, 1, 0) if model.get("requires_rgb") else None
    corrected = calibration.apply(original, model, rgb)
    prediction = np.clip(np.stack((original, corrected)), MIN_DEPTH_M, MAX_DEPTH_M).astype(np.float64)
    filled = file["depths"][image_id].T.astype(np.float32)
    direct = file["rawDepths"][image_id].T.astype(np.float32)
    assert original.shape == filled.shape == direct.shape == (480, 640)
    return prediction, filled, direct


def domains(filled, direct, cfg):
    crop = np.zeros(filled.shape, dtype=bool)
    crop[CI] = True
    filled_valid = dev_core.valid_gt(filled)
    direct_valid = dev_core.valid_gt(direct)
    course = crop & filled_valid
    measured = crop & direct_valid
    common = course & measured
    result = {
        "course": (filled, course),
        "full_image": (filled, filled_valid),
        "outside_crop": (filled, filled_valid & ~crop),
        "outside_filled_common": (filled, filled_valid & direct_valid & ~crop),
        "outside_filled_only": (filled, filled_valid & ~direct_valid & ~crop),
        "filled_common": (filled, common),
        "filled_only": (filled, course & ~measured),
        "direct_common": (direct, common),
        "direct_only": (direct, measured & ~course),
        "direct_all": (direct, measured),
    }
    result.update({label: (filled, course & (filled >= lo) & (filled <= hi))
                   for label, (lo, hi) in cfg["depth_masks"].items()})
    breaks = cfg["depth_bands_m"]
    for i, (lo, hi) in enumerate(zip(breaks[:-1], breaks[1:], strict=True)):
        below = (filled <= hi) if i == len(breaks) - 2 else (filled < hi)
        result[f"band_{i + 1}"] = filled, course & (filled >= lo) & below
    return result


def metric_array(totals, n):
    if n == 0:
        return [None] * len(METRICS)
    value = np.asarray(totals, dtype=float) / n
    value[1] = np.sqrt(value[1])
    return value.tolist()


def image_scores(prediction, filled, direct, info, cfg):
    ledger, counts = [], {}
    for domain, (target, mask) in domains(filled, direct, cfg).items():
        n = int(mask.sum())
        actual = target[mask].astype(np.float64)
        estimates = prediction[:, mask]
        error = estimates - actual
        totals = np.column_stack(((np.abs(error) / actual).sum(axis=1), (error ** 2).sum(axis=1),
                                  (np.maximum(estimates / actual, actual / estimates) < 1.25).sum(axis=1)))
        for method, values in zip(METHODS, totals, strict=True):
            ledger.append(dict(**info, domain=domain, method=method, valid_pixels=n,
                               **dict(zip(TOTAL_FIELDS, values, strict=True)),
                               **dict(zip(METRICS, metric_array(values, n), strict=True))))
        counts[domain] = n
    named = counts["course"]
    assert sum(counts[f"band_{i}"] for i in range(1, 5)) == named
    assert counts["full_image"] == named + counts["outside_crop"]
    assert counts["outside_crop"] == counts["outside_filled_common"] + counts["outside_filled_only"]
    assert named == counts["filled_common"] + counts["filled_only"]
    assert counts["direct_all"] == counts["direct_common"] + counts["direct_only"]
    good = dev_core.valid_gt(filled[CI]) & dev_core.valid_gt(direct[CI])
    difference = np.abs(filled[CI][good].astype(np.float64) - direct[CI][good])
    change = dict(**info, **counts, common_same_reading=int((difference == 0.).sum()),
                  common_abs_value_diff_sum=float(difference.sum()),
                  common_gt_difference_over_threshold=int((difference > cfg["reference_difference_m"]).sum()))
    return ledger, change


def replay_course(scores, original, corrected, tolerance):
    check = {r["method"]: r for r in scores if r["domain"] == "course"}
    max_diff = np.array([0.] * len(METRICS))
    for name, saved in zip(METHODS, (original, corrected), strict=True):
        r = check[name]
        assert int(saved["valid_pixels"]) == r["valid_pixels"]
        observed = np.array([r[m] for m in METRICS])
        previous = np.array([float(saved[m]) for m in METRICS])
        difference = np.abs(observed - previous)
        assert np.max(difference) <= tolerance, (r["image_id"], name, difference)
        max_diff = np.maximum(max_diff, difference)
    return max_diff


def aggregate(items):
    if not items:
        return {method: {metric: None for metric in METRICS} for method in WEIGHTINGS}
    n = sum(r["valid_pixels"] for r in items)
    pixel_sums = [sum(r[field] for r in items) for field in TOTAL_FIELDS]
    metrics = np.asarray([[r[name] for name in METRICS] for r in items])
    by_scene = defaultdict(list)
    for r, values in zip(items, metrics, strict=True):
        by_scene[r["scene"]].append(values)
    scene_mean = np.mean([np.mean(group, axis=0) for group in by_scene.values()], axis=0)
    means = (metrics.mean(axis=0), metric_array(pixel_sums, n), scene_mean)
    return {method: dict(zip(METRICS, values, strict=True)) for method, values in zip(WEIGHTINGS, means, strict=True)}


def by_domain(ledger):
    result = defaultdict(dict)
    for r in ledger:
        key = r["domain"], r["method"]
        if r["valid_pixels"]:
            result[key][r["image_id"]] = r
    return result


def benefit(first, second):
    return np.array([first[i]["AbsRel"] - second[i]["AbsRel"] for i in first])


def summarize(ledger, support):
    domains = by_domain(ledger)
    configs = sorted({r["domain"] for r in ledger})
    out = []
    base, base_new = (domains["course", method] for method in METHODS)
    eps = 1e-10
    for name in configs:
        left, right = (domains[name, method] for method in METHODS)
        assert left.keys() == right.keys()
        a, b = aggregate(list(left.values())), aggregate(list(right.values()))
        delta = benefit(left, right)
        baseline_delta = np.array([base[i]["AbsRel"] - base_new[i]["AbsRel"] for i in left])
        improved, hurt, tied = (delta > eps).sum(), (delta < -eps).sum(), (abs(delta) <= eps).sum()
        switched = ((abs(delta) > eps) & (abs(baseline_delta) > eps) & (delta * baseline_delta < 0)).sum()
        detail = dict(domain=name, images=len(left), valid_pixels=sum(r["valid_pixels"] for r in left.values()),
                      scenes=len({r["scene"] for r in left.values()}), improved_images=improved, worsened_images=hurt,
                      tied_images=tied, direction_flips_vs_course=switched)
        for method in WEIGHTINGS:
            out.append(dict(**detail, weighting=method, original=a[method], corrected=b[method],
                            absrel_reduction_pp=100 * (a[method]["AbsRel"] - b[method]["AbsRel"]) if left else None))
    matched_ids = sorted(domains["filled_common", "original"])
    assert set(matched_ids) == domains["direct_common", "original"].keys()
    chain = {}
    for name in REFERENCE_PATH:
        chain[name] = {method: aggregate([domains[name, method][i] for i in matched_ids]) for method in METHODS}
    counts = {field: sum(r[field] for r in support) for field in support[0] if field not in {"image_id", "scene", "fold"}}
    return out, dict(matched_images=len(matched_ids), metrics=chain), counts


def make_plot(folder, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [
        ("course", "equal_images", "Course protocol"),
        ("course", "pooled_pixels", "Course crop, pixel mean"),
        ("course", "equal_scenes", "Course crop, scene mean"),
        ("full_image", "equal_images", "Whole image"),
        ("min_0p5", "equal_images", "Reference at least 0.5 m"),
        ("max_8", "equal_images", "Reference at most 8 m"),
        ("filled_common", "equal_images", "Filled on common pixels"),
        ("direct_common", "equal_images", "Direct on common pixels"),
        ("direct_all", "equal_images", "All eligible direct pixels"),
    ]
    index = {(row["domain"], row["weighting"]): row for row in summary}
    a = 100 * np.array([index[d, w]["original"]["AbsRel"] for d, w, _ in entries])
    b = 100 * np.array([index[d, w]["corrected"]["AbsRel"] for d, w, _ in entries])
    y = np.arange(len(entries))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.2), width_ratios=(1.35, 1), sharey=True, layout="constrained")
    for j, before, after in zip(y, a, b, strict=True):
        left.plot([before, after], [j, j], color="#9aa4ad", lw=1.5)
    left.scatter(a, y, color="#9e603f", label="Original", zorder=3)
    left.scatter(b, y, color="#26786c", label="Fixed calibration", zorder=3)
    left.set(yticks=y, yticklabels=[r[2] for r in entries], xlabel="AbsRel (%)")
    left.invert_yaxis()
    left.legend(frameon=False, fontsize=9)
    right.barh(y, a - b, color="#26786c", height=.55)
    right.axvline(0, color="#4f6068", lw=.8)
    right.set_xlabel("AbsRel reduction (percentage points)")
    for ax in (left, right):
        ax.grid(axis="x", alpha=.20)
    fig.savefig(folder / "nyu-scoring-choices.png", dpi=165)
    plt.close(fig)


def main():
    ids, groups, folds, models, strict = cv_tables()
    original, earlier = baseline_rows()
    assert set(ids) == original.keys() == strict.keys() == groups.keys() == folds.keys()
    for scene in set(groups.values()):
        assert len({folds[i] for i in ids if groups[i] == scene}) == 1
    predictions, files = input_paths(ids)
    dependencies = [EVALUATION, Path(dev_core.legacy.__file__),
                    *(Path(sys.modules[name].__file__) for name in ("protocol", "calibration_models", "dev_core"))]
    declared = document(OLD_INPUTS)
    assert document(CV / "run.json")["status"] == "completed"
    with run(STAGE, Path(__file__), files, dependencies, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")
        bindings = receipt["input_sha256"]
        assert bindings[DATA.relative_to(ROOT).as_posix()] == declared["data_sha256"]
        assert bindings[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == declared["split_sha256"]
        assert receipt["source_sha256"][EVALUATION.relative_to(ROOT).as_posix()] == earlier["evaluator_sha256"]
        for image_id, path in predictions.items():
            assert bindings[path.relative_to(ROOT).as_posix()] == declared["prediction_sha256"][str(image_id)]
        ledger, support = [], []
        largest = np.zeros(len(METRICS))
        with h5py.File(DATA, "r") as file:
            for index, image_id in enumerate(ids, 1):
                info = dict(image_id=image_id, scene=groups[image_id], fold=folds[image_id])
                model = models[str(folds[image_id])]["risk_strict"]
                estimates, filled, direct = maps(file, image_id, model)
                values, count = image_scores(estimates, filled, direct, info, cfg)
                largest = np.maximum(largest, replay_course(values, original[image_id], strict[image_id], cfg["course_tolerance"]))
                ledger.extend(values)
                support.append(count)
                if index % 100 == 0:
                    print(f"{index}/{len(ids)} development images replayed", flush=True)
        summary, transitions, counts = summarize(ledger, support)
        base = next(r for r in summary if (r["domain"], r["weighting"]) == ("course", "equal_images"))
        np.testing.assert_allclose([base["original"][m] for m in METRICS], [earlier["summary"][m] for m in METRICS],
                                   atol=cfg["course_tolerance"], rtol=0)
        flat = [dict(**{k: v for k, v in row.items() if k not in METHODS},
                     **{f"{method}_{metric}": row[method][metric] for method in METHODS for metric in METRICS}) for row in summary]
        dev_core.csvout(folder / "per-image-scores.csv", ledger)
        dev_core.csvout(folder / "reference-support.csv", support)
        dev_core.csvout(folder / "protocol-summary.csv", flat)
        make_plot(folder, summary)
        dev_core.dump(folder / "result.json", dict(settings=cfg, development_images=len(ids), development_scenes=len(set(groups.values())),
                                                   score_rows=len(ledger), course_replay_max_error=dict(zip(METRICS, largest, strict=True)),
                                                   support=counts, reference_path=transitions, scores=summary))


if __name__ == "__main__":
    main()
