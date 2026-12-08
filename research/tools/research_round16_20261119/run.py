"""Compare mean-depth and depth-difference changes on the frozen measurement pairs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research_round15_20261119"))
from experiment import CLASSES, ROOT, nyu, rays, read_csv

OUTPUT = ROOT / "outputs/part3/round16-20261119"
PRIOR = ROOT / "outputs/part3/round15-20261119"
PAIRS = PRIOR / "length-001"
MARGIN = 1e-12
DEPTH_LIMITS = (.001, 10.)
METHODS = ("original", "calibrated", "mean_only", "difference_only")
AXIAL_BINS = ("<0.25", "0.25–<0.75", ">=0.75")
EXAMPLES = ((978, 125), (1250, 96))


def length(depth, ray_a, ray_b):
    segment = depth[:, 1, None]*ray_b-depth[:, 0, None]*ray_a
    return np.linalg.norm(segment, axis=-1)


def combine(original, calibrated):
    low, high = DEPTH_LIMITS
    original_mean = original.mean(axis=1)
    calibrated_mean = calibrated.mean(axis=1)
    original_half_gap = (original[:, 1]-original[:, 0]) / 2
    calibrated_half_gap = (calibrated[:, 1]-calibrated[:, 0]) / 2
    span = np.abs(original_half_gap)
    mean = np.clip(calibrated_mean, low+span, high-span)
    capacity = np.minimum(original_mean-low, high-original_mean)
    half_gap = np.clip(calibrated_half_gap, -capacity, capacity)
    depths = dict(original=original, calibrated=calibrated,
                  mean_only=mean[:, None]+np.column_stack((-original_half_gap, original_half_gap)),
                  difference_only=original_mean[:, None]+np.column_stack((-half_gap, half_gap)))
    assert all(np.all((depth >= low-MARGIN) & (depth <= high+MARGIN)) for depth in depths.values())
    assert np.allclose(np.diff(depths["mean_only"], axis=1), np.diff(original, axis=1), rtol=0, atol=MARGIN)
    assert np.allclose(depths["difference_only"].mean(axis=1), original_mean, rtol=0, atol=MARGIN)
    return depths, dict(mean_only=np.abs(mean-calibrated_mean) > MARGIN,
                        difference_only=np.abs(half_gap-calibrated_half_gap) > MARGIN)


def paired_scene_delta(diff, scenes):
    _, group = np.unique(scenes, return_inverse=True)
    per_scene = np.bincount(group, weights=diff)/np.bincount(group)
    mean = float(per_scene.mean())
    if len(per_scene) < 2:
        return mean, None, None
    sample = np.random.default_rng(320116).integers(len(per_scene), size=(4000, len(per_scene)))
    low, high = np.quantile(per_scene[sample].mean(axis=1), [.025, .975])
    return mean, float(low), float(high)


def summarize(scenes, folds, groups, support, axial, constrained, coordinates, lengths):
    summaries = []
    for reference, subset, eligible in (
        ("filled", "all", np.ones(support.shape, dtype=bool)),
        ("filled", "raw_supported", support),
        ("raw", "raw_supported", support),
    ):
        ref_lengths = lengths[reference]
        length_errors = {method: 100*np.abs(lengths[method]-ref_lengths) for method in METHODS}
        for group in ("all", *CLASSES):
            chosen = eligible if group == "all" else eligible & (groups == group)
            slices = [("all", "all", chosen)]
            if group != "all":
                slices.extend(("fold", str(fold), chosen & (folds == fold)) for fold in range(5))
            if subset == "all" or reference == "raw":
                slices.extend(("axial_share", label, chosen & (axial == index))
                              for index, label in enumerate(AXIAL_BINS))
            slices.append(("without_depth_limits", "all", chosen & ~constrained))
            for axis, bucket, selected in slices:
                n = int(selected.sum())
                if n == 0:
                    continue
                all_scenes = scenes[selected]
                scene_count = len(np.unique(all_scenes))
                for method, errors in length_errors.items():
                    current = errors[selected]
                    z_error = coordinates[method][selected]-coordinates[reference][selected]
                    against_raw = current-length_errors["original"][selected]
                    against_full = current-length_errors["calibrated"][selected]
                    summary = dict(
                        reference=reference, subset=subset, group=group, axis=axis, bucket=bucket,
                        method=method, pairs=n, scenes=scene_count,
                        endpoint_mae_cm=100*float(np.abs(z_error).mean()),
                        mean_depth_mae_cm=100*float(np.abs(z_error.mean(axis=1)).mean()),
                        depth_difference_mae_cm=100*float(np.abs(z_error[:, 1]-z_error[:, 0]).mean()),
                        length_mae_cm=float(current.mean()), median_length_error_cm=float(np.median(current)),
                        length_error_gt_2cm=int((current > 2.).sum()), length_error_gt_5cm=int((current > 5.).sum()),
                    )
                    for comparator, difference in (("original", against_raw), ("calibrated", against_full)):
                        mean, low, high = paired_scene_delta(difference, all_scenes)
                        summary.update({
                            f"scene_delta_vs_{comparator}_cm": mean,
                            f"scene_95_low_vs_{comparator}_cm": low,
                            f"scene_95_high_vs_{comparator}_cm": high,
                            f"worse_by_1cm_vs_{comparator}": int((difference >= 1.).sum()),
                            f"worse_by_5cm_vs_{comparator}": int((difference >= 5.).sum()),
                        })
                    summaries.append(summary)
    return summaries


def diagnose(groups, support, coordinates, lengths):
    strict_by_ref, improved_by_ref, relief_by_ref, loss_by_ref = [], [], [], []
    versus_original_by_ref = []
    for reference in ("filled", "raw"):
        z_ref = coordinates[reference]
        z_gain = np.abs(coordinates["original"]-z_ref) - np.abs(coordinates["calibrated"]-z_ref)
        old, full, mean = [np.abs(lengths[method]-lengths[reference])
                           for method in ("original", "calibrated", "mean_only")]
        strict_by_ref.append((z_gain >= .01).all(axis=1) & (full-old >= .01))
        improved_by_ref.append(old-full >= .01)
        relief_by_ref.append(full-mean >= .01)
        loss_by_ref.append(mean-full >= .01)
        versus_original_by_ref.append(mean-old)
    strict = support & strict_by_ref[0] & strict_by_ref[1]
    improved = support & improved_by_ref[0] & improved_by_ref[1]
    relief = relief_by_ref[0] & relief_by_ref[1]
    loss = loss_by_ref[0] & loss_by_ref[1]
    still_worse = (versus_original_by_ref[0] >= .01) & (versus_original_by_ref[1] >= .01)
    diagnostics = {}
    for group in ("all", *CLASSES):
        members = np.ones(support.shape, dtype=bool) if group == "all" else groups == group
        diagnostics[group] = dict(
            former_strict_reversals=int((members & strict).sum()),
            relief_by_1cm_on_both_references=int((members & strict & relief).sum()),
            still_worse_by_1cm_than_original_on_both_references=int((members & strict & still_worse).sum()),
            former_improvements_by_1cm=int((members & improved).sum()),
            loss_of_at_least_1cm_vs_calibrated_on_both_references=int((members & improved & loss).sum()),
            worse_by_1cm_than_original_on_both_references=int((members & improved & still_worse).sum()),
        )
    assert diagnostics["near_planar"]["former_strict_reversals"] == 437
    assert diagnostics["depth_step"]["former_strict_reversals"] == 167
    return diagnostics


def write_pairs(folder, rows, coordinates, lengths, limits, axial_share):
    keys = ("id", "scene", "fold", "pair_id", "group", "sensor_support", "u_a", "v_a", "u_b", "v_b")
    fields = [*keys, "original_axial_share", "mean_limited", "difference_limited"]
    fields += [f"{method}_{field}" for method in METHODS
               for field in ("a_m", "b_m", "length_m", "abs_error_filled_cm", "abs_error_raw_cm")]
    with (folder/"per_pair.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for index, row in enumerate(rows):
            values = [row[key] for key in keys]
            values.extend((axial_share[index], bool(limits["mean_only"][index]), bool(limits["difference_only"][index])))
            for method in METHODS:
                value = lengths[method][index]
                values.extend((*coordinates[method][index], value, 100*abs(value-lengths["filled"][index]),
                               100*abs(value-lengths["raw"][index]) if row["sensor_support"] == "True" else ""))
            writer.writerow(values)


def endpoints(rows, source):
    return np.array([[float(row[f"{source}_{end}"] or "nan") for end in ("a", "b")] for row in rows])


def experiment(folder):
    rows = read_csv(PAIRS/"per_pair.csv")
    roster = read_csv(PAIRS/"pair_roster.csv")
    for planned, scored in zip(roster, rows, strict=True):
        assert all(scored[key] == value for key, value in planned.items())
    scenes = np.array([row["scene"] for row in rows])
    groups = np.array([row["group"] for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    assert len({(row["id"], row["pair_id"]) for row in rows}) == 36506
    assert len(np.unique(scenes)) == 249 and set(folds) == set(range(5))
    assert {group: int((groups == group).sum()) for group in CLASSES} == {"near_planar": 35122, "depth_step": 1384}
    assert len(set(zip(scenes, folds, strict=True))) == 249
    camera = nyu.Camera(**nyu.document(PAIRS/"freeze.json")["camera"])
    ray_a, ray_b = [rays(camera, [int(row[f"u_{end}"]) for row in rows], [int(row[f"v_{end}"]) for row in rows])
                    for end in ("a", "b")]
    filled, raw = endpoints(rows, "reference"), endpoints(rows, "sensor")
    support = ((raw >= DEPTH_LIMITS[0]) & (raw <= DEPTH_LIMITS[1]) & (np.abs(filled-raw) <= .03)).all(axis=1)
    assert np.array_equal(support, [row["sensor_support"] == "True" for row in rows]) and support.sum() == 33938
    coordinates, limited = combine(endpoints(rows, "original"), endpoints(rows, "calibrated"))
    coordinates.update(filled=filled, raw=raw)
    lengths = {method: length(depth, ray_a, ray_b) for method, depth in coordinates.items()}
    for label, col, use in (("filled", "reference", np.ones(support.shape, dtype=bool)), ("raw", "sensor", support)):
        assert np.allclose(lengths[label][use], [float(row[f"{col}_length_m"]) for row, keep in zip(rows, use, strict=True) if keep],
                           rtol=0, atol=MARGIN)
        for method in ("original", "calibrated"):
            assert np.allclose(lengths[method][use],
                               [float(row[f"{col}_{method}_length_m"]) for row, keep in zip(rows, use, strict=True) if keep],
                               rtol=0, atol=MARGIN)
    axial_share = np.abs(np.diff(coordinates["original"], axis=1)[:, 0])/lengths["original"]
    assert np.all((0. <= axial_share) & (axial_share <= 1.+MARGIN))
    axial = np.digitize(axial_share, (.25, .75))
    constrained = limited["mean_only"] | limited["difference_only"]
    summary = summarize(scenes, folds, groups, support, axial, constrained, coordinates, lengths)
    nyu.dev_core.csvout(folder/"summary.csv", summary)
    write_pairs(folder, rows, coordinates, lengths, limited, axial_share)
    examples = []
    for image_id, pair_id in EXAMPLES:
        index, = [i for i, row in enumerate(rows) if int(row["id"]) == image_id and int(row["pair_id"]) == pair_id]
        examples.append(dict(id=image_id, pair_id=pair_id, group=groups[index],
                             coordinates_m={key: val[index].tolist() for key, val in coordinates.items()},
                             lengths_m={key: float(val[index]) for key, val in lengths.items()}))
    return dict(
        pairs=len(rows), scenes=len(np.unique(scenes)), raw_supported=int(support.sum()), summary_rows=len(summary),
        limits_by_method={method: int(mask.sum()) for method, mask in limited.items()},
        any_limit=int(constrained.sum()),
        diagnostics=diagnose(groups, support, coordinates, lengths),
        examples=examples,
    )


def source_receipt():
    qa = nyu.document(PRIOR/"DELIVERY_QA.json")
    assert qa["status"] == "passed" and qa["selected_run"] == PAIRS.name
    paths = [PAIRS/name for name in ("per_pair.csv", "pair_roster.csv", "freeze.json", "run.json")]
    expected = {**qa["run_output_sha256"], **qa["source_sha256"]}
    actual = nyu.fingerprints(paths)
    assert all(actual[key] == expected[key] for key in actual)
    actual.update(nyu.fingerprints([PRIOR/"DELIVERY_QA.json"]))
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("attempt must be positive")
    folder = OUTPUT/f"mean-{args.attempt:03}"
    folder.mkdir(parents=True)
    started = perf_counter()
    record = dict(status="running", started_utc=nyu.dev_core.stamp(), python=sys.executable, command=sys.argv)
    receipt = folder/"run.json"
    nyu.dev_core.dump(receipt, record)
    try:
        source_names = nyu.document(PAIRS/"run.json")["source_sha256"]
        unused = {f"tools/research_round15_20261119/{name}" for name in ("run.py", "report.py", "PROTOCOL.md")}
        sources = [HERE/"run.py", HERE/"PROTOCOL.md", *(ROOT/path for path in source_names if path not in unused)]
        actual_sources = nyu.fingerprints(sources)
        assert all(actual_sources[key] == source_names[key] for key in actual_sources.keys() & source_names.keys())
        for path in sources:
            snapshot = folder/"source_snapshot"/path.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, snapshot)
        record.update(source_sha256=actual_sources, input_sha256=source_receipt())
        result = experiment(folder)
        nyu.dev_core.dump(folder/"result.json", result)
        record.update(status="completed", output_sha256=nyu.fingerprints(
            sorted(path for path in folder.iterdir() if path.is_file() and path != receipt)
        ))
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=nyu.dev_core.stamp(), elapsed_s=perf_counter()-started)
        nyu.dev_core.dump(receipt, record)
        nyu.event("round16_mean_depth", status=record["status"], elapsed_s=record["elapsed_s"])


if __name__ == "__main__":
    main()
