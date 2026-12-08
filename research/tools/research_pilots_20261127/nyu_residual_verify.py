"""Replay the residual ledgers and check what a bounded correction could achieve."""

import argparse
from collections import defaultdict
import csv

import h5py
import numpy as np

from nyu_residual_audit import OUTPUT
from pilot_io import ROOT, dev_core, document
from protocol import DATA, calibration, cv_tables, fingerprints


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def check_receipt(folder):
    receipt = document(folder / "run.json")
    assert receipt["status"] == "completed"
    outputs = receipt["output_sha256"]
    assert outputs == fingerprints([ROOT / name for name in outputs])
    for path in (folder / "source_snapshot").iterdir():
        binding = [value for name, value in receipt["source_sha256"].items() if name.endswith("/" + path.name)]
        assert binding == [dev_core.legacy.sha(path)]
    return receipt


def tiles(image, xy, size):
    return np.stack([image[y:y+size, x:x+size].ravel() for x, y in xy]).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-attempt", required=True, type=int)
    args = parser.parse_args()
    fit = OUTPUT / f"nyu-residual-fit-{args.fit_attempt:03d}"
    spec = document(fit / "source_snapshot/nyu_residual_spec.json")
    audit_config, fit_config = spec["nyu-residual-audit"], spec["nyu-residual-fit"]
    audit = OUTPUT / f"nyu-residual-audit-{fit_config['audit_attempt']:03d}"
    prior, final = check_receipt(audit), check_receipt(fit)
    common_inputs = prior["input_sha256"].keys() & final["input_sha256"].keys()
    assert all(prior["input_sha256"][key] == final["input_sha256"][key] for key in common_inputs)
    roster = document(audit / "roster.json")
    training = {row["id"]: row for row in roster if row["role"] == "prior-fit-pool"}
    scoring = [row for row in roster if row["role"] == "audit-and-score"]
    assert len({row["scene"] for row in roster}) == len(roster)
    heads = document(fit / "heads.json")
    for fold, entry in heads.items():
        assert set(entry["scenes"]) == {i for i, row in training.items() if row["fold"] != int(fold)}
    _, groups, folds, models, _ = cv_tables()
    scene_folds = defaultdict(set)
    for i, scene in groups.items():
        scene_folds[scene].add(folds[i])
    assert all(len(values) == 1 for values in scene_folds.values())

    catalog = rows(audit / "scene-counts.csv")
    primary = {(int(row["id"]), int(row["phase"]), float(row["threshold"])): row for row in catalog
               if (row["method"], row["domain"]) == ("strict", "raw_confirmed")}
    scene_rows, sensor_rows = rows(fit / "per-scene.csv"), rows(fit / "sensor-control.csv")
    methods = tuple(dict.fromkeys(row["method"] for row in scene_rows))
    sensor_methods = ("strict", "reference_scene", "reference_patch")
    learned = {(int(row["id"]), int(row["phase"]), row["method"]): row for row in scene_rows}
    controls = {(int(row["id"]), int(row["phase"]), row["method"]): row for row in sensor_rows}
    assert len(scene_rows) == len(learned) == 2 * len(scoring) * len(methods)
    assert len(sensor_rows) == len(controls) == 2 * len(scoring) * len(sensor_methods)
    checked_errors, max_score_gap = 0, 0.
    size, limit = audit_config["patch_size"], fit_config["log_clip"]
    parity = np.add.outer(np.arange(size), np.arange(size)).ravel() % 2
    reachability = [dict(pairs=0, with_both_errors_below_10pct_at_gain_limit=0, inverted_pairs=0,
                         ordered_median_rank_endpoints=0, inverted_scene_ids=[], both_below_scene_ids=[]) for _ in (0, 1)]
    replay = document(fit / "result.json")
    with h5py.File(DATA, "r") as dataset, np.load(fit / "patch-scores.npz", allow_pickle=False) as archive:
        for member in scoring:
            idx, fold = member["id"], member["fold"]
            assert folds[idx] == fold and groups[idx] == member["scene"]
            rgb = dataset["images"][idx].transpose(2, 1, 0)
            strict = calibration.apply(dev_core.legacy.pred(idx), models[str(fold)]["risk_strict"], rgb)
            direct, filled = (dataset[key][idx].T.astype(np.float32, copy=False) for key in ("rawDepths", "depths"))
            for phase in (0, 1):
                prefix = f"{idx}_{phase}_"
                xy, selected, ref = (archive[prefix + key] for key in ("xy", "selected", "reference"))
                prediction, sensor, inpainted = (tiles(image, xy, size) for image in (strict, direct, filled))
                common = dev_core.valid_gt(sensor) & dev_core.valid_gt(inpainted)
                flat = common & selected[:, None]
                counts = common.sum(axis=1)
                order = np.sort(np.where(common, prediction, np.inf), axis=1)
                left = order[np.arange(len(xy)), np.maximum(0, (counts - 1) // 2)]
                right = order[np.arange(len(xy)), counts // 2]
                median = archive[prefix + "median_strict"]
                sensor_medians = [np.median(sensor[p, common[p]]) for p in np.flatnonzero(selected)]
                # Half an ULP at the top of the 10 m range covers float32 quantile rounding.
                assert np.allclose(ref[selected], sensor_medians, rtol=0, atol=5e-7)
                assert np.allclose(median[selected], (left[selected] + right[selected]) / 2, rtol=0, atol=5e-7)

                signed = median / ref - 1
                for threshold in audit_config["error_thresholds"]:
                    opposite = [(n, f) for n in np.flatnonzero(selected & (signed >= threshold))
                                for f in np.flatnonzero(selected & (signed <= -threshold))
                                if max(median[n], median[f]) <= min(median[n], median[f]) * audit_config["predicted_ratio_max"]]
                    inverse = [(n, f) for n, f in opposite if median[n] >= median[f]]
                    bands = [(n, f) for n, f in inverse if ref[n] * (1 + threshold) < ref[f] * (1 - threshold)]
                    record = primary[idx, phase, threshold]
                    assert (int(record["eligible_patches"]), int(record["pairs"]), int(record["inverted_pairs"]),
                            int(record["inverted_disjoint_bands"])) == (int(selected.sum()), len(opposite), len(inverse), len(bands))
                    if threshold == audit_config["error_thresholds"][0]:
                        totals = reachability[phase]
                        totals["pairs"] += len(opposite)
                        totals["inverted_pairs"] += len(inverse)
                        guaranteed = [(n, f) for n, f in inverse if left[n] >= left[f] and right[n] >= right[f]]
                        totals["ordered_median_rank_endpoints"] += len(guaranteed)
                        if inverse:
                            totals["inverted_scene_ids"].append(idx)
                        # Moving a patch median within its allowed interval is optimistically given the correct direction.
                        oracle = np.clip(ref, np.maximum(.001, median * np.exp(-limit)), np.minimum(10, median * np.exp(limit)))
                        error = np.abs(oracle / ref - 1)
                        accessible = [(n, f) for n, f in opposite if error[n] < threshold and error[f] < threshold]
                        totals["with_both_errors_below_10pct_at_gain_limit"] += len(accessible)
                        if accessible:
                            totals["both_below_scene_ids"].append(idx)

                for method in methods:
                    log_gain = archive[prefix + "log_gain_" + method]
                    assert (np.abs(log_gain) <= limit).all()
                    depth = np.clip(np.exp(log_gain[:, None]) * prediction, .001, 10)
                    err = np.abs(depth / np.where(common, sensor, 1.) - 1)
                    row = learned[idx, phase, method]
                    assert (int(row["patches"]), int(row["direct_pixels"]), int(row["flat_pixels"])) == (
                        int(selected.sum()), int(common.sum()), int(flat.sum()))
                    med = np.array([np.median(depth[p, common[p]]) for p in np.flatnonzero(selected)])
                    values = (np.abs(med / ref[selected] - 1).mean(), err[common].mean(), err[flat].mean())
                    for key, value in zip(("patch_absrel", "direct_absrel", "flat_pixel_absrel"), values, strict=True):
                        max_score_gap = max(max_score_gap, abs(float(row[key]) - value))
                        checked_errors += 1

                checker_covered, local_flat, local_error = 0, 0, np.zeros((3, 2))
                for half in (0, 1):
                    fit_mask = common & (((xy.sum(axis=1)[:, None] + parity) % 2) == half)
                    complement = common & ~fit_mask
                    chosen = fit_mask.any(axis=1) & complement.any(axis=1)
                    complement &= chosen[:, None]
                    truth_log_gain = np.log(np.where(common, sensor, 1.) / prediction)
                    scene_gain = np.clip(np.median(truth_log_gain[fit_mask]), -limit, limit)
                    patch_gain = np.array([np.clip(np.median(truth_log_gain[p, fit_mask[p]]), -limit, limit)
                                           for p in np.flatnonzero(chosen)])
                    checker_covered += int(complement.sum())
                    local_flat += int((complement & flat).sum())
                    for i, gain in enumerate((0, scene_gain, patch_gain[:, None])):
                        support, target = complement[chosen], np.where(common[chosen], sensor[chosen], 1.)
                        err = np.abs(np.clip(np.exp(gain) * prediction[chosen], .001, 10) / target - 1)
                        local_error[i] += (err[support].sum(), err[support & flat[chosen]].sum())
                for method, values in zip(sensor_methods, local_error / [checker_covered, local_flat], strict=True):
                    row = controls[idx, phase, method]
                    assert (checker_covered, local_flat) == (int(row["score_pixels"]), int(row["flat_pixels"]))
                    for key, value in zip(("direct_absrel", "flat_pixel_absrel"), values, strict=True):
                        max_score_gap = max(max_score_gap, abs(float(row[key]) - value))
                        checked_errors += 1

    assert max_score_gap < 2e-7, max_score_gap
    for phase, result in enumerate(replay["phases"]):
        for field, table in (("learned", learned), ("sensor_control", controls)):
            for metric, score in result[field].items():
                for method, mean in score["mean"].items():
                    listed = [float(row[metric]) for (idx, view, name), row in table.items() if view == phase and name == method]
                    assert len(listed) == score["scenes"] and np.isclose(np.mean(listed), mean, rtol=0, atol=1e-12)
    report = dict(status="checked", fit_attempt=args.fit_attempt, audit_attempt=fit_config["audit_attempt"],
                  scoring_scene_groups=len(scoring), checked_primary_scene_grid_thresholds=len(primary),
                  checked_scene_metrics=checked_errors, max_metric_difference=max_score_gap,
                  shared_input_hashes_match=len(common_inputs), fit_pool_scenes_per_fold={k: len(v["scenes"]) for k, v in heads.items()},
                  output_bindings_verified=len(prior["output_sha256"]) + len(final["output_sha256"]),
                  pair_reachability_by_grid=reachability)
    output = OUTPUT / f"nyu-residual-verification-{args.fit_attempt:03d}.json"
    dev_core.dump(output, report)
    print(output)


if __name__ == "__main__":
    main()
