"""Independently check held-out fitting, decisions, and native pixel samples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SPEC = Path(__file__).with_name("tum_strength_spec.json")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(row[k] for k in keys): row for row in rows}
    assert len(keyed) == len(rows), path
    return keyed


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-11)


def verify_native(inputs, prior, protocol, ledger):
    receipt = json_file(inputs / "run.json")
    assert receipt["stage"] == "tum-strength-inputs" and receipt["status"] == "completed"
    for key, expected in receipt["output_sha256"].items():
        assert digest(inputs / Path(key).name) == expected, key
    previous = table(prior, ("sequence", "frame", "method", "image_grid", "reference", "region"))
    n_old, max_diff = 0, 0.
    names = (*protocol["primary_sequences"], protocol["extra_sequence"])
    with np.load(inputs / "pixel-samples.npz", allow_pickle=False) as arrays:
        for sequence in names:
            raw, full, sensor = (arrays[f"{sequence}__{k}"] for k in ("raw", "strict", "sensor"))
            assert raw.shape == full.shape == sensor.shape == (426, 560) and sensor.dtype == np.uint16
            row = ledger[sequence, "0"]
            near, far = protocol["feature_boundaries_m"]
            counts = [raw.size, (raw < near).sum(), (raw >= far).sum()]
            assert counts == [int(row[k]) for k in ("feature_pixels", "near_pixels", "far_pixels")]
            gt = sensor.astype(np.float64) / 5000.
            low, high = protocol["reference_range_m"]
            valid = (gt >= low) & (gt <= high)
            # Match the established float32 reference values, after checking the equivalent mask.
            gt32 = sensor.astype(np.float32) / np.float32(5000.)
            np.testing.assert_array_equal(valid, (gt32 >= low) & (gt32 <= high))
            assert valid.sum() == int(row["eval_pixels"])
            depths = (raw, np.sqrt(raw.astype(float) * full), full)
            ref = gt32[valid].astype(float)
            for key, z in zip(("raw", "half_strength", "strict003"), depths, strict=True):
                error = np.mean(np.abs(z[valid] - ref) / ref)
                close(error, float(row[f"{key}_absrel"]))
    for (sequence, frame), row in ledger.items():
        if sequence not in protocol["primary_sequences"]:
            continue
        for key in ("raw", "half_strength", "strict003"):
            old = previous[sequence, frame, key, "native", "partner", "all"]
            assert all(old[k] == row[k] for k in ("rgb_file", "depth_file"))
            assert old["pixels"] == row["eval_pixels"]
            max_diff = max(max_diff, abs(float(old["absrel"]) - float(row[f"{key}_absrel"])))
            n_old += 1
    provenance = json_file(inputs / "result.json")
    assert max_diff <= protocol["prior_absrel_tolerance"]
    close(max_diff, provenance["maximum_absrel_difference"])
    assert n_old == provenance["previous_native_scores_compared"]
    return n_old, max_diff


def independently_fit(features, losses, groups, config):
    x = np.vstack(features)
    mean = np.array([group.mean(axis=0) for group in features]).mean(axis=0)
    variance = np.array([((group - mean)**2).mean(axis=0) for group in features]).mean(axis=0)
    scale = np.maximum(np.sqrt(variance), config["feature_scale_floor"])
    root_w = np.sqrt(np.concatenate([[1 / (len(g) * groups)] * len(g) for g in features]))
    a = np.column_stack((np.ones(len(x)), (x - mean) / scale)) * root_w[:, None]
    penalty = np.sqrt(config["ridge_penalty"]) * np.eye(3)[1:]
    y = np.vstack(losses)
    b = (y[:, 1:] - y[:, [0]]) * root_w[:, None]
    coeff = np.linalg.lstsq(np.vstack([a, penalty]), np.vstack([b, np.zeros((2, 2))]), rcond=None)[0]
    training_error = np.array([error.mean(axis=0) for error in losses]).mean(axis=0)
    return mean, scale, x.min(axis=0), x.max(axis=0), coeff, int(np.argmin(training_error))


def verify_folds(result, protocol, cfg, ledger, decisions, summaries):
    strengths = cfg["strengths"]
    common, extra = protocol["primary_sequences"], protocol["extra_sequence"]
    names = (*common, extra)
    assert [fold["recording"] for fold in result["folds"]] == list(names)
    assert len(ledger) == len(names) * protocol["frames_per_sequence"]
    data = {}
    for sequence in names:
        rows = [ledger[sequence, str(f)] for f in range(protocol["frames_per_sequence"])]
        features = [[int(row[k]) / int(row["feature_pixels"]) for k in ("near_pixels", "far_pixels")] for row in rows]
        scores = [[float(row[f"{m}_absrel"]) for m in strengths] for row in rows]
        data[sequence] = np.array(features), np.array(scores)
    n_decisions = 0
    checked = []
    for sequence, fold in zip(names, result["folds"], strict=True):
        training = [s for s in common if s != sequence]
        cohort = "office" if sequence == extra else "common"
        assert fold["training"] == training and fold["cohort"] == cohort
        mean, scale, lo, hi, coef, constant = independently_fit(
            [data[s][0] for s in training], [data[s][1] for s in training], len(training), cfg)
        for key, val in (("center", mean), ("scale", scale), ("feature_min", lo), ("feature_max", hi), ("coefficients", coef)):
            close(fold[key], val)
        assert fold["train_fixed"] == strengths[constant]
        assert fold["train_frames"] == sum(len(data[s][0]) for s in training)
        x, loss = data[sequence]
        n = len(loss)
        assert fold["frames"] == n
        actual_actions, outside = [], 0
        for i, (features, errors) in enumerate(zip(x, loss, strict=True)):
            decision = decisions.pop((sequence, str(i)))
            chosen_features = np.clip(features, lo, hi)
            flag = bool(np.any(chosen_features != features))
            predicted = np.r_[0., coef[0] + ((chosen_features - mean) / scale) @ coef[1:]]
            arm = int(np.argmin(predicted))
            assert decision["chosen"] == strengths[arm] and decision["cohort"] == cohort
            assert int(decision["outside_training"]) == flag
            close([float(decision[f"{k}_fraction"]) for k in ("near", "far")], features)
            close([float(decision[f"predicted_{k}_change"]) for k in ("half", "full")], predicted[1:])
            close(float(decision["actual_selected_absrel"]), errors[arm])
            actual_actions.append(arm)
            outside += int(flag)
            n_decisions += 1
        assert fold["outside_frames"] == outside
        n_actions = len(strengths)
        counts = np.bincount(actual_actions, minlength=n_actions)
        actions = {m: np.repeat(i, n) for i, m in enumerate(strengths)}
        actions.update(train_fixed=np.repeat(constant, n), by_distance=np.array(actual_actions),
                       hindsight_fixed=np.repeat(np.argmin(loss.mean(axis=0)), n),
                       hindsight_frame=np.argmin(loss, axis=1))
        raw = loss[:, 0]
        major = cfg["major_regression_absrel"]
        mixed = (float(loss.mean(axis=0) @ counts / n), float(((loss - raw[:, None]) < 0).sum(axis=0) @ counts / n),
                 float(((loss - raw[:, None]) > major).sum(axis=0) @ counts / n), counts)
        expected = {"same_strength_mix": mixed}
        for name, indices in actions.items():
            selected = loss[np.arange(n), indices]
            difference = selected - raw
            expected[name] = (selected.mean(), (difference < 0).sum(), (difference > major).sum(),
                              np.bincount(indices, minlength=n_actions))
        for method, (error, improved, harmed, actions_count) in expected.items():
            row = summaries.pop((sequence, method))
            assert row["cohort"] == cohort and int(row["frames"]) == n
            values = dict(absrel=error, change_from_raw=error - raw.mean(), improved_frames=improved, major_regressions=harmed)
            for k, val in values.items():
                close(float(row[k]), val)
            close(json.loads(row["action_counts"]), actions_count)
            checked.append(dict(cohort=cohort, method=method, frames=n, counts=actions_count, **values))
    assert not decisions and not summaries
    for cohort, results in result["totals"].items():
        for method, row in results.items():
            pool = [r for r in checked if r["cohort"] == cohort and r["method"] == method]
            assert row["recordings"] == len(pool) and row["frames"] == sum(r["frames"] for r in pool)
            for k in ("absrel", "change_from_raw"):
                close(row[k], np.mean([r[k] for r in pool]))
            for k in ("improved_frames", "major_regressions"):
                close(row[k], sum(r[k] for r in pool))
            close(row["action_counts"], np.sum([r["counts"] for r in pool], axis=0))
    return n_decisions, len(checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--spec", default=SPEC, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec = json_file(args.spec)
    protocol = spec["tum-strength-inputs"]
    ledger_path = args.inputs / "frame-inputs.csv"
    ledger = table(ledger_path, ("sequence", "frame"))
    result = json_file(args.result / "result.json")
    for file in (ledger_path, args.inputs / "run.json", args.spec, args.spec.with_name("tum_strength.py")):
        assert digest(file) == result["in_sha256"][file.name], file
    previous = args.previous or (args.inputs.parent / f"tum-shared-frames-{protocol['shared_attempt']:03}" / "per-frame.csv")
    n_previous, max_difference = verify_native(args.inputs, previous, protocol, ledger)
    decisions = table(args.result / "decisions.csv", ("recording", "frame"))
    scores = table(args.result / "by-recording.csv", ("recording", "method"))
    n_decisions, n_scores = verify_folds(result, protocol, spec["selection"], ledger, decisions, scores)
    fully_near = [r for (seq, _), r in ledger.items() if seq in protocol["primary_sequences"]
                  and r["near_pixels"] == r["feature_pixels"] and int(r["far_pixels"]) == 0]
    differences = [float(r["strict003_absrel"]) - float(r["raw_absrel"]) for r in fully_near]
    proof = dict(status="verified", checked_previous_frame_scores=n_previous, maximum_prior_absrel_difference=max_difference,
                 checked_native_pixel_sample_frames=4, checked_native_sample_losses=12,
                 checked_out_of_recording_decisions=n_decisions, checked_recording_scores=n_scores,
                 fully_near_common_frames=len(differences), fully_near_full_improvements=sum(d < 0 for d in differences),
                 fully_near_full_regressions=sum(d > 0 for d in differences),
                 inputs_sha256=digest(args.inputs / "run.json"), evaluated_sha256=digest(args.result / "result.json"))
    output = json.dumps(proof, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(output)
    print(output, end="")


if __name__ == "__main__":
    main()
