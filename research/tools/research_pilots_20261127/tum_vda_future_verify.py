"""Audit the published short-window samples, optionally against original TUM arrays."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from stereo_local_scores import digest, doc, read_csv


def check_schedule(case, timestamps, cfg):
    start, target = case["first"], case["target"]
    assert case["rgb_pair_times"] == [timestamps[start], timestamps[target]]
    for arm, entry in case["orders"].items():
        delay = 0 if arm == "history" else int(arm[-1])
        future_slots = np.arange(cfg["window_length"]) > (cfg["window_length"] - 1 - delay)
        enc = np.asarray(entry["encoding_positions"])
        slots = entry["target_slots"]
        assert enc[slots].tolist() == [start, target] and enc[-1] == target + delay
        assert len(enc) == cfg["window_length"] and np.array_equal(np.diff(enc), np.ones(len(enc) - 1))
        source = np.asarray(entry["source_frames"])
        np.testing.assert_array_equal(source, np.where(future_slots, target, enc) if arm.startswith("pad") else enc)
        if delay:
            assert case["wait_ms"][str(delay)] == 1000. * (timestamps[target + delay] - timestamps[target]) > 0.


def project(points, start, target, camera, rotations, centers):
    import cv2

    x, y, z = points.T
    xyz = z[:, None] * np.column_stack(((x - camera[0, 2]) / camera[0, 0], (y - camera[1, 2]) / camera[1, 1], np.ones(len(z))))
    rotation = rotations[target].T @ rotations[start]
    translation = rotations[target].T @ (centers[start] - centers[target])
    axis_angle, _ = cv2.Rodrigues(rotation)
    uv, _ = cv2.projectPoints(xyz, axis_angle, translation, camera, None)
    return uv[:, 0], xyz @ rotation[2] + translation[2]


def measured_edges(sensor, cfg, limits):
    import cv2

    valid = (limits[0] <= sensor) & (sensor <= limits[1])
    edges = np.zeros_like(valid)
    for axis in (0, 1):
        depth = np.swapaxes(sensor, axis, 0)
        good = np.swapaxes(valid, axis, 0)
        result = np.swapaxes(edges, axis, 0)
        limit = np.maximum(cfg["tum_depth_edge_absolute_m"], cfg["tum_depth_edge_relative"] * np.minimum(depth[1:], depth[:-1]))
        changed = good[1:] & good[:-1] & (np.abs(np.diff(depth, axis=0)) >= limit)
        result[1:] |= changed
        result[:-1] |= changed
    radius = cfg["tum_depth_edge_radius_px"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(edges.astype(np.uint8), kernel).astype(bool)


def check_original(input_folder, cases, data, study, receipt):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case["clip"]].append(case)
    checks = dict(clips=0, anchors=0, covisible=0, near_edge=0, revealed=0, skipped=0)
    geo = study["geometry"]
    for clip in study["clips"]:
        name = clip["clip"]
        path = input_folder / f"{name}.npz"
        upstream_keys = [key for key in receipt["input_sha256"] if key.endswith(f"/tum-video-inputs-{study['config']['input_attempt']:03d}/{path.name}")]
        assert len(upstream_keys) == 1 and digest(path) == receipt["input_sha256"][upstream_keys[0]]
        with np.load(path, allow_pickle=False) as packet:
            sensor = packet["sensor"].astype(np.float32) / 5000.
            cameras = tuple(packet[k] for k in ("camera", "camera_to_world", "position"))
            assert packet["rgb_times"].tolist() == clip["rgb_times"]
            for case in grouped[name]:
                first, target = case["first"], case["target"]
                pair_times = packet["sensor_times"][[first, target]]
                paired = np.isfinite(pair_times).all() and pair_times[0] < pair_times[1]
                if case["status"] != "scored":
                    if case["status"] == "unpaired_depth":
                        assert not paired
                    elif case["status"] == "insufficient_fit_points":
                        assert paired and case["fit_points"] < 250
                    else:
                        assert case["status"] == "insufficient_tracks" and paired
                        assert case["checked_points"] < geo["minimum_points_per_pair"]
                    checks["skipped"] += 1
                    continue
                assert paired and case["sensor_skew_ms"] == (1000. * (pair_times - case["rgb_pair_times"])).tolist()
                key = case["case"]
                fit, tracks, revealed = (data[f"{key}__{k}"] for k in ("fit", "tracks", "revealed"))
                x, y = fit[:, :2].astype(int).T
                np.testing.assert_array_equal(sensor[first, y, x], fit[:, 2])
                x, y = tracks[:, :2].astype(int).T
                np.testing.assert_array_equal(sensor[first, y, x], tracks[:, 4])
                uv, z = project(tracks[:, [0, 1, 4]], first, target, *cameras)
                np.testing.assert_allclose(uv, tracks[:, 2:4], atol=1e-9, rtol=0.)
                np.testing.assert_allclose(z, tracks[:, 5], atol=1e-11, rtol=0.)
                x, y = np.floor(uv).astype(int).T
                dx, dy = (uv - np.column_stack((x, y))).T
                s = sensor[target]
                bilinear = (s[y, x] * (1 - dx) + s[y, x + 1] * dx) * (1 - dy) + (s[y + 1, x] * (1 - dx) + s[y + 1, x + 1] * dx) * dy
                np.testing.assert_allclose(bilinear, tracks[:, 6], atol=1e-9, rtol=0.)
                uv_back, _ = project(np.column_stack((uv, bilinear)), target, first, *cameras)
                np.testing.assert_allclose(np.linalg.norm(uv_back - tracks[:, :2], axis=1), tracks[:, 7], atol=1e-9, rtol=0.)
                edges = [measured_edges(sensor[i], study["edge_config"], geo["sensor_range_m"]) for i in (first, target)]
                x0, y0 = tracks[:, :2].astype(int).T
                x1, y1 = np.rint(uv).astype(int).T
                near_edges = edges[0][y0, x0] | edges[1][y1, x1]
                np.testing.assert_array_equal(near_edges, tracks[:, 8].astype(bool))
                if len(revealed):
                    x, y = revealed[:, :2].astype(int).T
                    np.testing.assert_array_equal(sensor[target, y, x], revealed[:, 2])
                    hidden, depth = project(revealed[:, :3], target, first, *cameras)
                    np.testing.assert_allclose(hidden, revealed[:, 3:5], atol=1e-9, rtol=0.)
                    np.testing.assert_allclose(depth, revealed[:, 5], atol=1e-11, rtol=0.)
                    x, y = np.floor(revealed[:, 3:5]).astype(int).T
                    s = sensor[first]
                    np.testing.assert_array_equal(np.column_stack((s[y, x], s[y, x + 1], s[y + 1, x], s[y + 1, x + 1])), revealed[:, 6:])
                checks["anchors"] += len(fit)
                checks["covisible"] += len(tracks)
                checks["near_edge"] += int(near_edges.sum())
                checks["revealed"] += len(revealed)
        checks["clips"] += 1
    return checks


def score_rows(source, study, data):
    cfg = study["config"]
    names = study["arms"]
    minimum = cfg["minimum_points_per_group"]
    rows = read_csv(source / "scores.csv")
    index = {(r["case"], int(r["input_size"]), r["arm"], r["calibration"], r["domain"]): r for r in rows}
    checked = dict(score_rows=0, anchors=0, covisible=0, revealed=0)
    for entry in study["cases"]:
        if entry["status"] != "scored":
            continue
        case = entry["case"]
        fit, tracks, revealed = (data[f"{case}__{key}"] for key in ("fit", "tracks", "revealed"))
        assert len(fit) == entry["fit_points"] and len(tracks) == entry["checked_points"] and len(revealed) == entry["revealed_points"]
        margin = np.maximum(cfg["occlusion_margin_m"], cfg["occlusion_margin_relative"] * revealed[:, 5])
        assert (revealed[:, 5:6] - revealed[:, 6:] >= margin[:, None]).all()
        assert set(map(tuple, tracks[:, :2])).isdisjoint(map(tuple, fit[:, :2]))
        checked["anchors"] += len(fit)
        checked["covisible"] += len(tracks)
        checked["revealed"] += len(revealed)
        assert (tracks[:, 8] == 1).sum() == entry["near_edge_points"]
        domains = {"covisible": np.ones(len(tracks), dtype=bool), "near_edge": tracks[:, 8] == 1., "interior": tracks[:, 8] == 0.}
        reference = 1. / fit[:, 2]
        initial, end_geom, end_sensor = 1. / tracks[:, 4:7].T
        for size in cfg["input_sizes"]:
            anchor, joint, hidden = (data[f"{case}__{size}_{key}"].astype(float) for key in ("fit_prediction", "track_prediction", "reveal_prediction"))
            for delay in cfg["future_frames"]:
                first, tail = names.index(f"pad{delay}"), names.index(f"pad{delay}_tail")
                np.testing.assert_array_equal(anchor[first], anchor[tail])
                np.testing.assert_array_equal(joint[first, :, 0], joint[tail, :, 0])
            for arm_id, arm in enumerate(names):
                for calibration, fit_id in (("same_start_anchors", arm_id), ("history_calibration", 0)):
                    q = cfg["fit_quantiles"]
                    gain = (np.percentile(reference, 100 * q[1]) - np.percentile(reference, 100 * q[0])) / (
                        np.percentile(anchor[fit_id], 100 * q[1]) - np.percentile(anchor[fit_id], 100 * q[0]))
                    bias = np.percentile(reference - gain * anchor[fit_id], 50)
                    start, end = joint[arm_id].T * gain + bias
                    diff = end - start
                    base = (case, size, arm, calibration)
                    for domain, mask in domains.items():
                        if int(mask.sum()) < minimum:
                            continue
                        row = index.pop((*base, domain))
                        assert int(row["points"]) == int(mask.sum())
                        fields = dict(scale=gain, bias=bias, pose_change_mae=np.mean(np.abs(diff[mask] - (end_geom[mask] - initial[mask]))),
                                      sensor_change_mae=np.mean(np.abs(diff[mask] - (end_sensor[mask] - initial[mask]))),
                                      zero_change_mae=np.mean(np.abs(end_geom[mask] - initial[mask])),
                                      target_inverse_mae=np.mean(np.abs(end[mask] - end_sensor[mask])), signed_prediction=np.mean(diff[mask]))
                        np.testing.assert_allclose([float(row[key]) for key in fields], list(fields.values()), atol=1e-12, rtol=1e-12)
                        checked["score_rows"] += 1
                    if len(revealed) >= minimum:
                        row = index.pop((*base, "revealed"))
                        assert int(row["points"]) == len(revealed) and row["pose_change_mae"] == "" and row["sensor_change_mae"] == ""
                        expected = np.mean(np.abs(gain * hidden[arm_id] + bias - 1. / revealed[:, 2]))
                        np.testing.assert_allclose([float(row["target_inverse_mae"]), float(row["scale"]), float(row["bias"])],
                                                   [expected, gain, bias], atol=1e-12, rtol=1e-12)
                        checked["score_rows"] += 1
    assert not index and len(rows) == checked["score_rows"]
    return rows, checked


def check_summary(source, rows, cfg):
    fields = ("pose_change_mae", "sensor_change_mae", "zero_change_mae", "target_inverse_mae", "signed_prediction")
    groups = defaultdict(dict)
    for row in rows:
        for motion in ("all", row["kind"]):
            key = row["input_size"], motion, row["calibration"], row["domain"], row["arm"]
            groups[key][row["case"]] = row

    def mean(values):
        return sum(values) / len(values)

    def recording_clips(records, values):
        clips = defaultdict(list)
        for row, v in zip(records, values, strict=True):
            clips[row["sequence"], row["clip"]].append(v)
        sequences = sorted({key[0] for key in clips})
        return {sequence: [mean(v) for (name, _), v in clips.items() if name == sequence] for sequence in sequences}

    keys = ("input_size", "motion", "calibration", "domain")
    summaries = read_csv(source / "summary.csv")
    for row in summaries:
        selected = list(groups[tuple(row[key] for key in (*keys, "arm"))].values())
        assert len(selected) == int(row["pairs"]) and sum(int(item["points"]) for item in selected) == int(row["points"])
        for field in fields:
            if row[field] == "":
                assert all(v[field] == "" for v in selected)
            else:
                grouped = recording_clips(selected, [float(item[field]) for item in selected])
                np.testing.assert_allclose(float(row[field]), mean([mean(v) for v in grouped.values()]), atol=1e-12, rtol=0.)
    assert len(summaries) == len(groups)
    paired = read_csv(source / "paired.csv")
    for row in paired:
        base = tuple(row[key] for key in keys)
        a, b = (groups[(*base, row[key])] for key in ("lhs", "rhs"))
        assert a.keys() == b.keys()
        field = row["metric"]
        changes = [float(value[field]) - float(b[name][field]) for name, value in a.items()]
        seq = recording_clips(list(a.values()), changes)
        by_seq = {key: mean(value) for key, value in seq.items()}
        saved = json.loads(row["recording_deltas"])
        assert saved.keys() == by_seq.keys() and int(row["pairs"]) == len(changes)
        np.testing.assert_allclose(list(saved.values()), list(by_seq.values()), atol=1e-12, rtol=0.)
        assert int(row["pairs_better"]) == sum(v < 0. for v in changes) and int(row["pairs_worse"]) == sum(v > 0. for v in changes)
        draw = np.random.default_rng(cfg["bootstrap_seed"])
        totals = np.zeros(cfg["bootstrap_repetitions"])
        for values in seq.values():
            sample = draw.integers(len(values), size=(len(totals), len(values)))
            totals += np.asarray(values)[sample].sum(axis=1) / len(values)
        interval = np.percentile(totals / len(seq), [2.5, 97.5])
        np.testing.assert_allclose([float(row[k]) for k in ("delta", "low", "high")], [mean(list(by_seq.values())), *interval], atol=1e-12, rtol=0.)
    assert len(paired) * len(study_arms(cfg)) == len(summaries) * 4 * len(cfg["future_frames"])
    return len(summaries), len(paired)


def study_arms(cfg):
    return ["history", *(f"{prefix}{delay}{suffix}" for delay in cfg["future_frames"]
                         for prefix, suffix in (("pad", ""), ("pad", "_tail"), ("real", "")))]


def check_runtime(source, study, scored):
    cfg = study["config"]
    expected = {(case, size, arm) for case, spec in scored.items() for size in cfg["input_sizes"] for arm in spec["orders"]}
    runtime = read_csv(source / "runtime.csv")
    timing = defaultdict(list)
    for row in runtime:
        case, size, arm = row["case"], int(row["input_size"]), row["arm"]
        expected.remove((case, size, arm))
        wait = scored[case]["wait_ms"][arm[-1]] if arm.startswith("real") else 0.
        assert float(row["wait_ms"]) == wait and float(row["forward_ms"]) > 0.
        assert int(row["frames"]) == cfg["window_length"]
        assert int(row["allocated_peak_bytes"]) >= int(row["model_resident_bytes"]) + int(row["input_bytes"])
        timing[size, arm].append(row)
    assert not expected
    costs = read_csv(source / "cost.csv")
    for row in costs:
        group = timing.pop((int(row["input_size"]), row["arm"]))
        assert len(group) == int(row["timed_calls"])
        forward = np.array([float(v["forward_ms"]) for v in group])
        waiting = np.array([float(v["wait_ms"]) for v in group])
        np.testing.assert_allclose([float(row[k]) for k in ("median_forward_ms", "median_wait_ms", "median_wait_plus_forward_ms")],
                                   [np.median(forward), np.median(waiting), np.median(forward + waiting)], atol=1e-12, rtol=0.)
        assert float(row["peak_allocated_mib"]) == max(int(item["allocated_peak_bytes"]) for item in group) / 2**20
    assert not timing
    replays = read_csv(source / "replay-checks.csv")
    flags = defaultdict(set)
    for r in replays:
        assert r["exact"] == "True" and int(r["maps"]) == 2 + r["arm"].startswith("pad")
        flags[scored[r["case"]]["sequence"], int(r["input_size"])].add(r["arm"])
    assert len(flags) == len({row["sequence"] for row in scored.values()}) * len(cfg["input_sizes"])
    assert all(names == next(iter(scored.values()))["orders"].keys() for names in flags.values())
    assert len(replays) == sum(map(len, flags.values()))
    return len(runtime), len(replays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="Also verify original synchronized TUM depths and poses")
    args = parser.parse_args()
    run_path = args.run / "run.json"
    receipt = doc(run_path)
    assert receipt["status"] == "completed"
    for key, value in receipt["output_sha256"].items():
        assert digest(args.run / Path(key).name) == value
    study, result = (doc(args.run / name) for name in ("cases.json", "result.json"))
    assert study["arms"] == study_arms(study["config"])
    timestamps = {clip["clip"]: clip["rgb_times"] for clip in study["clips"]}
    scored = {r["case"]: r for r in study["cases"] if r["status"] == "scored"}
    assert result["scored"] == len(scored) and result["planned"] == len(study["cases"])
    for case in study["cases"]:
        check_schedule(case, timestamps[case["clip"]], study["config"])
    with np.load(args.run / "point-reads.npz", allow_pickle=False) as data:
        rows, counts = score_rows(args.run, study, data)
        native = check_original(args.inputs, study["cases"], data, study, receipt) if args.inputs else None
    summaries, pairs = check_summary(args.run, rows, study["config"])
    timings, replays = check_runtime(args.run, study, scored)
    evidence = dict(status="passed", run_sha256=digest(run_path), bound_outputs=len(receipt["output_sha256"]), scored_cases=len(scored),
                    checked_schedules=len(study["cases"]), **counts, summary_rows=summaries, paired_rows=pairs,
                    recorded_timings=timings, checked_exact_gpu_replays=replays, raw_geometry=native)
    with args.receipt.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
