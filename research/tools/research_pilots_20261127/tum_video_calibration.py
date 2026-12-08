"""Measure the time behavior of a frozen single-image depth correction on TUM RGB-D."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import calibration
from tum_video_calibration_inputs import OUT, SPEC
from tum_video_geometry import bilinear, continuous, grid_points
from tum_video_inputs import SPEC as GEOMETRY_SPEC


STAGE = "tum-video-calibration"
METHODS = ("raw", "shared_curve", "per_frame", "fixed_prefix", "trailing_mean")
CAMERAS = ("auto", "known")


def native_coordinates(uv, scale):
    return (uv - scale[:2, 2]) / scale.diagonal()[:2]


def sampling_patch(values, uv, base):
    x, y = uv.T
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    assert ((ix >= 0) & (ix + 1 < values.shape[1]) & (iy >= 0) & (iy + 1 < values.shape[0])).all()
    fx, fy = x - ix, y - iy
    weights = np.column_stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
    depths = values[iy[:, None] + (0, 0, 1, 1), ix[:, None] + (0, 1, 0, 1)]
    curve = calibration.curve_raw(depths, base)
    near, far = calibration.bases(depths, base)
    return weights, depths, curve, near, far


def sample(patch, coefficients=None):
    weights, raw, curve, near, far = patch
    values = raw if coefficients is None else curve + coefficients[0] * near + coefficients[1] * far
    return np.sum(weights * np.clip(values, .001, 10).astype(np.float32), axis=1)


def schedules(values, model, cfg):
    per_frame = np.stack([calibration.coefficient(model, calibration.features(depth)) for depth in values])
    prefix = cfg["fixed_prefix_frames"]
    length = cfg["trailing_mean_frames"]
    frozen = np.median(per_frame[:prefix], axis=0)
    moving = np.stack([per_frame[max(0, i + 1 - length):i + 1].mean(axis=0) for i in range(len(values))])
    return {"raw": [None] * len(values), "shared_curve": np.zeros_like(per_frame), "per_frame": per_frame,
            "fixed_prefix": np.broadcast_to(frozen, per_frame.shape), "trailing_mean": moving}


def frame_scores(values, sensor, times, smooth, scale, maps, identity, model, cfg):
    counts, verified = [], 0
    prefix = cfg["fixed_prefix_frames"]
    for i in range(prefix, len(values)):
        if not np.isfinite(times[i]) or times[i] in times[prefix:i]:
            continue
        coords = grid_points(smooth[i], cfg["frame_sample_stride_px"])
        if len(coords) < 30:
            continue
        x, y = coords.T
        truth = sensor[i, y, x].astype(np.float64)
        uv = native_coordinates(coords, scale)
        patch = sampling_patch(values[i], uv, model["base"])
        if verified == 0:
            direct = calibration.apply(values[i], model)
            np.testing.assert_allclose(sample(patch, maps["per_frame"][i]), bilinear(direct, uv), atol=1e-6, rtol=0)
            np.testing.assert_allclose(sample(patch), bilinear(np.clip(values[i], .001, 10), uv), atol=1e-10, rtol=0)
            verified = len(coords)
        for method in METHODS:
            pred = sample(patch, maps[method][i])
            counts.append(dict(**identity, frame=i, points=len(truth), method=method,
                               absrel=np.mean(abs(pred - truth) / truth), mae_m=np.mean(abs(pred - truth))))
    assert verified > 0
    return counts, verified


def motion_metrics(predicted, pose, measured, signal):
    return dict(pose_mae_m=np.mean(abs(predicted - pose)), sensor_mae_m=np.mean(abs(predicted - measured)),
                mean_delta_m=np.mean(predicted), mean_abs_delta_m=np.mean(abs(predicted)),
                reference_delta_m=np.mean(pose), reference_abs_delta_m=np.mean(abs(pose)),
                sign_accuracy=np.mean(predicted[signal] * pose[signal] > 0) if signal.any() else None,
                direction_points=int(signal.sum()))


def pair_scores(values, scale, maps, tracks, identity, base, cfg):
    scores, effects = [], []
    for (first, last), data in tracks.items():
        coords, endpoint = data[:, :2], data[:, 2:4]
        start_z, pose_z, sensor_z, back_error = data[:, 4:8].T
        pose, measured = pose_z - start_z, sensor_z - start_z
        start = sampling_patch(values[first], native_coordinates(coords, scale), base)
        end = sampling_patch(values[last], native_coordinates(endpoint, scale), base)
        start_estimates = {method: sample(start, mapping[first]) for method, mapping in maps.items()}
        end_estimates = {method: sample(end, mapping[last]) for method, mapping in maps.items()}
        held = sample(end, maps["per_frame"][first]) - start_estimates["per_frame"]
        raw = end_estimates["raw"] - start_estimates["raw"]
        adaptive = end_estimates["per_frame"] - start_estimates["per_frame"]
        shape_term, coefficient_term = held - raw, adaptive - held
        tight = (abs(pose_z - sensor_z) <= cfg["tight_sensor_pose_gap_m"]) & (back_error <= cfg["tight_roundtrip_px"])
        signal = (abs(pose) >= cfg["motion_sign_minimum_m"]) & (pose * measured > 0)
        for region, support in (("all", np.ones(len(data), dtype=bool)), ("tight", tight)):
            n = int(support.sum())
            if n < 30:
                continue
            row = dict(**identity, first=first, last=last, lag=last-first, region=region, points=n)
            for method in METHODS:
                delta = end_estimates[method] - start_estimates[method]
                scores.append(dict(**row, method=method, **motion_metrics(delta[support], pose[support],
                                                                         measured[support], signal[support])))
            before = abs(held[support] - pose[support])
            after = abs(adaptive[support] - pose[support])
            effects.append(dict(**row, frozen_curve_term_mae_m=np.mean(abs(shape_term[support])),
                                update_term_mae_m=np.mean(abs(coefficient_term[support])),
                                hold_first_pose_mae_m=before.mean(), per_frame_pose_mae_m=after.mean(),
                                pose_error_change_m=(after - before).mean(),
                                sensor_error_change_m=np.mean(abs(adaptive[support] - measured[support])
                                                              - abs(held[support] - measured[support])),
                                update_helps_fraction=float(np.mean(after < before - 1e-6)),
                                update_hurts_fraction=float(np.mean(after > before + 1e-6))))
    return scores, effects


def average(rows, fields):
    return {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
            if any(r[key] is not None for r in rows) else None for key in fields}


def summarize(rows, group_keys, metrics):
    observations = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        group = tuple(row[key] for key in group_keys)
        observations[group][row["sequence"]][row["clip"]].append(row)
    summaries = []
    for group, recordings in observations.items():
        means = {sequence: average([average(records, metrics) for records in clips.values()], metrics)
                 for sequence, clips in recordings.items()}
        samples = [row for clips in recordings.values() for records in clips.values() for row in records]
        summaries.append(dict(zip(group_keys, group, strict=True), **average(list(means.values()), metrics),
                              recordings=len(means), clips=sum(map(len, recordings.values())), rows=len(samples),
                              points=sum(row["points"] for row in samples), by_recording=means))
    return summaries


def means_for_plot(rows, **filters):
    return {r["method"]: r for r in rows if all(r[key] == value for key, value in filters.items())}


def figure(path, frames, pairs, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Raw", "Shared\ncurve", "Per\nframe", "Fixed\nstart", "Trailing\nmean")
    colors = ("#657782", "#9baaad", "#bb6435", "#319387", "#316c99")
    short_lag, long_lag = cfg["primary_lags"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.5), layout="constrained")
    for camera, line in zip(CAMERAS, axes, strict=True):
        picks = [means_for_plot(frames, camera=camera),
                 means_for_plot(pairs, camera=camera, lag=short_lag, kind="all", region="all"),
                 means_for_plot(pairs, camera=camera, lag=long_lag, kind="push", region="all")]
        titles = ("Single-frame depth", f"{short_lag}-frame gap · all clips", f"{long_lag}-frame gap · forward motion")
        for i, (ax, values, title) in enumerate(zip(line, picks, titles, strict=True)):
            field = "absrel" if i == 0 else "pose_mae_m"
            ax.bar(labels, [100 * values[key][field] for key in METHODS], color=colors, width=.69)
            ax.set_ylabel("AbsRel (%)" if i == 0 else "Change MAE (cm)")
            ax.set_title(f"{camera.title()} intrinsics · {title}", fontsize=9.5)
            ax.grid(axis="y", alpha=.16)
            ax.tick_params(axis="x", labelsize=8, length=0)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    geometry = document(GEOMETRY_SPEC)["tum-video-truth"]
    rgbd = OUT / f"tum-video-inputs-{cfg['rgbd_attempt']:03d}"
    tracks = OUT / f"tum-video-truth-{cfg['track_attempt']:03d}"
    predictions = OUT / f"tum-video-calibration-inputs-{cfg['prediction_attempt']:03d}"
    roster_path = rgbd / "roster.json"
    roster = document(roster_path)
    plan = document(FORMAL / "FROZEN_PLAN.json")
    assert plan["primary_method"] == "strict003"
    frozen = next(entry for entry in plan["methods"] if entry["id"] == plan["primary_method"])
    model_path = ROOT / frozen["source"]
    model = document(model_path)["model"]
    assert model["family"] == "joint" and not model["requires_rgb"]
    assert cfg["fixed_prefix_frames"] == geometry["prefix_frames"] and cfg["primary_lags"] == [1, 25]
    groups = {predictions: [predictions / f"{r['clip']}.npz" for r in roster],
              rgbd: [roster_path, *[rgbd / f"{r['clip']}.npz" for r in roster]],
              tracks: [tracks / "tracks.npz", tracks / "pair-support.csv"]}
    inputs = [model_path, *[p for folder, paths in groups.items() for p in (folder / "run.json", *paths)]]
    dependencies = [GEOMETRY_SPEC, *[Path(sys.modules[name].__file__) for name in
                                    ("calibration_models", "tum_video_geometry", "camera_math")]]
    frames, pairs, effects, coefficients, camera_jumps = [], [], [], [], []
    verified, pair_count, point_count = 0, 0, 0
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        inputs_in_receipt = document(folder / "run.json")["input_sha256"]
        assert inputs_in_receipt[frozen["source"]] == frozen["sha256"]
        for previous, files in groups.items():
            receipt = document(previous / "run.json")
            assert receipt["status"] == "completed"
            for path in files:
                key = path.relative_to(ROOT).as_posix()
                assert receipt["output_sha256"][key] == inputs_in_receipt[key], key
        with np.load(tracks / "tracks.npz", allow_pickle=False) as tracking:
            for clip in roster:
                name = clip["clip"]
                identity = {key: clip[key] for key in ("clip", "sequence", "kind", "category")}
                prefix = f"{name}__"
                trajectories = {tuple(map(int, key.removeprefix(prefix).split("-"))): tracking[key]
                                for key in tracking.files if key.startswith(prefix)}
                assert all(first >= cfg["fixed_prefix_frames"] for first, _ in trajectories)
                pair_count += len(trajectories)
                point_count += sum(map(len, trajectories.values()))
                with np.load(rgbd / f"{name}.npz", allow_pickle=False) as origin, \
                     np.load(predictions / f"{name}.npz", allow_pickle=False) as prediction:
                    sensor, times = origin["sensor"].astype(np.float32) / 5000, origin["sensor_times"]
                    smooth = [continuous(z, geometry) for z in sensor]
                    scale = prediction["native_to_track"]
                    np.testing.assert_allclose(scale @ prediction["native_intrinsics"], origin["camera"], atol=1e-12, rtol=0)
                    k = prediction["auto_intrinsics"]
                    focal = np.sqrt(k[:, 0, 0] * k[:, 1, 1]).astype(np.float64)
                    jumps = abs(np.diff(focal) / focal[:-1])
                    camera_jumps.append(dict(**identity, median_step=np.median(jumps), p90_step=np.quantile(jumps, .9),
                                             min_focal_px=focal.min(), max_focal_px=focal.max()))
                    for camera in CAMERAS:
                        depth = prediction[camera]
                        assert len(depth) == len(times)
                        maps = schedules(depth, model, cfg)
                        header = dict(**identity, camera=camera)
                        frame_rows, checked = frame_scores(depth, sensor, times, smooth, scale, maps, header, model, cfg)
                        pair_rows, attribution = pair_scores(depth, scale, maps, trajectories, header, model["base"], cfg)
                        frames.extend(frame_rows)
                        pairs.extend(pair_rows)
                        effects.extend(attribution)
                        verified += checked
                        for i in range(len(depth)):
                            coefficients.append(dict(**header, frame=i, focal_px=focal[i],
                                                     **{f"{method}_{band}": maps[method][i, k]
                                                        for method in METHODS[1:] for k, band in enumerate(("near", "far"))}))
                print(f"{name}: {len(trajectories)} fixed frame pairs", flush=True)
        assert pair_count == len(tracking.files)
        pair_metrics = ("pose_mae_m", "sensor_mae_m", "mean_delta_m", "mean_abs_delta_m",
                        "reference_delta_m", "reference_abs_delta_m", "sign_accuracy")
        effect_metrics = ("frozen_curve_term_mae_m", "update_term_mae_m", "hold_first_pose_mae_m", "per_frame_pose_mae_m",
                          "pose_error_change_m", "sensor_error_change_m", "update_helps_fraction", "update_hurts_fraction")
        all_kinds = lambda rows: [*rows, *(dict(row, kind="all") for row in rows)]
        frame_summary = summarize(frames, ("camera", "method"), ("absrel", "mae_m"))
        pair_summary = summarize(all_kinds(pairs), ("camera", "method", "lag", "region", "kind"), pair_metrics)
        attribution_summary = summarize(all_kinds(effects), ("camera", "lag", "region", "kind"), effect_metrics)
        for name, table in (("frame-scores", frames), ("pair-scores", pairs), ("coefficient-effects", effects),
                            ("coefficients", coefficients), ("estimated-focal", camera_jumps)):
            dev_core.csvout(folder / f"{name}.csv", table)
        figure(folder / "video-calibration.png", frame_summary, pair_summary, cfg)
        dev_core.dump(folder / "result.json", dict(clips=len(roster), pairs=pair_count, tracks=point_count,
                      sample_replay_checks=verified, scope=cfg["protocol"], frame_summary=frame_summary,
                      change_summary=pair_summary, attribution_summary=attribution_summary))


if __name__ == "__main__":
    main()
