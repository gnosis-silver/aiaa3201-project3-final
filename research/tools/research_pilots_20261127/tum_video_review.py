"""Check the saved TUM tracks and scores, then compare motion bias and proxy rankings."""

from collections import defaultdict
from pathlib import Path
import sys

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import array_digest
from tum_video_inputs import OUT

import cv2
import numpy as np

sys.path.insert(0, str(TOOLS / "part3_continuation"))
from video_continue import flow_pair


SPEC = Path(__file__).with_name("tum_video_review_spec.json")
MODELS = ("DAv2", "VDA")


def sample(image, uv):
    base = np.floor(uv).astype(np.intp)
    x, y = base.T
    assert np.all((x >= 0) & (y >= 0) & (x + 1 < image.shape[1]) & (y + 1 < image.shape[0]))
    dx, dy = (uv - base).T
    return ((1 - dx) * (1 - dy) * image[y, x] + dx * (1 - dy) * image[y, x + 1]
            + (1 - dx) * dy * image[y + 1, x] + dx * dy * image[y + 1, x + 1])


def transfer(uv, z, first, last, camera, rotations, positions):
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(camera).T
    relative = rotations[last].T @ rotations[first]
    shift = rotations[last].T @ (positions[first] - positions[last])
    local = (rays * z[:, None]) @ relative.T + shift
    projected = local @ camera.T
    return projected[:, :2] / projected[:, 2, None], local[:, 2]


def check_partition(projected, parity, cfg, shape):
    tile = cfg["checker_cell_px"]
    edge = cfg["checker_margin_px"]
    # Rotating an anchor back into its own frame can land exactly on the margin.
    tolerance = 1e-8
    assert np.all((projected >= edge - tolerance) & (projected < np.array(shape[::-1]) - edge + tolerance))
    inside = np.remainder(projected, tile)
    assert np.all((inside >= edge - tolerance) & (inside < tile - edge + tolerance))
    assert np.all((np.floor(projected / tile).sum(axis=1) % 2) == parity)


def close(actual, expected, atol=3e-10):
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=atol)


def check_fit(depth, sensor, geometry, anchors, saved, cfg):
    time, x, y = anchors[:, :3].astype(np.intp).T
    assert np.all(time < cfg["prefix_frames"])
    assert len(time) == int(saved["anchors"]) and len(set(time)) == int(saved["fit_frames"])
    measured = sensor[time, y, x].astype(np.float64)
    close(measured, anchors[:, 3])
    uv = anchors[:, 1:3]
    for frame in np.unique(time):
        use = time == frame
        start, _ = transfer(uv[use], measured[use], frame, 0, *geometry)
        check_partition(start, 0, cfg, sensor.shape[1:])
    design = np.column_stack((depth[time, y, x], np.ones(len(time))))
    actual = 1. / measured
    base_weight = 1. / np.bincount(time)[time]
    weight = base_weight
    for _ in range(8):
        root = np.sqrt(weight)
        gain, offset = np.linalg.lstsq(design * root[:, None], actual * root, rcond=None)[0]
        residual = np.abs(design @ [gain, offset] - actual)
        limit = max(.01, 1.5 * float(np.median(residual)))
        weight = base_weight / np.maximum(1., residual / limit)
    normalization = np.diff(np.quantile(depth[:cfg["prefix_frames"], ::2, ::2], (.01, .99)))[0]
    close([gain, offset, normalization, np.average(residual, weights=base_weight)],
          [float(saved[name]) for name in ("gain", "offset", "prefix_range", "anchor_abs_error_per_m")])
    assert gain > 0 and normalization > 0
    return gain, offset, normalization


def check_track(points, sensor, geometry, first, last, cfg):
    source_xy, target_xy = points[:, :2], points[:, 2:4]
    x, y = source_xy.astype(np.intp).T
    assert np.array_equal(source_xy, np.column_stack((x, y)))
    initial_z, pose_z, measured_z = points[:, 4:7].T
    close(initial_z, sensor[first, y, x])
    start, _ = transfer(source_xy, initial_z, first, 0, *geometry)
    check_partition(start, 1, cfg, sensor.shape[1:])
    coord, depth = transfer(source_xy, initial_z, first, last, *geometry)
    close(coord, target_xy)
    close(depth, pose_z)
    close(sample(sensor[last], coord), measured_z)
    returned, returned_z = transfer(coord, measured_z, last, first, *geometry)
    error = np.linalg.norm(returned - source_xy, axis=1)
    close(error, points[:, 7])
    assert np.all(error <= cfg["backprojection_tolerance_px"])
    for reference, measured in ((pose_z, measured_z), (initial_z, returned_z)):
        assert np.all(np.abs(reference - measured) <= np.maximum(
            cfg["pair_depth_absolute_tolerance_m"], cfg["pair_depth_relative_tolerance"] * reference))
    return x, y


def point_changes(prediction, actual, sensed, mask):
    predicted, expected, observed = prediction[mask], actual[mask], sensed[mask]
    error = predicted - expected
    return dict(physical_error=np.abs(error).mean(), sensor_error=np.abs(predicted - observed).mean(),
                frozen_error=np.abs(expected).mean(), mean_predicted_motion=np.abs(predicted).mean(),
                measured_signed_motion=observed.mean(), pose_signed_motion=expected.mean(),
                signed_prediction=predicted.mean(), common_error_squared=error.mean()**2,
                spatial_error_variance=error.var())


def verify_fields(saved, fields):
    for field, value in fields.items():
        if np.isfinite(value):
            close(float(saved[field]), value)
        else:
            assert not saved[field], field


def check_contrast(saved, a, b, u0, up, us, initial_z, cfg):
    k = int(len(a) * cfg["near_far_quantile"])
    ordered = np.argsort(initial_z, kind="stable")
    n, f = ordered[:k], ordered[-k:]
    t0, tp, ts, p0, pp = (x[n].mean() - x[f].mean() for x in (u0, up, us, a, b))
    assert int(saved["points_per_layer"]) == k
    close([t0, tp, ts, p0, pp], [float(saved[name]) for name in
          ("true_initial", "true_final", "sensor_final", "estimate_initial", "estimate_final")], atol=3e-7)
    scorable = t0 >= cfg["near_far_minimum_initial_contrast_per_m"] and abs(tp - t0) >= cfg["minimum_direction_signal_per_m"]
    scorable = scorable and (tp - t0) * (ts - t0) > 0
    assert (saved["enough_change_to_score"] == "True") == scorable
    assert (saved["initial_order_correct"] == "True") == (p0 > 0)
    assert (saved["final_order_correct"] == "True") == (pp > 0)
    if scorable:
        assert (saved["direction_correct"] == "True") == ((tp - t0) * (pp - p0) > 0)


def verify_clip(info, source, maps, packet, tables, cfg, extra, ownership, checked):
    support, model_rows, contrast_rows, fit_rows = tables
    clip, sequence = info["clip"], info["sequence"]
    rgb, stamps, rgb_times = (source[name] for name in ("rgb", "sensor_times", "rgb_times"))
    assert array_digest(rgb) == ownership["rgb_sha256"]
    assert ownership["predictions_sha256"] == {f"{size}_{model}": array_digest(v) for (size, model), v in maps.items()}
    assert np.all(np.diff(rgb_times) > 0)
    sensor = source["sensor"].astype(np.float32) / 5000.
    geometry = tuple(source[key] for key in ("camera", "camera_to_world", "position"))
    tracks, anchors = packet
    fit = {key: check_fit(values, sensor, geometry, anchors, fit_rows[clip, *key], cfg) for key, values in maps.items()}
    output = []
    for row in support:
        i, j, lag = (int(row[name]) for name in ("first", "last", "lag"))
        assert j - i == lag and i >= cfg["prefix_frames"] and j < len(rgb)
        close(float(row["time_s"]), rgb_times[j] - rgb_times[i])
        pair = f"{clip}__{i}-{j}"
        if row["status"] == "missing_depth":
            assert pair not in tracks and not np.isfinite(stamps[[i, j]]).all()
            continue
        if row["status"] == "shared_sensor_frame":
            assert pair not in tracks and stamps[i] == stamps[j]
            continue
        assert np.isfinite(stamps[[i, j]]).all() and stamps[i] != stamps[j]
        if row["status"] == "insufficient_geometry":
            assert pair not in tracks and int(row["checked_points"]) < cfg["minimum_points_per_pair"]
            continue
        assert row["status"] == "scored"
        points = tracks[pair]
        assert len(points) == int(row["checked_points"])
        x, y = check_track(points, sensor, geometry, i, j, cfg)
        u0, up, us = (1. / points[:, k] for k in (4, 5, 6))
        actual, sensed = up - u0, us - u0
        available = points[:, 10].astype(bool)
        flow_uv = points[:, 8:10]
        distance = np.linalg.norm(flow_uv - points[:, 2:4], axis=1)
        close(distance, points[:, 11])
        close_flow = available & (distance <= cfg["flow_agreement_px"])
        assert available.sum() == int(row["flow_supported_points"]) and close_flow.sum() == int(row["flow_close_points"])
        tight = ((np.abs(points[:, 5] - points[:, 6]) <= extra["tight_sensor_pose_gap_m"])
                 & (points[:, 7] <= extra["tight_roundtrip_px"]))
        domains = {"geometry": np.ones(len(points), bool), "joint_flow": available, "flow_close": close_flow, "tight": tight}
        dense = None
        if (sequence, lag) not in checked["flow_spots"]:
            left, right = (cv2.cvtColor(rgb[k], cv2.COLOR_RGB2GRAY) for k in (i, j))
            mx, my, valid, _ = flow_pair(right, left)
            assert np.array_equal(valid[y, x], available) and valid.sum() == int(row["flow_dense_allowed"])
            close(np.column_stack((mx[y, x], my[y, x])), flow_uv)
            dense = (mx, my, valid)
            checked["flow_spots"].add((sequence, lag))
        for (size, model), raw in maps.items():
            gain, offset, span = fit[size, model]
            before = raw[i, y, x].astype(np.float64)
            after = sample(raw[j], points[:, 2:4])
            flowed = np.full(len(points), np.nan)
            flowed[available] = sample(raw[j], flow_uv[available])
            a, b = gain * before + offset, gain * after + offset
            prediction = gain * (after - before)
            if lag == max(cfg["lags"]):
                check_contrast(contrast_rows[clip, i, j, size, model], a, b, u0, up, us, points[:, 4], cfg)
                checked["contrast_rows"] += 1
            for domain, mask in domains.items():
                key = (clip, i, j, size, model, domain)
                if mask.sum() < cfg["minimum_points_per_pair"]:
                    assert key not in model_rows
                    continue
                identity = dict(clip=clip, sequence=sequence, kind=info["kind"], lag=lag, start=i, end=j,
                                input_size=size, model=model, domain=domain, points=int(mask.sum()))
                stats = point_changes(prediction, actual, sensed, mask)
                if domain == "tight":
                    output.append(dict(**identity, **stats))
                    continue
                saved = model_rows.pop(key)
                assert int(saved["points"]) == mask.sum()
                flow_motion = None if domain == "geometry" else float(np.abs(flowed[mask] - before[mask]).mean())
                subset = mask & available
                verify_fields(saved, {name: stats[name] for name in
                              ("physical_error", "sensor_error", "frozen_error", "mean_predicted_motion")})
                verify_fields(saved, dict(
                    endpoint_inverse_error=.5 * (np.abs(a[mask] - u0[mask]).mean() + np.abs(b[mask] - up[mask]).mean()),
                    nonpositive_predictions=np.count_nonzero(a[mask] <= 0) + np.count_nonzero(b[mask] <= 0),
                    same_pixel_prefix_range=np.abs(raw[j, y[mask], x[mask]] - before[mask]).mean() / span,
                    pose_step_prefix_range=np.abs(after[mask] - before[mask]).mean() / span,
                    flow_step_prefix_range=np.nan if flow_motion is None else flow_motion / span,
                    flow_delta_error_on_joint=np.abs(gain * (flowed[subset] - before[subset]) - actual[subset]).mean()
                    if subset.sum() >= cfg["minimum_points_per_pair"] else np.nan,
                ))
                eligible = mask & (np.abs(actual) >= cfg["minimum_direction_signal_per_m"])
                confirmed = eligible & (sensed * actual > 0.)
                direction = prediction * actual > 0.
                verify_fields(saved, dict(direction_eligible=eligible.sum(), direction_confirmed=confirmed.sum(),
                                          direction_correct=(eligible & direction).sum(),
                                          direction_correct_confirmed=(confirmed & direction).sum()))
                if dense is not None and domain == "geometry":
                    mx, my, valid = dense
                    warped = cv2.remap(raw[j], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                    close(np.abs(warped[valid] - raw[i][valid]).mean() / span, float(saved["flow_dense_prefix_range"]), atol=2e-8)
                output.append(dict(**identity, **stats, flow_metric_magnitude=None if flow_motion is None else gain * flow_motion,
                                   flow_normalized_magnitude=None if flow_motion is None else flow_motion / span))
                checked["score_rows"] += 1
        checked["point_pairs"] += len(points)
        checked["frame_pairs"] += 1
    return output, (float(rgb_times[0]), float(rgb_times[-1]))


def recording_average(items, field):
    clips, recordings = defaultdict(list), defaultdict(list)
    for item in items:
        value = item.get(field)
        if value is not None:
            clips[item["sequence"], item["clip"]].append(value)
    for (sequence, _), values in clips.items():
        recordings[sequence].append(np.mean(values))
    result = {sequence: float(np.mean(values)) for sequence, values in recordings.items()}
    return (float(np.mean(list(result.values()))) if result else None), result


def summarize(ledger, expected):
    groups = defaultdict(list)
    for row in ledger:
        for kind in (row["kind"], "all"):
            groups[row["input_size"], row["lag"], row["domain"], kind, row["model"]].append(row)
    output = []
    for key, items in sorted(groups.items()):
        size, lag, domain, kind, model = key
        fields = ("physical_error", "sensor_error", "frozen_error", "mean_predicted_motion", "pose_signed_motion",
                  "measured_signed_motion", "signed_prediction", "common_error_squared", "spatial_error_variance",
                  "flow_metric_magnitude", "flow_normalized_magnitude")
        means = {name: recording_average(items, name)[0] for name in fields}
        pair_count, point_count = len(items), sum(r["points"] for r in items)
        rec = recording_average(items, "physical_error")[1]
        if domain != "tight":
            source = expected[size, lag, domain, kind]
            assert pair_count == source["pairs"] and point_count == source["points"] and len(rec) == source["recordings"]
            baseline = source["means"][model]
            close([means[k] for k in fields[:4]], [baseline[k] for k in fields[:4]])
            if domain != "geometry":
                close(means["flow_normalized_magnitude"], baseline["flow_step_prefix_range"])
        output.append(dict(input_size=size, lag=lag, domain=domain, kind=kind, model=model, pairs=pair_count,
                           points=point_count, recordings=len(rec), clips=len({r["clip"] for r in items}), **means,
                           common_error_share=means["common_error_squared"] / (means["common_error_squared"] + means["spatial_error_variance"]),
                           physical_error_by_recording=rec, signed_prediction_by_recording=recording_average(items, "signed_prediction")[1]))
    return output


def make_figure(path, aggregate, ledger):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"DAv2": "#bc5426", "VDA": "#006783"}
    table = {(r["lag"], r["domain"], r["model"]): r for r in aggregate if r["input_size"] == 518 and r["kind"] == "push"}
    lags = sorted({key[0] for key in table})
    figure, axes = plt.subplots(1, 3, figsize=(12.4, 3.65), layout="constrained")
    a, b, c = axes
    for model in MODELS:
        a.plot(lags, [table[lag, "geometry", model]["physical_error"] for lag in lags], marker="o",
               lw=2, color=colors[model], label=model)
    a.plot(lags, [table[lag, "geometry", "DAv2"]["frozen_error"] for lag in lags], ls="--",
           lw=1.5, color="#545454", label="Zero change")
    a.set(title="A  Error over time", xlabel="Separation (frames)", ylabel="Change MAE (m⁻¹)", xticks=lags, ylim=(0, .30))
    a.legend(frameon=False, loc="upper left")
    for k, model in enumerate(MODELS):
        row = table[15, "flow_close", model]
        heights = [row["flow_metric_magnitude"], row["physical_error"]]
        bars = b.bar(np.arange(2) + (k - .5) * .28, heights, width=.27, color=colors[model])
        b.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    b.set(title=f"B  Same {table[15, 'flow_close', 'DAv2']['points']:,} matches at 15 frames", ylabel="Mean (m⁻¹)", ylim=(0, .12))
    b.set_xticks([0, 1], ["Flow-aligned\nabsolute change", "Error vs.\npose reference"])
    for model in MODELS:
        end = [r for r in ledger if r["input_size"] == 518 and r["kind"] == "push" and r["lag"] == 25
               and r["domain"] == "geometry" and r["model"] == model]
        c.scatter([r["pose_signed_motion"] for r in end], [r["signed_prediction"] for r in end],
                  color=colors[model], s=25, alpha=.85, zorder=3)
    c.plot([0, .42], [0, .42], ls="--", color="#545454", lw=1.4, label="Exact change")
    c.axhline(0, color="#909090", lw=1)
    c.set(title="C  Change direction by clip", xlabel="Reference Δ inverse depth (m⁻¹)", ylabel="Predicted Δ inverse depth (m⁻¹)",
          xlim=(0, .42), ylim=(-.18, .42))
    c.legend(frameon=False, loc="upper left")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontweight("bold")
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def main():
    review = document(SPEC)["tum-video-review"]
    truth = OUT / f"tum-video-truth-{review['truth_attempt']:03d}"
    frozen_spec = truth / "source_snapshot/tum_video_spec.json"
    cfg = document(frozen_spec)["tum-video-truth"]
    inputs = OUT / f"tum-video-inputs-{cfg['input_attempt']:03d}"
    models = OUT / f"tum-video-models-{cfg['model_attempt']:03d}"
    receipts = [check_receipt(folder) for folder in (inputs, models, truth)]
    specs = {key: value for receipt in receipts for key, value in receipt["output_sha256"].items()}
    assert all(specs.get(k, v) == v for receipt in receipts for k, v in receipt["input_sha256"].items())
    paths = [folder / "run.json" for folder in (inputs, models, truth)]
    paths.extend(ROOT / key for key in specs)
    roster = document(inputs / "roster.json")
    replay = document(models / "result.json")
    ownership = {r["clip"]: r for r in replay["clips"]}
    pair_support, by_clip = rows(truth / "pair-support.csv"), defaultdict(list)
    for row in pair_support:
        by_clip[row["clip"]].append(row)
    fits = {(r["clip"], int(r["input_size"]), r["model"]): r for r in rows(truth / "calibration.csv")}
    pairs = {(r["clip"], int(r["first"]), int(r["last"]), int(r["input_size"]), r["model"], r["domain"]): r
             for r in rows(truth / "model-pairs.csv")}
    contrast = {(r["clip"], int(r["first"]), int(r["last"]), int(r["input_size"]), r["model"]): r
                for r in rows(truth / "contrast.csv")}
    expected = document(truth / "result.json")
    compare = {(r["input_size"], r["lag"], r["domain"], r["kind"]): r for r in expected["metrics"]}
    sources = [Path(sys.modules[name].__file__) for name in ("nyu_residual_verify", "protocol", "video_continue")]
    with run("tum-video-review", Path(__file__), [*paths, frozen_spec], sources, SPEC) as (folder, review):
        checked = dict(frame_pairs=0, point_pairs=0, score_rows=0, contrast_rows=0, flow_spots=set())
        ledger, periods = [], defaultdict(list)
        with np.load(truth / "tracks.npz") as tracks, np.load(truth / "anchors.npz") as anchors:
            assert len(tracks.files) == expected["geometry_pairs"] and len(pair_support) == expected["frame_pairs"]
            for info in roster:
                clip = info["clip"]
                with np.load(inputs / f"{clip}.npz") as source, np.load(models / f"{clip}.npz") as predicted:
                    maps = {(size, model): predicted[f"{size}_{model}"] for size in replay["input_sizes"] for model in MODELS}
                    scores, period = verify_clip(info, source, maps, (tracks, anchors[clip]), (by_clip[clip], pairs, contrast, fits),
                                                 cfg, review, ownership[clip], checked)
                ledger.extend(scores)
                periods[info["sequence"]].append(period)
        assert not pairs and checked["frame_pairs"] == expected["geometry_pairs"] and checked["contrast_rows"] == len(contrast)
        for events in periods.values():
            order = sorted(events)
            assert all(prev[1] < nxt[0] for prev, nxt in zip(order, order[1:]))
        checked["flow_spots"] = sorted(checked["flow_spots"])
        aggregate = summarize(ledger, compare)
        make_figure(folder / "tum-motion.png", aggregate, ledger)
        dev_core.csvout(folder / "motion-by-pair.csv", ledger)
        dev_core.dump(folder / "result.json", dict(verified=checked, metrics=aggregate,
                      scope="Replay of recorded fits, 3D tracks, model scores, and one dense flow pair per recording and lag. "
                            "The stricter support and the decomposition of mean and spatial error are follow-up sensitivity checks. "
                            "No refitting on scoring pixels or new inference."))


if __name__ == "__main__":
    main()
