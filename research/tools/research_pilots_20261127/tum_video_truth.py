"""Score RGB-only video depths against measured and pose-derived same-point change."""

from collections import defaultdict
from pathlib import Path
import sys

from pilot_io import TOOLS, dev_core, document, fingerprints, run
from tum_video_geometry import bilinear, continuous, geometry_match, prepare_points
from tum_video_inputs import OUT, SPEC

import cv2
import numpy as np

sys.path.insert(0, str(TOOLS / "part3_continuation"))
from video_continue import flow_pair


MODELS = ("DAv2", "VDA")
DOMAINS = ("geometry", "joint_flow", "flow_close")


def fit_inverse_scale(values, anchors):
    frame, x, y = anchors[:, :3].astype(np.int64).T
    raw = values[frame, y, x].astype(np.float64)
    true = 1. / anchors[:, 3]
    # Every available prefix frame contributes the same weight.
    weight = 1. / np.bincount(frame)[frame]
    center, std = float(np.average(raw, weights=weight)), float(np.std(raw))
    assert len(np.unique(frame)) >= 3 and len(raw) >= 250 and std > 1e-5
    design = np.column_stack(((raw - center) / std, np.ones(len(raw))))
    effective = weight.copy()
    for _ in range(8):
        beta = np.linalg.solve(design.T @ (design * effective[:, None]), design.T @ (true * effective))
        err = design @ beta - true
        limit = max(.01, 1.5 * float(np.median(np.abs(err))))
        effective = weight * np.minimum(1., limit / np.maximum(1e-8, np.abs(err)))
    a, b = beta[0] / std, beta[1] - center * (beta[0] / std)
    assert a > 0 and np.isfinite(b), (a, b)
    return dict(gain=float(a), offset=float(b), anchors=len(raw), fit_frames=len(np.unique(frame)),
                anchor_abs_error_per_m=float(np.average(np.abs(err), weights=weight)))


def point_metrics(pred, actual, sensed, before, after, gt_before, gt_after, signal, sensor_sign_agrees):
    denom = np.dot(actual, actual)
    both = signal & sensor_sign_agrees
    return dict(physical_error=float(np.mean(np.abs(pred - actual))), sensor_error=float(np.mean(np.abs(pred - sensed))),
                frozen_error=float(np.mean(np.abs(actual))), frozen_sensor_error=float(np.mean(np.abs(sensed))),
                mean_predicted_motion=float(np.mean(np.abs(pred))), mean_true_sensor_pose_difference=float(np.mean(np.abs(actual-sensed))),
                endpoint_inverse_error=float(.5 * (np.mean(np.abs(before - gt_before)) + np.mean(np.abs(after - gt_after)))),
                projected_motion_gain=float(np.dot(pred, actual) / denom) if denom > 1e-8 else None,
                nonpositive_predictions=int((before <= 0).sum() + (after <= 0).sum()),
                direction_eligible=int(signal.sum()), direction_correct=int((signal & (pred * actual > 0)).sum()),
                direction_confirmed=int(both.sum()), direction_correct_confirmed=int((both & (pred * actual > 0)).sum()))


def comparison_rows(depth, fit, prefix_range, dense, data, first, last, identity, cfg):
    uv, target_uv = data["first_uv"], data["last_uv"]
    x, y = uv.T
    s0 = depth[first, y, x].astype(np.float64)
    same = depth[last, y, x].astype(np.float64)
    s1 = bilinear(depth[last], target_uv)
    flow_uv, available, matching_error = data["flow_uv"], data["flow_valid"], data["flow_distance_px"]
    s2 = np.full(len(x), np.nan)
    s2[available] = bilinear(depth[last], flow_uv[available])
    before_sensor, after_geom, after_sensor = (1 / data[k] for k in ("first_z", "pose_z", "sensor_z"))
    actual = after_geom - before_sensor
    sensed = after_sensor - before_sensor
    gain, offset = fit["gain"], fit["offset"]
    a = s0 * gain + offset
    b = s1 * gain + offset
    prediction = gain * (s1 - s0)
    direction = np.abs(actual) >= cfg["minimum_direction_signal_per_m"]
    sensor_agrees = actual * sensed > 0
    named = (("geometry", np.ones(len(x), bool)), ("joint_flow", available),
             ("flow_close", available & (matching_error <= cfg["flow_agreement_px"])))
    for domain, mask in named:
        if mask.sum() < cfg["minimum_points_per_pair"]:
            continue
        vals = point_metrics(prediction[mask], actual[mask], sensed[mask], a[mask], b[mask], before_sensor[mask], after_geom[mask],
                             direction[mask], sensor_agrees[mask])
        both = mask & available
        has_flow = int(both.sum()) >= cfg["minimum_points_per_pair"]
        flow_change = gain * (s2[both] - s0[both])
        yield dict(**identity, domain=domain, points=int(mask.sum()), **vals,
                   same_pixel_prefix_range=float(np.abs(same[mask] - s0[mask]).mean() / prefix_range),
                   pose_step_prefix_range=float(np.abs(s1[mask] - s0[mask]).mean() / prefix_range),
                   flow_step_prefix_range=float(np.abs(s2[mask] - s0[mask]).mean() / prefix_range) if domain != "geometry" else None,
                   flow_delta_error_on_joint=float(np.mean(np.abs(flow_change - actual[both]))) if has_flow else None,
                   flow_dense_prefix_range=dense / prefix_range)


def contrast(depth, fit, data, identity, cfg):
    first, last = identity["first"], identity["last"]
    gt = data["first_z"]
    k = int(np.floor(len(gt) * cfg["near_far_quantile"]))
    if k < 8:
        return None
    ordered = np.argsort(gt, kind="stable")
    n, f = ordered[:k], ordered[-k:]
    x, y = data["first_uv"].T
    before = depth[first, y, x]
    future = bilinear(depth[last], data["last_uv"])
    tracks = (1 / gt, 1 / data["pose_z"], 1 / data["sensor_z"], before * fit["gain"] + fit["offset"], future * fit["gain"] + fit["offset"])
    contrast0, contrast1, alternate, guess0, guess1 = (float(np.mean(row[n], dtype=np.float64) - np.mean(row[f], dtype=np.float64)) for row in tracks)
    dt, dp = contrast1 - contrast0, guess1 - guess0
    supports = (contrast0 >= cfg["near_far_minimum_initial_contrast_per_m"]
                and abs(dt) >= cfg["minimum_direction_signal_per_m"] and dt * (alternate - contrast0) > 0.)
    return dict(**identity, points_per_layer=k, true_initial=contrast0, true_final=contrast1, sensor_final=alternate,
                estimate_initial=guess0, estimate_final=guess1, true_change=dt, estimate_change=dp,
                initial_order_correct=guess0 > 0, final_order_correct=guess1 > 0,
                enough_change_to_score=bool(supports), direction_correct=bool(dt * dp > 0.) if supports else None)


def evaluate_clip(info, source, predictions, sizes, cfg):
    arrays = {k: source[k] for k in ("rgb", "sensor", "sensor_times", "rgb_times", "camera", "camera_to_world", "position")}
    rgb = arrays["rgb"]
    depth = arrays["sensor"].astype(np.float32) / 5000.
    rotations, origins, camera = (arrays[k] for k in ("camera_to_world", "position", "camera"))
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    support = [continuous(z, cfg) for z in depth]
    anchors, candidates = prepare_points(depth, support, camera, rotations, origins, cfg)
    methods = [(size, name) for size in sizes for name in MODELS]
    maps = {key: predictions[f"{key[0]}_{key[1]}"] for key in methods}
    assert all(array.shape == depth.shape for array in maps.values())
    prefix = cfg["prefix_frames"]
    fits = {}
    for key, values in maps.items():
        low, high = np.quantile(values[:prefix, ::2, ::2], (.01, .99))
        assert high > low
        fits[key] = dict(**fit_inverse_scale(values, anchors), prefix_range=float(high - low))
    scores, contrasts, status, tracks = [], [], [], {}
    common = {k: info[k] for k in ("clip", "sequence", "kind", "category")}
    for lag in cfg["lags"]:
        for i in range(prefix, len(rgb) - lag, cfg["scoring_start_stride"]):
            j = i + lag
            sense = arrays["sensor_times"][[i, j]]
            row = dict(**common, lag=lag, first=i, last=j, time_s=float(np.diff(arrays["rgb_times"][[i,j]])[0]))
            if not np.isfinite(sense).all() or sense[0] == sense[1]:
                status.append(dict(**row, status="missing_depth" if not np.isfinite(sense).all() else "shared_sensor_frame"))
                continue
            data, counts = geometry_match(candidates[i], i, j, depth, support, camera, rotations, origins, cfg)
            if counts["checked_points"] < cfg["minimum_points_per_pair"]:
                status.append(dict(**row, **counts, status="insufficient_geometry"))
                continue
            # Warp onto the earlier image for a comparison beginning at its grid points.
            mx, my, allowed, _ = flow_pair(gray[j], gray[i])
            x, y = data["first_uv"].T
            is_flow = allowed[y, x]
            flow_uv = np.column_stack((mx[y, x], my[y, x]))
            distance = np.linalg.norm(flow_uv - data["last_uv"], axis=1)
            data.update(flow_uv=flow_uv, flow_valid=is_flow, flow_distance_px=distance)
            status.append(dict(**row, **counts, status="scored", flow_dense_allowed=int(allowed.sum()), dense_pixels=allowed.size,
                               flow_supported_points=int(is_flow.sum()), flow_close_points=int((is_flow & (distance <= cfg["flow_agreement_px"])).sum()),
                               flow_endpoint_median_px=float(np.median(distance[is_flow])) if is_flow.any() else None))
            for size, model in methods:
                raw, fit = maps[size, model], fits[size, model]
                warped = cv2.remap(raw[j], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
                dense = float(np.mean(np.abs(warped[allowed] - raw[i][allowed])))
                identity = dict(**row, input_size=size, model=model)
                scores.extend(comparison_rows(raw, fit, fit["prefix_range"], dense, data, i, j, identity, cfg))
                if lag == max(cfg["lags"]):
                    outcome = contrast(raw, fit, data, identity, cfg)
                    if outcome is not None:
                        contrasts.append(outcome)
            tracks[f"{info['clip']}__{i}-{j}"] = np.column_stack([data[k] for k in
                ("first_uv", "last_uv", "first_z", "pose_z", "sensor_z", "back_error", "flow_uv", "flow_valid", "flow_distance_px")])
    return scores, contrasts, status, tracks, anchors, [dict(**common, input_size=size, model=model, **fit) for (size, model), fit in fits.items()]


def by_clip(values):
    groups = defaultdict(list)
    for row, value in values:
        groups[row["sequence"], row["clip"]].append(value)
    return {key: float(np.mean(items)) for key, items in groups.items()}


def recording_means(clips):
    recordings = defaultdict(list)
    for (rec, _), value in clips.items():
        recordings[rec].append(value)
    return {rec: float(np.mean(values)) for rec, values in recordings.items()}


def paired(values, cfg):
    clips = by_clip(values)
    co = defaultdict(list)
    for (sequence, _), item in clips.items():
        co[sequence].append(item)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    bootstrap = []
    for vals in co.values():
        sample = rng.integers(0, len(vals), (cfg["bootstrap_repetitions"], len(vals)))
        bootstrap.append(np.asarray(vals)[sample].mean(axis=1))
    values = np.array(list(clips.values()))
    return dict(mean=float(np.mean(list(recording_means(clips).values()))),
                CI95=np.quantile(np.mean(bootstrap, axis=0), [.025, .975]),
                clips_favoring_vda=int((values < 0).sum()), clips_favoring_dav2=int((values > 0).sum()),
                by_recording=recording_means(clips))


def summaries(rows, cfg):
    fields = ("physical_error", "sensor_error", "frozen_error", "frozen_sensor_error", "mean_true_sensor_pose_difference",
              "mean_predicted_motion", "endpoint_inverse_error", "same_pixel_prefix_range", "pose_step_prefix_range", "flow_step_prefix_range",
              "flow_dense_prefix_range", "flow_delta_error_on_joint", "projected_motion_gain")
    output = []
    for size, lag, domain in dict.fromkeys((r["input_size"], r["lag"], r["domain"]) for r in rows):
        for name in ("all", "push", "rotation"):
            part = [r for r in rows if (r["input_size"], r["lag"], r["domain"]) == (size, lag, domain) and (name == "all" or r["kind"] == name)]
            lookup = [{(r["clip"], r["first"], r["last"]): r for r in part if r["model"] == m} for m in MODELS]
            assert lookup[0].keys() == lookup[1].keys()
            if not lookup[0]:
                continue
            pairs = [(v, lookup[1][k]) for k, v in lookup[0].items()]
            methods, effects = {}, {}
            for method, table in zip(MODELS, lookup, strict=True):
                result = {}
                for field in fields:
                    means = recording_means(by_clip([(r, r[field]) for r in table.values() if r[field] is not None]))
                    result[field] = float(np.mean(list(means.values()))) if means else None
                for field in ("direction_eligible", "direction_correct", "direction_confirmed", "direction_correct_confirmed"):
                    result[field] = sum(r[field] for r in table.values())
                methods[method] = result
            for metric in ("physical_error", "sensor_error", "same_pixel_prefix_range", "flow_step_prefix_range", "pose_step_prefix_range",
                           "flow_dense_prefix_range", "flow_delta_error_on_joint"):
                deltas = [(a, b[metric] - a[metric]) for a, b in pairs if a[metric] is not None and b[metric] is not None]
                if deltas:
                    effects[metric] = paired(deltas, cfg)
            metric = "physical_error"
            comparisons = {model: paired([(r, r[metric] - r["frozen_error"]) for r in group.values()], cfg)
                           for model, group in zip(MODELS, lookup, strict=True)}
            output.append(dict(input_size=size, lag=lag, domain=domain, kind=name, pairs=len(pairs),
                               clips=len({r["clip"] for r in lookup[0].values()}), recordings=len({r["sequence"] for r in lookup[0].values()}),
                               points=sum(r["points"] for r in lookup[0].values()), means=methods, vda_minus_dav2=effects,
                               change_error_vs_zero=comparisons))
    return output


def contrast_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["input_size"], row["model"], row["kind"]].append(row)
    return [dict(input_size=size, model=model, kind=kind, cases=len(items), 
                 scoreable=sum(r["enough_change_to_score"] for r in items),
                 correct=sum(r["direction_correct"] is True for r in items),
                 initial_order_correct=sum(r["initial_order_correct"] for r in items)) for (size, model, kind), items in groups.items()]


def main():
    cfg = document(SPEC)["tum-video-truth"]
    frozen = OUT / f"tum-video-inputs-{cfg['input_attempt']:03d}"
    replay = OUT / f"tum-video-models-{cfg['model_attempt']:03d}"
    roster = document(frozen / "roster.json")
    model_info = document(replay / "result.json")
    sizes = model_info["input_sizes"]
    inputs = [replay / "result.json", frozen / "roster.json"]
    for directory in (frozen, replay):
        files = [directory / f"{row['clip']}.npz" for row in roster]
        receipt = document(directory / "run.json")
        assert receipt["status"] == "completed" and all(receipt["output_sha256"][key] == v for key, v in fingerprints(files).items())
        inputs.extend([directory / "run.json", *files])
    sources = [Path(sys.modules[k].__file__) for k in ("tum_video_geometry", "camera_math", "video_continue", "tum_video_inputs")]
    with run("tum-video-truth", Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        scores, contrasts, pairs, fits = [], [], [], []
        all_tracks, all_anchors = {}, {}
        for info in roster:
            name = info["clip"]
            with np.load(frozen / f"{name}.npz", allow_pickle=False) as src, np.load(replay / f"{name}.npz", allow_pickle=False) as pred:
                values, endpoints, support, tracks, anchors, fits_per_clip = evaluate_clip(info, src, pred, sizes, cfg)
            scores.extend(values)
            contrasts.extend(endpoints)
            pairs.extend(support)
            fits.extend(fits_per_clip)
            all_tracks.update(tracks)
            all_anchors[name] = anchors
            print(f"{name}: {len(tracks)} geometry-checked frame pairs", flush=True)
        for name, ledger in (("model-pairs", scores), ("contrast", contrasts), ("pair-support", pairs), ("calibration", fits)):
            dev_core.csvout(folder / f"{name}.csv", ledger)
        np.savez_compressed(folder / "anchors.npz", **all_anchors)
        np.savez_compressed(folder / "tracks.npz", **all_tracks)
        dev_core.dump(folder / "result.json", dict(clips=len(roster), sizes=sizes, frame_pairs=len(pairs), geometry_pairs=len(all_tracks),
                      metrics=summaries(scores, cfg), endpoint_contrast=contrast_summary(contrasts),
                      track_columns=["first_x", "first_y", "last_x", "last_y", "first_z", "pose_last_z", "sensor_last_z", "back_px",
                                     "flow_x", "flow_y", "flow_valid", "flow_endpoint_distance_px"],
                      scope="Time and first-view spatial holdout for each clip, one positive affine inverse-depth map per model and clip. "
                            "Use TUM pose-predicted static point depth and a symmetric check against measured surfaces. Intervals weight clips "
                            "within recordings and condition on these four recordings. Flow proxy scores use the fixed prefix output range."))


if __name__ == "__main__":
    main()
