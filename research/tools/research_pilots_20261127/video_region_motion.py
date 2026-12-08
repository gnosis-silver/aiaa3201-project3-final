"""Measure video-depth consistency by image region and displacement with fixed model outputs."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

from external_video_flow import CLIPS, LEDGER, PILOTS, mappings, normalize_limits, normalized, remap
from external_video_replay import SPEC as EXTERNAL_SPEC, decoded_frames
from pilot_io import ROOT, dev_core, document, run
from tum_video_geometry import bilinear
from tum_video_inputs import SPEC as TUM_SPEC
from video_region_motion_scores import (MODELS, STAGE, SPEC, TUM_FIELDS, external_quantile, write_scores)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_output(bound, folder, files):
    receipt = document(folder / "run.json")
    assert receipt["status"] == "completed", folder
    for file in files:
        key = file.relative_to(ROOT).as_posix()
        assert bound[key] == receipt["output_sha256"][key], key


def cv_edge_band(gray, cfg, kernel):
    lo, hi = cfg["rgb_canny_thresholds"]
    edges = cv2.Canny(gray, lo, hi, L2gradient=True)
    return cv2.dilate(edges, kernel) != 0


def kernel_for(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def add_external(hist, tags, masks, errors, bins):
    for m, values in enumerate(errors):
        for a, mask in enumerate(masks):
            cells = tags[mask].astype(np.int32)
            bucket = (values[mask].astype(np.float64) * bins).astype(np.int32)
            totals = np.bincount(cells * (bins + 1) + bucket, minlength=6 * (bins + 1))
            hist[a, m] += totals.reshape(2, 3, bins + 1)


def score_external(clip, stacks, cfg, tolerance, baseline):
    n, height, width = stacks[0].shape
    assert stacks[0].shape == stacks[1].shape and n == clip["frames"]
    bins = cfg["histogram_bins"]
    hist = np.zeros((2, 2, 2, 3, bins + 1), dtype=np.int64)
    limits = [normalize_limits(stack) for stack in stacks]
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    band_kernel = kernel_for(cfg["rgb_edge_radius_px"])
    lo, hi = cfg["motion_thresholds_px"]
    previous_gray = None
    support = []
    for i, image in enumerate(decoded_frames(CLIPS / clip["file"], clip)):
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (width, height))
        depth = [normalized(stack[i], interval) for stack, interval in zip(stacks, limits, strict=True)]
        if previous_gray is not None:
            _, back, magnitude, regions = mappings(previous_gray, gray, grid_x, grid_y, tolerance)
            masks = regions[2:]
            edge = cv_edge_band(gray, cfg, band_kernel)
            speed = (magnitude >= lo).astype(np.uint8) + (magnitude >= hi)
            tags = (edge.astype(np.uint8) * 3) + speed
            errors = [np.abs(after - remap(before, *back)) for before, after in zip(previous_depth, depth, strict=True)]
            for arm, mask in zip(("backward_common", "backward_checked"), masks, strict=True):
                old = baseline[clip["id"], i, arm]
                assert int(old["points"]) == mask.sum() and int(old["available_pixels"]) == tags.size
                for name, error in zip(MODELS, errors, strict=True):
                    equal = str(float(np.median(error[mask]))) == old[f"{name}_median"] if mask.any() else not old[f"{name}_median"]
                    assert equal, (clip["id"], i, arm, name)
            add_external(hist, tags, masks, errors, bins)
            counts = [np.bincount(tags[mask], minlength=6) for mask in masks]
            available = np.bincount(tags.ravel(), minlength=6)
            for tag in range(6):
                support.append(dict(clip=clip["id"], frame=i, cell=tag, available=int(available[tag]),
                                    common=int(counts[0][tag]), checked=int(counts[1][tag])))
        previous_gray, previous_depth = gray, depth
    assert len(support) == (n - 1) * 6
    return hist, support


def compare_external_histogram(hist, baseline, exact, clips, demo_bins):
    fine = hist.shape[-1] - 1
    coarse = baseline.shape[-1] - 1
    assert fine % coarse == 0 and fine == demo_bins
    pooled = hist.sum(axis=(3, 4))
    reduced = pooled[..., :-1].reshape(*pooled.shape[:-1], coarse, fine // coarse).sum(axis=-1)
    reduced = np.concatenate((reduced, pooled[..., -1:]), axis=-1)
    delta = reduced - baseline[:, 2:4]
    np.testing.assert_array_equal(delta.sum(axis=-1), 0)
    # Treat a few historical bucket-boundary discrepancies as measurable, while
    # checking the old exact quantiles against the narrower new intervals below.
    cumulative_gap = np.abs(delta.cumsum(axis=-1))
    assert (cumulative_gap.max(axis=-1) <= pooled.sum(axis=-1) * 1e-5).all()
    for i, clip in enumerate(clips):
        for j, arm in enumerate(("backward_common", "backward_checked")):
            row = exact[clip["id"], arm]
            for m, name in enumerate(MODELS):
                for q, metric in ((.5, "median"), (.95, "p95")):
                    _, a, b = external_quantile(pooled[i, j, m], q)
                    assert a - 1e-12 <= float(row[f"{name}_{metric}"]) <= b + 1e-12
    return dict(histograms=int(delta.shape[0]*delta.shape[1]*delta.shape[2]),
                differing_bins=int(np.count_nonzero(delta)), reassigned_pixels=int(np.abs(delta).sum() // 2),
                max_cumulative_gap=int(cumulative_gap.max()))


def sensor_edge_band(sensor, cfg, depth_range):
    live = (depth_range[0] <= sensor) & (sensor <= depth_range[1])
    edges = np.zeros(sensor.shape, dtype=bool)
    windows = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))
    for left, right in windows:
        a, b = sensor[left], sensor[right]
        separation = np.maximum(cfg["tum_depth_edge_absolute_m"], cfg["tum_depth_edge_relative"] * np.minimum(a, b))
        jump = live[left] & live[right] & (np.abs(a - b) >= separation)
        edges[left] |= jump
        edges[right] |= jump
    return cv2.dilate(edges.astype(np.uint8), kernel_for(cfg["tum_depth_edge_radius_px"])).astype(bool)


def describe_track(points, bands, first, last, sensors, prediction):
    positions = points[:, :2].astype(np.intp)
    end = points[:, 2:4]
    x, y = positions.T
    u, v = np.rint(end).astype(np.intp).T
    near = bands[first][y, x] | bands[last][v, u]
    flow = points[:, 10].astype(bool)
    distance = points[:, 11]
    basis, pose_depth, sensor_depth = points[:, 4:7].T
    np.testing.assert_array_equal(sensors[first, y, x].astype(float), basis)
    np.testing.assert_allclose(bilinear(sensors[last], end), sensor_depth, atol=1e-10, rtol=1e-10)
    true_motion, sensor_motion = 1. / pose_depth - 1. / basis, 1. / sensor_depth - 1. / basis
    data = [near, flow, distance, true_motion, sensor_motion]
    for maps in prediction:
        start = maps[first, y, x].astype(np.float64)
        pose_step = bilinear(maps[last], end) - start
        flow_step = np.full(len(near), np.nan)
        flow_step[flow] = bilinear(maps[last], points[flow, 8:10]) - start[flow]
        data.extend([pose_step, flow_step])
    table = np.column_stack(data)
    assert table.shape[1] == len(TUM_FIELDS)
    return table


def check_tum_prior(item, points, old, tolerance):
    i, j = item["first"], item["last"]
    domains = {"geometry": np.ones(len(points), dtype=bool), "joint_flow": points[:, 1].astype(bool)}
    domains["flow_close"] = domains["joint_flow"] & (points[:, 2] <= tolerance)
    checked = 0
    for m, name in enumerate(MODELS):
        gain, gap = item["fits"][name]
        pose, flow = points[:, 5 + 2*m:7 + 2*m].T
        for domain, mask in domains.items():
            key = item["clip"], i, j, name, domain
            row = old.get(key)
            if row is None:
                assert mask.sum() < 30
                continue
            assert len(points[mask]) == int(row["points"])
            candidate = {"physical_error": np.abs(gain * pose[mask] - points[mask, 3]).mean(),
                         "sensor_error": np.abs(gain * pose[mask] - points[mask, 4]).mean(),
                         "pose_step_prefix_range": np.abs(pose[mask]).mean() / gap}
            if domain != "geometry":
                candidate["flow_step_prefix_range"] = np.abs(flow[mask]).mean() / gap
            np.testing.assert_allclose(list(candidate.values()), [float(row[k]) for k in candidate], rtol=0, atol=1e-11)
            checked += 1
    return checked


def run_tum(roster, cached, originals, reference, cfg, old_cfg):
    fits = {(r["clip"], r["model"]): [float(r["gain"]), float(r["prefix_range"])]
            for r in rows(reference / "calibration.csv") if int(r["input_size"]) == cfg["tum_size"]}
    old = {(r["clip"], int(r["first"]), int(r["last"]), r["model"], r["domain"]): r
           for r in rows(reference / "model-pairs.csv") if int(r["input_size"]) == cfg["tum_size"] and int(r["lag"]) in cfg["tum_lags"]}
    pairs = defaultdict(list)
    for row in rows(reference / "pair-support.csv"):
        if row["status"] == "scored" and int(row["lag"]) in cfg["tum_lags"]:
            pairs[row["clip"]].append(row)
    packed, index, checked, audit = {}, [], 0, {}
    with np.load(reference / "tracks.npz", allow_pickle=False) as saved:
        for scene, sensor_path, model_path in zip(roster, originals, cached, strict=True):
            clip = scene["clip"]
            with np.load(sensor_path, allow_pickle=False) as source:
                sensor_raw = source["sensor"]
                sensors = sensor_raw.astype(np.float32) / 5000.
                rgb = source["rgb"] if scene["sequence"] not in audit else None
            with np.load(model_path, allow_pickle=False) as stack:
                prediction = [stack[f"{cfg['tum_size']}_{name}"] for name in MODELS]
            assert prediction[0].shape == prediction[1].shape == sensors.shape
            used = {int(r[k]) for r in pairs[clip] for k in ("first", "last")}
            bands = {i: sensor_edge_band(sensors[i], cfg, old_cfg["sensor_range_m"]) for i in used}
            for row in pairs[clip]:
                first, last, lag = (int(row[k]) for k in ("first", "last", "lag"))
                key = f"{clip}__{first}-{last}"
                record = dict(key=key, clip=clip, sequence=scene["sequence"], kind=scene["kind"],
                              first=first, last=last, lag=lag, elapsed_s=float(row["time_s"]),
                              fits={name: fits[clip, name] for name in MODELS})
                points = saved[key]
                assert len(points) == int(row["checked_points"])
                packed[key] = describe_track(points, bands, first, last, sensors, prediction)
                if scene["sequence"] not in audit and lag == min(cfg["tum_lags"]):
                    audit[scene["sequence"]] = dict(record=record, sensor=sensor_raw[[first,last]], points=points[:, :4],
                                                     rgb=rgb[last])
                checked += check_tum_prior(record, packed[key], old, old_cfg["flow_agreement_px"])
                index.append(record)
            print(f"{clip}: {len(pairs[clip])} TUM pairs", flush=True)
    assert checked == len(old)
    return packed, index, checked, audit


def main():
    cv2.setNumThreads(2)
    cfg = document(SPEC)[STAGE]
    ext_flow = PILOTS / f"external-video-flow-{cfg['external_flow_attempt']:03d}"
    ext_replay = PILOTS / f"external-video-replay-{cfg['external_replay_attempt']:03d}"
    tum_input = PILOTS / f"tum-video-inputs-{cfg['tum_input_attempt']:03d}"
    tum_models = PILOTS / f"tum-video-models-{cfg['tum_model_attempt']:03d}"
    tum_truth = PILOTS / f"tum-video-truth-{cfg['tum_truth_attempt']:03d}"
    ledger = document(LEDGER)["clips"]
    roster = document(tum_input / "roster.json")
    videos = [CLIPS / r["file"] for r in ledger]
    ext_maps = [ext_replay / f"{r['id']}.npz" for r in ledger]
    sensor_arrays, tum_maps = ([folder / f"{r['clip']}.npz" for r in roster] for folder in (tum_input, tum_models))
    evidence = [(ext_flow, [ext_flow / n for n in ("per-pair.csv", "by-clip.csv", "residual-histograms.npz")]),
                (ext_replay, ext_maps), (tum_input, [tum_input / "roster.json", *sensor_arrays]), (tum_models, tum_maps),
                (tum_truth, [tum_truth / n for n in ("tracks.npz", "calibration.csv", "pair-support.csv", "model-pairs.csv")])]
    declared = [LEDGER, *videos, EXTERNAL_SPEC, TUM_SPEC, *(f for d, paths in evidence for f in [d / "run.json", *paths])]
    extra = [Path(sys.modules[name].__file__) for name in ("external_video_flow", "external_video_replay",
             "external_video_inputs", "tum_video_inputs", "tum_video_geometry", "camera_math", "video_region_motion_scores")]
    with run(STAGE, Path(__file__), declared, extra, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        for root, paths in evidence:
            verify_output(bound, root, paths)
        assert all(bound[path.relative_to(ROOT).as_posix()] == item["sha256"] for path, item in zip(videos, ledger, strict=True))
        old_pairs = {(r["clip"], int(r["frame"]), r["protocol"]): r for r in rows(ext_flow / "per-pair.csv")}
        old_scores = {(r["clip"], r["protocol"]): r for r in rows(ext_flow / "by-clip.csv")}
        external_cfg = document(EXTERNAL_SPEC)["external-video-flow"]
        tum_cfg = document(TUM_SPEC)["tum-video-truth"]
        histograms, supports = [], []
        for info, cached in zip(ledger, ext_maps, strict=True):
            with np.load(cached, allow_pickle=False) as stack:
                maps = [stack[m] for m in MODELS]
            hist, region_support = score_external(info, maps, cfg, external_cfg["forward_backward_tolerance_px"], old_pairs)
            histograms.append(hist)
            supports.extend(region_support)
            print(f"{info['id']}: {info['frames'] - 1} external pairs", flush=True)
        histograms = np.stack(histograms)
        with np.load(ext_flow / "residual-histograms.npz", allow_pickle=False) as old:
            old_hist_check = compare_external_histogram(histograms, old["counts"], old_scores, ledger, cfg["histogram_bins"])
        print(f"Prior external histograms: {old_hist_check}", flush=True)
        dev_core.csvout(folder / "external-pairs.csv", supports)
        np.savez_compressed(folder / "external-region-hists.npz", counts=histograms)
        tracks, index, checked, audit = run_tum(roster, tum_maps, sensor_arrays, tum_truth, cfg, tum_cfg)
        np.savez_compressed(folder / "tum-regional-points.npz", **tracks)
        np.savez_compressed(folder / "tum-edge-samples.npz", **{f"{item['record']['key']}__{kind}": item[kind]
                            for item in audit.values() for kind in ("sensor", "points", "rgb")})
        dev_core.dump(folder / "inputs.json", dict(external=[r["id"] for r in ledger], tum=index, fields=TUM_FIELDS,
                      retained_tum_point_tolerance_px=tum_cfg["flow_agreement_px"], tum_sensor_range_m=tum_cfg["sensor_range_m"],
                      checked_previous_external_pair_scores=2 * len(supports) // 6, checked_previous_tum_scores=checked,
                      previous_histograms=old_hist_check, audit_pairs=[r["record"]["key"] for r in audit.values()],
                      opencv=cv2.__version__))
        write_scores(folder, folder, cfg)


if __name__ == "__main__":
    main()
