"""Verify TUM depth evidence with independent scoring and OpenCV geometry."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tum_hole_geometry import frontmost, native_rays
from tum_hole_scores import SPEC, STAGE, digest, read_json


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def agree(a, b, cfg):
    limits = cfg["agreement_m"], np.minimum(a, b) * cfg["agreement_relative"]
    return (a != 0) & (b != 0) & (np.abs(a-b) <= np.maximum(*limits))


def cv_project(points, camera, coefficients):
    if not len(points):
        return np.empty((0, 2), dtype=float)
    out, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera, coefficients)
    return out.reshape(-1, 2)


def transform(points, a, b, rotations, positions):
    world = rotations[a] @ points.T + positions[a, :, None]
    return (rotations[b].T @ (world - positions[b, :, None])).T


def check_projection(case, uv, cfg):
    source, r, c = (case[k] for k in ("source", "rotations", "positions"))
    camera, coeff = case["camera"], case["distortion"]
    z_lo, z_hi = cfg["zbuffer_sensor_range_m"]
    lo, hi = cfg["sensor_range_m"]
    y, x = np.indices(source.shape[1:])
    original = np.column_stack((x.ravel(), y.ravel())).astype(float)
    ray = cv2.undistortPointsIter(original[:, None], camera, coeff, None, None, (3, 50, 1e-12)).reshape(-1, 2)
    ray = np.column_stack((ray, np.ones(len(ray))))
    h, w = x.shape
    chosen = uv[:, 0] + w * uv[:, 1].astype(np.intp)
    warp = np.empty((len(chosen), 4), dtype=np.float32)
    for j, observed in enumerate(source, start=1):
        z = observed.ravel() / 5000.
        okay = (z >= z_lo) & (z <= z_hi)
        xyz = transform(ray[okay] * z[okay, None], j, 0, r, c)
        front = xyz[:, 2] > .05
        depths = xyz[front, 2]
        points = np.floor(cv_project(xyz[front], camera, coeff) + .5)
        inside = ((points >= (0, 0)) & (points < (w, h))).all(axis=1)
        ix, iy = points[inside].astype(int).T
        location, depth = ix + w * iy, depths[inside]
        order = np.lexsort((depth, location))
        unique, first = np.unique(location[order], return_index=True)
        minimum = depth[order[first]]
        buffer = np.zeros(w*h)
        buffer[unique] = np.where((minimum >= lo) & (minimum <= hi), minimum, 0)
        warp[:, j-1] = buffer[chosen]
    visible = np.zeros((len(uv), 2), dtype=bool)
    for pair in range(2):
        a, b = warp[:, 2*pair:2*pair+2].astype(float).T
        match = np.flatnonzero(agree(a, b, cfg))
        target = ray[chosen[match]] * ((a[match] + b[match])/2)[:, None]
        good = np.ones(len(match), bool)
        for j in (2*pair+1, 2*pair+2):
            p = transform(target, 0, j, r, c)
            projected = cv_project(p, camera, coeff)
            within = (p[:, 2] > .05) & ((projected >= (0, 0)) & (projected < (w-1, h-1))).all(axis=1)
            use = np.flatnonzero(within)
            u, v = projected[use].T
            ii, jj = np.floor(u).astype(int), np.floor(v).astype(int)
            fu, fv = u-ii, v-jj
            depths = source[j-1][jj[:, None] + (0, 1, 0, 1), ii[:, None] + (0, 0, 1, 1)] / 5000.
            weights = np.column_stack(((1-fu)*(1-fv), (1-fu)*fv, fu*(1-fv), fu*fv))
            z = (depths * weights).sum(axis=1)
            allowed = np.maximum(cfg["source_patch_span_m"], cfg["source_patch_span_relative"] * depths.min(axis=1))
            valid = (((depths >= lo) & (depths <= hi)).all(axis=1) & (np.ptp(depths, axis=1) <= allowed) & agree(p[use, 2], z, cfg))
            support = np.zeros(len(p), bool)
            support[use] = valid
            good &= support
        visible[match, pair] = good
    return warp, visible


def synthetic(cfg):
    camera = np.array([[20., 0, 20], [0, 20, 16], [0, 0, 1]])
    distortion = np.zeros(5)
    rot, pos = np.eye(3), np.zeros(3)
    z = np.full((33, 41), 7500, dtype=np.uint16)
    ray = native_rays(z.shape, camera, distortion)
    np.testing.assert_array_equal(frontmost(z, ray, rot, pos, rot, pos, camera, distortion, cfg), z / 5000.)
    shifted = frontmost(z, ray, rot, np.array((0, 0, .2)), rot, pos, camera, distortion, cfg)
    np.testing.assert_allclose(shifted[shifted > 0], 1.7, atol=1e-12, rtol=0)
    z.fill(0)
    z[16, 20], z[16, 22] = 5000, 10000
    mixed = frontmost(z, ray, rot, np.array((.2, 0, 0)), rot, pos, camera, distortion, cfg)
    assert mixed[16, 24] == 1. and np.count_nonzero(mixed) == 1
    return 3


def reconstruct(data, cfg):
    a, b, c, d = data["projected"].astype(float).transpose(2, 0, 1)
    vb = data["visible"][:, :, 0]
    vw = data["visible"][:, :, 1]
    near, far = (a+b)*.5, (c+d)*.5
    copied = data["copy"].astype(float)
    masks = {"copy": copied > 0, "short_past": a > 0, "short_agreement": agree(a, b, cfg), "short_visible": vb,
             "wide_visible": vw, "corroborated": vb & vw & agree(near, far, cfg)}
    assert np.all(~vb | masks["short_agreement"]) and np.all(~vw | agree(c, d, cfg))
    proj = {"copy": copied, "short_past": a, "short_agreement": near, "short_visible": near, "wide_visible": far, "corroborated": near}
    return masks, proj


def group(data, context, region, cfg):
    target = data["target"] / 5000.
    edge, close_missing, close_measured = data["regions"].transpose(2, 0, 1)
    if context == "held_measurement":
        lo, hi = cfg["sensor_range_m"]
        available, depth, boundary = (target >= lo) & (target <= hi), target, close_missing
    else:
        available, depth, boundary = target == 0, data["predictions"][..., 0], close_measured
    by_region = {"all": available, "under_2m": depth < 2, "2_to_4m": (depth >= 2) & (depth < 4), "4m_plus": depth >= 4,
                 "near_depth_edge": edge, "near_hole": boundary, "interior": ~edge & ~boundary}
    return available & by_region[region]


def check_error(row, evidence, cfg):
    if evidence is None or not len(evidence):
        assert all(row[k] == "" for k in ("mae_cm", "median_cm", "p90_cm", "over_5cm"))
        return
    real = list(np.asarray((np.mean(evidence), *np.percentile(evidence, (50, 90)))) * 100)
    real.append(np.count_nonzero(evidence > cfg["report_error_threshold_m"]) / len(evidence))
    np.testing.assert_allclose([float(row[k]) for k in ("mae_cm", "median_cm", "p90_cm", "over_5cm")], real, rtol=0, atol=1e-12)


def check_scores(folder, data, meta, cfg):
    frames = meta["frames"]
    shape = data["target"].shape
    sequence_index = {seq: np.array([row["sequence"] == seq for row in frames])[:, None] for seq in cfg["sequences"]}
    sequence_index["all_recordings"] = np.ones((shape[0], 1), dtype=bool)
    frame_index = {(row["sequence"], row["frame"]): i for i, row in enumerate(frames)}
    target = data["target"] / 5000.
    masks, proj = reconstruct(data, cfg)
    coverage = rows(folder / "coverage-quality.csv")
    per_frame = rows(folder / "per-frame.csv")
    model = rows(folder / "model-comparison.csv")
    copies = rows(folder / "copy-vs-projection.csv")
    group_cache = {(label, region): group(data, label, region, cfg) for label in ("held_measurement", "natural_zero")
                   for region in ("all", "under_2m", "2_to_4m", "4m_plus", "near_depth_edge", "near_hole", "interior")}
    for row in coverage + per_frame:
        label, arm, sequence = (row[key] for key in ("cohort", "candidate", "sequence"))
        pool = group_cache[label, row.get("region", "all")]
        if "frame" in row:
            frame = frame_index[sequence, int(row["frame"])]
            keep = np.arange(shape[0])[:, None] == frame
            assert row["block"] == str(frames[frame]["block"])
        else:
            keep = sequence_index[sequence]
        has = keep & pool & masks[arm]
        n = np.count_nonzero(keep & pool)
        m = np.count_nonzero(has)
        assert n == int(row["eligible"]) and m == int(row["accepted"])
        assert row["coverage"] == (str(m/n) if n else "")
        check_error(row, abs(proj[arm][has] - target[has]) if label == "held_measurement" else None, cfg)
    for row in model:
        l, g, s, arm, reference = (row[key] for key in ("cohort", "region", "sequence", "accepted_by", "evaluated_reference"))
        include = group_cache[l, g] & sequence_index[s]
        if arm != "unfiltered":
            include &= masks[arm]
        measured = {"target_sensor": target, "short_pair": proj["short_visible"], "wide_pair": proj["wide_visible"]}[reference][include]
        scores = np.abs(data["predictions"][include].astype(float) / measured[:, None] - 1.)
        first, second = scores.mean(axis=0)
        assert int(row["points"]) == len(measured)
        np.testing.assert_allclose([float(row[k]) for k in ("raw_absrel", "strict_absrel", "strict_change")],
                                   [first, second, second-first], rtol=0, atol=1e-12)
        # Distances use the primary numerator form to identify exact ties.
        exact = np.abs(data["predictions"][include].astype(float) - measured[:, None]) / measured[:, None]
        assert int(row["strict_better_pixels"]) == np.count_nonzero(exact[:, 1] < exact[:, 0])
        assert int(row["strict_worse_pixels"]) == np.count_nonzero(exact[:, 1] > exact[:, 0])
    paired = masks["copy"] & masks["short_past"] & masks["short_visible"]
    for row in copies:
        support = paired & group_cache["held_measurement", row["region"]] & sequence_index[row["sequence"]]
        arm = "copy" if row["candidate"] == "copy" else "short_past"
        assert int(row["points"]) == support.sum()
        check_error(row, abs(proj[arm][support] - target[support]), cfg)
    return len(coverage), len(per_frame), len(model), len(copies)


def verify(folder):
    root = read_json(folder / "run.json")
    cfg = read_json(SPEC)[STAGE]
    assert root["stage"] == STAGE and root["status"] == "completed"
    for file, sha in root["output_sha256"].items():
        assert digest(folder / Path(file).name) == sha
    meta = read_json(folder / "source-frames.json")
    frame_ids = {}
    for i, frame in enumerate(meta["frames"]):
        frame_ids[frame["sequence"], frame["frame"]] = i
        used = [source["depth_index"] for source in frame["sources"] if source is not None]
        assert len(used) == len(set(used)) and frame["target_depth_index"] not in used
        for k, source in enumerate(frame["sources"]):
            if source is not None:
                elapsed = source["time"] - frame["depth_time"]
                assert elapsed == source["offset_s"] and (elapsed < 0 if k % 2 == 0 else elapsed > 0)
                assert abs(abs(elapsed) - cfg["pair_offsets_s"][k//2]) <= cfg["pair_offset_slack_s"][k//2]
    with np.load(folder / "sampled-points.npz", allow_pickle=False) as packed:
        data = {name: packed[name] for name in packed.files}
    points, gap = 0, 0.
    with np.load(folder / "geometry-cases.npz", allow_pickle=False) as packed:
        for sequence in cfg["sequences"]:
            case = {name.split("__", 1)[1]: packed[name] for name in packed.files if name.startswith(sequence + "__")}
            i = frame_ids[sequence, int(case["frame"])]
            warp, seen = check_projection(case, data["uv"], cfg)
            x, y = data["uv"].T
            np.testing.assert_array_equal(case["target"][y, x], data["target"][i])
            np.testing.assert_array_equal(warp > 0, data["projected"][i] > 0)
            np.testing.assert_allclose(warp, data["projected"][i], rtol=0, atol=5e-6)
            np.testing.assert_array_equal(seen, data["visible"][i])
            gap = max(gap, float(np.abs(warp - data["projected"][i]).max()))
            points += warp.size
    assert len(frame_ids) == data["target"].shape[0] == 96
    results = read_json(folder / "result.json")
    counted = int(group(data, "held_measurement", "all", cfg).sum()), int((data["target"] == 0).sum())
    assert counted == (results["held_measurement_points"], results["natural_zero_points"])
    coverage, frames, models, pairs = check_scores(folder, data, meta, cfg)
    return dict(status="passed", run_sha256=digest(folder / "run.json"), output_hashes=len(root["output_sha256"]),
                synthetic_geometry_checks=synthetic(cfg), native_geometry_cases=len(cfg["sequences"]),
                checked_projection_slots=points, maximum_projection_difference_m=gap, coverage_rows=coverage,
                frame_rows=frames, matched_model_rows=models, copy_pair_rows=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
