"""Recount TUM path outcomes and independently reconstruct the reference projection."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from pilot_io import ROOT, dev_core, document
from tum_flow_chain import ARMS, GATES, STAGE
from tum_flow_filter import STAGE as FILTER
from tum_flow_rematch import STAGE as REMATCH, normalize_contrast
from tum_photometry_replay import OUT, STAGE as REPLAY, csv_rows, pair_key, sources_for
from tum_photometry_verify import validate_means
from tum_video_geometry import continuous


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def image_coords(points, intrinsic):
    out = points @ intrinsic.T
    return out[:, :2] / out[:, 2, None]


def image_inside(uv, h, w, margin):
    return ((uv >= margin) & (uv < np.array([w, h]) - margin)).all(axis=1)


def independent_reference(packet, track, i, j, cfg):
    sensor = packet["sensor"].astype(np.float32) / 5000.
    matrix, rotations, centers = (packet[key] for key in ("camera", "camera_to_world", "position"))
    known = np.isfinite(packet["sensor_times"])
    h, w = sensor.shape[-2:]
    start = track[:, :2]
    rz = track[:, 4]
    inverse = np.linalg.inv(matrix).T
    world = (np.column_stack((start, np.ones(len(start)))) @ inverse * rz[:, None]) @ rotations[i].T + centers[i]
    frames, labels = [start], [np.zeros(len(start), dtype=np.uint8)]
    absolute, relative = cfg["pair_depth_absolute_tolerance_m"], cfg["pair_depth_relative_tolerance"]
    for k in range(i + 1, j + 1):
        here = (world - centers[k]) @ rotations[k]
        uv = np.full_like(start, np.nan)
        positive = here[:, 2] > .05
        uv[positive] = image_coords(here[positive], matrix)
        visible = positive & image_inside(uv, h, w, 2)
        status = np.where(visible, 4 if known[k] else 3, 2).astype(np.uint8)
        if known[k]:
            ix = np.flatnonzero(visible)
            x, y = np.floor(uv[ix]).astype(int).T
            regular = continuous(sensor[k], cfg)
            ix = ix[regular[y, x] & regular[y + 1, x] & regular[y, x + 1] & regular[y + 1, x + 1]]
            z = map_coordinates(sensor[k].astype(float), uv[ix, ::-1].T, order=1, prefilter=False)
            new_world = ((np.column_stack((uv[ix], np.ones(len(ix)))) @ inverse) * z[:, None]) @ rotations[k].T + centers[k]
            back = (new_world - centers[i]) @ rotations[i]
            original_uv = image_coords(back, matrix)
            d = np.hypot(*(original_uv - start[ix]).T)
            threshold = np.maximum(absolute, relative * here[ix, 2])
            agrees = ((back[:, 2] > .05) & image_inside(original_uv, h, w, 1)
                      & (d <= cfg["backprojection_tolerance_px"])
                      & (abs(z - here[ix, 2]) <= threshold)
                      & (abs(back[:, 2] - rz[ix]) <= np.maximum(absolute, relative * rz[ix])))
            status[ix[agrees]] = 0
            status[ix[z < here[ix, 2] - threshold]] = 1
        frames.append(uv)
        labels.append(status)
    return np.stack(frames), np.stack(labels)


def independently_link(rgb, start, normalization=None):
    frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    if normalization is not None:
        frames = [normalize_contrast(frame, normalization) for frame in frames]
    h, w = frames[0].shape
    grid = np.stack(np.indices((h, w), dtype=np.float32)[::-1], axis=-1)
    path = [start]
    for a, b in zip(frames[:-1], frames[1:], strict=True):
        f = cv2.calcOpticalFlowFarneback(a, b, None, .5, 4, 21, 3, 7, 1.5, 0) + grid
        at = path[-1]
        valid = image_inside(at, h - 1, w - 1, 1)
        after = np.full_like(at, np.nan)
        for axis in (0, 1):
            after[valid, axis] = map_coordinates(f[..., axis].astype(float), at[valid, ::-1].T, order=1, prefilter=False)
        after[~image_inside(after, h - 1, w - 1, 1)] = np.nan
        path.append(after)
    return np.stack(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    delivery = OUT / f"tum-flow-chain-verification-{args.attempt:03d}.json"
    assert not delivery.exists()
    run = document(folder / "run.json")
    assert run["status"] == "completed"
    for key in ("input_sha256", "source_sha256", "output_sha256"):
        assert all(sha(ROOT / name) == v for name, v in run[key].items()), key
    cfg = document(folder / "source_snapshot/tum_flow_chain_spec.json")[STAGE]
    rematch = OUT / f"{REMATCH}-{cfg['rematch_attempt']:03d}"
    normalization = document(rematch / "source_snapshot/tum_flow_rematch_spec.json")[REMATCH]
    filtering = OUT / f"{FILTER}-{normalization['filter_attempt']:03d}"
    previous = document(filtering / "source_snapshot/tum_flow_filter_spec.json")[FILTER]
    replay = OUT / f"{REPLAY}-{previous['replay_attempt']:03d}"
    photo_cfg = document(replay / "source_snapshot/tum_photometry_spec.json")[REPLAY]
    truth, frames, _, rec = sources_for(photo_cfg)
    tol = photo_cfg["reference_pixel_tolerance"]
    cases = [r for r in document(replay / "plan.json") if r["lag"] == cfg["lag"]]
    saved = document(folder / "result.json")
    scored = csv_rows(folder / "pair-scores.csv")
    progression = csv_rows(folder / "path-progress.csv")
    validate_means(scored, saved["summary"], ("method", "domain"))
    validate_means(progression, saved["progress"], ("method", "offset"),
                   subset=lambda r: int(r["points"]) >= cfg["minimum_points_for_group_mean"])
    ledger = {(pair_key(r), r["method"], r["domain"]): r for r in scored}
    stage_rows = {(pair_key(r), r["method"], int(r["offset"])): r for r in progression}
    restarts = {(pair_key(r), r["method"]): r for r in csv_rows(folder / "restart-control.csv")}
    failures = {(pair_key(r), r["method"], r["first_gate_outcome"]): r for r in csv_rows(folder / "first-gate-failure.csv")}
    totals = defaultdict(int)
    restart_stats = defaultdict(lambda: defaultdict(list))
    checked_recordings = set()
    cv2.setNumThreads(2)
    with (np.load(truth / "tracks.npz", allow_pickle=False) as refs,
          np.load(folder / "paths.npz", allow_pickle=False) as saved_npz):
        for pair in cases:
            tag, i, j = pair_key(pair), pair["first"], pair["last"]
            with np.load(frames / f"{pair['clip']}.npz", allow_pickle=False) as packet:
                uv, status = independent_reference(packet, refs[tag], i, j, rec)
                if pair["sequence"] not in checked_recordings:
                    rgbs = packet["rgb"][i:j + 1]
                    for method, norm in (("adjacent", None), ("adjacent_normalized", normalization)):
                        replayed = independently_link(rgbs, uv[0], norm)
                        np.testing.assert_allclose(replayed, saved_npz[f"{tag}/{method}/positions"], rtol=0., atol=1e-9)
                        totals["path_samples_replayed"] += int(np.isfinite(replayed[..., 0]).sum())
                    checked_recordings.add(pair["sequence"])
            np.testing.assert_allclose(uv, saved_npz[f"{tag}/reference_uv"], rtol=0., atol=1e-10)
            np.testing.assert_array_equal(status, saved_npz[f"{tag}/visibility"])
            totals["reference_frame_points"] += status.size
            for code, name in enumerate(saved["reference_status_codes"]):
                totals[f"middle_{name}"] += int((status[1:-1] == code).sum())
            support = (status[1:-1] == 0).all(axis=0)
            nearer = (status[1:-1] == 1).any(axis=0)
            outside = (status[1:-1] == 2).any(axis=0)
            large = np.hypot(*(uv[-1] - uv[0]).T) >= cfg["large_motion_px"]
            areas = {"all_endpoints": np.ones(len(support), bool), "continuous_support": support,
                     "intermediate_nearer": nearer, "intermediate_outside": outside,
                     "uncertain_middle": ~(support | nearer | outside),
                     "large_motion": large, "large_motion_continuous_support": large & support}
            for name, mask in areas.items():
                totals[f"group_{name}"] += int(mask.sum())
            for method in ARMS:
                prefix = f"{tag}/{method}/"
                path, gates, long, one = (saved_npz[prefix + key] for key in ("positions", "step_gate", "full_cycle", "restart_error"))
                error = np.hypot(*(path[-1] - uv[-1]).T)
                valid = np.isfinite(error)
                hit = error <= tol
                passed = (gates == 0).all(axis=0)
                cycle = valid & (long[:, 0] < cfg["long_roundtrip_px"]) & (long[:, 1] == 1)
                names = ("points", "in_frame_paths", "correct", "step_gate_passed", "step_gate_correct", "step_gate_wrong",
                         "full_cycle_passed", "full_cycle_correct", "full_cycle_wrong")
                selectors = (np.ones(len(hit), bool), valid, hit, passed, passed & hit, passed & ~hit, cycle, cycle & hit, cycle & ~hit)
                for name, area in areas.items():
                    if not area.any():
                        continue
                    row = ledger[tag, method, name]
                    assert [int(row[k]) for k in names] == [int((s & area).sum()) for s in selectors]
                    totals["evaluation_rows"] += 1
                start_fail = [next((code for code in column if code), 0) for column in gates.T]
                for k, name in enumerate(GATES[:4]):
                    group = np.asarray(start_fail) == k
                    row = failures[tag, method, name]
                    assert int(row["points"]) == group.sum() and int(row["afterward_correct"]) == (group & hit).sum()
                walk = ([0, cfg["lag"]] if method == "direct" else
                        ([0, cfg["midpoint_offset"], cfg["lag"]] if method == "two_steps" else list(range(cfg["lag"] + 1))))
                for step, offset in enumerate(walk):
                    row = stage_rows[tag, method, offset]
                    err = np.hypot(*(path[step] - uv[offset]).T)
                    active = np.isfinite(err) & support
                    assert [int(row[k]) for k in ("points", "reached", "correct", "passed")] == [
                        int(support.sum()), int(active.sum()), int((active & (err <= tol)).sum()), int(((gates[:step] == 0).all(axis=0) & support).sum())]
                    totals["progress_rows"] += 1
                subset = support & valid & np.isfinite(one)
                row = restarts[tag, method]
                assert [int(row[k]) for k in ("points", "propagated_correct", "restarted_correct")] == [
                    int(subset.sum()), int((subset & hit).sum()), int((subset & (one <= tol)).sum())]
                if subset.sum() >= cfg["minimum_points_for_group_mean"]:
                    restart_stats[method][pair["sequence"]].append((fmean(error[subset]), fmean(one[subset]),
                        fmean(hit[subset]), fmean(one[subset] <= tol)))
    assert totals["evaluation_rows"] == len(scored) and totals["progress_rows"] == len(progression)
    recovery = {}
    for method, by_seq in restart_stats.items():
        sequence_means = [tuple(fmean(v) for v in zip(*rows, strict=True)) for rows in by_seq.values()]
        keys = ("propagated_mean_px", "last_step_restarted_mean_px", "propagated_correct_rate", "last_step_restarted_correct_rate")
        recovery[method] = dict(zip(keys, (fmean(x) for x in zip(*sequence_means, strict=True)), strict=True))
    dev_core.dump(delivery, dict(status="verified", counts=totals, recordings_replayed=len(checked_recordings),
                                 receipt_sha256=sha(folder / "run.json"), source_sha256=sha(Path(__file__)),
                                 restart_control=recovery))
    print(f"Verified {totals['evaluation_rows']} score rows and {totals['reference_frame_points']} reference frame/point positions.")


if __name__ == "__main__":
    main()
