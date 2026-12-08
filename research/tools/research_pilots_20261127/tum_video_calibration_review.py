"""Reassign the same two correction coefficient pairs and replay the TUM scores."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import calibration
from tum_video_calibration import CAMERAS, OUT, SPEC as MAIN_SPEC, STAGE as MAIN_STAGE, summarize


STAGE = "tum-video-calibration-review"
SPEC = Path(__file__).with_name("tum_video_calibration_review_spec.json")
ARMS = ("recorded", "swapped", "midpoint")


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def calibrated_views(depth, coordinates, scale, rules, model):
    # Interpolate only after applying the public calibration to each native corner.
    uv = (coordinates + .5) / np.diag(scale)[:2] - .5
    x, y = uv.T
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - ix, y - iy
    native = np.column_stack((depth[iy, ix], depth[iy, ix + 1], depth[iy + 1, ix], depth[iy + 1, ix + 1]))
    result = {}
    for arm, coefficients in rules.items():
        fixed = dict(model, kind="fixed", coefficients=coefficients, coefficient_shrink=1.)
        nw, ne, sw, se = calibration.apply(native, fixed, x=[]).T
        result[arm] = (1 - fy) * ((1 - fx) * nw + fx * ne) + fy * ((1 - fx) * sw + fx * se)
    return result


def robustness(main):
    scores = {}
    for region in ("all", "tight"):
        for lag, kind in ((1, "all"), (25, "push")):
            for camera in CAMERAS:
                subset = [r for r in main["change_summary"] if
                          (r["region"], r["lag"], r["kind"], r["camera"]) == (region, lag, kind, camera)]
                sources = list(subset[0]["by_recording"])
                cell = {}
                for excluded in sources:
                    cell[excluded] = {
                        row["method"]: {key: float(np.mean([value[key] for seq, value in row["by_recording"].items()
                                                            if seq != excluded]))
                                        for key in ("pose_mae_m", "sensor_mae_m")}
                        for row in subset
                    }
                scores[f"{camera}-{lag}-{kind}-{region}"] = cell
    return scores


def main():
    original_cfg = document(MAIN_SPEC)[MAIN_STAGE]
    cfg = document(SPEC)[STAGE]
    main_run = OUT / f"tum-video-calibration-{cfg['score_attempt']:03d}"
    rgbd = OUT / f"tum-video-inputs-{original_cfg['rgbd_attempt']:03d}"
    tracked = OUT / f"tum-video-truth-{original_cfg['track_attempt']:03d}"
    predictions = OUT / f"tum-video-calibration-inputs-{original_cfg['prediction_attempt']:03d}"
    roster = {r["clip"]: r for r in document(rgbd / "roster.json")}
    plan = document(FORMAL / "FROZEN_PLAN.json")
    model_entry = next(r for r in plan["methods"] if r["id"] == plan["primary_method"])
    model_path = ROOT / model_entry["source"]
    model = document(model_path)["model"]
    primary_files = [main_run / n for n in ("coefficients.csv", "pair-scores.csv", "result.json")]
    reference_files = [tracked / "tracks.npz", rgbd / "roster.json", model_path,
                       *(predictions / f"{name}.npz" for name in roster)]
    sources = [main_run / "run.json", *primary_files, *reference_files]
    dependencies = [MAIN_SPEC, *[Path(sys.modules[n].__file__) for n in ("calibration_models", "tum_video_calibration")]]
    rows = []
    maximum_error = 0.
    with run(STAGE, Path(__file__), sources, dependencies, SPEC) as (folder, cfg):
        checked = document(folder / "run.json")["input_sha256"]
        primary = document(main_run / "run.json")
        assert primary["status"] == "completed"
        for path in primary_files:
            key = path.relative_to(ROOT).as_posix()
            assert checked[key] == primary["output_sha256"][key]
        for path in reference_files:
            key = path.relative_to(ROOT).as_posix()
            assert checked[key] == primary["input_sha256"][key]
        records = {(r["clip"], r["camera"], int(r["frame"])): np.array([float(r["per_frame_near"]), float(r["per_frame_far"])])
                   for r in read(main_run / "coefficients.csv")}
        recorded = {(r["clip"], int(r["first"]), int(r["last"]), r["camera"], r["region"]): r
                    for r in read(main_run / "pair-scores.csv") if r["method"] == "per_frame"}
        used = set()
        by_clip = defaultdict(list)
        with np.load(tracked / "tracks.npz", allow_pickle=False) as store:
            for key in store.files:
                clip, pair = key.split("__")
                first, last = map(int, pair.split("-"))
                by_clip[clip].append((first, last, store[key]))
        for clip, entries in by_clip.items():
            meta = {key: roster[clip][key] for key in ("clip", "sequence", "kind")}
            with np.load(predictions / f"{clip}.npz", allow_pickle=False) as packet:
                scale = packet["native_to_track"]
                for camera in CAMERAS:
                    depth = packet[camera]
                    for first, last, tracks in entries:
                        c0, c1 = records[clip, camera, first], records[clip, camera, last]
                        mid = (c0 + c1) / 2
                        a = calibrated_views(depth[first], tracks[:, :2], scale, dict(zip(ARMS, (c0, c1, mid))), model)
                        b = calibrated_views(depth[last], tracks[:, 2:4], scale, dict(zip(ARMS, (c1, c0, mid))), model)
                        first_z, pose_z, measured_z, error_px = tracks[:, 4:8].T
                        pose, measured = pose_z - first_z, measured_z - first_z
                        strict = ((abs(pose_z - measured_z) <= original_cfg["tight_sensor_pose_gap_m"])
                                  & (error_px <= original_cfg["tight_roundtrip_px"]))
                        for region, support in (("all", np.ones(len(pose), dtype=bool)), ("tight", strict)):
                            idx = clip, first, last, camera, region
                            if idx not in recorded:
                                assert support.sum() < 30
                                continue
                            before = recorded[idx]
                            used.add(idx)
                            assert int(before["points"]) == support.sum()
                            for arm in ARMS:
                                delta = b[arm][support] - a[arm][support]
                                field = dict(pose_mae_m=np.mean(abs(delta - pose[support])),
                                             sensor_mae_m=np.mean(abs(delta - measured[support])))
                                if arm == "recorded":
                                    error = max(abs(value - float(before[key])) for key, value in field.items())
                                    maximum_error = max(maximum_error, error)
                                rows.append(dict(**meta, first=first, last=last, lag=last - first, camera=camera,
                                                 region=region, arm=arm, points=int(support.sum()), **field))
        assert used == set(recorded) and maximum_error < 1e-10
        combined = [*rows, *(dict(row, kind="all") for row in rows)]
        summary = summarize(combined, ("camera", "lag", "kind", "region", "arm"), ("pose_mae_m", "sensor_mae_m"))
        dev_core.csvout(folder / "time-assignment.csv", rows)
        dev_core.dump(folder / "result.json", dict(replayed_scores=len(used), max_replay_error_m=maximum_error,
                      time_assignment=summary, scope=cfg["protocol"],
                      leave_one_recording_out=robustness(document(main_run / "result.json"))))


if __name__ == "__main__":
    main()
