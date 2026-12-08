"""Independently replay the fixed-track photometry measurements from their saved arrays."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from pilot_io import ROOT, dev_core, document
from protocol import array_digest
from tum_photometry_replay import MODELS, OUT, STAGE as REPLAY, csv_rows, pair_key, sources_for


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interpolated(depth, uv):
    return map_coordinates(depth.astype(np.float64), uv[:, ::-1].T, order=1, mode="nearest", prefilter=False)


def check_fields(row, values):
    assert all(abs(float(row[name]) - expected) <= 1e-12 for name, expected in values.items()), (row, values)


def validate_means(rows, groups, keys, subset=lambda r: True):
    for row in groups:
        cases = [r for r in rows if subset(r) and all(str(row[k]) == r[k] for k in keys)
                 and (row["kind"] == "all" or r["kind"] == row["kind"])]
        assert len(cases) == row["pairs"] and sum(int(r["points"]) for r in cases) == row["points"]
        for metric, value in row["metrics"].items():
            by_recording = defaultdict(lambda: defaultdict(list))
            for r in cases:
                if r.get(metric):
                    by_recording[r["sequence"]][r["clip"]].append(float(r[metric]))
            verified = {name: fmean(fmean(v) for v in clips.values()) for name, clips in by_recording.items()}
            assert verified.keys() == value["by_recording"].keys()
            assert all(abs(v - value["by_recording"][name]) <= 1e-12 for name, v in verified.items())
            assert abs(fmean(verified.values()) - value["mean"]) <= 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    arg = parser.parse_args()
    scores = OUT / f"tum-photometry-scores-{arg.attempt:03d}"
    cfg = document(scores / "source_snapshot/tum_photometry_spec.json")
    repeat = cfg["tum-photometry-scores"]["replay_attempt"]
    replay = OUT / f"{REPLAY}-{repeat:03d}"
    for directory in (scores, replay):
        receipt = document(directory / "run.json")
        assert receipt["status"] == "completed"
        for key in ("input_sha256", "source_sha256", "output_sha256"):
            assert all(sha(ROOT / name) == v for name, v in receipt[key].items())
    cfg = cfg[REPLAY]
    truth, inputs, models, _ = sources_for(cfg)
    flow_rows = csv_rows(scores / "flow-by-pair.csv")
    motion_rows = csv_rows(scores / "motion-by-pair.csv")
    meta = document(scores / "result.json")
    for observed, count in ((flow_rows, meta["flow_rows"]), (motion_rows, meta["motion_rows"])):
        assert len(observed) == count
    validate_means(flow_rows, meta["flow"], ("lag", "condition", "domain"))
    fields = ("size", "lag", "condition", "model", "domain")
    validate_means(motion_rows, meta["motion"], fields)
    validate_means(motion_rows, meta["matched_input_size_comparison"], fields, subset=lambda r: r["in_size_comparison"] == "True")
    plan = document(replay / "plan.json")
    historic = csv_rows(truth / "pair-support.csv")
    all_conditions = cfg["conditions"]
    unique = set()
    bound_edits = {(r["pair"], r["condition"]): r for r in csv_rows(replay / "replays.csv") if r["model"] == "input"}
    fit = {(r["clip"], int(r["input_size"]), r["model"]): float(r["gain"]) for r in csv_rows(truth / "calibration.csv")}
    cases = defaultdict(list)
    for pair in plan:
        key = pair["clip"], pair["lag"]
        assert key not in unique
        unique.add(key)
        candidates = [int(r["first"]) for r in historic if r["clip"] == pair["clip"] and r["status"] == "scored" and int(r["lag"]) == pair["lag"]]
        assert pair["first"] == min(candidates)
        cases[pair["clip"]].append(pair)
    assert len(unique) == len(cases) * len(cfg["lags"])
    flow_cases = {(pair_key(r | {"first": int(r["first"]), "last": int(r["last"])}), r["condition"]): r
                  for r in flow_rows if r["domain"] == "geometry"}
    depth_cases = {(r["clip"], int(r["first"]), int(r["last"]), int(r["size"]), r["model"], r["condition"], r["domain"]): r
                   for r in motion_rows if r["domain"] in ("geometry", "common_in_bounds")}
    checks = defaultdict(int)
    maxima = []
    with np.load(truth / "tracks.npz", allow_pickle=False) as refs, np.load(replay / "flow-samples.npz", allow_pickle=False) as flow:
        for clip, clip_plan in cases.items():
            with (np.load(inputs / f"{clip}.npz", allow_pickle=False) as original,
                  np.load(models / f"{clip}.npz", allow_pickle=False) as baseline,
                  np.load(replay / f"{clip}.npz", allow_pickle=False) as replays):
                frames = original["rgb"]
                cache = {k: baseline[k] for k in baseline.files}
                for pair in clip_plan:
                    i, j = pair["first"], pair["last"]
                    tag = pair_key(pair)
                    geom = refs[tag]
                    x, y = geom[:, :2].astype(int).T
                    target = geom[:, 2:4]
                    clean = flow[tag + "/original"]
                    np.testing.assert_array_equal(clean[:, :2], geom[:, 8:10])
                    checks["baseline_flow_points"] += len(geom)
                    grey = cv2.cvtColor(frames[j], cv2.COLOR_RGB2GRAY).astype(np.float64)
                    for condition, recipe in all_conditions.items():
                        gain = recipe["gain"]
                        if "left_gain" in recipe:
                            gain = np.linspace(recipe["left_gain"], gain, frames.shape[2])[None, :, None]
                        floating = frames[j].astype(np.float64) * gain + recipe["offset"] * 255
                        image = np.round(np.minimum(255, np.maximum(0, floating))).astype(np.uint8)
                        dose = bound_edits[tag, condition]
                        assert dose["edited_rgb_sha256"] == array_digest(image)
                        assert abs(((floating > 255) | (floating < 0)).any(axis=-1).mean() - float(dose["clipped_pixel_share"])) <= 1e-12
                        assert abs(np.mean(abs(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) - grey)) - float(dose["gray_mae"])) <= 1e-12
                        changed = flow[tag + "/" + condition]
                        measurements = {}
                        for prefix, rows in (("original", clean), ("edit", changed)):
                            error = np.hypot(*(rows[:, :2] - target).T)
                            close = (rows[:, 4] == 1) & (error <= cfg["reference_pixel_tolerance"])
                            cycle = (rows[:, 4] == 1) & (rows[:, 2] < 1.5)
                            keep = cycle & (rows[:, 3] < 20)
                            fields = (close, close & cycle, close & keep, ~close & keep)
                            measurements.update({prefix + "_" + label: np.count_nonzero(mask) / len(mask)
                                                 for label, mask in zip(("raw_close", "cycle_close", "kept_close", "kept_wrong"), fields, strict=True)})
                        check_fields(flow_cases[tag, condition], measurements)
                        checks["geometry_flow_rows"] += 1
                        jointly_in = (clean[:, 4] == 1) & (changed[:, 4] == 1)
                        actual = 1. / geom[:, 5] - 1. / geom[:, 4]
                        sensor = 1. / geom[:, 6] - 1. / geom[:, 4]
                        for text_size, selected in pair["conditions_by_size"].items():
                            if condition not in selected:
                                continue
                            size = int(text_size)
                            mono, v_first, v_last = replays[f"{tag}/{size}/{condition}"]
                            for model in MODELS:
                                arrays = cache[f"{size}_{model}"]
                                gain = fit[clip, size, model]
                                begin = gain * arrays[i, y, x].astype(np.float64)
                                updated_start = begin if model == "DAv2" else gain * v_first[y, x].astype(np.float64)
                                end = mono if model == "DAv2" else v_last
                                base_delta = gain * interpolated(arrays[j], target) - begin
                                new_delta = gain * interpolated(end, target) - updated_start
                                key = (clip, i, j, size, model, condition)
                                raw_errors = dict(geom_original=fmean(abs(base_delta - actual)), geom_edit=fmean(abs(new_delta - actual)),
                                                  sensor_original=fmean(abs(base_delta - sensor)), sensor_edit=fmean(abs(new_delta - sensor)),
                                                  initial_depth_drift=fmean(abs(updated_start - begin)))
                                row = depth_cases[(*key, "geometry")]
                                check_fields(row, raw_errors)
                                maxima.extend(abs(float(row[k]) - v) for k, v in raw_errors.items())
                                checks["geometry_depth_rows"] += 1
                                if (*key, "common_in_bounds") not in depth_cases:
                                    continue
                                row = depth_cases[(*key, "common_in_bounds")]
                                assert int(row["points"]) == jointly_in.sum()
                                uv = clean[jointly_in, :2], changed[jointly_in, :2]
                                before = [gain * interpolated(arrays[j], p) - begin[jointly_in] for p in uv]
                                after = [gain * interpolated(end, p) - updated_start[jointly_in] for p in uv]
                                e00, e10, e01, e11 = [fmean(abs(a - actual[jointly_in])) for a in (*before, *after)]
                                check_fields(row, dict(flow_baseline=e00, flow_only=e10, depth_only=e01, both=e11,
                                                       flow_effect=((e10 - e00) + (e11 - e01)) / 2,
                                                       depth_effect=((e01 - e00) + (e11 - e10)) / 2,
                                                       interaction=e11 - e10 - e01 + e00))
                                checks["factorial_depth_rows"] += 1
    assert checks["geometry_flow_rows"] == len(flow_cases) == len(bound_edits)
    assert checks["geometry_depth_rows"] + checks["factorial_depth_rows"] == len(depth_cases)
    output = OUT / f"tum-photometry-verification-{arg.attempt:03d}.json"
    assert not output.exists()
    dev_core.dump(output, dict(status="verified", **checks, flow_summary_rows=len(meta["flow"]), motion_summary_rows=len(meta["motion"]),
                  sensitivity_summary_rows=len(meta["matched_input_size_comparison"]), max_geometry_metric_difference=max(maxima),
                  scored_sha256=sha(scores / "run.json"), predictions_sha256=sha(replay / "run.json"), verify_source_sha256=sha(Path(__file__))))
    print(f"Verified {dict(checks)}, the edit digests, and all summary rows.")


if __name__ == "__main__":
    main()
