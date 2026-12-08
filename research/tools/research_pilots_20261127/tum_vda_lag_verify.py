"""Verify distinct coding calls, repeated reference sets, and lag-study scores."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.ndimage import map_coordinates

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from tum_vda_lag import ARMS, EFFECTS, FIELDS, RULES, STAGE, pair_key
from tum_vda_neighbor_scores import anchors_at_start
from tum_vda_short import OUT, upstream


def check_numbers(known, saved, tolerance=1e-11):
    np.testing.assert_allclose(known, saved, atol=tolerance, rtol=0.)


def summary_checks(result, ledger):
    groups = defaultdict(list)
    for row in ledger:
        k = int(row["input_size"]), int(row["lag"]), row["kind"], row["calibration"], row["domain"]
        groups[(*k, "all")].append(row)
        groups[(*k, row["start_group"])].append(row)

    def average(records, key):
        per_clip = defaultdict(list)
        for record in records:
            per_clip[record["sequence"], record["clip"]].append(float(record[key]))
        per_recording = defaultdict(list)
        for (sequence, _), values in per_clip.items():
            per_recording[sequence].append(fmean(values))
        return {sequence: fmean(values) for sequence, values in per_recording.items()}

    for logged in result["quality"]:
        k = tuple(logged[s] for s in ("input_size", "lag", "kind", "calibration", "domain", "starts"))
        entries = groups.pop(k)
        controls = {}
        for arm, record in logged["means"].items():
            candidates = [r for r in entries if r["arm"] == arm]
            assert len(candidates) == logged["pairs"]
            assert sum(int(r["points"]) for r in candidates) == logged["points"]
            assert len({r["clip"] for r in candidates}) == logged["clips"]
            assert len({r["sequence"] for r in candidates}) == logged["recordings"]
            for field in FIELDS:
                aggregated = average(candidates, field)
                check_numbers(fmean(aggregated.values()), record[field])
                if field == "physical_error":
                    assert aggregated.keys() == record["error_by_recording"].keys()
                    check_numbers(list(aggregated.values()), [record["error_by_recording"][s] for s in aggregated])
            for field in ("correct_direction_points", "known_points"):
                assert sum(int(r[field]) for r in candidates) == record[field]
            controls[arm] = {r["pair"]: r for r in candidates}
        for effect, (candidate, control) in EFFECTS.items():
            comp = logged["effects"][effect]
            pairs = controls[candidate]
            assert pairs.keys() == controls[control].keys()
            diffs = [dict(**r, delta=float(r["physical_error"]) - float(controls[control][key]["physical_error"]))
                     for key, r in pairs.items()]
            aggregated = average(diffs, "delta")
            check_numbers(fmean(aggregated.values()), comp["mean"])
            assert set(aggregated) == set(comp["by_recording"])
            check_numbers(list(aggregated.values()), [comp["by_recording"][s] for s in aggregated])
            assert comp["pairs_improved"] == sum(r["delta"] < -1e-12 for r in diffs)
            assert comp["pairs_worsened"] == sum(r["delta"] > 1e-12 for r in diffs)
    assert not groups


def rescore(pair, points, reads, scale, mask, truth, measured, known, row):
    assert int(row["points"]) == int(mask.sum()) and pair["start_group"] == row["start_group"]
    chosen = known & mask
    delta = (reads[:, 1] - reads[:, 0]) * scale
    got, a, b = delta[mask], truth[mask], measured[mask]
    checks = dict(physical_error=fmean(abs(got - a)), sensor_error=fmean(abs(got - b)), frozen_error=fmean(abs(a)),
                  zero_sensor_error=fmean(abs(b)), signed_prediction=fmean(got), pose_signed_motion=fmean(a), mean_predicted_motion=fmean(abs(got)))
    check_numbers([float(row[k]) for k in FIELDS], [checks[k] for k in FIELDS])
    check_numbers(float(row["scale"]), scale)
    assert int(row["known_points"]) == chosen.sum()
    assert int(row["correct_direction_points"]) == (delta[chosen] * truth[chosen] > 0.).sum()
    assert len(points) == len(reads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    delivery = folder.with_name(f"{STAGE}-verification-{args.attempt:03d}.json")
    assert not delivery.exists()
    receipt = check_receipt(folder)
    for name in ("input_sha256", "source_sha256"):
        assert receipt[name] == fingerprints([ROOT / item for item in receipt[name]])
    settings = document(folder / "source_snapshot/tum_vda_lag_spec.json")[STAGE]
    short = OUT / f"tum-vda-short-{settings['short_attempt']:03d}"
    previous = document(short / "source_snapshot/tum_vda_short_spec.json")["tum-vda-short"]
    _, neighbor_spec, truth, truth_spec, inputs = upstream(previous)
    geometry = document(truth_spec)["tum-video-truth"]
    old = OUT / f"tum-video-models-{geometry['model_attempt']:03d}"
    comparison = document(neighbor_spec)["tum-vda-neighbor-scores"]
    quantile = comparison["initial_range_quantiles"]
    plan = document(folder / "plan.json")
    ledger = rows(folder / "pair-scores.csv")
    timing = rows(folder / "runtime.csv")
    summary = document(folder / "result.json")
    values = {pair_key(r): r for r in rows(truth / "pair-support.csv") if r["status"] == "scored"}
    assert len(plan) == summary["pairs"] == len(values) and {pair_key(r) for r in plan} == values.keys()
    slots = {(r["pair"], int(r["input_size"]), int(r["pos0"]), int(r["pos1"])): r for r in timing}
    assert len(slots) == len(timing) == summary["inference_calls"]
    metric = {(r["pair"], int(r["input_size"]), r["arm"], r["calibration"], r["domain"]): r for r in ledger}
    assert len(metric) == len(ledger)
    prefixes = {(r["clip"], int(r["input_size"])): float(r["gain"]) for r in rows(truth / "calibration.csv") if r["model"] == "VDA"}
    by_clip = defaultdict(list)
    counts = Counter()
    for pair in plan:
        by_clip[pair["clip"]].append(pair)
    minimum = geometry["minimum_points_per_pair"]
    with np.load(truth / "tracks.npz", allow_pickle=False) as tracks:
        for clip, cases in by_clip.items():
            data = {pair_key(pair): tracks[pair_key(pair)] for pair in cases}
            cohorts = defaultdict(dict)
            for pair in cases:
                if pair["lag"] in settings["new_lags"]:
                    cohorts[pair["first"]][pair["lag"]] = {tuple(pt[:2]) for pt in data[pair_key(pair)]}
            shared = {start: set.intersection(*points.values()) for start, points in cohorts.items()
                      if set(points) == set(settings["new_lags"])}
            for selected in shared.values():
                if len(selected) >= minimum:
                    counts["shared_clip_starts"] += 1
                    counts["shared_start_points"] += len(selected)
            filename = f"{clip}.npz"
            with (np.load(inputs / filename, allow_pickle=False) as packet,
                  np.load(folder / filename, allow_pickle=False) as archive, np.load(old / filename, allow_pickle=False) as full):
                anchors = {i: anchors_at_start({"first": i}, packet, geometry) for i in {r["first"] for r in cases}}
                full_maps = {size: full[f"{size}_VDA"] for size in settings["input_sizes"]}
                for pair in cases:
                    tag = pair_key(pair)
                    i, j, lag = (pair[k] for k in ("first", "last", "lag"))
                    frozen = values[tag]
                    assert frozen["sequence"] == pair["sequence"] and frozen["kind"] == pair["kind"]
                    assert int(frozen["checked_points"]) == pair["points"] and j - i == lag
                    points = data[tag]
                    counts["point_pairs"] += len(points)
                    xy, reverse = points[:, :2].astype(int), points[:, 2:4][:, ::-1]
                    z0, z1, sensed = points[:, 4:7].T
                    pose, sensor = 1 / z1 - 1 / z0, 1 / sensed - 1 / z0
                    real = (abs(pose) >= geometry["minimum_direction_signal_per_m"]) & (pose * sensor > 0.)
                    masks = dict(geometry=np.ones(len(points), bool), tight=(abs(z1 - sensed) <= comparison["tight_sensor_pose_gap_m"])
                                 & (points[:, 7] <= comparison["tight_roundtrip_px"]))
                    if lag in settings["new_lags"] and i in shared:
                        masks["shared_starts_and_points"] = np.array([tuple(uv) in shared[i] for uv in xy])
                    a, anchor_inverse = anchors[i]
                    lo, hi = np.quantile(anchor_inverse, quantile)
                    goal_span = hi - lo
                    use = ((0, 1), (i, i + 1), (0, lag), (i, j))
                    assert {arm: list(code) for arm, code in zip(RULES, use, strict=True)} == pair["codes"]
                    for size in settings["input_sizes"]:
                        for first, last in set(use):
                            runtime = slots.pop((tag, size, first, last))
                            assert runtime["frames"] == "2" and float(runtime["forward_ms"]) > 0
                            assert int(runtime["allocated_peak_bytes"]) >= int(runtime["model_resident_bytes"]) + int(runtime["input_bytes"])
                        duplicate = {}
                        for arm in ARMS:
                            key = f"{size}/{i}-{j}/{arm}"
                            reads, given = (archive[f"{key}/{suffix}"] for suffix in ("reads", "anchors"))
                            assert np.isfinite(reads).all() and np.isfinite(given).all() and len(given) == len(a)
                            if arm == "full32":
                                x, y = xy.T
                                ax, ay = a.T
                                before, after = full_maps[size][[i, j]]
                                check_numbers(reads[:, 0], before[y, x])
                                check_numbers(reads[:, 1], map_coordinates(after.astype(float), reverse.T, order=1, prefilter=False))
                                np.testing.assert_array_equal(given, before[ay, ax])
                            else:
                                code = tuple(pair["codes"][arm])
                                if code in duplicate:
                                    old_reads, old_anchors = duplicate[code]
                                    np.testing.assert_array_equal(old_reads, reads)
                                    np.testing.assert_array_equal(old_anchors, given)
                                    counts["equivalent_encoding_pairs"] += 1
                                duplicate[code] = reads, given
                            lo, hi = np.quantile(given, quantile)
                            scale = goal_span / (hi - lo)
                            for name, gain in (("frozen_prefix", prefixes[clip, size]), ("same_start_frame", scale)):
                                for domain, mask in masks.items():
                                    if mask.sum() >= minimum:
                                        row = metric.pop((tag, size, arm, name, domain))
                                        rescore(pair, points, reads, gain, mask, pose, sensor, real, row)
                                        counts["score_rows"] += 1
    assert not slots and not metric
    assert counts["score_rows"] == summary["score_rows"]
    assert counts["point_pairs"] == summary["point_pairs"]
    summary_checks(summary, ledger)
    for entry in summary["timing"]:
        samples = [r for r in timing if int(r["input_size"]) == entry["size"]]
        check_numbers(entry["median_forward_ms"], np.median([float(r["forward_ms"]) for r in samples]))
        check_numbers(entry["maximum_allocated_mib"], max(int(r["allocated_peak_bytes"]) for r in samples) / 2**20)
    counts.update(timing_rows=len(timing), summary_groups=len(summary["quality"]))
    dev_core.dump(delivery, dict(status="verified", counts=counts, receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                                 verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(ledger)} scores, {len(timing)} actual calls, and {counts['shared_clip_starts']} shared starts.")


if __name__ == "__main__":
    main()
