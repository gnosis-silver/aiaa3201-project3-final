"""Independently rescore the short-window and temporal-encoding experiments."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.ndimage import map_coordinates

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints
from tum_vda_neighbor_scores import anchors_at_start
from tum_vda_short import ARMS, OUT, PAST, STAGE as REPLAY, upstream
from tum_vda_short_positions import STAGE as POSITIONS
from tum_vda_short_scores import METRICS, STAGE as SCORES


def accepted(stage):
    receipt = check_receipt(stage)
    for key in ("input_sha256", "source_sha256"):
        assert fingerprints([ROOT / name for name in receipt[key]]) == receipt[key]
    return dev_core.legacy.sha(stage / "run.json")


def approx(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-11)


def check_runtime(replay, score, plan):
    data = rows(replay / "runtime.csv")
    lookup = {(r["clip"], r["arm"], int(r["size"])): r for r in data}
    assert len(lookup) == len(data) == len(plan) * len(ARMS) * 2 + 2
    for spec in plan:
        for n in (2, 8, 32):
            order = spec["orders"][f"real_{n}"]
            selected = list(range(32)) if n == 32 else [6 + (25 * j + (n - 1) // 2) // (n - 1) for j in range(n)]
            assert order["source_frames"] == selected and order["encoding_positions"] == list(range(n))
            assert [selected[i] for i in order["target_slots"]] == [6, 31]
            if n < 32:
                assert spec["orders"][f"real_{n}_original_positions"] == {**order, "encoding_positions": selected}
        for arm in ARMS:
            for size in (280, 518):
                r = lookup[spec["clip"], arm, size]
                count = len(spec["orders"][arm]["source_frames"])
                assert int(r["frames"]) == count and min(int(r["input_height"]), int(r["input_width"])) == size
                assert int(r["input_bytes"]) == count * 3 * 4 * int(r["input_height"]) * int(r["input_width"])
                assert int(r["reserved_peak_bytes"]) >= int(r["allocated_peak_bytes"]) >= int(r["model_resident_bytes"]) + int(r["input_bytes"])
                assert float(r["forward_ms"]) > 0.
    for group in score["runtime"]:
        selected = [r for r in data if r["arm"] == group["arm"] and int(r["size"]) == group["size"]]
        time, memory = ([float(r[k]) for r in selected] for k in ("forward_ms", "allocated_peak_bytes"))
        assert len(selected) == group["calls"]
        approx((np.median(time), np.median(memory) / 2**20, max(memory) / 2**20, min(time), max(time)),
               [group[n] for n in ("median_forward_ms", "peak_allocated_median_mib", "peak_allocated_max_mib", "forward_min_ms", "forward_max_ms")])
        approx(np.quantile(time, (.1, .9)), group["forward_q10_q90_ms"])
    replayed = rows(replay / "replay-checks.csv")
    assert len(replayed) == 42 and all(float(r["maximum_error"]) <= 1e-6 for r in replayed)
    return len(data), len(replayed)


def reconstruct_rows(raw, anchors, actual, observed, partitions, z0, settings, old_gain, intrinsic_range, cfg, lookup):
    gain = (old_gain, intrinsic_range / np.diff(np.quantile(anchors, cfg["initial_range_quantiles"]))[0])
    verified = 0
    for name, scale in zip(("frozen_prefix", "same_start_frame"), gain, strict=True):
        for domain, select in partitions.items():
            row = lookup.get((name, domain))
            if select.sum() < settings["minimum_points_per_pair"]:
                assert row is None
                continue
            assert row is not None and select.sum() == int(row["points"])
            p, a, m = raw[select] * scale, actual[select], observed[select]
            check = {"physical_error": np.mean(np.abs(p - a)), "sensor_error": np.mean(np.abs(p - m)),
                     "signed_prediction": p.mean(), "pose_signed_motion": a.mean(), "frozen_error": np.mean(abs(a))}
            correct = float(p.mean() * a.mean()) > 0.
            assert row["correct_mean_direction"] == str(correct)
            if "near_far_prediction_change" in row:
                order = np.argsort(z0[select], kind="stable")
                count = int(len(order) * settings["near_far_quantile"])
                def gap(values):
                    return values[order[:count]].mean() - values[order[-count:]].mean()

                pg, tg = gap(p), gap(a)
                check.update(near_far_pose_change=tg, near_far_prediction_change=pg, near_far_change_error=abs(pg - tg))
                strong = (abs(a) >= settings["minimum_direction_signal_per_m"]) & (a * m > 0.)
                assert int(row["known_direction_points"]) == strong.sum() and int(row["correct_direction_points"]) == (strong & (p * a > 0)).sum()
            if "gain" in row:
                check["gain"] = scale
            for field, value in check.items():
                approx(float(row[field]), value)
            verified += 1
    return verified


def clip_index(ledger, supplementary=False):
    output = defaultdict(dict)
    for row in ledger:
        variant = (int(row["frames"]), row["mode"]) if supplementary else (row["arm"],)
        key = (row["clip"], int(row["input_size"]), *variant)
        sub = row["calibration"], row["domain"]
        assert sub not in output[key]
        output[key][sub] = row
    return output


def verify_summary(result, ledger, auxiliary):
    groups = defaultdict(list)
    for row in ledger:
        key = (int(row["input_size"]), row["kind"], row["calibration"], row["domain"], row["arm"])
        groups[key].append(row)
    def recording_avg(members, key):
        output = defaultdict(list)
        for member in members:
            output[member["sequence"]].append(float(member[key]))
        return fmean(fmean(x) for x in output.values())

    main = {}
    for row in result["quality"]:
        key = tuple(row[k] for k in ("input_size", "kind", "calibration", "domain"))
        main[key] = row
        for arm, scores in row["methods"].items():
            records = groups.pop((*key, arm))
            assert len(records) == row["clips"] and sum(int(r["points"]) for r in records) == row["points"]
            assert scores["clips_correct_direction"] == sum(r["correct_mean_direction"] == "True" for r in records)
            for name in METRICS:
                approx(scores["means"][name], recording_avg(records, name))
    assert not groups
    for row in auxiliary[0]["summary"]:
        common = tuple(row[k] for k in ("size", "kind", "calibration", "domain"))
        n = row["frames"]
        for mode, record in row["arms"].items():
            if mode in ("default", "original"):
                arm = f"real_{n}" + ("_original_positions" if mode == "original" else "")
                source = main[common]["methods"][arm]["means"]
                for key in ("physical_error", "sensor_error", "signed_prediction"):
                    approx(source[key], record[key])
            else:
                matches = [r for r in auxiliary[1] if (int(r["input_size"]), r["kind"], r["calibration"], r["domain"], int(r["frames"]), r["mode"]) == (*common, n, mode)]
                assert len(matches) == row["clips"]
                for key in ("physical_error", "sensor_error", "signed_prediction"):
                    approx(record[key], recording_avg(matches, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=int, required=True)
    parser.add_argument("--scores", type=int, required=True)
    parser.add_argument("--positions", type=int, required=True)
    args = parser.parse_args()
    replay = OUT / f"{REPLAY}-{args.replay:03d}"
    score = OUT / f"{SCORES}-{args.scores:03d}"
    positions = OUT / f"{POSITIONS}-{args.positions:03d}"
    delivery = OUT / f"tum-vda-short-verification-{args.replay:03d}-{args.scores:03d}-{args.positions:03d}.json"
    assert not delivery.exists()
    receipts = {stage.name: accepted(stage) for stage in (replay, score, positions)}
    base = document(replay / "source_snapshot/tum_vda_short_spec.json")[REPLAY]
    old, neighbor_spec, truth, truth_spec, rgbd = upstream(base)
    geometry = document(truth_spec)["tum-video-truth"]
    cfg = document(neighbor_spec)["tum-vda-neighbor-scores"]
    plan = document(replay / "plan.json")
    overview = document(score / "result.json")
    runtime_count, original_count = check_runtime(replay, overview, plan)
    ledger, details = rows(score / "motion-by-clip.csv"), rows(positions / "scores.csv")
    aux = document(positions / "result.json"), details
    verify_summary(overview, ledger, aux)
    main, intervention = clip_index(ledger), clip_index(details, supplementary=True)
    changed = document(positions / "positions.json")
    orderings = {(r["clip"], r["input_size"], r["frames"], r["mode"]): r for r in changed}
    assert len(changed) == len(orderings) == aux[0]["inference_calls"]
    prefix_gain = {(r["clip"], int(r["input_size"])): float(r["gain"]) for r in rows(truth / "calibration.csv") if r["model"] == "VDA"}
    counts = Counter()
    with (np.load(truth / "tracks.npz", allow_pickle=False) as tracks,
          np.load(positions / "point-reads.npz", allow_pickle=False) as point_reads):
        for item in plan:
            clip = item["clip"]
            filename = f"{clip}.npz"
            points = tracks[f"{clip}__6-31"]
            x, y = points[:, :2].astype(int).T
            with np.load(rgbd / filename, allow_pickle=False) as source:
                anchor, inv = anchors_at_start(item, source, geometry)
            ax, ay = anchor.T
            reference_span = np.diff(np.quantile(inv, cfg["initial_range_quantiles"]))[0]
            u0, pose, sensor = [1. / points[:, i] for i in (4, 5, 6)]
            mask = {"geometry": np.ones(len(points), bool),
                    "tight": (np.abs(points[:, 5] - points[:, 6]) <= cfg["tight_sensor_pose_gap_m"]) & (points[:, 7] <= cfg["tight_roundtrip_px"])}
            common = (pose - u0, sensor - u0, mask, points[:, 4], geometry)
            with (np.load(replay / filename, allow_pickle=False) as results, np.load(old / filename, allow_pickle=False) as former):
                for size in base["input_sizes"]:
                    for name in (*ARMS, PAST):
                        pred = (former if name == PAST else results)[f"{size}_{name}"]
                        after = map_coordinates(pred[1].astype(float), points[:, 2:4][:, ::-1].T, order=1, prefilter=False)
                        raw = after - pred[0, y, x]
                        counts["main_score_rows"] += reconstruct_rows(raw, pred[0, ay, ax], *common, prefix_gain[clip, size], reference_span, cfg,
                                                                        main[clip, size, name])
                    for n in (2, 8):
                        rest = item["orders"][f"real_{n}"]
                        for mode, codes in (("shift", list(range(6, 6 + n))), ("gaps", [j - 6 for j in rest["source_frames"]])):
                            entry = orderings.pop((clip, size, n, mode))
                            assert entry["encoding_positions"] == codes and entry["source_frames"] == rest["source_frames"]
                            assert entry["target_slots"] == rest["target_slots"]
                            key = f"{clip}/{size}_{n}_{mode}"
                            start, end = point_reads[f"{key}/start_end"].T
                            prior = point_reads[f"{key}/anchors"]
                            assert len(start) == len(points) and len(prior) == len(inv)
                            counts["position_score_rows"] += reconstruct_rows(end - start, prior, *common, prefix_gain[clip, size], reference_span, cfg,
                                                                                intervention[clip, size, n, mode])
            counts["geometry_point_pairs"] += len(points)
    assert not orderings
    assert counts["main_score_rows"] == len(ledger) == overview["score_rows"]
    assert counts["position_score_rows"] == len(details) == aux[0]["score_rows"]
    counts.update(runtime_rows=runtime_count, original_output_checks=original_count)
    dev_core.dump(delivery, dict(status="verified", counts=counts, run_sha256=receipts,
                                 verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(ledger)} window scores, {len(details)} encoding scores, and {runtime_count} timing rows.")


if __name__ == "__main__":
    main()
