"""Score real short VDA batches on the same held TUM geometry and time budgets."""

from collections import defaultdict
from pathlib import Path
import sys

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from nyu_residual_verify import rows
from tum_vda_neighbor_scores import CALIBRATIONS, anchors_at_start
from tum_vda_short import ARMS, MAIN, OUT, PAST, SPEC, STAGE as REPLAY, upstream
from tum_video_review import point_changes, recording_average, sample
from tum_video_truth import paired

import numpy as np


STAGE = "tum-vda-short-scores"
COMPARED = (*ARMS, PAST)
METRICS = ("physical_error", "sensor_error", "frozen_error", "signed_prediction", "pose_signed_motion",
           "near_far_pose_change", "near_far_prediction_change", "near_far_change_error")


def score_case(case, source, predictions, padded, points, gains, geometry, comparison, sizes):
    clip = case["clip"]
    assert len(points) == case["points"]
    xy_fit, inv_z_fit = anchors_at_start(case, source, geometry)
    coordinates = points[:, :2].astype(int)
    x, y = coordinates.T
    fx, fy = xy_fit.T
    assert set(map(tuple, xy_fit)).isdisjoint(map(tuple, coordinates.tolist()))
    z0, z1, zsensor = points[:, 4:7].T
    physical = 1. / z1 - 1. / z0
    observed = 1. / zsensor - 1. / z0
    known = (np.abs(physical) >= geometry["minimum_direction_signal_per_m"]) & (physical * observed > 0.)
    tight = (np.abs(z1 - zsensor) <= comparison["tight_sensor_pose_gap_m"]) & (points[:, 7] <= comparison["tight_roundtrip_px"])
    masks = {"geometry": np.ones(len(points), dtype=bool), "tight": tight}
    quantile = comparison["initial_range_quantiles"]
    truth_span = np.diff(np.quantile(inv_z_fit, quantile))[0]
    assert truth_span > 0.
    motion, fits = [], []
    for size in sizes:
        for arm in COMPARED:
            folder = padded if arm == PAST else predictions
            before, after = folder[f"{size}_{arm}"]
            difference = sample(after, points[:, 2:4]) - before[y, x].astype(np.float64)
            span = np.diff(np.quantile(before[fy, fx], quantile))[0]
            assert span > 1e-6
            scales = dict(frozen_prefix=gains[clip, size], same_start_frame=truth_span / span)
            identity = dict(clip=clip, sequence=case["sequence"], kind=case["kind"], input_size=size, arm=arm)
            fits.append(dict(**identity, anchors=len(xy_fit), reference_span=truth_span, predicted_span=span, **scales))
            for name in CALIBRATIONS:
                estimate = scales[name] * difference
                for domain, keep in masks.items():
                    count = int(keep.sum())
                    if count < geometry["minimum_points_per_pair"]:
                        continue
                    result = point_changes(estimate, physical, observed, keep)
                    sorted_ids = np.flatnonzero(keep)[np.argsort(z0[keep], kind="stable")]
                    n = int(count * geometry["near_far_quantile"])
                    near, far = sorted_ids[:n], sorted_ids[-n:]
                    gap_true = physical[near].mean() - physical[far].mean()
                    gap_est = estimate[near].mean() - estimate[far].mean()
                    motion.append(dict(**identity, calibration=name, domain=domain, points=count, **result,
                                       correct_mean_direction=bool(result["pose_signed_motion"] * result["signed_prediction"] > 0.),
                                       known_direction_points=int((known & keep).sum()),
                                       correct_direction_points=int((known & keep & (estimate * physical > 0.)).sum()),
                                       near_far_pose_change=gap_true, near_far_prediction_change=gap_est,
                                       near_far_change_error=abs(gap_est - gap_true)))
    return motion, fits


def reduce_scores(ledger, geometry):
    group = defaultdict(list)
    for row in ledger:
        key = (row["input_size"], row["kind"], row["calibration"], row["domain"])
        group[key].append(row)
    output = []
    for (size, kind, calibration, domain), entries in sorted(group.items()):
        ordered = {r["clip"]: r for r in entries if r["arm"] == "real_32"}
        arms = {}
        for method in COMPARED:
            table = [r for r in entries if r["arm"] == method]
            assert {r["clip"] for r in table} == ordered.keys()
            measures = {name: recording_average(table, name)[0] for name in METRICS}
            delta = paired([(r, r["physical_error"] - ordered[r["clip"]]["physical_error"]) for r in table], geometry)
            arms[method] = dict(means=measures, clips_correct_direction=sum(r["correct_mean_direction"] for r in table),
                                points_correct_direction=sum(r["correct_direction_points"] for r in table),
                                pose_error_delta_from_32=dict(mean=delta["mean"], CI95=delta["CI95"], recordings=delta["by_recording"],
                                                              improved_clips=delta["clips_favoring_vda"], worsened_clips=delta["clips_favoring_dav2"]))
        output.append(dict(input_size=size, kind=kind, calibration=calibration, domain=domain,
                           clips=len(ordered), recordings=len({r["sequence"] for r in ordered.values()}),
                           points=sum(r["points"] for r in ordered.values()),
                           known_direction_points=sum(r["known_direction_points"] for r in ordered.values()), methods=arms))
    return output


def reduce_runtime(table):
    group = defaultdict(list)
    for row in table:
        group[int(row["size"]), row["arm"]].append(row)
    output = []
    for (size, arm), records in sorted(group.items()):
        unique = {k: {int(r[k]) for r in records} for k in ("frames", "input_height", "input_width", "input_bytes")}
        assert all(len(values) == 1 for values in unique.values())
        time = np.array([float(r["forward_ms"]) for r in records])
        alloc = np.array([int(r["allocated_peak_bytes"]) for r in records]) / 2**20
        memory = {"peak_allocated_median_mib": np.median(alloc), "peak_allocated_max_mib": alloc.max(),
                  "peak_reserved_max_mib": max(int(r["reserved_peak_bytes"]) for r in records) / 2**20}
        output.append(dict(size=size, arm=arm, calls=len(time), **{field: next(iter(values)) for field, values in unique.items()},
                           median_forward_ms=np.median(time), forward_q10_q90_ms=np.quantile(time, (.1, .9)),
                           forward_min_ms=time.min(), forward_max_ms=time.max(), **memory))
    return output


def plot(path, quality, runtime, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    motion = next(r for r in quality if (r["input_size"], r["kind"], r["calibration"], r["domain"]) ==
                  (primary, "push", "frozen_prefix", "geometry"))["methods"]
    order = ("real_2", "real_2_original_positions", "real_8", "real_8_original_positions", "real_32", PAST)
    labels = ("2 actual", "2 actual\nsource positions", "8 actual", "8 actual\nsource positions", "32 actual", "2 views\nin 32 slots")
    colors = ("#286e89", "#80a0b2", "#25766b", "#82a99f", "#586470", "#a57b48")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1.65, 1., 1.]})
    ax = axes[0]
    values = [motion[arm]["means"]["physical_error"] for arm in order]
    bars = ax.bar(np.arange(len(order)), values, width=.65, color=colors)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    zero = motion["real_32"]["means"]["frozen_error"]
    ax.axhline(zero, ls="--", lw=1., color="#686868", label="Zero change")
    ax.set(title=f"11 TUM forward-motion clips, {primary} px", ylabel="Inverse-depth change MAE (1/m)",
           xticks=np.arange(len(order)), xticklabels=labels, ylim=(0, 1.18 * max(zero, max(values))))
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    for field, name, ax in (("median_forward_ms", "Synchronized forward (ms)", axes[1]),
                            ("peak_allocated_median_mib", "Peak allocated (MiB)", axes[2])):
        for size, line in zip(sorted({r["size"] for r in runtime}), ("#597f9c", "#2c7163"), strict=True):
            lookup = {(r["size"], r["arm"]): r for r in runtime}
            ax.plot((2, 8, 32), [lookup[size, arm][field] for arm in MAIN], "o-", color=line, label=f"{size} px")
        ax.set(title=name, xlabel="Actual frames", xticks=(2, 8, 32))
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    task = document(SPEC)[STAGE]
    replay = OUT / f"{REPLAY}-{task['replay_attempt']:03d}"
    replay_spec = replay / "source_snapshot/tum_vda_short_spec.json"
    cfg = document(replay_spec)[REPLAY]
    neighbor, neighbor_spec, truth, truth_spec, rgbd = upstream(cfg)
    earlier = OUT / f"tum-vda-neighbor-scores-{cfg['neighbor_scores_attempt']:03d}"
    geometry = document(truth_spec)["tum-video-truth"]
    comparison = document(neighbor_spec)["tum-vda-neighbor-scores"]
    plan = document(replay / "plan.json")
    observed = document(replay / "result.json")
    old_arrays = {r["clip"]: r for r in document(neighbor / "result.json")["clips"]}
    saved = {r["clip"]: r for r in observed["cases"]}
    matrices = [f"{p['clip']}.npz" for p in plan]
    dependency = {replay: ["plan.json", "runtime.csv", "replay-checks.csv", "result.json", *matrices],
                  neighbor: ["result.json", *matrices], rgbd: matrices, truth: ["calibration.csv", "tracks.npz"],
                  earlier: ["motion-by-clip.csv"]}
    files = [replay_spec, truth_spec, neighbor_spec, *(f / key for f, names in dependency.items() for key in ("run.json", *names))]
    code = [Path(sys.modules[k].__file__) for k in ("tum_vda_short", "tum_vda_neighbor_scores", "tum_video_truth",
                                                  "tum_video_geometry", "tum_video_review", "protocol")]
    with run(STAGE, Path(__file__), files, code, SPEC) as (out, _):
        bound = document(out / "run.json")["input_sha256"]
        for stage, names in dependency.items():
            receipt = document(stage / "run.json")
            assert receipt["status"] == "completed"
            for name in names:
                key = (stage / name).relative_to(ROOT).as_posix()
                assert bound[key] == receipt["output_sha256"][key]
        gains = {(r["clip"], int(r["input_size"])): float(r["gain"]) for r in rows(truth / "calibration.csv") if r["model"] == "VDA"}
        old = {(r["clip"], int(r["input_size"]), r["arm"], r["calibration"], r["domain"]): r
               for r in rows(earlier / "motion-by-clip.csv") if r["arm"] in ("ordered", PAST)}
        ledger, fit, matched = [], [], 0
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks:
            for case in plan:
                clip = case["clip"]
                file = f"{clip}.npz"
                key = f"{clip}__{case['first']}-{case['last']}"
                with (np.load(rgbd / file, allow_pickle=False) as packet, np.load(replay / file, allow_pickle=False) as pred,
                      np.load(neighbor / file, allow_pickle=False) as cached):
                    assert array_digest(packet["rgb"]) == saved[clip]["rgb_sha256"] == old_arrays[clip]["rgb_sha256"]
                    assert {k: array_digest(pred[k]) for k in pred.files} == saved[clip]["outputs"]
                    for size in cfg["input_sizes"]:
                        control = f"{size}_{PAST}"
                        assert array_digest(cached[control]) == old_arrays[clip]["predictions_sha256"][control]
                    scores, scales = score_case(case, packet, pred, cached, tracks[key], gains, geometry, comparison, cfg["input_sizes"])
                for r in scores:
                    if r["arm"] in ("real_32", PAST):
                        action = "ordered" if r["arm"] == "real_32" else PAST
                        prior = old[clip, r["input_size"], action, r["calibration"], r["domain"]]
                        assert int(prior["points"]) == r["points"]
                        for name in METRICS:
                            assert abs(float(prior[name]) - r[name]) <= 2e-7, (clip, action, name)
                        matched += 1
                ledger.extend(scores)
                fit.extend(scales)
        assert matched == len(old)
        timing = reduce_runtime(rows(replay / "runtime.csv"))
        aggregate = reduce_scores(ledger, geometry)
        dev_core.csvout(out / "motion-by-clip.csv", ledger)
        dev_core.csvout(out / "initial-scales.csv", fit)
        plot(out / "short-window-tradeoff.png", aggregate, timing, cfg["main_input_size"])
        dev_core.dump(out / "result.json", dict(gpu=observed["gpu"], torch=observed["torch"], clips=len(plan),
                      geometry_point_pairs=sum(r["points"] for r in plan), primary_size=cfg["main_input_size"],
                      score_rows=len(ledger), reproduced_score_rows=matched, quality=aggregate, runtime=timing,
                      runtime_scope="Synchronized warmed model forward only; peak allocated includes weights, actual inputs and forward tensors. "
                                    "The padded control was timed once at each size and reused across all geometry scores."))
        print(f"Scored {len(ledger)} motion rows, including {matched} reproduced prior controls.")


if __name__ == "__main__":
    main()
