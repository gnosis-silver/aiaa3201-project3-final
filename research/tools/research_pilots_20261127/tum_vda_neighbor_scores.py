"""Compare the window interventions against the previously verified TUM tracks."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from tum_vda_neighbors import OUT, REAL_ARMS, SPEC, WINDOWS
from tum_video_geometry import continuous, grid_points, partition_at_first, world_points
from tum_video_review import point_changes, recording_average, sample
from tum_video_truth import paired


ARMS = (*REAL_ARMS, "two_views", "repeat_targets", "repeat_same_slot", "DAv2")
CALIBRATIONS = ("frozen_prefix", "same_start_frame")


def verify_orders(case, frames):
    first, last = case["first"], case["last"]
    ids = np.arange(frames)
    orders = {name: np.asarray(case["orders"][name]) for name in WINDOWS}
    for name in (*REAL_ARMS, "two_views"):
        assert orders[name][first] == first and orders[name][last] == last
    assert np.array_equal(orders["ordered"], ids)
    for block in (ids[:first], ids[first + 1:last], ids[last + 1:]):
        assert np.array_equal(orders["reverse_neighbors"][block], block[::-1])
        assert np.array_equal(np.sort(orders["shuffle_neighbors"][block]), block)
    assert not np.array_equal(orders["ordered"], orders["shuffle_neighbors"])
    assert not np.array_equal(orders["reverse_neighbors"], orders["shuffle_neighbors"])
    midpoint = (first + last) // 2
    assert np.all(orders["two_views"][:midpoint + 1] == first) and np.all(orders["two_views"][midpoint + 1:] == last)
    assert np.all(orders["repeat_start"] == first) and np.all(orders["repeat_end"] == last)


def anchors_at_start(case, source, previous):
    sensor = source["sensor"].astype(np.float32) / 5000.
    frame = case["first"]
    geometry = tuple(source[name] for name in ("camera", "camera_to_world", "position"))
    support = continuous(sensor[frame], previous)
    pixels = grid_points(support, previous["fit_stride"])
    meters, world = world_points(frame, pixels, sensor, *geometry)
    allowed = partition_at_first(world, *geometry, sensor.shape[1:], previous) == 0
    pixels, meters = pixels[allowed], meters[allowed]
    assert len(meters) >= 250
    return pixels, 1 / meters


def score_case(case, source, maps, models, points, old_fits, old_rows, recorded, sizes, previous, cfg):
    label = case["clip"]
    first, last = case["first"], case["last"]
    verify_orders(case, len(source["rgb"]))
    assert len(points) == case["points"]
    assert recorded["rgb_sha256"] == array_digest(source["rgb"])
    assert recorded["predictions_sha256"] == {name: array_digest(maps[name]) for name in maps.files}
    xy_fit, inverse_fit = anchors_at_start(case, source, previous)
    xy, uv = points[:, :2].astype(np.intp), points[:, 2:4]
    x, y = xy.T
    assert set(map(tuple, xy_fit)).isdisjoint(map(tuple, xy))
    fx, fy = xy_fit.T
    initial, pose_final, sensor_final = (1 / points[:, column] for column in (4, 5, 6))
    actual, measured = pose_final - initial, sensor_final - initial
    signal = (np.abs(actual) >= previous["minimum_direction_signal_per_m"]) & (actual * measured > 0)
    tight = ((np.abs(points[:, 5] - points[:, 6]) <= cfg["tight_sensor_pose_gap_m"])
             & (points[:, 7] <= cfg["tight_roundtrip_px"]))
    reference_span = float(np.diff(np.quantile(inverse_fit, cfg["initial_range_quantiles"]))[0])
    assert reference_span > 0.
    output, calibration, slots = [], [], []
    for size in sizes:
        cached = {arm: maps[f"{size}_{arm}"] for arm in WINDOWS}
        baseline = models[f"{size}_VDA"][[first, last]]
        np.testing.assert_allclose(cached["ordered"], baseline, atol=1e-6, rtol=0)
        variants = {arm: cached[arm] for arm in (*REAL_ARMS, "two_views")}
        variants["repeat_targets"] = np.stack((cached["repeat_start"][0], cached["repeat_end"][1]))
        variants["repeat_same_slot"] = np.stack((cached["repeat_start"][0], cached["repeat_end"][0]))
        variants["DAv2"] = models[f"{size}_DAv2"][[first, last]]
        vda_gain = old_fits[label, size, "VDA"]
        slots.append(dict(clip=label, sequence=case["sequence"], kind=case["kind"], input_size=size,
                          first_slot_abs_change=vda_gain * np.mean(np.abs(cached["repeat_start"][0, y, x] - cached["repeat_start"][1, y, x])),
                          last_slot_abs_change=vda_gain * np.mean(np.abs(sample(cached["repeat_end"][1], uv)
                                                                          - sample(cached["repeat_end"][0], uv)))))
        for arm in ARMS:
            before, after = variants[arm]
            raw_start, raw_end = before[y, x].astype(np.float64), sample(after, uv)
            raw_change = raw_end - raw_start
            first_frame_span = float(np.diff(np.quantile(before[fy, fx], cfg["initial_range_quantiles"]))[0])
            assert first_frame_span > 1e-6, (label, size, arm)
            saved_gain = old_fits[label, size, "DAv2"] if arm == "DAv2" else vda_gain
            gains = dict(zip(CALIBRATIONS, (saved_gain, reference_span / first_frame_span), strict=True))
            identity = dict(clip=label, sequence=case["sequence"], kind=case["kind"], input_size=size, arm=arm)
            calibration.append(dict(**identity, spatial_anchors=len(fx), ground_truth_start_span=reference_span,
                                    output_start_span=first_frame_span, **gains))
            for method, gain in gains.items():
                predicted = gain * raw_change
                for domain, mask in (("geometry", np.ones(len(x), bool)), ("tight", tight)):
                    if mask.sum() < previous["minimum_points_per_pair"]:
                        continue
                    score = point_changes(predicted, actual, measured, mask)
                    truth_direction = float(np.mean(actual[mask]))
                    spatial_order = np.argsort(points[mask, 4], kind="stable")
                    group_size = int(len(spatial_order) * previous["near_far_quantile"])
                    near, far = spatial_order[:group_size], spatial_order[-group_size:]
                    pred_gap = predicted[mask][near].mean() - predicted[mask][far].mean()
                    pose_gap = actual[mask][near].mean() - actual[mask][far].mean()
                    if method == "frozen_prefix" and domain == "geometry" and arm in ("ordered", "DAv2"):
                        recorded_row = old_rows[label, size, "VDA" if arm == "ordered" else arm]
                        for metric in ("physical_error", "sensor_error", "frozen_error"):
                            np.testing.assert_allclose(score[metric], float(recorded_row[metric]), rtol=1e-8, atol=1e-8)
                    output.append(dict(**identity, calibration=method, domain=domain, points=int(mask.sum()),
                                       **score, correct_mean_direction=bool(truth_direction * score["signed_prediction"] > 0),
                                       known_direction_points=int((signal & mask).sum()),
                                       correct_direction_points=int((signal & mask & (predicted * actual > 0)).sum()),
                                       near_far_pose_change=pose_gap, near_far_prediction_change=pred_gap,
                                       near_far_change_error=abs(pred_gap - pose_gap)))
    return output, calibration, slots


def summarize(ledger, settings):
    groups = defaultdict(list)
    for row in ledger:
        groups[row["input_size"], row["kind"], row["calibration"], row["domain"]].append(row)
    summaries = []
    for key, values in groups.items():
        size, kind, calibration, domain = key
        ordered = {r["clip"]: r for r in values if r["arm"] == "ordered"}
        result = {}
        for arm in ARMS:
            table = [r for r in values if r["arm"] == arm]
            assert {r["clip"] for r in table} == ordered.keys()
            tracked = ("physical_error", "sensor_error", "frozen_error", "signed_prediction",
                       "pose_signed_motion", "near_far_pose_change", "near_far_prediction_change", "near_far_change_error")
            means = {metric: recording_average(table, metric)[0] for metric in tracked}
            effects = {}
            for metric in ("physical_error", "sensor_error"):
                differences = [(r, r[metric] - ordered[r["clip"]][metric]) for r in table]
                effect = paired(differences, settings)
                effects[metric] = dict(mean=effect["mean"], CI95=effect["CI95"], by_recording=effect["by_recording"],
                                       clips_with_smaller_error=sum(delta < 0 for _, delta in differences),
                                       clips_with_larger_error=sum(delta > 0 for _, delta in differences))
            result[arm] = dict(means=means, differences_from_ordered=effects,
                               mean_direction_correct_clips=sum(r["correct_mean_direction"] for r in table),
                               direction_correct_on_points=sum(r["correct_direction_points"] for r in table))
        summaries.append(dict(input_size=size, kind=kind, calibration=calibration, domain=domain,
                              clips=len(ordered), recordings=len({r["sequence"] for r in ordered.values()}),
                              points=sum(r["points"] for r in ordered.values()),
                              known_direction_points=sum(r["known_direction_points"] for r in ordered.values()), methods=result))
    return summaries


def draw_summary(aggregates, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plotted = ("ordered", "reverse_neighbors", "shuffle_neighbors", "two_views", "repeat_targets", "DAv2")
    labels = ("Ordered", "Reversed\nneighbors", "Shuffled\nneighbors", "Two views", "Repeat\neach target", "DAv2")
    colors = ["#176987", "#46869e", "#71a5b7", "#c0922c", "#ad5b3d", "#606160"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", sharey=True)
    for ax, size in zip(axes, (280, 518), strict=True):
        match = {row["calibration"]: row for row in aggregates
                 if (row["input_size"], row["kind"], row["domain"]) == (size, "push", "geometry")}
        for i, arm in enumerate(plotted):
            a, b = (match[k]["methods"][arm]["means"]["physical_error"] for k in CALIBRATIONS)
            ax.bar(i - .16, a, .29, color=colors[i])
            ax.bar(i + .16, b, .29, facecolor="white", edgecolor=colors[i], linewidth=1.5)
        ax.axhline(match["frozen_prefix"]["methods"]["ordered"]["means"]["frozen_error"], lw=1.2, color="#606160", ls="--")
        ax.set(title=f"VDA target windows, input {size} px", xticks=np.arange(len(plotted)), xticklabels=labels)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("25-frame change MAE (m⁻¹)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#176987", label="Frozen prefix scale"),
                        Patch(facecolor="white", edgecolor="#176987", label="Rescaled on first target"),
                        Line2D([0], [0], ls="--", color="#606160", label="Zero change")],
               loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output, facecolor="white", dpi=180)
    plt.close(fig)


def main():
    spec = document(SPEC)
    prediction = OUT / f"tum-vda-neighbors-{spec['tum-vda-neighbor-scores']['prediction_attempt']:03d}"
    truth = OUT / f"tum-video-truth-{spec['tum-vda-neighbors']['truth_attempt']:03d}"
    freeze_spec = truth / "source_snapshot/tum_video_spec.json"
    previous = document(freeze_spec)["tum-video-truth"]
    frozen = OUT / f"tum-video-inputs-{previous['input_attempt']:03d}"
    model = OUT / f"tum-video-models-{previous['model_attempt']:03d}"
    folders = prediction, truth, frozen, model
    receipts = [check_receipt(folder) for folder in folders]
    original = document(prediction / "source_snapshot/tum_vda_neighbors_spec.json")
    assert original["tum-vda-neighbors"] == spec["tum-vda-neighbors"]
    inference, plan = document(prediction / "result.json"), document(prediction / "plan.json")
    ownership = {row["clip"]: row for row in inference["clips"]}
    assert ownership.keys() == {case["clip"] for case in plan}
    sizes = inference["input_sizes"]
    fits = {(r["clip"], int(r["input_size"]), r["model"]): float(r["gain"]) for r in rows(truth / "calibration.csv")}
    lag = spec["tum-vda-neighbors"]["lag"]
    former = {(r["clip"], int(r["input_size"]), r["model"]): r for r in rows(truth / "model-pairs.csv")
              if r["domain"] == "geometry" and int(r["lag"]) == lag}
    assert len(former) == len(plan) * len(sizes) * 2
    files = [freeze_spec, truth / "tracks.npz", truth / "calibration.csv", truth / "model-pairs.csv",
             prediction / "plan.json", prediction / "result.json", *(folder / "run.json" for folder in folders)]
    files.extend(folder / f"{case['clip']}.npz" for case in plan for folder in (prediction, frozen, model))
    binding = {name: sha for receipt in receipts for name, sha in receipt["output_sha256"].items()}
    sources = [Path(sys.modules[name].__file__) for name in ("tum_video_truth", "tum_video_geometry", "tum_video_review",
                                                            "nyu_residual_verify", "tum_vda_neighbors")]
    with run("tum-vda-neighbor-scores", Path(__file__), files, sources, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[name] == binding[name] for name in bound.keys() & binding.keys())
        ledger, scales, slots = [], [], []
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks:
            for case in plan:
                name = case["clip"]
                key = f"{name}__{case['first']}-{case['last']}"
                with (np.load(frozen / f"{name}.npz", allow_pickle=False) as source,
                      np.load(prediction / f"{name}.npz", allow_pickle=False) as maps,
                      np.load(model / f"{name}.npz", allow_pickle=False) as models):
                    a, b, c = score_case(case, source, maps, models, tracks[key], fits, former, ownership[name], sizes, previous, cfg)
                ledger.extend(a)
                scales.extend(b)
                slots.extend(c)
        aggregates = summarize(ledger, previous)
        draw_summary(aggregates, folder / "context-motion.png")
        for name, table in (("motion-by-clip", ledger), ("initial-scales", scales), ("repeat-slot-effect", slots)):
            dev_core.csvout(folder / f"{name}.csv", table)
        dev_core.dump(folder / "result.json", dict(lag_frames=lag, clips=len(plan), points=sum(case["points"] for case in plan),
                      metrics=aggregates, score_rows=len(ledger), reproduced_baselines=len(former),
                      scope="The main comparisons share the two original RGB targets, evaluation slots, and geometry. "
                            "Repeated targets use two separate constant windows, with a same-slot sensitivity. The matched-start sensitivity estimates one "
                            "positive scale per condition using initial-frame samples in the other checkerboard cells."))


if __name__ == "__main__":
    main()
