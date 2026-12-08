"""Rebuild scores, paired intervals, and costs from the eight-frame VDA sample pack."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from stereo_local_scores import doc, read_csv, write_csv


STAGE = "tum-vda-future"
SPEC = Path(__file__).with_name("tum_vda_future_spec.json")
CALIBRATIONS = ("same_start_anchors", "history_calibration")
FIELDS = ("pose_change_mae", "sensor_change_mae", "zero_change_mae", "target_inverse_mae", "signed_prediction")


def arms(cfg):
    return ["history", *(name for wait in cfg["future_frames"] for name in (f"pad{wait}", f"pad{wait}_tail", f"real{wait}"))]


def fit_anchors(measured_meters, values, limits):
    expected = 1. / measured_meters
    spans = np.diff(np.quantile(values, limits, axis=1), axis=0)[0]
    assert (spans > 1e-6).all()
    gain = np.diff(np.quantile(expected, limits))[0] / spans
    bias = np.median(expected - gain[:, None] * values, axis=1)
    return gain, bias


def score_case(case, size, data, cfg):
    tag = case["case"]
    names = arms(cfg)
    fit, tracks, revealed = (data[f"{tag}__{name}"] for name in ("fit", "tracks", "revealed"))
    fitting, joint, formerly_hidden = (data[f"{tag}__{size}_{suffix}"].astype(float)
                                        for suffix in ("fit_prediction", "track_prediction", "reveal_prediction"))
    assert fitting.shape == (len(names), len(fit)) and joint.shape == (len(names), len(tracks), 2)
    assert formerly_hidden.shape == (len(names), len(revealed))
    scale, offset = fit_anchors(fit[:, 2], fitting, cfg["fit_quantiles"])
    initial, terminal_pose, terminal_sensor = 1. / tracks[:, 4:7].T
    pose_change, sensor_change = terminal_pose - initial, terminal_sensor - initial
    near = tracks[:, 8].astype(bool)
    minimum = cfg["minimum_points_per_group"]
    domains = (("covisible", np.ones(len(joint[0]), dtype=bool)), ("near_edge", near), ("interior", ~near))
    ident = {key: case[key] for key in ("case", "clip", "sequence", "kind")}
    for index, arm in enumerate(names):
        start, end = joint[index].T
        for calibration, selected in zip(CALIBRATIONS, (index, 0), strict=True):
            gain, bias = scale[selected], offset[selected]
            estimate = (end - start) * gain
            absolute = end * gain + bias
            info = dict(**ident, input_size=size, arm=arm, calibration=calibration, scale=float(gain), bias=float(bias))
            for name, keep in domains:
                if keep.sum() < minimum:
                    continue
                yield dict(**info, domain=name, points=int(keep.sum()),
                           pose_change_mae=float(np.mean(np.abs(estimate[keep] - pose_change[keep]))),
                           sensor_change_mae=float(np.mean(np.abs(estimate[keep] - sensor_change[keep]))),
                           zero_change_mae=float(np.mean(np.abs(pose_change[keep]))),
                           target_inverse_mae=float(np.mean(np.abs(absolute[keep] - terminal_sensor[keep]))),
                           signed_prediction=float(estimate[keep].mean()))
            if len(revealed) >= minimum:
                target = formerly_hidden[index] * gain + bias
                yield dict(**info, domain="revealed", points=len(revealed), pose_change_mae=None, sensor_change_mae=None,
                           zero_change_mae=None, target_inverse_mae=float(np.mean(np.abs(target - 1. / revealed[:, 2]))),
                           signed_prediction=None)


def by_recording(records, values):
    clips = defaultdict(list)
    for row, value in zip(records, values, strict=True):
        clips[row["sequence"], row["clip"]].append(value)
    grouped = defaultdict(list)
    for (sequence, _), values in clips.items():
        grouped[sequence].append(np.mean(values))
    return {key: np.asarray(grouped[key]) for key in sorted(grouped)}


def paired(records, changes, cfg):
    by_seq = by_recording(records, changes)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = np.stack([vals[rng.integers(len(vals), size=(cfg["bootstrap_repetitions"], len(vals)))].mean(axis=1)
                     for vals in by_seq.values()]).mean(axis=0)
    mean_by_seq = {key: float(value.mean()) for key, value in by_seq.items()}
    low, high = np.quantile(boot, [.025, .975])
    return dict(delta=float(np.mean(list(mean_by_seq.values()))), low=float(low), high=float(high),
                pairs_better=int(np.count_nonzero(changes < 0.)), pairs_worse=int(np.count_nonzero(changes > 0.)),
                recording_deltas=json.dumps(mean_by_seq, separators=(",", ":")))


def summarize(scores, cfg):
    grouped = defaultdict(list)
    for row in scores:
        for motion in ("all", row["kind"]):
            grouped[row["input_size"], motion, row["calibration"], row["domain"]].append(row)
    contrasts = [(f"{lead}{wait}{suffix}", opponent.format(wait=wait)) for wait in cfg["future_frames"]
                 for lead, suffix, opponent in (("real", "", "pad{wait}"), ("real", "", "history"),
                                                ("pad", "_tail", "pad{wait}"), ("pad", "", "history"))]
    summary, effects = [], []
    for (size, motion, calibration, domain), rows in sorted(grouped.items()):
        lookup = {arm: {row["case"]: row for row in rows if row["arm"] == arm} for arm in arms(cfg)}
        baseline = lookup["history"]
        assert len(rows) == len(baseline) * len(lookup) and all(list(a) == list(baseline) for a in lookup.values())
        records = list(baseline.values())
        info = dict(input_size=size, motion=motion, calibration=calibration, domain=domain, pairs=len(records),
                    clips=len({row["clip"] for row in records}), recordings=len({row["sequence"] for row in records}),
                    points=sum(row["points"] for row in records))
        for arm, selected in lookup.items():
            metrics = {}
            for field in FIELDS:
                values = [row[field] for row in selected.values()]
                if values[0] is None:
                    metrics[field] = None
                else:
                    grouped_values = by_recording(records, values)
                    metrics[field] = float(np.mean([v.mean() for v in grouped_values.values()]))
            summary.append(dict(**info, arm=arm, **metrics))
        metric = "target_inverse_mae" if domain == "revealed" else "pose_change_mae"
        for lhs, rhs in contrasts:
            change = np.array([lookup[lhs][key][metric] - lookup[rhs][key][metric] for key in baseline])
            effects.append(dict(**info, metric=metric, lhs=lhs, rhs=rhs, **paired(records, change, cfg)))
    return summary, effects


def resource_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row["input_size"]), row["arm"]].append(row)
    for (size, arm), run in sorted(grouped.items()):
        forward_ms = np.array([float(row["forward_ms"]) for row in run])
        wait_ms = np.array([float(row["wait_ms"]) for row in run])
        yield dict(input_size=size, arm=arm, timed_calls=len(run), model_frames=int(run[0]["frames"]),
                   input_height=int(run[0]["input_height"]), input_width=int(run[0]["input_width"]),
                   median_forward_ms=float(np.median(forward_ms)), median_wait_ms=float(np.median(wait_ms)),
                   median_wait_plus_forward_ms=float(np.median(wait_ms + forward_ms)),
                   peak_allocated_mib=max(int(row["allocated_peak_bytes"]) for row in run) / 2**20,
                   peak_reserved_mib=max(int(row["reserved_peak_bytes"]) for row in run) / 2**20)


def plot(path, summary, effects, costs, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10., 6.6), layout="constrained")
    lookup = {(row["motion"], row["domain"], row["arm"]): row for row in summary
              if row["input_size"] == cfg["primary_size"] and row["calibration"] == CALIBRATIONS[0]}
    waits = [0, *cfg["future_frames"]]
    methods = [("real", "Real future RGB", "#126762"), ("pad", "Repeated target at same slot", "#94532c")]
    color = dict(covisible="#285f6c", near_edge="#93733d", interior="#758f80", revealed="#9b5050")
    for axis, motion, title in zip(axes[0], ("push", "rotation"), ("Forward-dominant clips", "Rotation-dominant clips"), strict=True):
        field = "pose_change_mae"
        for name, label, tone in methods:
            y = [lookup[motion, "covisible", "history" if not wait else f"{name}{wait}"][field] for wait in waits]
            axis.plot(waits, y, "o-", color=tone, lw=1.9, label=label)
        axis.axhline(lookup[motion, "covisible", "history"]["zero_change_mae"], label="Zero change", ls="--", color="#4d525c")
        axis.set(title=title, xticks=waits, xlabel="Future slots", ylabel="Change MAE (1/m)")
        axis.legend(frameon=False, fontsize=8)
    final = cfg["future_frames"][-1]
    groups = [r for r in effects if r["input_size"] == cfg["primary_size"] and r["motion"] == "all"
              and r["calibration"] == CALIBRATIONS[0] and (r["lhs"], r["rhs"]) == (f"real{final}", f"pad{final}")]
    axis = axes[1, 0]
    labels = {"covisible": "Co-visible", "near_edge": "Near edge", "interior": "Interior", "revealed": "Revealed (target depth)"}
    for i, r in enumerate(groups):
        axis.hlines(i, r["low"], r["high"], color=color[r["domain"]], linewidth=1.4)
        axis.plot(r["delta"], i, "o", color=color[r["domain"]], ms=5)
    axis.set(yticks=range(len(groups)), yticklabels=[labels[r["domain"]] for r in groups], xlabel="Real minus repeated error (1/m)",
             title=f"Same-slot effect of {final} real future frames")
    axis.axvline(0., color="#4d525c", linewidth=.9)
    axis.invert_yaxis()
    axis = axes[1, 1]
    for size, tone in zip(cfg["input_sizes"], ("#38677d", "#836285"), strict=True):
        runtime = {row["arm"]: row for row in costs if row["input_size"] == size}
        names = ["history", *(f"real{wait}" for wait in cfg["future_frames"])]
        axis.plot(waits, [runtime[name]["median_wait_plus_forward_ms"] for name in names], "o-", lw=1.9, color=tone, label=f"{size} px")
    axis.set(title="Wait plus one GPU forward", xticks=waits, xlabel="Future frames waited", ylabel="Median time (ms)")
    axis.legend(frameon=False, fontsize=8)
    for axis in axes.ravel():
        axis.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def write_scores(source, output):
    meta = doc(source / "cases.json")
    cfg = meta["config"]
    assert meta["arms"] == arms(cfg)
    cases = [case for case in meta["cases"] if case["status"] == "scored"]
    with np.load(source / "point-reads.npz", allow_pickle=False) as data:
        scores = [row for case in cases for size in cfg["input_sizes"] for row in score_case(case, size, data, cfg)]
    summary, effects = summarize(scores, cfg)
    timings = read_csv(source / "runtime.csv")
    costs = list(resource_summary(timings))
    for name, rows in (("scores", scores), ("summary", summary), ("paired", effects), ("cost", costs)):
        write_csv(output / f"{name}.csv", rows)
    plot(output / "future-window.png", summary, effects, costs, cfg)
    counts = {field: sum(case[field] for case in cases) for field in ("checked_points", "near_edge_points", "revealed_points",
                                                                      "seed_points", "reveal_target_candidates", "reveal_previous_measured")}
    coverage = {row["domain"]: {key: row[key] for key in ("pairs", "clips", "recordings", "points")}
                for row in summary if (row["input_size"], row["motion"], row["calibration"], row["arm"]) ==
                (cfg["primary_size"], "all", CALIBRATIONS[0], "history")}
    delays = [1000. * (case["rgb_pair_times"][1] - case["rgb_pair_times"][0]) for case in cases]
    report = dict(inference=meta["inference"], planned=len(meta["cases"]), scored=len(cases), counts=counts, coverage=coverage,
                  reference_pair_gap_ms={name: float(fn(delays)) for name, fn in (("minimum", np.min), ("median", np.median), ("maximum", np.max))},
                  score_rows=len(scores), summary_rows=len(summary), paired_rows=len(effects), timed_calls=len(timings),
                  exact_replay_calls=len(read_csv(source / "replay-checks.csv")), resources=costs)
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = write_scores(args.run, args.output)
    print(f"Rebuilt {result['score_rows']} scores, {result['paired_rows']} paired results, and the figure.")


if __name__ == "__main__":
    main()
