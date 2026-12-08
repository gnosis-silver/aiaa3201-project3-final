"""Recompute causal video ruler coverage, error and jitter from frozen RGB track samples."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tum_ruler import length, write_csv


TRACKERS = ("rgb", "normalized")
SOURCES = ("raw", "strict003")
COVERAGE = ("lines", "emitted", "both_correct", "off_target", "depth_discrepancy", "verified_window")
GROUPS = ("all", "push", "rotation", "lateral", "axial")
METRICS = {"latest_mae_cm": ("sum_latest_abs_cm", "windows"), "median_mae_cm": ("sum_median_abs_cm", "windows"),
           "latest_step_cm": ("sum_latest_step_cm", "steps"), "median_step_cm": ("sum_median_step_cm", "steps")}


def tracking_status(parent, tracked, tracker, study):
    offsets = parent["frame_indices"] - parent["frame_indices"][:, :1]
    failure = tracked["failure"][tracker][:, None, :]
    active = (failure < 0) | (offsets[..., None] < failure)
    error = np.linalg.norm(tracked["track_uv"][tracker] - parent["uv"], axis=-1)
    correct = active & (error <= study["endpoint_tolerance_px"])
    depth = parent["sensor"]
    gap = np.maximum(study["surface_depth_gap_m"], study["surface_depth_gap_fraction"] * depth)
    discrepant = active & ~correct & (np.abs(tracked["sensor_at_track"][tracker] - depth) > gap)
    return active.all(axis=-1), correct.all(axis=-1), discrepant.any(axis=-1)


def metrics(views, truth, selected, observations):
    window = sliding_window_view(views, observations, axis=1)
    latest, median = window[..., -1], np.median(window, axis=-1)
    steps = selected[:, 1:] & selected[:, :-1]
    assert np.isfinite(latest[selected]).all() and np.isfinite(median[selected]).all()
    return dict(windows=int(selected.sum()), steps=int(steps.sum()),
                sum_latest_abs_cm=float(np.abs(latest - truth[:, None])[selected].sum()),
                sum_median_abs_cm=float(np.abs(median - truth[:, None])[selected].sum()),
                sum_latest_step_cm=float(np.abs(np.diff(latest, axis=1))[steps].sum()),
                sum_median_step_cm=float(np.abs(np.diff(median, axis=1))[steps].sum()))


def balanced(rows):
    counts = {column: sum(row[column] for row in rows) for column in ("windows", "steps")}
    result = dict(**counts, clips_with_windows=sum(row["windows"] > 0 for row in rows),
                  clips_with_steps=sum(row["steps"] > 0 for row in rows),
                  recordings_with_windows=len({row["sequence"] for row in rows if row["windows"] > 0}),
                  recordings_with_steps=len({row["sequence"] for row in rows if row["steps"] > 0}))
    for key, (total, count) in METRICS.items():
        by_recording = defaultdict(list)
        for row in rows:
            if row[count]:
                by_recording[row["sequence"]].append(row[total] / row[count])
        result[key] = mean(map(mean, by_recording.values())) if by_recording else None
    return result


def plot(path, coverage, measurements):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), layout="constrained")
    colors = {"rgb": "#596878", "normalized": "#168279"}
    labels = {"rgb": "Original grayscale", "normalized": "Local normalization"}
    for name, color in colors.items():
        rows = coverage[name]["all"]
        x = [r["observation"] for r in rows]
        for field, suffix, style in (("emitted", "output", "--"), ("both_correct", "both endpoints agree", "-")):
            axes[0].plot(x, [r[field] / r["lines"] * 100 for r in rows], style, marker="o", ms=3, color=color,
                         label=f"{labels[name]} · {suffix}")
    axes[0].set(xlabel="Observation", ylabel="Share of all lines (%)", xticks=range(1, 10, 2), ylim=(0, 103),
                title="Can both ends still be located?")
    axes[0].legend(frameon=False, fontsize=7)
    for ax, suffix, title in zip(axes[1:], ("mae_cm", "step_cm"), ("Length error", "Reading-to-reading change"), strict=True):
        groups = ("all", "push", "rotation")
        records = [measurements["normalized"]["emitted"][group]["rgb_position"]["raw"] for group in groups]
        x = np.arange(len(groups))
        for m, offset, color in (("latest", -.18, "#596878"), ("median", .18, "#168279")):
            heights = [row[f"{m}_{suffix}"] for row in records]
            assert all(value is not None for value in heights)
            ax.bar(x + offset, heights, width=.34, color=color, label={"latest": "Latest", "median": "Five-read median"}[m])
        ax.set(xticks=x, xticklabels=("All", "Forward", "Turning"), title=title, ylabel="Centimeters")
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def score(parent, tracked, study, ruler_cfg, output):
    observations = ruler_cfg["causal_observations"]
    slots = parent["uv"].shape[1]
    truth = 100 * np.median(length(parent["rays"][:, 1:] * parent["sensor"][:, 1:, :, None]), axis=1)
    reference_length = {key: 100 * length(parent["rays"] * parent[key][..., None]) for key in SOURCES}
    coverage_rows, score_rows = [], []
    for tracker, name in enumerate(TRACKERS):
        emitted, correct, discrepancy = tracking_status(parent, tracked, tracker, study)
        verified = sliding_window_view(correct, observations, axis=1).all(axis=-1)
        measured = {key: 100 * length(tracked["track_rays"][tracker] * tracked[f"pred_{key}"][tracker, ..., None])
                    for key in SOURCES}
        domains = {"emitted": emitted[:, observations - 1:], "verified": verified}
        verified_padded = np.pad(verified, ((0, 0), (observations - 1, 0)))
        counts = dict(emitted=emitted, both_correct=correct, off_target=emitted & ~correct,
                      depth_discrepancy=emitted & discrepancy, verified_window=verified_padded)
        scopes = {"all": np.ones(len(truth), dtype=bool)}
        for field, keys in (("kind", ("push", "rotation")), ("orientation", ("lateral", "axial"))):
            scopes.update({key: parent[field] == key for key in keys})
        for clip in np.unique(parent["clip"]):
            on_clip = parent["clip"] == clip
            sequence = str(parent["sequence"][on_clip][0])
            for group, member in scopes.items():
                select = on_clip & member
                if not select.any():
                    continue
                identity = dict(tracker=name, clip=str(clip), sequence=sequence, group=group)
                group_coverage = {key: values[select].sum(axis=0) for key, values in counts.items()}
                for t in range(slots):
                    coverage_rows.append(dict(**identity, observation=t + 1,
                                              **{key: int(values[t]) for key, values in group_coverage.items()},
                                              lines=int(select.sum())))
                for domain, use in domains.items():
                    for position, lengths in (("rgb_position", measured), ("reference_position", reference_length)):
                        for source, views in lengths.items():
                            score_rows.append(dict(**identity, domain=domain, position=position, source=source,
                                                   **metrics(views[select], truth[select], use[select], observations)))

    coverage, results = {}, {}
    for tracker in TRACKERS:
        coverage[tracker], results[tracker] = {}, {}
        for group in GROUPS:
            rows = [row for row in coverage_rows if row["tracker"] == tracker and row["group"] == group]
            coverage[tracker][group] = [dict(observation=t, **{key: sum(row[key] for row in rows if row["observation"] == t)
                                                            for key in COVERAGE}) for t in range(1, slots + 1)]
        for domain in ("emitted", "verified"):
            results[tracker][domain] = {group: {position: {source: balanced([
                row for row in score_rows if (row["tracker"], row["group"], row["domain"], row["position"], row["source"])
                == (tracker, group, domain, position, source)]) for source in SOURCES}
                for position in ("rgb_position", "reference_position")} for group in GROUPS}
    write_csv(output / "coverage.csv", coverage_rows)
    write_csv(output / "length-scores.csv", score_rows)
    summary = dict(segments=len(truth), observation_slots=slots, causal_observations=observations,
                   coverage=coverage, measurements=results)
    (output / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(output / "ruler-rgb.png", coverage, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruler-samples", type=Path, required=True)
    parser.add_argument("--tracked-samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("tum_ruler_rgb_spec.json"))
    parser.add_argument("--ruler-spec", type=Path, default=Path(__file__).with_name("tum_ruler_spec.json"))
    args = parser.parse_args()
    cfg = json.loads(args.spec.read_text(encoding="utf-8-sig"))["tum-ruler-rgb"]
    parent_cfg = json.loads(args.ruler_spec.read_text(encoding="utf-8-sig"))["tum-ruler"]
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.ruler_samples, allow_pickle=False) as parent, np.load(args.tracked_samples, allow_pickle=False) as tracked:
        score(dict(parent), dict(tracked), cfg, parent_cfg, args.output)


if __name__ == "__main__":
    main()
