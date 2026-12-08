"""Replay static 3D line measurements on a CPU from frozen TUM endpoint samples."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("latest", "median_length", "median_depth", "pose_compensated")
INPUTS = ("raw", "strict003", "sensor")
METRICS = ("mae_cm", "seed_mae_cm", "step_cm", "bad_fraction", "persistently_wrong")


def length(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1)


def readouts(rays, depth, rotation, center, observations):
    points = rays * depth[..., None]
    per_view_length = length(points)
    world = np.einsum("ntij,ntej->ntei", rotation, points) + center[:, :, None, :]
    values = defaultdict(list)
    for end in range(observations - 1, depth.shape[1]):
        history = slice(end - observations + 1, end + 1)
        last_rays = rays[:, end]
        relative = world[:, history] - center[:, end, None, None]
        aligned = np.einsum("ntej,nj->nte", relative, rotation[:, end, :, 2])
        median_z = np.median(depth[:, history], axis=1)
        median_aligned = np.median(aligned, axis=1)
        values["latest"].append(per_view_length[:, end])
        values["median_length"].append(np.median(per_view_length[:, history], axis=1))
        values["median_depth"].append(length(last_rays * median_z[..., None]))
        values["pose_compensated"].append(length(last_rays * median_aligned[..., None]))
    return {key: np.column_stack(series) for key, series in values.items()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[row["sequence"], row["clip"]].append([row[field] for field in METRICS])
    by_recording = defaultdict(list)
    for (sequence, _), measurements in by_clip.items():
        by_recording[sequence].append(np.mean(measurements, axis=0))
    recording = {key: np.mean(values, axis=0) for key, values in sorted(by_recording.items())}
    mean = np.mean(list(recording.values()), axis=0)
    return dict(zip(METRICS, mean.tolist()), pairs=len(rows), clips=len(by_clip), recordings=len(recording),
                by_recording={key: dict(zip(METRICS, values.tolist())) for key, values in recording.items()})


def plot(destination, totals, trace, reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("Latest frame", "Median length", "Median depth", "Pose + median depth")
    colors = ("#5a6573", "#137d70", "#b66b38", "#5c62ae")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout="constrained")
    for ax, metric, title in zip(axes[:2], ("step_cm", "mae_cm"),
                                 ("Change between readings", "Error against RGB-D"), strict=True):
        values = [totals["all"]["raw"][method][metric] for method in METHODS]
        ax.barh(names, values, color=colors)
        ax.set(title=title, xlabel="Centimeters")
        ax.set_xlim(0, max(values) * 1.25)
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=4)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[2]
    ax.axhline(reference, linestyle="--", label="RGB-D reference", color="#252b35", linewidth=1)
    for key, color, label in zip(METHODS[:2], colors[:2], names[:2], strict=True):
        ax.plot([row["frame"] for row in trace], [row[key] for row in trace], "o-", color=color, label=label)
    ax.set(title="Example with a persistent error", xlabel="RGB frame index", ylabel="Reported length (cm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def score(bundle, cfg, output):
    rays, rotation, center = (bundle[key] for key in ("rays", "rotation", "center"))
    observations = cfg["causal_observations"]
    true_views = length(rays * bundle["sensor"][..., None])
    reference = np.median(true_views[:, 1:], axis=1) * 100
    seed = true_views[:, 0] * 100
    assert len(reference) > 0 and (reference > 0).all()
    pose_check = readouts(rays, bundle["pose"], rotation, center, observations)
    pose_error = {key: float(np.max(np.abs(values * 100 - seed[:, None]))) for key, values in pose_check.items()}
    assert max(pose_error[key] for key in ("latest", "median_length", "pose_compensated")) < 1e-8

    all_rows = []
    for source in INPUTS:
        values = readouts(rays, bundle[source], rotation, center, observations)
        for method, measurements in values.items():
            cm = measurements * 100
            error = cm - reference[:, None]
            tolerance = cfg["large_error_cm"]
            mae = np.mean(np.abs(error), axis=1)
            seed_mae = np.mean(np.abs(cm - seed[:, None]), axis=1)
            steps = np.mean(np.abs(np.diff(cm, axis=1)), axis=1)
            bad = np.mean(np.abs(error) > tolerance, axis=1)
            persistent = np.all(error > tolerance, axis=1) | np.all(error < -tolerance, axis=1)
            columns = zip(mae, seed_mae, steps, bad, persistent, strict=True)
            for i, (abs_error, seed_error, step, large, same_side) in enumerate(columns):
                identity = {key: str(bundle[key][i]) for key in ("sequence", "clip", "orientation", "kind")}
                all_rows.append(dict(pair=i, **identity, source=source, method=method, seed_cm=seed[i],
                                     reference_cm=reference[i], mae_cm=abs_error, seed_mae_cm=seed_error,
                                     step_cm=step, bad_fraction=large, persistently_wrong=int(same_side)))
        if source == "raw":
            stable_errors = np.flatnonzero(np.all(np.abs(values["median_length"] * 100 - reference[:, None])
                                                  > cfg["large_error_cm"], axis=1))
            choices = stable_errors if len(stable_errors) else np.arange(len(reference))
            spread = np.ptp(values["median_length"], axis=1)
            example = int(choices[np.argmin(spread[choices])])
            times = bundle["frame_indices"][example, observations - 1:]
            trace = [dict(frame=int(frame), **{key: float(item[example, j] * 100) for key, item in values.items()})
                     for j, frame in enumerate(times)]

    selectors = {"all": all_rows}
    selectors.update({key: [r for r in all_rows if r[field] == key]
                      for field in ("orientation", "kind") for key in sorted(set(bundle[field]))})
    totals = {group: {source: {method: summarize([r for r in rows if r["source"] == source and r["method"] == method])
                              for method in METHODS} for source in INPUTS}
              for group, rows in selectors.items()}
    seed_agreement = {"median_cm": float(np.median(abs(seed - reference))),
                      "p95_cm": float(np.quantile(abs(seed - reference), .95))}
    report = dict(pairs=len(reference), paired_windows=int(len(reference) * len(times)),
                  reference_agreement=seed_agreement, exact_geometry_max_error_cm=pose_error,
                  metrics=totals, example=dict(pair=example, clip=str(bundle["clip"][example]),
                  orientation=str(bundle["orientation"][example]), reference_cm=float(reference[example])))
    write_csv(output / "per-segment.csv", all_rows)
    write_csv(output / "example.csv", trace)
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(output / "ruler.png", totals, trace, reference[example])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("tum_ruler_spec.json"))
    args = parser.parse_args()
    cfg = json.loads(args.spec.read_text(encoding="utf-8-sig"))["tum-ruler"]
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.samples, allow_pickle=False) as bundle:
        score(bundle, cfg, args.output)


if __name__ == "__main__":
    main()
