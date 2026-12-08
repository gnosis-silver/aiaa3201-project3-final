"""Replay TUM held-out and naturally missing depth comparisons from saved points."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tum_hole_geometry import agreement, depth_m, sample_grid, valid


STAGE = "tum-hole-reprojection"
SPEC = Path(__file__).with_name("tum_hole_spec.json")
ARMS = ("copy", "short_past", "short_agreement", "short_visible", "wide_visible", "corroborated")
REGIONS = ("all", "under_2m", "2_to_4m", "4m_plus", "near_depth_edge", "near_hole", "interior")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_points(path, cfg):
    with np.load(path, allow_pickle=False) as f:
        data = {name: f[name] for name in f.files}
    np.testing.assert_array_equal(data["uv"], sample_grid(cfg))
    shape = (len(data["target"]), len(data["uv"]))
    assert data["target"].dtype == np.uint16 and data["target"].shape == shape
    assert data["copy"].shape == shape
    for name, width in (("predictions", 2), ("projected", 4), ("visible", 2), ("regions", 3)):
        assert data[name].shape == (*shape, width)
    assert np.isfinite(data["predictions"]).all() and (data["predictions"] > 0).all()
    for name in ("copy", "projected"):
        assert valid(data[name], cfg["sensor_range_m"]).sum() + (data[name] == 0).sum() == data[name].size
    return data


def arm_values(data, cfg):
    past, future, long_past, long_future = np.moveaxis(data["projected"].astype(float), -1, 0)
    copy = data["copy"].astype(float)
    agrees = agreement(past, future, cfg)
    near_gate, far_gate = np.moveaxis(data["visible"], -1, 0)
    assert not (near_gate & ~agrees).any() and not (far_gate & ~agreement(long_past, long_future, cfg)).any()
    short, wide = (past + future) / 2, (long_past + long_future) / 2
    cross = near_gate & far_gate & agreement(short, wide, cfg)
    required = (copy > 0, past > 0, agrees, near_gate, far_gate, cross)
    return dict(zip(ARMS, zip((copy, past, short, short, wide, short), required, strict=True), strict=True)), wide


def abs_cm_fields(error, cfg):
    return dict(mae_cm=float(100 * error.mean()), median_cm=float(100 * np.median(error)),
                p90_cm=float(100 * np.quantile(error, .9)), over_5cm=float(np.mean(error > cfg["report_error_threshold_m"])))


def quality_row(region, cohort, arm, reference, values, keep, cfg):
    n, count = int(region.sum()), int(keep.sum())
    metrics = dict(mae_cm=None, median_cm=None, p90_cm=None, over_5cm=None)
    if count and cohort == "held_measurement":
        metrics = abs_cm_fields(abs(values[keep] - reference[keep]), cfg)
    return dict(candidate=arm, eligible=n, accepted=count, coverage=count/n if n else None, **metrics)


def model_score(estimates, ref):
    errors = abs(estimates - ref[:, None]) / ref[:, None]
    a, b = errors.mean(axis=0)
    return dict(raw_absrel=float(a), strict_absrel=float(b), strict_change=float(b-a),
                strict_better_pixels=int((errors[:, 1] < errors[:, 0]).sum()),
                strict_worse_pixels=int((errors[:, 1] > errors[:, 0]).sum()))


def groups_for(target, data, cfg):
    seen = valid(target, cfg["sensor_range_m"])
    no_read = target == 0
    edge, near_missing, near_read = np.moveaxis(data["regions"], -1, 0)
    shape = {"held_measurement": (seen, target, near_missing),
             "natural_zero": (no_read, data["predictions"][..., 0], near_read)}
    for cohort, (eligible, depth, rim) in shape.items():
        domains = (eligible, depth < 2, (depth >= 2) & (depth < 4), depth >= 4, edge, rim, ~rim & ~edge)
        yield cohort, {label: eligible & mask for label, mask in zip(REGIONS, domains, strict=True)}


def per_recording(data, frames, cfg):
    reference = depth_m(data["target"])
    predictions = data["predictions"].astype(float)
    values, wide = arm_values(data, cfg)
    subsets = defaultdict(list)
    for i, frame in enumerate(frames):
        subsets[frame["sequence"]].append(i)
    subsets["all_recordings"] = list(range(len(frames)))
    quality, effects, copy_checks, per_frame = [], [], [], []
    for cohort, masks in groups_for(reference, data, cfg):
        for sequence, indices in subsets.items():
            for region, full in masks.items():
                domain = full[indices]
                base = dict(sequence=sequence, cohort=cohort, region=region)
                for arm, (z, accepted) in values.items():
                    used = accepted[indices] & domain
                    quality.append(dict(**base, **quality_row(domain, cohort, arm, reference[indices], z[indices], used, cfg)))
                for arm in ("unfiltered", "short_visible", "corroborated"):
                    if arm == "unfiltered":
                        if cohort == "natural_zero":
                            continue
                        used = domain
                        references = (("target_sensor", reference),)
                    else:
                        z, accepted = values[arm]
                        used = domain & accepted[indices]
                        references = [("short_pair", z)]
                        if cohort == "held_measurement":
                            references.append(("target_sensor", reference))
                        if arm == "corroborated":
                            references.append(("wide_pair", wide))
                    if used.any():
                        for name, compare in references:
                            effects.append(dict(**base, accepted_by=arm, evaluated_reference=name, points=int(used.sum()),
                                                **model_score(predictions[indices][used], compare[indices][used])))
                if cohort == "held_measurement" and region in ("all", "near_hole", "near_depth_edge"):
                    a, ua = values["copy"]
                    b, ub = values["short_past"]
                    keep = domain & ua[indices] & ub[indices] & values["short_visible"][1][indices]
                    if keep.any():
                        truth = reference[indices][keep]
                        for name, guess in (("copy", a), ("same_frame_projected", b)):
                            errors = abs(guess[indices][keep] - truth)
                            copy_checks.append(dict(sequence=sequence, region=region, candidate=name,
                                                    points=int(keep.sum()), **abs_cm_fields(errors, cfg)))
        mask = masks["all"]
        for i, frame in enumerate(frames):
            header = {key: frame[key] for key in ("sequence", "frame", "block")}
            for arm, (z, accepted) in values.items():
                used = mask[i] & accepted[i]
                per_frame.append(dict(**header, cohort=cohort,
                                      **quality_row(mask[i], cohort, arm, reference[i], z[i], used, cfg)))
    return quality, effects, copy_checks, per_frame


def make_figure(path, quality, effects, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(r["sequence"], r["cohort"], r["region"], r["candidate"]): r for r in quality}
    methods = ("short_past", "short_agreement", "short_visible", "corroborated")
    titles = ("One view", "Two agree", "Two + visibility", "Four views")
    hs, missing = "held_measurement", "natural_zero"
    colors = ("#497688", "#b36a48", "#6b8263")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), layout="constrained")
    x = np.arange(len(methods))
    for k, (cohort, title) in enumerate(((hs, "Held readings"), (missing, "Natural holes"))):
        coverage = [100 * lookup["all_recordings", cohort, "all", arm]["coverage"] for arm in methods]
        axes[0, 0].bar(x + (k-.5)*.36, coverage, .36, color=colors[k], label=title)
    axes[0, 0].set(title="How many locations get a depth", ylabel="Coverage (%)", xticks=x, xticklabels=titles, ylim=(0, 100))
    axes[0, 0].legend(frameon=False)
    for k, (region, title) in enumerate((("all", "All"), ("near_hole", "Beside a hole"), ("near_depth_edge", "Beside depth edge"))):
        tails = [lookup["all_recordings", hs, region, arm]["p90_cm"] for arm in methods]
        axes[0, 1].bar(x + (k-1)*.24, [float('nan') if value is None else value for value in tails], .24, color=colors[k], label=title)
    axes[0, 1].set(title="Test against held target readings", ylabel="90th percentile error (cm)", xticks=x, xticklabels=titles)
    axes[0, 1].legend(frameon=False, fontsize=8)

    recordings = cfg["sequences"]
    captions = ("xyz", "desk", "structure near", "office")
    xx = np.arange(len(recordings))
    for k, (domain, label) in enumerate((("near_hole", "Rim"), ("interior", "Beyond rim and edge"))):
        values = [lookup[seq, missing, domain, "corroborated"]["coverage"] for seq in recordings]
        axes[1, 0].bar(xx + (k-.5)*.36, [100 * item if item is not None else float('nan') for item in values],
                       .36, color=colors[k], label=label)
    axes[1, 0].set(title="Four-view depth in natural holes", ylabel="Coverage (%)", xticks=xx, xticklabels=captions)
    axes[1, 0].legend(frameon=False, fontsize=8)
    book = {(r["sequence"], r["cohort"], r["evaluated_reference"]): r["strict_change"] for r in effects
            if r["accepted_by"] == "corroborated" and r["region"] == "all"}
    lines = ((hs, "target_sensor", "Held · sensor"), (missing, "short_pair", "Hole · short pair"), (missing, "wide_pair", "Hole · wide pair"))
    for k, (cohort, name, title) in enumerate(lines):
        score = [100 * book.get((seq, cohort, name), float('nan')) for seq in recordings]
        axes[1, 1].bar(xx + (k-1)*.24, score, .24, color=colors[k], label=title)
    axes[1, 1].axhline(0, color="#43494d", linewidth=.8)
    axes[1, 1].set(title="strict003 on the same four-view support", ylabel="AbsRel change from raw (pp)", xticks=xx, xticklabels=captions)
    axes[1, 1].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_scores(source, output, cfg):
    frames = read_json(source / "source-frames.json")["frames"]
    data = read_points(source / "sampled-points.npz", cfg)
    assert len(frames) == len(data["target"]) and len({(x["sequence"], x["frame"]) for x in frames}) == len(frames)
    quality, effects, comparison, per_frame = per_recording(data, frames, cfg)
    for name, rows in (("coverage-quality", quality), ("model-comparison", effects), ("copy-vs-projection", comparison), ("per-frame", per_frame)):
        write_csv(output / f"{name}.csv", rows)
    measured = valid(depth_m(data["target"]), cfg["sensor_range_m"])
    none = data["target"] == 0
    result = dict(frames=len(frames), recordings=len({x["sequence"] for x in frames}), lattice_points=len(data["uv"]),
                  held_measurement_points=int(measured.sum()), natural_zero_points=int(none.sum()),
                  other_nonzero_points=int((~measured & ~none).sum()),
                  complete_short_pairs=sum(all(source is not None for source in row["sources"][:2]) for row in frames),
                  complete_all_pairs=sum(all(source is not None for source in row["sources"]) for row in frames),
                  coverage_quality=quality, model_comparison=effects, copy_vs_projection=comparison)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    make_figure(output / "coverage-and-accuracy.png", quality, effects, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = read_json(args.run / "run.json")
    assert receipt["stage"] == STAGE and receipt["status"] == "completed"
    for key, value in receipt["output_sha256"].items():
        assert digest(args.run / Path(key).name) == value, key
    for file in (SPEC, Path(__file__).resolve(), SPEC.with_name("tum_hole_geometry.py"),
                 SPEC.parents[1] / "research_round28_20261120/camera_math.py"):
        key = file.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert digest(file) == receipt["source_sha256"][key], key
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.output, read_json(SPEC)[STAGE])


if __name__ == "__main__":
    main()
