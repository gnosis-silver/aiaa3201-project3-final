"""Reproduce regional video-depth tables and figure from CPU score evidence."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


STAGE = "video-region-motion"
SPEC = Path(__file__).with_name("video_region_motion_spec.json")
MODELS = ("DAv2", "VDA")
REGIONS = ("rgb_interior", "rgb_edge")
MOTION = ("under_0_5", "0_5_to_2", "at_least_2")
MASKS = ("common", "checked")
TUM_REGIONS = ("all", "depth_edge", "depth_interior")
TUM_FIELDS = ("edge", "flow_valid", "flow_distance_px", "pose_truth", "sensor_truth",
              "DAv2_pose_step", "DAv2_flow_step", "VDA_pose_step", "VDA_flow_step")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def external_quantile(hist, q):
    counts = np.cumsum(hist)
    if counts[-1] == 0:
        return None, None, None
    bins = len(hist) - 1
    rank = q * int(counts[-1] - 1)
    first, last = np.searchsorted(counts, [np.floor(rank), np.ceil(rank)], side="right")
    w = rank % 1
    lo = ((1 - w)*first + w*last) / bins
    hi = ((1 - w)*min(first + 1, bins) + w*min(last + 1, bins)) / bins
    return float((lo + hi) / 2), float(lo), float(hi)


def read_counts(path, clips):
    totals = {clip: np.zeros((3, 2, 3), dtype=np.int64) for clip in clips}
    pair_totals = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name, frame, cell = row["clip"], int(row["frame"]), int(row["cell"])
            counts = [int(row[key]) for key in ("available", "common", "checked")]
            assert 0 <= counts[2] <= counts[1] <= counts[0]
            assert 0 <= cell < 6 and cell not in pair_totals[name, frame]
            pair_totals[name, frame].add(cell)
            totals[name][:, cell // 3, cell % 3] += counts
    assert all(len(cells) == 6 for cells in pair_totals.values())
    return totals, len(pair_totals)


def external_scores(order, hists, counts, cfg):
    rows = []
    areas = {"all": slice(None), **{name: slice(i, i+1) for i, name in enumerate(REGIONS)}}
    speeds = {"all": slice(None), **{name: slice(i, i+1) for i, name in enumerate(MOTION)}}
    for name, hist in zip(order, hists, strict=True):
        assert hist.shape == (2, 2, 2, 3, cfg["histogram_bins"]+1)
        counts_in_hist = hist.sum(axis=-1)
        broadcast = np.broadcast_to(counts[name][1:, None], counts_in_hist.shape)
        np.testing.assert_array_equal(counts_in_hist, broadcast)
        for area, region in areas.items():
            for speed, bins in speeds.items():
                available, common, checked = counts[name][:, region, bins].sum(axis=(1, 2))
                stats = hist[:, :, region, bins].sum(axis=(2, 3))
                for mask, all_counts, points in zip(MASKS, stats, (common, checked), strict=True):
                    row = dict(clip=name, region=area, speed=speed, mask=mask, available=int(available),
                               common=int(common), checked=int(checked), points=int(points),
                               checked_of_common=float(checked / common) if common else None,
                               common_of_available=float(common / available) if available else None)
                    intervals = {}
                    for owner, values in zip(MODELS, all_counts, strict=True):
                        assert values.sum() == points
                        for label, q in (("median", .50), ("p95", .95)):
                            estimate, lo, hi = external_quantile(values, q)
                            row[f"{owner}_{label}"] = estimate
                            intervals[owner, label] = (lo, hi)
                    for label in ("median", "p95"):
                        da, vda = (row[f"{m}_{label}"] for m in MODELS)
                        low_da, high_da = intervals["DAv2", label]
                        low_vda, high_vda = intervals["VDA", label]
                        eligible = points >= cfg["minimum_external_clip_points"] and low_da is not None and low_da > 0
                        row[f"{label}_reduction_pct"] = 100. * (1. - vda / da) if eligible else None
                        row[f"{label}_definitely_lower"] = int(high_vda < low_da) if eligible else None
                        row[f"{label}_definitely_higher"] = int(low_vda > high_da) if eligible else None
                    rows.append(row)
    return rows


def average(items, key):
    values = [row[key] for row in items if row[key] is not None]
    return float(np.mean(values)) if values else None


def external_totals(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["region"], row["speed"], row["mask"]].append(row)
    out = []
    for (region, speed, mask), members in groups.items():
        valid = [r for r in members if r["median_reduction_pct"] is not None]
        out.append(dict(region=region, speed=speed, mask=mask, clips=len(valid), points=sum(r["points"] for r in members),
                        common=sum(r["common"] for r in members), checked=sum(r["checked"] for r in members),
                        checked_of_common=average(members, "checked_of_common"),
                        common_of_available=average(members, "common_of_available"),
                        median_reduction_pct=average(valid, "median_reduction_pct"),
                        p95_reduction_pct=average(members, "p95_reduction_pct"),
                        median_lower_in_vda=sum(r["median_definitely_lower"] for r in valid),
                        median_higher_in_vda=sum(r["median_definitely_higher"] for r in valid)))
    return out


def describe_tum(index, contents, tolerance):
    assert {r["key"] for r in index} == set(contents.files)
    rows = []
    for pair in index:
        points = contents[pair["key"]]
        assert points.shape[1] == len(TUM_FIELDS)
        edge, flow, distance = (points[:, k] for k in range(3))
        assert np.isin(edge, (0, 1)).all() and np.isin(flow, (0, 1)).all()
        flow = flow.astype(bool) & (distance <= tolerance)
        e = edge.astype(bool)
        for area, in_region in zip(TUM_REGIONS, (np.ones(len(e), bool), e, ~e), strict=True):
            eligible = int(in_region.sum())
            for use_flow, domain in enumerate(("geometry", "flow_close")):
                mask = in_region & flow if use_flow else in_region
                a = points[mask, :]
                p, s = a[:, 3:5].T
                row = {k: pair[k] for k in ("clip", "sequence", "kind", "lag", "first", "last", "elapsed_s")}
                row.update(region=area, domain=domain, geometry_points=eligible, points=len(a))
                row["zero_pose_error_sum"] = float(np.abs(p).sum())
                for m, name in enumerate(MODELS):
                    gain, gap = pair["fits"][name]
                    pose, at_flow = a[:, 5 + m*2:7 + m*2].T
                    row[f"{name}_pose_residual_sum"] = float(np.abs(pose).sum() / gap)
                    row[f"{name}_pose_error_sum"] = float(np.abs(pose * gain - p).sum())
                    row[f"{name}_sensor_error_sum"] = float(np.abs(pose * gain - s).sum())
                    row[f"{name}_flow_residual_sum"] = float(np.abs(at_flow).sum() / gap) if use_flow else None
                    row[f"{name}_flow_error_sum"] = float(np.abs(at_flow * gain - p).sum()) if use_flow else None
                rows.append(row)
    return rows


def pool_tum(rows):
    groups = defaultdict(list)
    values = [k.removesuffix("_sum") for k in rows[0] if k.endswith("_sum")]
    for r in rows:
        groups[r["sequence"], r["clip"], r["lag"], r["region"], r["domain"]].append(r)
    clips = []
    for key, items in groups.items():
        sequence, clip, lag, region, domain = key
        n = sum(r["points"] for r in items)
        total = sum(r["geometry_points"] for r in items)
        row = dict(sequence=sequence, clip=clip, lag=lag, region=region, domain=domain, points=n,
                   geometry_points=total, support=n / total if total else None, pairs=sum(r["points"] > 0 for r in items))
        for k in values:
            raw = [r[k+"_sum"] for r in items if r[k+"_sum"] is not None]
            row[k] = sum(raw) / n if raw and n else None
        clips.append(row)
    groups = defaultdict(list)
    for row in clips:
        groups[row["lag"], row["region"], row["domain"]].append(row)
    out = []
    for (lag, region, domain), items in groups.items():
        by_recording = defaultdict(list)
        for row in items:
            if row["points"]:
                by_recording[row["sequence"]].append(row)
        record_means = [{k: average(members, k) for k in values} for members in by_recording.values()]
        stats = {k: average(record_means, k) for k in values}
        points = sum(r["points"] for r in items)
        geometry = sum(r["geometry_points"] for r in items)
        out.append(dict(lag=lag, region=region, domain=domain, clips=sum(len(g) for g in by_recording.values()),
                        recordings=len(by_recording), points=points, geometry_points=geometry,
                        support=points/geometry if geometry else None, **stats))
    return clips, out


def draw(path, external, tum):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.3), layout="constrained")
    bank = {(r["region"], r["speed"]): r for r in external if r["mask"] == "checked"}
    for ax, field, mult, title, low, high in (
        (axes[0,0], "median_reduction_pct", 1, "VDA residual reduction on checked pixels (%)", 0, 100),
        (axes[0,1], "checked_of_common", 100, "Pixels kept after the flow check (%)", 0, 100),
    ):
        values = np.array([[mult * bank[region, motion][field] if bank[region, motion][field] is not None else np.nan
                            for motion in MOTION] for region in ("rgb_edge", "rgb_interior")])
        ax.imshow(values, cmap="YlGnBu", vmin=low, vmax=high, aspect="auto")
        for (i,j), val in np.ndenumerate(values):
            if np.isfinite(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color="white" if val >= 74 else "#213048")
        ax.set(title=title, xticks=(0,1,2), xticklabels=("<0.5 px", "0.5–2 px", "≥2 px"),
               yticks=(0,1), yticklabels=("RGB edge band", "Interior"))
    comparison = {(r["lag"], r["region"]): r for r in tum if r["domain"] == "flow_close"}
    panels = [(lag, region) for lag in sorted({r["lag"] for r in tum}) for region in TUM_REGIONS[1:]]
    labels = [f"{lag} frame{'s' if lag > 1 else ''}\n{'Edge' if region == 'depth_edge' else 'Interior'}"
              for lag, region in panels]
    positions = np.arange(len(panels))
    for ax, key, mult, title, unit in (
        (axes[1,0], "flow_residual", 100, "TUM change after following optical flow", "Residual (% of prefix span)"),
        (axes[1,1], "pose_error", 1, "TUM error in the same point’s depth change", "Error (inverse metres)"),
    ):
        for i, (name, color) in enumerate(zip(MODELS, ("#aa6747", "#237c75"), strict=True)):
            values = [comparison[p][f"{name}_{key}"] for p in panels]
            ax.bar(positions + (i-.5)*.35, [mult * v if v is not None else np.nan for v in values],
                   width=.33, label=name, color=color)
        ax.set(title=title, ylabel=unit, xticks=positions, xticklabels=labels)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def to_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_scores(run, output, cfg):
    metadata = read_json(run / "inputs.json")
    ext_counts, n_pairs = read_counts(run / "external-pairs.csv", metadata["external"])
    with np.load(run / "external-region-hists.npz", allow_pickle=False) as ext:
        ranked = external_scores(metadata["external"], ext["counts"], ext_counts, cfg)
    external = external_totals(ranked)
    assert metadata["fields"] == list(TUM_FIELDS)
    with np.load(run / "tum-regional-points.npz", allow_pickle=False) as tum:
        tracks = describe_tum(metadata["tum"], tum, metadata["retained_tum_point_tolerance_px"])
        clips, recording_equal = pool_tum(tracks)
    to_csv(output / "external-by-clip.csv", ranked)
    to_csv(output / "tum-per-pair.csv", tracks)
    to_csv(output / "tum-by-clip.csv", clips)
    draw(output / "video-regional-scores.png", external, recording_equal)
    result = dict(external_frame_pairs=n_pairs, external_clip_rows=len(ranked), tum_frame_pairs=len(metadata["tum"]),
                  tum_pair_rows=len(tracks), tum_clip_rows=len(clips), external=external, tum=recording_equal)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = read_json(args.run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == STAGE
    for relative, digest in receipt["output_sha256"].items():
        assert hashlib.sha256((args.run / Path(relative).name).read_bytes()).hexdigest() == digest, relative
    for path in (SPEC, Path(__file__)):
        relative = path.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["source_sha256"][relative]
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.output, read_json(SPEC)[STAGE])


if __name__ == "__main__":
    main()
