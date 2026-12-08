"""Rebuild the TUM subpixel sampling comparisons from the saved four-tap evidence."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from video_region_motion_scores import MODELS, average, read_json, to_csv


STAGE = "tum-edge-sampling"
SPEC = Path(__file__).with_name("tum_edge_sampling_spec.json")
SAMPLERS = ("bilinear", "nearest", "same_surface")
NEIGHBORS = ((0, 1), (0, 2), (1, 3), (2, 3))
FIELDS = ("near", "flow_close", "last_x", "last_y", "previous_z", "pose_z",
          "sensor00", "sensor10", "sensor01", "sensor11", "DAv2_before", "VDA_before",
          "DAv2_00", "DAv2_10", "DAv2_01", "DAv2_11", "VDA_00", "VDA_10", "VDA_01", "VDA_11")


def describe_support(uv, taps, z, cfg, policy):
    fx, fy = (uv - np.floor(uv)).T
    weights = np.column_stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy))
    active = weights > 1e-12
    live = (taps >= policy["sensor_range_m"][0]) & (taps <= policy["sensor_range_m"][1])
    tolerance = np.maximum(policy["pair_depth_absolute_tolerance_m"], policy["pair_depth_relative_tolerance"] * z)
    agrees = live & active & (np.abs(taps-z[:, None]) <= tolerance[:, None])
    confirmed = np.zeros(len(z), dtype=bool)
    adjacent_agrees = np.zeros_like(confirmed)
    for a,b in NEIGHBORS:
        za, zb = taps[:, a], taps[:, b]
        limit = np.maximum(cfg["edge_absolute_m"], cfg["edge_relative"] * np.minimum(za, zb))
        confirmed |= active[:,a] & active[:,b] & live[:,a] & live[:,b] & (np.abs(za-zb) >= limit)
        adjacent_agrees |= agrees[:,a] & agrees[:,b]
    nearest = (fx >= .5).astype(np.intp) + 2*(fy >= .5)
    coverage = np.sum(weights * agrees, axis=1)
    return dict(weights=weights, coverage=coverage, agrees=agrees, adjacent=adjacent_agrees, cross=confirmed,
                gap=np.any(active & ~live, axis=1), nearest=nearest)


def sample_methods(taps, support):
    weights, agree = support["weights"], support["agrees"]
    agreeing_weights = weights * agree
    same = np.full(len(taps), np.nan)
    np.divide((agreeing_weights*taps).sum(axis=1), support["coverage"], where=support["coverage"]>0., out=same)
    return np.column_stack(((weights*taps).sum(axis=1),
                            taps[np.arange(len(taps)), support["nearest"]], same))


def controlled_check(policy, cfg):
    uv = np.array([[.25,.20], [.25,.20], [.25,.20]])
    sensed = np.array([[1.4, 2.2, 1.4, 2.2], [1.4, 0., 1.4, 0.], [1.4]*4])
    sample = np.array([[.7, .3, .7, .3]]*3)
    grouping = describe_support(uv, sensed, np.array([1.4]*3), cfg, policy)
    assert grouping["cross"].tolist() == [True,False,False]
    assert grouping["gap"].tolist() == [False,True,False]
    np.testing.assert_allclose(grouping["coverage"], [.75,.75,1.], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sample_methods(sample, grouping), [[.6,.7,.7], [.6,.7,.7], [.6,.7,.6]], atol=1e-12, rtol=0)


def groups_for(table, support, name, cfg):
    count = len(table)
    if name == "screened_pose":
        return (("all", np.ones(count,dtype=bool)), ("near_edge", table[:,0]>0.),
                ("flow_close_near_edge", (table[:,0]>0.) & (table[:,1]>0.)))
    if name == "screened_flow":
        return (("all", np.ones(count,dtype=bool)), ("near_edge", table[:,0]>0.))
    cross, gap = support["cross"], support["gap"]
    strict = support["coverage"] >= cfg["strict_same_side_weight"]
    return (("cross", cross), ("cross_only", cross & ~gap), ("gap_only", gap & ~cross),
            ("strict_cross", strict & cross))


def pair_rows(data, metadata, cfg, policy):
    record_fields = ("clip", "sequence", "kind", "lag", "first", "last", "elapsed_s")
    result = []
    expected = set()
    for item in metadata:
        prefix = item["key"]
        for name in ("screened_pose", "screened_flow", "edge_check"):
            key = f"{prefix}__{name}"
            expected.add(key)
            table = data[key]
            assert table.ndim == 2 and table.shape[1] == len(FIELDS) and np.isfinite(table).all()
            near, checked = table[:, :2].T
            assert np.isin(near, (0.,1.)).all() and np.isin(checked, (0.,1.)).all()
            uv, start_z, pose_z, sensor = table[:, 2:4], table[:, 4], table[:, 5], table[:, 6:10]
            assert np.all(start_z > 0) and np.all(pose_z>0)
            support = describe_support(uv, sensor, pose_z, cfg, policy)
            if name == "edge_check":
                assert np.all(support["cross"] | support["gap"])
                assert np.all(support["coverage"] >= cfg["minimum_same_side_weight"])
                assert np.all(support["adjacent"])
            diffs = [sample_methods(table[:, 12+4*m:16+4*m], support)-table[:, 10+m,None] for m in range(2)]
            true_change = 1./pose_z - 1./start_z
            available = support["coverage"] > 0.
            for group, mask in groups_for(table, support, name, cfg):
                common = mask & available
                cross = support["cross"] & mask
                gap = support["gap"] & mask
                row = {k: item[k] for k in record_fields}
                row.update(cohort=name, group=group, points=int(mask.sum()), matched=int(common.sum()),
                           confirmed_cross=int(cross.sum()), missing_taps=int(gap.sum()),
                           nearest_disagrees=int((mask & ~support["agrees"][np.arange(len(table)), support["nearest"]]).sum()))
                row["zero_change_error_sum"] = float(np.abs(true_change[common]).sum())
                for m, owner in enumerate(MODELS):
                    gain, span = item["fits"][owner]
                    located = diffs[m][common]
                    change_errors = np.abs(gain*located - true_change[common,None]).sum(axis=0)
                    residuals = np.abs(located).sum(axis=0)/span
                    for j, sampler in enumerate(SAMPLERS):
                        row[f"{owner}_{sampler}_error_sum"] = float(change_errors[j])
                        row[f"{owner}_{sampler}_residual_sum"] = float(residuals[j])
                result.append(row)
    assert set(data.files) == expected
    return result


def summarize(rows):
    accum = defaultdict(list)
    keys = ("cohort", "group", "lag", "sequence", "clip")
    metric = tuple(k.removesuffix("_sum") for k in rows[0] if k.endswith("_sum"))
    counts = ("points","matched","confirmed_cross","missing_taps","nearest_disagrees")
    for row in rows:
        accum[tuple(row[k] for k in keys)].append(row)
    clips = []
    for tag, items in accum.items():
        row = dict(zip(keys, tag, strict=True))
        row.update({k: sum(x[k] for x in items) for k in counts})
        n = row["matched"]
        row.update({k: sum(x[k+"_sum"] for x in items)/n if n else None for k in metric})
        clips.append(row)
    by_recording = defaultdict(list)
    for row in clips:
        by_recording[tuple(row[k] for k in keys[:4])].append(row)
    recordings = []
    for tag, members in by_recording.items():
        available = [r for r in members if r["matched"]]
        recordings.append(dict(**dict(zip(keys[:4], tag, strict=True)),
                               **{k: sum(r[k] for r in members) for k in counts},
                               clips=len(available), **{k: average(available, k) for k in metric}))
    grouped = defaultdict(list)
    for row in recordings:
        grouped[tuple(row[k] for k in keys[:3])].append(row)
    output = []
    for tag, members in grouped.items():
        available = [r for r in members if r["matched"]]
        output.append(dict(**dict(zip(keys[:3], tag, strict=True)), **{k: sum(r[k] for r in members) for k in counts},
                           clips=sum(r["clips"] for r in available), recordings=len(available),
                           **{k: average(available, k) for k in metric}))
    return clips, recordings, output


def sensitivity(rows, recordings):
    crossed_pairs = {(r["clip"], r["first"], r["last"]) for r in rows
                     if r["cohort"] == "edge_check" and r["group"] == "cross" and r["matched"]}
    screened = [r for r in rows if r["cohort"] == "screened_pose" and r["group"] == "near_edge"
                and (r["clip"], r["first"], r["last"]) in crossed_pairs]
    _, _, same_frames = summarize(screened)
    leave_one_out = []
    errors = tuple(f"{name}_{method}_error" for name in MODELS for method in SAMPLERS)
    for lag in sorted({r["lag"] for r in recordings}):
        group = [r for r in recordings if r["cohort"] == "edge_check" and r["group"] == "cross"
                 and r["lag"] == lag and r["matched"]]
        for omitted in group:
            included = [r for r in group if r["sequence"] != omitted["sequence"]]
            leave_one_out.append(dict(lag=lag, omitted=omitted["sequence"], points_omitted=omitted["matched"],
                                      retained_points=sum(r["matched"] for r in included),
                                      **{k: average(included, k) for k in errors}))
    return same_frames, leave_one_out


def draw(path, summary, recordings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(r["cohort"],r["group"],r["lag"]):r for r in summary}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
    scenarios = (
        ("screened_pose","near_edge",15,"Previously screened near edges"),
        ("edge_check","cross",1,"Measured crossed edges · adjacent"),
        ("edge_check","cross",15,"Measured crossed edges · 15 frames"),
    )
    names = ("Bilinear", "Nearest", "Same-side\nsensor guide")
    scale = 1.18 * max(lookup[bank, group, lag][f"{name}_{sampler}_error"] or 0.
                       for bank, group, lag, _ in scenarios for name in MODELS for sampler in SAMPLERS)
    for ax, (bank, group, lag, title) in zip(axes.flat[:3], scenarios, strict=True):
        row = lookup[bank, group, lag]
        slots = np.arange(3)
        for m, (owner,color) in enumerate(zip(MODELS,("#aa6747","#237c75"),strict=True)):
            values = [row[f"{owner}_{method}_error"] for method in SAMPLERS]
            ax.bar(slots+(m-.5)*.34, [v if v is not None else np.nan for v in values],
                   color=color, width=.32, label=owner)
        ax.set(title=title, xticks=slots, xticklabels=names, ylim=(0, scale),
               xlabel=f"{row['matched']:,} matched observations · {row['recordings']} recordings")
    last = [r for r in recordings if r["cohort"] == "edge_check" and r["group"] == "cross" and r["lag"] == 15]
    labels = {"freiburg1_xyz": "xyz", "freiburg1_desk": "desk",
              "freiburg3_structure_texture_near": "structure near", "freiburg3_long_office_household": "office"}
    ax = axes[1, 1]
    slots = np.arange(len(last))
    for m, (name, color) in enumerate(zip(MODELS, ("#aa6747", "#237c75"), strict=True)):
        values = [r[f"{name}_bilinear_error"] for r in last]
        ax.bar(slots + (m-.5)*.34, [v if v is not None else np.nan for v in values], width=.32, color=color)
    ax.set(title="Half-second crossed edges · bilinear by recording", xticks=slots,
           xticklabels=[f"{labels[r['sequence']]}\n{r['matched']} observations" for r in last])
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Error in depth change (inverse metres)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(path,dpi=155)
    plt.close(fig)


def write_scores(source, output, cfg):
    metadata = read_json(source / "inputs.json")
    assert metadata["fields"] == list(FIELDS)
    controlled_check(metadata["reference"], cfg)
    with np.load(source / "four-taps.npz", allow_pickle=False) as data:
        rows = pair_rows(data, metadata["pairs"], cfg, metadata["reference"])
    clips, recordings, summary = summarize(rows)
    same_frames, leave_one_out = sensitivity(rows, recordings)
    to_csv(output / "per-pair.csv", rows)
    to_csv(output / "by-clip.csv", clips)
    to_csv(output / "by-recording.csv", recordings)
    draw(output / "sampling-comparison.png", summary, recordings)
    result = dict(frame_pairs=len(metadata["pairs"]), tested_score_rows=len(rows), clip_rows=len(clips), summary=summary,
                  screened_on_crossing_frame_pairs=same_frames, cross_recording_sensitivity=leave_one_out)
    (output / "result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    receipt = read_json(args.run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == STAGE
    for rel,digest in receipt["output_sha256"].items():
        assert hashlib.sha256((args.run/Path(rel).name).read_bytes()).hexdigest() == digest,rel
    for path in (SPEC,Path(__file__)):
        rel = path.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["source_sha256"][rel]
    args.output.mkdir(parents=True,exist_ok=False)
    write_scores(args.run,args.output,read_json(SPEC)[STAGE])


if __name__ == "__main__":
    main()
