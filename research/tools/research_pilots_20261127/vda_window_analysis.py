"""Separate VDA window inference, affine alignment and overlap interpolation."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run
from vda_windows import BASELINE, PILOTS, REPO, VDA_SPEC

sys.path[:0] = [str(REPO), str(TOOLS / "part3_continuation")]
from utils.util import compute_scale_and_shift, get_interpolate_frames
from video_continue import sample


TRACKS = PILOTS / "video-002/rgb-tracks.csv"


@dataclass
class Seam:
    start: int
    stop: int
    before: np.ndarray
    after: np.ndarray
    gain: float
    bias: float
    fit: str


def reconstruct(raw, ids, origin, end, keyframes, blend, alternate_offsets=None):
    align = len(keyframes) - blend
    stride = raw.shape[1] - len(keyframes)
    official, hard = list(raw[0]), list(raw[0])
    keyframes = keyframes[:align]
    ref = [official[i] for i in keyframes]
    seams = []
    for w in range(1, len(raw)):
        begin = origin + (w - 1) * stride + raw.shape[1] - blend
        stop = min(begin + blend, end)
        before = np.stack(official[-blend:])
        assert np.array_equal(ids[w - 1, -blend:], ids[w, align:align + blend])
        assert np.array_equal(ids[w, align:align + blend], np.minimum(np.arange(begin, begin + blend), end - 1))
        fit = "stock_keyframes"
        x, y = raw[w, :align], ref
        if alternate_offsets is not None and stop - begin == blend:
            x, y = raw[w, align + alternate_offsets], before[alternate_offsets]
            fit = "overlap_endpoints"
        target = np.concatenate(y)
        a, b = compute_scale_and_shift(np.concatenate(x), target, np.ones_like(target, dtype=bool))
        assert np.isfinite([a, b]).all() and a > 0
        aligned = raw[w] * a + b
        aligned[aligned < 0] = 0
        after = aligned[align:align + blend]
        official[-blend:] = get_interpolate_frames(before, after)
        official.extend(aligned[align + blend:])
        hard[-blend:] = [*before[:blend // 2], *after[blend // 2:]]
        hard.extend(aligned[align + blend:])
        ref = ref[:1] + [aligned[i] for i in keyframes[1:]]
        seams.append(Seam(begin, stop, before, after, float(a), float(b), fit))
    n = end - origin
    return np.stack(official[:n]), np.stack(hard[:n]), seams


def affine_fit(x, y):
    x, y = x.astype(np.float64).ravel(), y.astype(np.float64).ravel()
    center = x - x.mean()
    gain = np.sum(center * (y - y.mean())) / np.sum(center * center)
    bias = y.mean() - gain * x.mean()
    assert gain > 0 and np.isfinite([gain, bias]).all()
    return float(gain), float(bias)


def load_tracks():
    tracks = defaultdict(lambda: defaultdict(dict))
    with TRACKS.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            frame, track = int(row["frame"]), int(row["track"])
            region = tracks[frame][row["region"]]
            assert track not in region
            region[track] = (float(row["x"]), float(row["y"]))
    return tracks


def paired_tracks(tracks, frame):
    for region, current in tracks.get(frame, {}).items():
        earlier = tracks.get(frame - 1, {}).get(region, {})
        shared = sorted(current.keys() & earlier.keys())
        if shared:
            xy0, xy1 = (np.asarray([points[i] for i in shared], dtype=np.float32) for points in (earlier, current))
            yield region, xy0, xy1


def same_frame_rows(images, tracks, frame, step, units, **fields):
    old, new = images["raw"]
    a, b = affine_fit(new[::step, ::step], old[::step, ::step])
    images["per_frame_affine"] = (old, new * a + b)
    grid = np.s_[step // 2::step, step // 2::step]
    regions = {"image_grid": None, **tracks.get(frame, {})}
    for region, points in regions.items():
        if points is None:
            values = {name: (left[grid], right[grid]) for name, (left, right) in images.items()}
        else:
            xy = np.asarray(list(points.values()), np.float32)
            values = {name: (sample(left, xy), sample(right, xy)) for name, (left, right) in images.items()}
        yield dict(frame=frame, region=region, points=values["raw"][0].size,
                   per_frame_gain=a, per_frame_bias=b, **fields,
                   **{name: float(np.abs(right - left).mean() * units) for name, (left, right) in values.items()})


def seam_scores(seam, tracks, variants, origin, origin_window, held_out, units):
    first, stop = seam.start, seam.stop
    weights = np.arange(len(seam.before)) / (len(seam.before) - 1)
    for frame in range(first + 1, stop):
        k = frame - first
        w = (weights[k] + weights[k - 1]) / 2
        dw = weights[k] - weights[k - 1]
        for region, xy0, xy1 in paired_tracks(tracks, frame):
            left0, left1 = sample(seam.before[k - 1], xy0), sample(seam.before[k], xy1)
            right0, right1 = sample(seam.after[k - 1], xy0), sample(seam.after[k], xy1)
            within = (1 - w) * (left1 - left0) + w * (right1 - right0)
            change_weight = dw * ((right0 + right1) - (left0 + left1)) / 2
            t = frame - origin
            deltas = {name: sample(array[t], xy1) - sample(array[t - 1], xy0) for name, array in variants.items()}
            assert np.allclose(deltas["linear"], within + change_weight, rtol=0, atol=4e-6)
            values = dict(within_window=within, blend_weight_term=change_weight)
            yield dict(origin=origin, incoming_window=origin_window, frame=frame, region=region, points=len(xy0),
                       held_out=k in held_out and k - 1 in held_out,
                       **{name: float(np.abs(delta).mean() * units) for name, delta in {**deltas, **values}.items()})


def group_means(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    results = []
    for key, subset in groups.items():
        values = {name: float(np.mean([r[name] for r in subset if name in r]))
                  for name in fields if any(name in r for r in subset)}
        results.append(dict(zip(keys, key, strict=True), frame_observations=len(subset),
                            point_observations=sum(r["points"] for r in subset), **values))
    return results


def phase_scores(phase, tracks, config, units):
    first, last = config["phase_adjacent_pairs"]
    step = config["affine_grid_step"]
    base = phase[0][0]
    anchor = np.asarray(config["phase_gauge_frames"])
    rows, gauges = [], {}
    for origin, (prediction, seams) in phase.items():
        assert anchor.min() >= origin and anchor.max() < seams[0].start
        scale, shift = ((1., 0.) if origin == 0 else affine_fit(
            prediction[anchor - origin, ::step, ::step], base[anchor, ::step, ::step]))
        gauges[origin] = dict(gain=scale, bias=shift, fit_frames=anchor.tolist())
        for frame in range(first, last + 1):
            for region, xy0, xy1 in paired_tracks(tracks, frame):
                t = frame - origin
                delta = (sample(prediction[t], xy1) - sample(prediction[t - 1], xy0)) * scale
                rows.append(dict(origin=origin, frame=frame, region=region, points=len(xy0),
                                 changing_weight=any(seam.start < frame < seam.stop for seam in seams),
                                 adjacent_change=float(np.abs(delta).mean() * units)))
    return rows, gauges


def phase_matched(rows, origins):
    by_key = {(r["origin"], r["frame"], r["region"]): r for r in rows}
    first, second = origins
    paired = []
    for r in rows:
        if r["origin"] != first:
            continue
        other = by_key[second, r["frame"], r["region"]]
        assert r["points"] == other["points"]
        if r["changing_weight"] != other["changing_weight"]:
            active, stable = (r, other) if r["changing_weight"] else (other, r)
            paired.append(dict(region=r["region"], frame=r["frame"], points=r["points"],
                               blending_origin=active["origin"], blend_change=active["adjacent_change"],
                               other_change=stable["adjacent_change"],
                               difference=active["adjacent_change"] - stable["adjacent_change"]))
    return paired


def plot(path, clean, overlap, temporal, phase, seams):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    blue, red, green = "#256377", "#b95138", "#3b8159"
    cases = [("Car", "car"), ("Steel brace", "steel_brace"), ("Image grid", "image_grid")]
    x = np.arange(len(cases))
    for key, name, color, offset in (("raw", "Before alignment", blue, -.17),
                                     ("per_frame_affine", "After affine fit on other pixels", green, .17)):
        vals = [next(r[key] for r in clean if r["region"] == region) for _, region in cases]
        axes[0, 0].bar(x + offset, vals, width=.32, color=color, label=name)
    axes[0, 0].set(xticks=x, xticklabels=[label for label, _ in cases],
                   title="Same RGB in two unstitched windows", ylabel="Same-frame difference (% of output range)")
    axes[0, 0].legend(frameon=False, fontsize=8)

    for o, color in ((0, blue), (4, "#7a638c"), (8, red)):
        points = [r for r in phase if r["origin"] == o and r["region"] == "steel_brace"]
        axes[0, 1].plot([r["frame"] for r in points], [r["adjacent_change"] for r in points],
                        "o-", ms=3, lw=1.35, color=color, label=f"Start at frame {o}")
        start = next(r["start"] for r in seams if r["origin"] == o)
        axes[0, 1].axvspan(start + .5, start + 7.5, alpha=.09, color=color, linewidth=0)
    axes[0, 1].set(title="Moving the first overlap on the steel brace", xlabel="Ending source frame",
                   ylabel="Tracked adjacent change (% of range)")
    axes[0, 1].legend(frameon=False, fontsize=8)

    by_overlap = defaultdict(list)
    for row in temporal:
        if row["origin"] == 0 and row["region"] == "steel_brace":
            by_overlap[row["incoming_window"]].append(row)
    for field, label, color, style in (("within_window", "Within each window", blue, "-"),
                                        ("blend_weight_term", "Changing blend weight", red, "--"),
                                        ("linear", "Observed in stitched output", green, ":")):
        for i, these in enumerate(by_overlap.values()):
            axes[1, 0].plot([r["frame"] for r in these], [r[field] for r in these], color=color, marker="o",
                            ms=3.2, lw=1.3, ls=style, label=label if i == 0 else None)
    axes[1, 0].set(title="Sources of change inside the original overlaps", xlabel="Ending source frame",
                   ylabel="Mean absolute component (% of range)")
    axes[1, 0].legend(frameon=False, fontsize=8)

    cases = [("Steel brace", "steel_brace"), ("Crossing rails", "rail_crossing"), ("Image grid", "image_grid")]
    for key, name, color, offset in (("stock_affine", "Original keyframes", blue, -.17),
                                     ("overlap_affine", "Two overlap endpoints", green, .17)):
        vals = [next(r[key] for r in overlap if r["region"] == region) for _, region in cases]
        axes[1, 1].bar(x + offset, vals, width=.32, color=color, label=name)
    axes[1, 1].set(xticks=x, xticklabels=[label for label, _ in cases], title="Gauge agreement on six other overlap frames",
                   ylabel="Same-frame difference (% of range)")
    axes[1, 1].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    config = document(VDA_SPEC)["vda-window-analysis"]
    upstream_run = PILOTS / f"vda-windows-{config['replay_attempt']:03d}"
    manifest, arrays = upstream_run / "model-windows.json", upstream_run / "windows.npz"
    files = [arrays, manifest, upstream_run / "run.json", upstream_run / "result.json", TRACKS, BASELINE / "raw_depths.npz"]
    helpers = [Path(sys.modules[name].__file__) for name in ("vda_windows", "video_continue", "utils.util")]
    with run("vda-window-analysis", Path(__file__), files, helpers, VDA_SPEC) as (folder, config):
        parent = document(upstream_run / "run.json")
        assert parent["status"] == "completed"
        for path in (arrays, manifest, upstream_run / "result.json"):
            assert dev_core.legacy.sha(path) == parent["output_sha256"][path.relative_to(ROOT).as_posix()]
        source = document(manifest)["windows"]
        setup = document(upstream_run / "result.json")
        amplitude, end = setup["full_range"], setup["source_shape"][0]
        units, step = 100 / amplitude, config["affine_grid_step"]
        blend, overlap = setup["blend"], setup["overlap"]
        hold = set(range(blend)) - set(config["overlap_anchor_offsets"])
        alternate = np.asarray(config["overlap_anchor_offsets"])
        tracks = load_tracks()
        spatial, temporal, seams, phase, first_windows, checks = [], [], [], {}, {}, {}
        with np.load(arrays, allow_pickle=False) as archive:
            for origin in setup["origins"]:
                key = f"origin_{origin}"
                raw, ids = archive[f"{key}_raw"], archive[f"{key}_ids"]
                assert ids.tolist() == [r["source_frame_ids"] for r in source[key]]
                expected = archive[f"{key}_upstream"]
                official, hard, stock = reconstruct(raw, ids, origin, end, setup["keyframes"], blend)
                difference = float(np.max(np.abs(expected - official)))
                assert difference == 0, (origin, difference)
                checks[str(origin)] = difference
                replacement, _, refit = reconstruct(raw, ids, origin, end, setup["keyframes"], blend, alternate)
                phase[origin] = (official, stock)
                if origin in config["clean_origin_pair"]:
                    first_windows[origin] = {i: image.copy() for i, image in zip(ids[0], raw[0], strict=True)}
                variants = dict(linear=official, hard_midpoint=hard, overlap_alignment=replacement)
                for j, (prior, updated) in enumerate(zip(stock, refit, strict=True), 1):
                    seams.append(dict(origin=origin, incoming_window=j, start=prior.start, stop=prior.stop,
                                      stock_gain=prior.gain, stock_bias=prior.bias, alternate_gain=updated.gain,
                                      alternate_bias=updated.bias, alternate_fit=updated.fit))
                    held_out = hold if prior.stop - prior.start == blend else set()
                    for k, frame in enumerate(range(prior.start, prior.stop)):
                        images = dict(raw=(raw[j - 1, -blend + k], raw[j, overlap - blend + k]),
                                      stock_affine=(prior.before[k], prior.after[k]),
                                      overlap_affine=(updated.before[k], updated.after[k]))
                        spatial.extend(same_frame_rows(images, tracks, frame, step, units,
                                                       case="overlap", origin=origin, incoming_window=j,
                                                       before_slot=raw.shape[1] - blend + k, after_slot=overlap - blend + k,
                                                       held_out=k in held_out))
                    temporal.extend(seam_scores(prior, tracks, variants, origin, j, held_out, units))
            left, right = config["clean_origin_pair"]
            for frame in sorted(first_windows[left].keys() & first_windows[right].keys()):
                spatial.extend(same_frame_rows(dict(raw=(first_windows[left][frame], first_windows[right][frame])),
                                               tracks, frame, step, units, case="clean_windows",
                                               before_slot=frame - left, after_slot=frame - right))
            for frame in setup["static"]:
                static = archive[f"static_{frame}_raw"][0]
                assert np.all(archive[f"static_{frame}_ids"] == frame)
                for k in range(blend):
                    p, q = len(static) - blend + k, overlap - blend + k
                    spatial.extend(same_frame_rows(dict(raw=(static[p], static[q])), tracks, frame, step, units,
                                                   case="identical_rgb_window", before_slot=p, after_slot=q))
        phase_rows, gauges = phase_scores(phase, tracks, config, units)
        matched = phase_matched(phase_rows, config["phase_comparison_origins"])
        spatial_fields = ("raw", "per_frame_affine", "stock_affine", "overlap_affine")
        temporal_fields = ("linear", "hard_midpoint", "overlap_alignment", "within_window", "blend_weight_term")
        spatial_summary = group_means(spatial, ("case", "region"), spatial_fields)
        clean = [r for r in spatial_summary if r["case"] == "clean_windows"]
        held_out_spatial = group_means([r for r in spatial if r.get("held_out")], ("region",), spatial_fields)
        held_out_time = group_means([r for r in temporal if r["held_out"]], ("region",), temporal_fields)
        for label, rows in (("same-frame", spatial), ("seam-temporal", temporal), ("phase-temporal", phase_rows),
                            ("phase-matched", matched), ("alignments", seams)):
            dev_core.csvout(folder / f"{label}.csv", rows)
        plot(folder / "vda-windows.png", clean, held_out_spatial, temporal, phase_rows, seams)
        dev_core.dump(folder / "result.json", dict(
            upstream_reconstruction_max_abs=checks, baseline_cache=setup["baseline_cache"], full_range=amplitude,
            same_frame=spatial_summary, overlap_held_out=held_out_spatial, temporal_held_out=held_out_time,
            temporal_by_seam=group_means(temporal, ("origin", "incoming_window", "region"), temporal_fields),
            phase_gauges=gauges, moved_overlap=group_means(matched, ("blending_origin", "region"),
                                                          ("blend_change", "other_change", "difference")),
            scope="One course clip. Differences and temporal change are percentages of the original VDA full range. Equal weight per source-frame observation within each region and schedule. Score only existing RGB tracks or the disjoint image grid; no depth reference.",
        ))


if __name__ == "__main__":
    main()
