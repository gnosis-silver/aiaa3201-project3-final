"""Compare saved temporal depth estimates on shared RGB correspondences."""
from pathlib import Path
import sys

import cv2
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run

sys.path[:0] = [str(TOOLS / name) for name in (
    "research_round4_20261118", "research_round3_20261118",
    "research_directions_20261118", "part3_continuation", "part2",
)]
from compare_video_depth import read_video_frames, video_info
from course_events import extract_signal, replay, score_events
from video_continue import flow_pair, sample

SOURCE = ROOT / "sources/repositories/video-depth-anything/assets/example_videos/davis_rollercoaster.mp4"
MODEL_RUN = ROOT / "outputs/part2/part2b_video/baseline-001/run.json"
COMPARISON = ROOT / "outputs/part2/part2b_video/comparison-dav2-vda-001/comparison_metadata.json"
OLD = ROOT / "outputs/part3/continuation-20261112"
LABELS = TOOLS / "research_round4_20261118/course_track.json"
REFERENCE = ROOT / "outputs/part3/round4-20261118/course-events-002/events.csv"
SYNTHETIC = OLD / "video-innovation-001/result.json"
PHYSICAL = ROOT / "outputs/part3/round18-20261120/replay-002/model_summary.csv"
FILES = {
    model: {
        "raw": OLD / f"video-003/{model}_raw.npy",
        "bounded": OLD / f"video-003/{model}_bounded_edge003.npy",
        "response": OLD / f"video-innovation-001/{model}_innovation.npy",
    }
    for model in ("dav2", "vda")
}
BLENDS = [(24, 31), (46, 53), (68, 69)]
NAMES = ("dav2", "vda")


def in_blend(frame):
    return any(lo <= frame <= hi for lo, hi in BLENDS)


def depth_stack(raw, width, height):
    assert raw.ndim == 3 and len(raw) == 70 and np.isfinite(raw).all()
    if raw.shape[1:] == (height, width):
        return raw
    return np.stack([cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in raw])


def adjacent(gray, depths, scales):
    rows = []
    for t in range(1, len(gray)):
        mx, my, allowed, _ = flow_pair(gray[t - 1], gray[t])
        assert allowed.any()
        # The same mask and native RGB correspondence are shared by all variants.
        for (model, method), array in depths.items():
            present, prior = array[t], array[t - 1]
            warped = cv2.remap(prior, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            same = float(np.mean(np.abs(present[allowed] - prior[allowed])))
            aligned = float(np.mean(np.abs(present[allowed] - warped[allowed])))
            rows.append({
                "model": model, "method": method, "frame": t,
                "touches_blend": in_blend(t) or in_blend(t - 1),
                "coverage": float(allowed.mean()),
                "same_pixel_mae": same, "warp_mae": aligned,
                "same_pixel_full_range": same * scales[model],
                "warp_full_range": aligned * scales[model],
            })
    return rows


def rgb_tracks(gray, region, scale):
    first, last = region["start"], region["end"]
    x0, y0, x1, y1 = np.rint(np.asarray(region["box_xyxy"]) * scale).astype(int)
    mask = np.zeros_like(gray[first])
    mask[y0:y1, x0:x1] = 255
    seed = cv2.goodFeaturesToTrack(gray[first], 70, .015, 4, mask=mask, blockSize=5)
    if seed is None:
        return np.empty((last - first + 1, 0, 2), np.float32)
    coords = np.full((last - first + 1, len(seed), 2), np.nan, np.float32)
    coords[0] = seed[:, 0]
    h, w = mask.shape
    for j in range(1, len(coords)):
        ids = np.flatnonzero(np.isfinite(coords[j - 1, :, 0]))
        if not len(ids):
            break
        previous, current = gray[first + j - 1:first + j + 1]
        old = coords[j - 1, ids, None, :].copy()
        kwargs = dict(winSize=(17, 17), maxLevel=3)
        new, ok, error = cv2.calcOpticalFlowPyrLK(previous, current, old, None, **kwargs)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None, **kwargs)
        xx, yy = new[:, 0].T
        keep = ((ok[:, 0] == 1) & (reverse[:, 0] == 1) & (error[:, 0] < 15)
                & (np.linalg.norm(back[:, 0] - old[:, 0], axis=1) < .75)
                & (xx >= 3) & (xx < w - 3) & (yy >= 3) & (yy < h - 3))
        coords[j, ids[keep]] = new[keep, 0]
    return coords


def trajectory_metrics(coords, region, depths, lags):
    valid = np.isfinite(coords[:, :, 0])
    first = region["start"]
    per_lag, per_frame, positions = [], [], []
    for j, xy in enumerate(coords):
        for i in np.flatnonzero(valid[j]):
            positions.append(dict(region=region["name"], frame=first + j, track=int(i),
                                  x=float(xy[i, 0]), y=float(xy[i, 1])))
    for (model, method), array in depths.items():
        values = np.full(valid.shape, np.nan, np.float32)
        for j, xy in enumerate(coords):
            values[j, valid[j]] = sample(array[first + j], xy[valid[j]])
        for j in range(len(values)):
            use = valid[j]
            if use.any():
                med = float(np.median(values[j, use] - values[0, use]))
                per_frame.append(dict(region=region["name"], model=model, method=method, frame=first + j,
                                      signed_change_from_same_seed=med, track_count=int(use.sum())))
        for lag in lags:
            if lag >= len(values):
                continue
            use = valid[:-lag] & valid[lag:]
            delta = (values[lag:] - values[:-lag])[use]
            if len(delta):
                per_lag.append(dict(region=region["name"], model=model, method=method, lag=lag,
                                    pairs=len(delta), distinct_tracks=int(use.any(axis=0).sum()),
                                    abs_change=float(np.mean(np.abs(delta))),
                                    signed_change=float(np.median(delta))))
    return per_lag, per_frame, positions


def rod_profiles(frames, sections, arrays):
    rows = []
    for t, x, y in sections:
        offsets = np.arange(-24, 25, dtype=np.float32)
        xs = x + offsets
        xy = np.column_stack([xs, np.full_like(xs, y)])
        rgb = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        contrast = sample(rgb, xy)
        for (model, method), values in arrays.items():
            h, w = values.shape[1:]
            # Pixel centers under the resize to the native map.
            native = ((xy + .5) * [w / frames[t].shape[1], h / frames[t].shape[0]] - .5).astype(np.float32)
            profile = sample(values[t], native)
            for o, gray, d in zip(offsets, contrast, profile, strict=True):
                rows.append(dict(frame=t, center_x=x, source_y=y, offset_px=int(o), model=model,
                                 method=method, rgb_gray=float(gray), fixed_relative_depth=float(d)))
    return rows


def events(frames, arrays, annotation):
    rows = []
    for (model, method), depth in arrays.items():
        for track in annotation["tracks"]:
            patches, similarity, _, _ = extract_signal(frames, depth, track)
            initialization = track["initial_visible_frames"]
            detection = replay(patches, similarity, initialization)["raw_depth"]
            states = [None if state == "uncertain" else state == "occluded"
                      for _, _, _, state in track["frames"]]
            summary, changes = score_events(states, detection, track["frames"][0][0], initialization)
            for change in changes:
                rows.append(dict(model=model, method=method, track=track["name"],
                                 false_switches_for_track=summary["false_switches"], **change))
    return rows


def summarize(rows):
    result = {}
    for model in NAMES:
        result[model] = {}
        for method in FILES[model]:
            subset = [r for r in rows if r["model"] == model and r["method"] == method]
            result[model][method] = {
                field: float(np.mean([r[field] for r in subset]))
                for field in ("same_pixel_mae", "warp_mae", "same_pixel_full_range", "warp_full_range", "coverage")
            }
            for band in (False, True):
                scores = [r["warp_mae"] for r in subset if r["touches_blend"] == band]
                result[model][method][f"warp_blend_{band}"] = float(np.mean(scores))
                result[model][method][f"pairs_blend_{band}"] = len(scores)
    return result


def figure(folder, rows, series, rods):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.3), constrained_layout=True)
    colors = {"dav2": "#a44625", "vda": "#145d7e"}
    styles = {"raw": "-", "bounded": ":", "response": "--"}
    for model in NAMES:
        for method in FILES[model]:
            label = f"{model} {method}"
            plot = dict(color=colors[model], ls=styles[method], label=label, lw=1.35)
            use = [r for r in rows if r["model"] == model and r["method"] == method]
            axes[0, 0].plot([r["frame"] for r in use], [r["warp_mae"] for r in use], **plot)
            use = [r for r in series if r["region"] == "steel_brace" and r["model"] == model and r["method"] == method]
            axes[0, 1].plot([r["frame"] for r in use], [r["signed_change_from_same_seed"] for r in use], **plot)
        for frame, style in zip((35, 36, 37), ("-", "--", ":"), strict=True):
            use = [r for r in rods if r["frame"] == frame and r["source_y"] == 241
                   and r["model"] == model and r["method"] == "raw"]
            axes[1, 0].plot([r["offset_px"] for r in use], [r["fixed_relative_depth"] for r in use],
                            color=colors[model], ls=style, label=f"{model} f{frame}")
    for lo, hi in BLENDS:
        for ax in axes[0]:
            ax.axvspan(lo - .5, hi + .5, color="#b8a8d0", alpha=.23, lw=0)
    axes[0, 0].set(title="Flow-aligned adjacent change on the shared mask", xlabel="Ending source frame", ylabel="Mean normalized absolute change")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[0, 1].set(title="Same surviving RGB tracks on the steel brace", xlabel="Source frame", ylabel="Median change from each track's start")
    reference = [r for r in rods if r["frame"] == 36 and r["source_y"] == 241
                 and r["model"] == "dav2" and r["method"] == "raw"]
    rgb_axis = axes[1, 0].twinx()
    rgb_axis.plot([r["offset_px"] for r in reference], [r["rgb_gray"] for r in reference],
                  color="#555", alpha=.55, lw=1.4)
    rgb_axis.set_ylabel("Frame 36 RGB gray", color="#555")
    rgb_axis.set_ylim(0, 1)
    axes[1, 0].set(title="Raw depth through one RGB rod section", xlabel="Offset in source pixels", ylabel="Fixed relative value")
    axes[1, 0].legend(ncol=2, fontsize=8)
    for region in ("car", "steel_brace", "rail_crossing"):
        use = [r for r in series if r["region"] == region and r["model"] == "dav2" and r["method"] == "raw"]
        axes[1, 1].plot([r["frame"] for r in use], [r["track_count"] for r in use], label=region.replace("_", " "))
    axes[1, 1].set(title="Number of RGB tracks still supported", xlabel="Source frame", ylabel="Tracks")
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.savefig(folder / "video-diagnosis.png", dpi=150)
    plt.close(fig)


def main():
    paths = [SOURCE, MODEL_RUN, COMPARISON, LABELS, REFERENCE, SYNTHETIC, PHYSICAL, *(
        path for by_method in FILES.values() for path in by_method.values()
    )]
    repository_file = SOURCE.parents[2] / "video_depth_anything/video_depth.py"
    with run("video", Path(__file__), paths,
             (Path(sys.modules["course_events"].__file__), Path(sys.modules["video_continue"].__file__), repository_file)) as (folder, spec):
        frames = read_video_frames(SOURCE, spec["frame_count"])
        assert video_info(SOURCE)["fps"] == spec["source_fps"]
        assert dev_core.legacy.sha(SOURCE) == document(LABELS)["source_sha256"] == document(MODEL_RUN)["video_sha256"]
        for marker in ("INFER_LEN = 32", "OVERLAP = 10", "INTERP_LEN = 8"):
            assert marker in repository_file.read_text(encoding="utf-8")
        dims = tuple(spec["grid_width_height"])
        gray = [cv2.cvtColor(cv2.resize(frame, dims, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for frame in frames]
        arrays = {(model, method): np.load(path, mmap_mode="r", allow_pickle=False)
                  for model, variants in FILES.items() for method, path in variants.items()}
        depths = {key: depth_stack(array, *dims) for key, array in arrays.items()}
        # Compare a second fixed coordinate using clip-wide native full range.
        # The p1–p99 transform is linear and the saved raw arrays are unclipped.
        scales = {model: 1 / float(np.ptp(arrays[model, "raw"])) for model in NAMES}
        rows = adjacent(gray, depths, scales)
        lag_rows, series, positions = [], [], []
        for region in spec["chain_regions_source_pixels"]:
            coords = rgb_tracks(gray, region, dims[0] / frames[0].shape[1])
            lengths, signals, tracks = trajectory_metrics(coords, region, depths, spec["lags"])
            lag_rows.extend(lengths)
            series.extend(signals)
            positions.extend(tracks)
        rods = rod_profiles(frames, spec["rod_sections_source_pixels"], arrays)
        visibility = events(frames, arrays, document(LABELS))
        assert len(rows) == 69 * 6 and len(visibility) == 4 * 6 and len(rods) == 6 * 49 * 6
        with REFERENCE.open(encoding="utf-8", newline="") as source:
            prior_events = {(r["model"].lower(), r["track"], r["event"]): r["switch_frame"]
                            for r in csv.DictReader(source) if r["method"] == "raw_depth"}
        for event in visibility:
            if event["method"] != "raw":
                continue
            key = (event["model"], event["track"], event["event"])
            new = event["switch_frame"]
            assert prior_events[key] == ("" if new is None else str(new))
        with PHYSICAL.open(encoding="utf-8", newline="") as source:
            physical = [r for r in csv.DictReader(source) if r["model"] == "VDA" and float(r["gap_m"]) == 1.5]
        assert len(physical) == 1
        for label, records in (
            ("adjacent", rows), ("lags", lag_rows), ("track-change", series),
            ("rgb-tracks", positions), ("rod-profiles", rods), ("occlusion", visibility),
        ):
            dev_core.csvout(folder / f"{label}.csv", records)
        figure(folder, rows, series, rods)
        dev_core.dump(folder / "result.json", {
            "grid": dims, "frames": len(frames), "blend_intervals": BLENDS,
            "normalization": "Each model's fixed p1–p99 and full-range coordinates. All variants share the original model's scaling. Cross-model comparisons remain scale-dependent.",
            "full_range_scales_from_saved_coordinate": scales,
            "adjacent": summarize(rows), "lags": lag_rows, "occlusion": visibility,
            "existing_synthetic_reference": document(SYNTHETIC)["synthetic"],
            "existing_physical_reference": physical[0],
            "scope": "Same RGB support for all predictions, with no metric GT. Display-rate visibility review is independent of the numerical analysis.",
        })
        print(f"video: {len(rows)} frame pairs/variants, {len(positions)} track positions, {len(visibility)} event/variant checks", flush=True)


if __name__ == "__main__":
    main()
