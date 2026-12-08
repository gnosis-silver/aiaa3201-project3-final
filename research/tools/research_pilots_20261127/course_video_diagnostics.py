"""Audit relative-depth display, sky statistics and motion on the full course clip."""

from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import SPEC as SOURCE_SPEC, document, dev_core, run
from video import FILES, LABELS, MODEL_RUN, NAMES, SOURCE, depth_stack, in_blend, rgb_tracks
from video import read_video_frames, sample, video_info
from video_continue import flow_pair


STAGE = "course-video-diagnostics"
SPEC = Path(__file__).with_name("course_video_diagnostics_spec.json")


def blue_mask(frame, excess, green_margin):
    blue, green, red = np.moveaxis(frame.astype(np.int16), 2, 0)
    return (blue - red >= excess) & (blue - green >= green_margin)


def change_row(model, range_name, group_name, frame, target, previous, domain, inside, reliable, maps):
    valid = inside & domain
    kept = reliable & domain
    warped = cv2.remap(previous, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    same = np.abs(target - previous)
    aligned = np.abs(target - warped)
    row = dict(model=model, display=range_name, region=group_name, frame=frame,
               blend=in_blend(frame) or in_blend(frame - 1), area=int(domain.sum()),
               in_bounds=int(valid.sum()), kept=int(kept.sum()))
    for name, support in (("in_bounds", valid), ("kept", kept)):
        row[f"same_{name}"] = float(same[support].mean()) if support.any() else None
        row[f"warp_{name}"] = float(aligned[support].mean()) if support.any() else None
    return row


def frame_slices(values, index, x_axis):
    return values[:, index, x_axis]


def draw(folder, arrays, rgb, fixed_row, moving, medians, summary):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), constrained_layout=True)
    axes[0, 0].imshow(rgb[:, fixed_row, :, ::-1], aspect="auto")
    axes[0, 0].set(title="RGB · fixed row", xlabel="Image x", ylabel="Frame")
    for ax, name in zip(axes[0, 1:], NAMES, strict=True):
        ax.imshow(arrays[name, "percentile"][:, fixed_row], aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set(title=f"{name.upper()} · fixed row", xlabel="Image x", ylabel="Frame")
    colors = {"dav2": "#ab4c2f", "vda": "#196988"}
    for name in NAMES:
        rows = [r for r in medians if r["model"] == name and r["excess"] == 25]
        for key, style in (("all", "-"), ("non_blue", "--"), ("anchor", ":")):
            axes[1, 0].plot([r["frame"] for r in rows], [r[key] for r in rows],
                            color=colors[name], ls=style, label=f"{name} {key}")
    axes[1, 0].set(title="Median by RGB support", xlabel="Frame", ylabel="Fixed relative units")
    axes[1, 0].legend(fontsize=7, ncol=2)
    for name in NAMES:
        traces = moving[f"{name}_tracked"]
        fixed = moving[f"{name}_fixed"]
        axes[1, 1].plot(moving["frames"], np.mean(traces[:, 18:31], axis=1), color=colors[name], label=f"{name} tracked")
        axes[1, 1].plot(moving["frames"], np.mean(fixed[:, 18:31], axis=1), color=colors[name], ls="--", label=f"{name} fixed")
    axes[1, 1].set(title="Car detail · same image row vs RGB tracking", xlabel="Frame", ylabel="Mean relative depth")
    axes[1, 1].legend(fontsize=7)
    keys = ("blue", "non_blue", "edge", "fast_edge", "car_roi", "crossing_roi")
    coverage = [100 * summary["regions"][key]["coverage"] for key in keys]
    bars = axes[1, 2].barh(range(len(keys)), coverage, color="#508b94")
    axes[1, 2].bar_label(bars, fmt="%.0f%%", padding=3)
    axes[1, 2].set(title="Shared flow-filter coverage", xlim=(0, 112),
                   yticks=range(len(keys)), yticklabels=[key.replace("_", " ") for key in keys])
    fig.savefig(folder / "course-video.png", dpi=150)
    plt.close(fig)


def render_short_clip(folder, rgb, arrays, dims):
    first, last = 19, 59
    width, height = dims
    writer = cv2.VideoWriter(str(folder / "course-detail.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             12, (3 * width, height + 30))
    assert writer.isOpened()
    try:
        for i in range(first, last):
            panels = [rgb[i]]
            for name in NAMES:
                value = (255 * arrays[name, "percentile"][i]).astype(np.uint8)
                panels.append(cv2.applyColorMap(value, cv2.COLORMAP_VIRIDIS))
            canvas = np.zeros((height + 30, 3 * width, 3), np.uint8)
            canvas[30:] = np.hstack(panels)
            for column, label in enumerate(("RGB", "DAv2 · fixed range", "VDA · fixed range")):
                ascii_label = label.replace("·", "-")
                cv2.putText(canvas, f"{ascii_label} | source frame {i}", (column * width + 9, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    copied = read_video_frames(folder / "course-detail.mp4", last - first)
    assert len(copied) == last - first
    return dict(first_source_frame=first, last_source_frame=last-1, playback_fps=12)


def main():
    source_paths = [SOURCE, SOURCE_SPEC, LABELS, MODEL_RUN, *(FILES[name]["raw"] for name in NAMES)]
    module_paths = [Path(sys.modules[name].__file__) for name in ("video", "video_continue", "compare_video_depth")]
    with run(STAGE, Path(__file__), source_paths, module_paths, SPEC) as (folder, cfg):
        spec = document(SOURCE_SPEC)["video"]
        frames = read_video_frames(SOURCE, spec["frame_count"])
        assert video_info(SOURCE)["fps"] == 24
        assert dev_core.legacy.sha(SOURCE) == document(LABELS)["source_sha256"] == document(MODEL_RUN)["video_sha256"]
        dims = tuple(spec["grid_width_height"])
        width, height = dims
        rgb = np.stack([cv2.resize(frame, dims, interpolation=cv2.INTER_AREA) for frame in frames])
        gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in rgb]
        yy, xx = np.indices((height, width), dtype=np.float32)
        x0, y0, x1, y1 = cfg["anchor_xyxy_fraction"]
        anchor = (xx >= x0 * width) & (xx < x1 * width) & (yy >= y0 * height) & (yy < y1 * height)
        blues = {threshold: [blue_mask(f, threshold, cfg["blue_over_green"]) for f in rgb]
                 for threshold in cfg["blue_excess"]}
        main_blues = blues[cfg["main_blue_excess"]]
        arrays, ranges = {}, {}
        for name in NAMES:
            raw = np.load(FILES[name]["raw"], mmap_mode="r", allow_pickle=False)
            stack = depth_stack(raw, *dims)
            low, high = np.quantile(raw[::1, ::2, ::2], cfg["clip_display_quantiles"]).tolist()
            assert high > low
            bands = {"linear": (low, high), "percentile": (low, high), "full": (float(raw.min()), float(raw.max()))}
            ranges[name] = bands
            for key, (a, b) in bands.items():
                value = (stack - a) / (b - a)
                arrays[name, key] = value if key == "linear" else value.clip(0, 1)

        regions = {r["name"]: r for r in spec["chain_regions_source_pixels"]}
        coordinates = {name: rgb_tracks(gray, regions[name], width / frames[0].shape[1])
                       for name in ("car", "rail_crossing")}
        rows, medians = [], []
        for i in range(len(frames)):
            for threshold, mask_list in blues.items():
                blue = mask_list[i]
                for name in NAMES:
                    depth = arrays[name, "linear"][i]
                    assert blue.any() and (anchor & blue).any() and (~blue).any()
                    medians.append(dict(frame=i, excess=threshold, model=name, blue_fraction=float(blue.mean()),
                                        all=float(np.median(depth)), non_blue=float(np.median(depth[~blue])),
                                        anchor=float(np.median(depth[anchor & blue])),
                                        blue=float(np.median(depth[blue]))))
            if i == 0:
                continue
            mx, my, consistent, _ = flow_pair(gray[i - 1], gray[i])
            inside = (mx >= 1) & (mx < width - 2) & (my >= 1) & (my < height - 2)
            assert not (consistent & ~inside).any()
            motion = np.hypot(xx - mx, yy - my)
            threshold = max(cfg["minimum_fast_displacement_px"], np.quantile(motion[inside], cfg["fast_position_quantile"]))
            frame = gray[i]
            gx = cv2.Sobel(frame, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(frame, cv2.CV_32F, 0, 1)
            grad = np.hypot(gx, gy)
            edge_seed = grad > np.percentile(grad, cfg["rgb_edge_percentile"])
            edge = cv2.dilate(edge_seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            blue = main_blues[i]
            domains = dict(all=np.ones_like(blue), blue=blue, non_blue=~blue, edge=edge,
                           fast_edge=edge & (motion >= threshold))
            for region, label in (("car", "car_roi"), ("rail_crossing", "crossing_roi")):
                desc, coords = regions[region], coordinates[region]
                if desc["start"] < i <= desc["end"]:
                    pts = coords[i - desc["start"]]
                    surviving = np.isfinite(pts[:, 0])
                    if surviving.any():
                        offset = np.median(pts[surviving] - coords[0, surviving], axis=0)
                        a, b, c, d = np.asarray(desc["box_xyxy"]) * width / frames[0].shape[1]
                        domains[label] = ((xx >= a + offset[0]) & (xx < c + offset[0])
                                          & (yy >= b + offset[1]) & (yy < d + offset[1]))
            for (name, display), sequence in arrays.items():
                for group, mask in domains.items():
                    rows.append(change_row(name, display, group, i, sequence[i], sequence[i - 1],
                                           mask, inside, consistent, (mx, my)))
        assert {row["frame"] for row in rows if row["region"] == "all"} == set(range(1, 70))

        car = regions["car"]
        coords = coordinates["car"]
        still = np.isfinite(coords[-1, :, 0])
        center = np.median(coords[:, still], axis=1)
        assert still.any() and np.isfinite(center).all()
        indices = np.arange(car["start"], car["end"] + 1)
        offsets = np.arange(-24, 25, dtype=np.float32)
        moving = dict(frames=indices, centers_xy=center, offsets=offsets)
        for name in NAMES:
            sequence = arrays[name, "linear"]
            initial = np.column_stack((center[0, 0] + offsets, np.full_like(offsets, center[0, 1])))
            moving[f"{name}_fixed"] = np.stack([sample(sequence[i], initial) for i in indices])
            moving[f"{name}_tracked"] = np.stack([
                sample(sequence[i], np.column_stack((x + offsets, np.full_like(offsets, y))))
                for i, (x, y) in zip(indices, center, strict=True)
            ])
        np.savez_compressed(folder / "car-slices.npz", **moving)

        summary = dict(frames=len(frames), unit="model-relative clip span", ranges=ranges, regions={},
                       car_surviving_features=int(still.sum()), median_statistics=[], changes=[])
        for region in sorted({r["region"] for r in rows}):
            selected = [r for r in rows if r["region"] == region and r["model"] == "dav2" and r["display"] == "linear"]
            area = sum(r["area"] for r in selected)
            summary["regions"][region] = dict(pairs=len(selected), area=area,
                                              coverage=sum(r["kept"] for r in selected) / area)
            for name, display in arrays:
                for part in ("all", "touches_blend", "outside_blend"):
                    subset = [r for r in rows if r["region"] == region and r["model"] == name and r["display"] == display
                              and (part == "all" or r["blend"] == (part == "touches_blend"))]
                    averages = {}
                    for key in ("warp_kept", "same_kept", "warp_in_bounds", "same_in_bounds"):
                        data = [r[key] for r in subset if r[key] is not None]
                        averages[key] = float(np.mean(data)) if data else None
                    summary["changes"].append(dict(region=region, model=name, display=display, frames=part,
                                                    pairs=len(subset), **averages))
        for name in NAMES:
            for threshold in blues:
                group = [r for r in medians if r["model"] == name and r["excess"] == threshold]
                summary["median_statistics"].append(dict(model=name, blue_threshold=threshold,
                    mean_blue_fraction=float(np.mean([r["blue_fraction"] for r in group])),
                    **{f"{k}_range": float(np.ptp([r[k] for r in group])) for k in ("all", "non_blue", "anchor", "blue")}))
        summary["clip"] = render_short_clip(folder, rgb, arrays, dims)
        row_id = round(cfg["fixed_rows_source"][1] * height / frames[0].shape[0])
        draw(folder, arrays, rgb, row_id, moving, medians, summary)
        dev_core.csvout(folder / "frame-pairs.csv", rows)
        dev_core.csvout(folder / "rgb-mask-medians.csv", medians)
        dev_core.csvout(folder / "comparison.csv", summary["changes"])
        dev_core.dump(folder / "result.json", summary)


if __name__ == "__main__":
    main()
