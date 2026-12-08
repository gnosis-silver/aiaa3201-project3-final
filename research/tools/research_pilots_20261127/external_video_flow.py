"""Compare the original optical-flow score with backward sampling and a shared support check."""

from collections import defaultdict
from contextlib import ExitStack
import csv
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

from external_video_inputs import CLIPS, LEDGER, ORIGINAL, SOURCE
from external_video_replay import SPEC, decoded_frames
from pilot_io import ROOT, dev_core, document, fingerprints, run


PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
ANNOTATIONS = SOURCE / "rgb-annotations.json"
MODELS = ("DAv2", "VDA")
PROTOCOLS = ("original", "forward_common", "backward_common", "backward_checked")
FLOW_PARAMS = (.5, 3, 15, 3, 5, 1.2, 0)


def remap(array, x, y):
    return cv2.remap(array, x, y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def warp_coordinates(flow, grid_x, grid_y):
    x = grid_x + flow[..., 0]
    y = grid_y + flow[..., 1]
    height, width = x.shape
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    valid = (x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2)
    return x, y, magnitude, valid & (magnitude < .30 * max(width, height))


def mappings(previous, current, grid_x, grid_y, tolerance):
    forward = cv2.calcOpticalFlowFarneback(previous, current, None, *FLOW_PARAMS)
    backward = cv2.calcOpticalFlowFarneback(current, previous, None, *FLOW_PARAMS)
    fx, fy, _, original = warp_coordinates(forward, grid_x, grid_y)
    bx, by, flow_size, valid_backward = warp_coordinates(backward, grid_x, grid_y)
    common = original & valid_backward
    discrepancy = np.linalg.norm(backward + remap(forward, bx, by), axis=2)
    checked = common & (discrepancy <= tolerance)
    return (fx, fy), (bx, by), flow_size, (original, common, common, checked)


def translation_control(tolerance):
    height, width, dx = 128, 176, 4
    rng = np.random.default_rng(32911)
    texture = cv2.GaussianBlur(rng.integers(0, 256, (height, width), dtype=np.uint8), (5, 5), 0)
    grid_y, grid_x = np.indices(texture.shape, dtype=np.float32)
    depth = grid_x / width
    affine = np.array([[1, 0, dx], [0, 1, 0]], dtype=np.float32)
    shifted = cv2.warpAffine(texture, affine, (width, height))
    moved = cv2.warpAffine(depth, affine, (width, height))
    forward, backward, _, masks = mappings(texture, shifted, grid_x, grid_y, tolerance)
    interior = np.s_[24:-24, 24:-24]
    scored = masks[1][interior]
    assert scored.all()
    errors = [float(np.median(np.abs(moved - remap(depth, *coordinates))[interior]))
              for coordinates in (forward, backward)]
    offsets = [float(np.median((coordinates[0] - grid_x)[interior])) for coordinates in (forward, backward)]
    assert abs(offsets[0] - dx) < .1 and abs(offsets[1] + dx) < .1
    assert errors[0] > .03 and errors[1] < .001
    return dict(translation_px=dx, original_sampling_offset_px=offsets[0], corrected_sampling_offset_px=offsets[1],
                original_median=errors[0], corrected_median=errors[1], tested_pixels=int(scored.sum()))


def normalize_limits(raw):
    assert raw.dtype == np.float16 and np.isfinite(raw).all()
    low, high = np.percentile(raw.astype(np.float32), (1, 99), overwrite_input=True)
    return low, high


def normalized(frame, limits):
    low, high = limits
    return np.clip((frame.astype(np.float32) - low) / max(float(high - low), 1e-8), 0, 1)


def selected_quantiles(pool, bins):
    length = pool.tell() // np.dtype(np.float64).itemsize
    pool.flush()
    if length == 0:
        return (None, None), np.zeros(bins + 1, dtype=np.int64)
    values = np.memmap(pool, mode="r+", dtype=np.float64, shape=(length,))
    ranks = np.array([.50, .95]) * (length - 1)
    left, right = np.floor(ranks).astype(int), np.ceil(ranks).astype(int)
    values.partition(np.unique(np.concatenate((left, right))))
    quantiles = tuple(float(values[a] + (values[b] - values[a]) * (q - a))
                      for a, b, q in zip(left, right, ranks, strict=True))
    hist = np.zeros(bins + 1, dtype=np.int64)
    for start in range(0, length, 1_000_000):
        bucket = (values[start:start + 1_000_000] * bins).astype(np.int32)
        hist += np.bincount(bucket, minlength=bins + 1)
    values.flush()
    del values
    assert hist.sum() == length
    return quantiles, hist


def reduction(dav2, vda):
    return 100. * (1. - vda / max(dav2, 1e-12))


def score_clip(clip, stacks, cfg, notes, scratch):
    length, height, width = stacks[0].shape
    assert length == clip["frames"] and stacks[0].shape == stacks[1].shape
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    gray, before = None, None
    bins, tolerance = cfg["released_sample_bins"], cfg["forward_backward_tolerance_px"]
    limits = [normalize_limits(stack) for stack in stacks]
    out_rows, scores, histograms = [], [], []
    with ExitStack() as opened:
        pools = [[opened.enter_context(TemporaryFile(dir=scratch)) for _ in MODELS] for _ in PROTOCOLS]
        for i, rgb in enumerate(decoded_frames(CLIPS / clip["file"], clip)):
            current = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (width, height))
            after = [normalized(stack[i], bounds) for stack, bounds in zip(stacks, limits, strict=True)]
            if gray is not None:
                forward, backward, magnitude, masks = mappings(gray, current, grid_x, grid_y, tolerance)
                flow_px = float(np.median(magnitude[masks[2]])) if masks[2].any() else None
                differences = [(np.abs(new - remap(old, *forward)), np.abs(new - remap(old, *backward)))
                               for old, new in zip(before, after, strict=True)]
                for j, (protocol, mask) in enumerate(zip(PROTOCOLS, masks, strict=True)):
                    point_count = int(mask.sum())
                    row = dict(clip=clip["id"], frame=i, seconds=i / clip["fps"], protocol=protocol,
                               points=point_count, available_pixels=height * width, motion_px=flow_px)
                    for name, pair, pool in zip(MODELS, differences, pools[j], strict=True):
                        data = pair[int(j >= 2)][mask]
                        if point_count:
                            data.astype(np.float64, copy=False).tofile(pool)
                        row[name + "_median"] = float(np.median(data)) if point_count else None
                    out_rows.append(row)
            gray, before = current, after

        for protocol, files in zip(PROTOCOLS, pools, strict=True):
            stats, hist = zip(*(selected_quantiles(file, bins) for file in files), strict=True)
            histograms.append(hist)
            covered = int(hist[0].sum())
            assert covered == hist[1].sum()
            scores.append(dict(clip=clip["id"], frames=length, protocol=protocol, points=covered,
                               available_pixels=(length - 1) * height * width,
                               coverage=covered / ((length - 1) * height * width),
                               DAv2_median=stats[0][0], VDA_median=stats[1][0], DAv2_p95=stats[0][1],
                               VDA_p95=stats[1][1], reduction_pct=reduction(stats[0][0], stats[1][0])))

    hard_cuts = set(notes["hard_cuts"])
    after_cut = {i for cut in hard_cuts for i in range(cut + 1, cut + 4)}
    light_changes = set(notes["light_changes"])
    excluded = hard_cuts | after_cut | light_changes
    continuous_motion = [r["motion_px"] for r in out_rows if r["protocol"] == "backward_common"
                         and r["frame"] not in excluded and r["motion_px"] is not None]
    threshold = max(cfg["minimum_motion_px"], float(np.quantile(continuous_motion, cfg["fast_motion_quantile"])))
    for row in out_rows:
        frame = row["frame"]
        if frame in hard_cuts:
            group = "across_cut"
        elif frame in after_cut:
            group = "first_four_frames_after_cut"
        elif frame in light_changes:
            group = "light_change"
        elif row["motion_px"] is None:
            group = "insufficient_flow"
        elif row["motion_px"] >= threshold:
            group = "higher_motion"
        else:
            group = "other"
        row["rgb_group"] = group
    assert len(out_rows) == (length - 1) * len(PROTOCOLS)
    return out_rows, scores, np.array(histograms), dict(clip=clip["id"], motion_threshold_px=threshold,
                                                       normalize_p1_p99=dict(zip(MODELS, limits, strict=True)))


def group_scores(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["clip"], row["protocol"], row["rgb_group"]].append(row)
    for (clip, protocol, group), items in sorted(groups.items()):
        observations = [r for r in items if r["points"]]
        medians = [float(np.median([r[name + "_median"] for r in observations]))
                   if observations else None for name in MODELS]
        yield dict(clip=clip, protocol=protocol, rgb_group=group, total_pairs=len(items),
                   scored_pairs=len(observations), coverage=sum(r["points"] for r in items) /
                   sum(r["available_pixels"] for r in items), DAv2_pair_medians_median=medians[0],
                   VDA_pair_medians_median=medians[1],
                   reduction_pct=reduction(*medians) if observations else None)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_curves(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained",
                                gridspec_kw={"height_ratios": [2, 1]}, sharex="col")
    examples = (("bili_train_window", "Train window"), ("local_basketball", "Basketball"))
    for column, (clip, title) in enumerate(examples):
        upper, lower = axes[:, column]
        for protocol, style in (("forward_common", "--"), ("backward_common", "-")):
            curve = [r for r in rows if r["clip"] == clip and r["protocol"] == protocol]
            for name, color in (("DAv2", "#b65c39"), ("VDA", "#327a8b")):
                direction = "original" if style == "--" else "corrected"
                upper.plot([r["seconds"] for r in curve], [r[name + "_median"] for r in curve],
                           color=color, linestyle=style, linewidth=1.15, label=f"{name}, {direction}")
        points = [r for r in rows if r["clip"] == clip and r["protocol"] == "backward_checked"]
        lower.plot([r["seconds"] for r in points], [100 * r["points"] / r["available_pixels"] for r in points],
                   color="#3d5b61", linewidth=1.5)
        lower.set(xlabel="Time (s)", ylabel="Checked support (%)", ylim=(0, 102))
        upper.set(title=title, ylabel="Median residual per pair")
        upper.legend(fontsize=8)
        for axis in (upper, lower):
            axis.grid(alpha=.25)
    figure.suptitle("Consecutive-pair depth consistency on the same pixels")
    figure.savefig(path, dpi=155)
    plt.close(figure)


def main():
    cv2.setNumThreads(2)
    cfg = document(SPEC)["external-video-flow"]
    replay = PILOTS / f"external-video-replay-{cfg['replay_attempt']:03d}"
    receipt_path = replay / "run.json"
    receipt = document(receipt_path)
    assert receipt["status"] == "completed"
    source = document(LEDGER)
    videos = [CLIPS / r["file"] for r in source["clips"]]
    predictions = [replay / f"{r['id']}.npz" for r in source["clips"]]
    notes = document(ANNOTATIONS)["clips"]
    inputs = [LEDGER, ORIGINAL, ANNOTATIONS, receipt_path, replay / "result.json", *videos, *predictions]
    helpers = tuple(Path(__file__).with_name(n) for n in ("external_video_inputs.py", "external_video_replay.py"))
    with run("external-video-flow", Path(__file__), inputs, helpers, SPEC) as (folder, cfg):
        actual = document(folder / "run.json")["input_sha256"]
        assert all(actual[p.relative_to(ROOT).as_posix()] == receipt["output_sha256"][p.relative_to(ROOT).as_posix()]
                   for p in predictions)
        assert all(actual[p.relative_to(ROOT).as_posix()] == r["sha256"]
                   for p, r in zip(videos, source["clips"], strict=True))
        all_rows, summaries, histograms, details = [], [], [], []
        control = translation_control(cfg["forward_backward_tolerance_px"])
        scratch = folder / "scratch"
        scratch.mkdir()
        try:
            for clip, path in zip(source["clips"], predictions, strict=True):
                with np.load(path, allow_pickle=False) as arrays:
                    stacks = [arrays[name] for name in MODELS]
                ledger, summary, hist, detail = score_clip(clip, stacks, cfg, notes[clip["id"]], scratch)
                all_rows.extend(ledger)
                summaries.extend(summary)
                histograms.append(hist)
                details.append(detail)
                print(clip["id"], [(r["protocol"], round(r["reduction_pct"], 2)) for r in summary], flush=True)
        finally:
            scratch.rmdir()
        write_csv(folder / "by-clip.csv", summaries)
        write_csv(folder / "per-pair.csv", all_rows)
        write_csv(folder / "by-rgb-group.csv", list(group_scores(all_rows)))
        np.savez_compressed(folder / "residual-histograms.npz", counts=np.stack(histograms))
        draw_curves(all_rows, folder / "external-flow-curves.png")
        aggregate = {}
        for protocol in PROTOCOLS:
            chosen = [s for s in summaries if s["protocol"] == protocol]
            aggregate[protocol] = dict(mean_reduction_pct=float(np.mean([r["reduction_pct"] for r in chosen])),
                                       lower_in_vda=sum(r["reduction_pct"] > 0 for r in chosen),
                                       mean_clip_coverage=float(np.mean([r["coverage"] for r in chosen])))
        dev_core.dump(folder / "result.json", dict(
            clips=[r["id"] for r in source["clips"]], protocols=PROTOCOLS, models=MODELS,
            original_score_each_clip=aggregate, frame_pairs=sum(r["frames"] - 1 for r in source["clips"]),
            normalization="Each fixed prediction stack uses its own 1st and 99th percentiles over the whole clip.",
            aggregation="Exact pooled pixel medians per clip and equal-clip average of VDA reductions.",
            bins=cfg["released_sample_bins"], published_partner_reduction_pct=54.38,
            translation_control=control, motion_thresholds=details, opencv=cv2.__version__,
        ))


if __name__ == "__main__":
    main()
