"""Score frozen temporal fusion on VDA predictions from known scene geometry."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import array_digest
from video_shutter import FUSION_SPEC
from vda_windows import PILOTS
from video_continue import flow_pair, sample
from video_innovation_runtime import fuse_innovation
from video_runtime import RECOMMENDED, fuse


ROUND18 = ROOT / "outputs/part3/round18-20261120"
GEOMETRY = ROUND18 / "geometry-001"
PREDICTIONS = ROUND18 / "replay-002"
MODELS = ROOT / "outputs/part3/continuation-20261112/models"
BOUNDED = MODELS / "temporal_bounded.json"
PROTECTION = MODELS / "temporal_innovation.json"
METHODS = ("raw", "ema", "matched_ema", "bounded", "protected")


def normalize(raw, prefix):
    low, high = np.quantile(raw[:prefix:2, ::2, ::2], [.01, .99])
    assert np.isfinite(raw).all() and high > low
    out = (raw - np.float32(low)) / np.float32(high - low)
    return out, [float(low), float(high)]


def flows(rgb):
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    return [flow_pair(first, second) for first, second in zip(gray[:-1], gray[1:], strict=True)]


def smooth(raw, flow, config, protection=None):
    result = np.empty_like(raw)
    result[0] = raw[0]
    for t, (mx, my, allowed, confidence) in enumerate(flow, 1):
        def warp(image):
            return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

        previous = warp(result[t - 1])
        if protection is None:
            result[t] = fuse(raw[t], previous, allowed, confidence, config)
        else:
            result[t] = fuse_innovation(raw[t], previous, warp(raw[t - 1]), allowed, confidence, **protection)
        assert np.array_equal(result[t, ~allowed], raw[t, ~allowed])
        if "cap" in config:
            assert np.max(np.abs(result[t] - raw[t])) <= config["cap"] + 1e-6
    return result


def variants(raw, flow, bounded, protection, fixed_weight, match_weight):
    return dict(raw=raw, ema=smooth(raw, flow, {"weight": fixed_weight}),
                matched_ema=smooth(raw, flow, {"weight": match_weight}),
                bounded=smooth(raw, flow, bounded), protected=smooth(raw, flow, bounded, protection))


def load_motion(filename):
    with np.load(GEOMETRY / "clips" / filename, allow_pickle=False) as g:
        rgb, masks, focal, travel = (g[name] for name in ("rgb", "regions", "focal_px", "travel_m"))
    with np.load(PREDICTIONS / "predictions" / filename, allow_pickle=False) as p:
        depth = p["VDA"]
    assert depth.shape == masks.shape == rgb.shape[:-1]
    return rgb, masks, focal, travel, depth


def material_points(masks, focal, travel, gap, step):
    frame_h, frame_w = masks.shape[1:]
    center = np.array([(frame_w - 1) / 2, (frame_h - 1) / 2])
    coordinates = []
    for layer, depth in ((1, 4.), (2, 4. - gap)):
        core = cv2.erode(np.uint8(masks[0] == layer), np.ones((9, 9), np.uint8))
        y, x = np.where(core[::step, ::step])
        xy = np.column_stack((x * step, y * step))
        factor = focal / focal[0] * (depth - travel[0]) / (depth - travel)
        moved = np.float32(center + factor[:, None, None] * (xy - center))
        assert len(xy) >= 25 and (moved >= 1).all() and (moved < [frame_w - 2, frame_h - 2]).all()
        for frame, points in enumerate(moved):
            assert np.all(sample(np.float32(masks[frame] == layer), points) == 1)
        coordinates.append(moved)
    return coordinates


def material_samples(arrays, coordinates):
    return [np.stack([sample(frame, pts) for frame, pts in zip(arrays, layer, strict=True)]) for layer in coordinates]


def constant_step(points, indices=None):
    layers = [np.abs(np.diff(x, axis=0)) for x in points]
    if indices is not None:
        layers = [v[indices] for v in layers]
    return float(np.mean([np.mean(v, dtype=np.float64) for v in layers]))


def match_strength(cases, cfg, bounded, protection):
    ledger = []
    for case in cases:
        i = case["appearance"]
        if case["gap_m"] != .5 or i not in cfg["noise_matching_layouts"]:
            continue
        rgb, masks, focal, travel, depth = load_motion(case["files"]["zoom"]["path"])
        raw, _ = normalize(depth, cfg["prefix_frames"])
        coordinates = material_points(masks, focal, travel, .5, cfg["motion_point_stride_px"])
        flow = flows(rgb)
        protected = constant_step(material_samples(smooth(raw, flow, bounded, protection), coordinates))
        for weight in cfg["ema_grid"]:
            jitter = constant_step(material_samples(smooth(raw, flow, {"weight": weight}), coordinates))
            ledger.append(dict(layout=i, ema_weight=weight, protected_jitter=protected, ema_jitter=jitter))
    assert len(ledger) == len(cfg["ema_grid"]) * len(cfg["noise_matching_layouts"])
    candidates = {weight: np.mean([r["ema_jitter"] - r["protected_jitter"] for r in ledger if r["ema_weight"] == weight])
                  for weight in cfg["ema_grid"]}
    return min(candidates, key=lambda w: (abs(candidates[w]), w)), ledger


def score_motion(case, mode, cfg, bounded, protection, match_weight, expected):
    gap = case["gap_m"]
    clip = case["files"][mode]["path"]
    rgb, masks, focal, travel, depth = load_motion(clip)
    assert array_digest(rgb) == case["files"][mode]["rgb_sha256"]
    prefix = cfg["prefix_frames"]
    raw, normalization = normalize(depth, prefix)
    coords = material_points(masks, focal, travel, gap, cfg["motion_point_stride_px"])
    actual = np.stack((1 / (4. - travel), 1 / (4. - gap - travel)), axis=1)
    truth_contrast = actual[:, 1] - actual[:, 0]
    assert np.all(travel[:prefix] == 0) and np.all(travel[-prefix:] == travel[-1])
    points = material_samples(raw, coords)
    start = np.asarray([np.median(x[:prefix]) for x in points])
    observed_contrast = float(start[1] - start[0])
    metric_ok = observed_contrast >= cfg["minimum_anchor_span"]
    gain = float(truth_contrast[0] / observed_contrast) if metric_ok else None
    shift = float(actual[0, 0] - gain * start[0]) if metric_ok else None
    true_amplitude = float(truth_contrast[-1] - truth_contrast[0])
    input_baseline = expected[clip]
    assert np.allclose([np.median(depth[t][masks[t] == layer]) for t in (0, len(depth) - 1) for layer in (1, 2)],
                       input_baseline, rtol=0, atol=1e-7)
    hold_pairs = np.r_[np.arange(prefix - 1), np.arange(len(raw) - prefix, len(raw) - 1)]
    results, signals = [], []
    for method, array in variants(raw, flows(rgb), bounded, protection, cfg["ema_weight"], match_weight).items():
        layers = material_samples(array, coords)
        signal = np.stack([np.median(x, axis=1) for x in layers], axis=1)
        contrast = signal[:, 1] - signal[:, 0]
        raw_amplitude = float(np.median(contrast[-prefix:]) - np.median(contrast[:prefix]))
        fields = dict(clip=clip, layout=case["appearance"], gap_m=gap, motion=mode, method=method,
                      far_points=coords[0].shape[1], near_points=coords[1].shape[1], reference_amplitude_per_m=true_amplitude,
                      observed_amplitude=raw_amplitude, positive_amplitude=raw_amplitude > 0, anchor_usable=metric_ok,
                      initial_raw_gap=observed_contrast, gauge_gain=gain, gauge_shift=shift,
                      p01=normalization[0], p99=normalization[1], hold_jitter=constant_step(layers, hold_pairs),
                      constant_jitter=constant_step(layers) if mode == "zoom" else None)
        if metric_ok:
            metric = signal * gain + shift
            errors = np.diff(metric, axis=0) - np.diff(actual, axis=0)
            fields.update(observed_amplitude_per_m=raw_amplitude * gain,
                          amplitude_error_per_m=raw_amplitude * gain - true_amplitude,
                          ratio_to_true_amplitude=raw_amplitude * gain / true_amplitude if mode == "push" else None,
                          temporal_mae_per_m=float(np.mean(abs(errors))),
                          moving_segment_mae_per_m=float(np.mean(abs(metric[prefix:-prefix] - actual[prefix:-prefix]))))
        results.append(fields)
        signals.extend(dict(clip=clip, method=method, frame=t, far=signal[t, 0], near=signal[t, 1],
                            contrast=contrast[t], true_far=actual[t, 0], true_near=actual[t, 1]) for t in range(len(raw)))
    return results, signals


def score_shutter(data, clip, cfg, bounded, protection, match_weight):
    key, layout = clip["clip"], clip["layout"]
    rgb, depth, centers, edge, new, probe_y, radius = (
        data[f"{key}_{name}"] for name in ("rgb", "raw", "board_center_x", "shutter_edge_y", "newly_visible_board", "probe_y", "patch_radius"))
    assert array_digest(rgb) == clip["rgb_digest"] and array_digest(depth) == clip["raw_digest"]
    prefix = cfg["prefix_frames"]
    raw, _ = normalize(depth, prefix)
    flow = flows(rgb)
    outputs = variants(raw, flow, bounded, protection, cfg["ema_weight"], match_weight)
    rows, traces, supports = [], [], []
    for t, (mx, my, allowed, _) in enumerate(flow, 1):
        support = new[t]
        if support.any():
            prior_is_shutter = (my < edge[t - 1] - 1) & (mx >= 19) & (mx <= rgb.shape[2] - 21)
            supports.append(dict(clip=key, layout=layout, frame=t, newly_visible=int(support.sum()),
                                 admitted=int((support & allowed).sum()),
                                 admitted_from_shutter=int((support & allowed & prior_is_shutter).sum()),
                                 **{f"{name}_change": float(np.abs(image[t] - raw[t])[support].mean())
                                    for name, image in outputs.items() if name != "raw"}))
    for side, xs in enumerate(centers.T):
        surface = "near" if (side == 0) == (clip["near_side"] == "left") else "far"
        def patch_signal(array, y):
            ys = np.broadcast_to(y, len(array))
            return np.asarray([np.median(frame[row - radius:row + radius + 1, x - radius:x + radius + 1])
                               for frame, x, row in zip(array, xs, ys, strict=True)])

        # Check both deep interior patches and patches just across the known edge.
        assert (32 + radius < edge).all() and (112 - radius >= edge).all()
        interior_span = patch_signal(raw, 32) - patch_signal(raw, 112)
        offset = 6
        assert (edge - offset - radius >= 0).all() and (edge + offset + radius < 142).all()
        low_live, high_live = patch_signal(raw, edge + offset), patch_signal(raw, edge - offset)
        live_threshold = (low_live + high_live) / 2
        live_available = high_live - low_live >= cfg["minimum_anchor_span"]
        for y in probe_y:
            visible = edge <= y - radius
            hidden = edge > y + radius
            assert visible[:prefix].all() and hidden.any()
            central = len(edge) // 2
            assert hidden[central - 1:central + 2].all()
            reveal = int(np.flatnonzero(visible & (np.arange(len(edge)) > central))[0])
            last_hidden = int(np.flatnonzero(hidden)[-1])
            assert last_hidden < reveal and visible[reveal:].all()
            signals = {name: patch_signal(image, y) for name, image in outputs.items()}
            board_base = float(np.median(signals["raw"][:prefix]))
            shutter_base = float(np.median(signals["raw"][central - 1:central + 2]))
            usable = shutter_base - board_base >= cfg["minimum_anchor_span"]
            threshold = (board_base + shutter_base) / 2
            stop = min(reveal + cfg["reveal_max_frames"], len(edge))
            dwell = cfg["reveal_dwell"]
            for name, signal in signals.items():
                decoded = signal <= threshold
                accepted = [t for t in range(reveal, stop - dwell + 1) if decoded[t:t + dwell].all()] if usable else []
                live_decoded = (signal <= live_threshold) & live_available
                live_usable = any(live_available[t:t + dwell].all() for t in range(reveal, stop - dwell + 1))
                live_accepted = [t for t in range(reveal, stop - dwell + 1) if live_decoded[t:t + dwell].all()]
                rows.append(dict(clip=key, layout=layout, side=side, surface=surface, y=int(y), method=name,
                                 anchor_usable=bool(usable), board_base=board_base, shutter_base=shutter_base,
                                 threshold=threshold, reveal_frame=reveal, last_hidden_frame=last_hidden,
                                 first_recovered_frame=accepted[0] if accepted else None,
                                 delay_frames=accepted[0] - reveal if accepted else None, window_frames=stop - reveal,
                                 live_usable=live_usable, live_delay_frames=live_accepted[0] - reveal if live_accepted else None,
                                 live_frames=int(live_available[reveal:stop].sum()),
                                 interior_reference_frames=int((interior_span[reveal:stop] >= cfg["minimum_anchor_span"]).sum()),
                                 early_release=bool(decoded[last_hidden]) if usable else None,
                                 first_visible_signal=float(signal[reveal])))
                traces.extend(dict(clip=key, side=side, y=int(y), method=name, frame=t, value=float(value),
                                   visible=bool(visible[t]), hidden=bool(hidden[t]), live_threshold=float(live_threshold[t]),
                                   live_reference_available=bool(live_available[t])) for t, value in enumerate(signal))
    return rows, traces, supports


def combined(rows, fields):
    return {key: float(np.mean(values)) if (values := [r[key] for r in rows if r.get(key) is not None]) else None
            for key in fields}


def summaries(motion, events, flow, cfg):
    output = {}
    motion_fields = ("hold_jitter", "constant_jitter", "temporal_mae_per_m", "moving_segment_mae_per_m",
                     "observed_amplitude_per_m", "ratio_to_true_amplitude")
    all_layouts = set(r["layout"] for r in motion)
    held_layouts = sorted(all_layouts - set(cfg["noise_matching_layouts"]))
    for name in METHODS:
        output[name] = {}
        method = [row for row in motion if row["method"] == name]
        scopes = {"zoom_all": [r for r in method if r["motion"] == "zoom"],
                  "zoom_held": [r for r in method if r["motion"] == "zoom" and r["layout"] in held_layouts],
                  "push_all": [r for r in method if r["motion"] == "push"],
                  "push_held": [r for r in method if r["motion"] == "push" and r["layout"] in held_layouts]}
        for key, rows in scopes.items():
            anchor = [r for r in rows if r["anchor_usable"]]
            errors = [abs(r["amplitude_error_per_m"]) for r in anchor]
            wrong_sign = sum(not r["positive_amplitude"] for r in rows) if key.startswith("push_") else None
            output[name][key] = dict(clips=len(rows), usable_anchors=len(anchor), wrong_sign=wrong_sign,
                                     mean_amplitude_error_per_m=float(np.mean(errors)) if errors else None, **combined(rows, motion_fields))
        corresponding = [r for r in events if r["method"] == name]
        usable = [r for r in corresponding if r["anchor_usable"]]
        valid = [r for r in usable if r["delay_frames"] is not None]
        output[name]["shutter"] = dict(events=len(corresponding), usable=len(usable), recovered=len(valid),
                                       zero_delay=sum(r["delay_frames"] == 0 for r in valid),
                                       early=sum(r["early_release"] for r in usable),
                                       mean_delay=combined(valid, ["delay_frames"])["delay_frames"],
                                       window_penalty=float(np.mean([r["window_frames"] if r["delay_frames"] is None else r["delay_frames"]
                                                                   for r in usable])) if usable else None)
        usable_live = [r for r in corresponding if r["live_usable"]]
        recovered_live = [r for r in usable_live if r["live_delay_frames"] is not None]
        output[name]["shutter_live_reference"] = dict(usable=len(usable_live), recovered=len(recovered_live),
                                                       coverage_frames=sum(r["live_frames"] for r in corresponding),
                                                       interior_coverage_frames=sum(r["interior_reference_frames"] for r in corresponding),
                                                       zero_delay=sum(r["live_delay_frames"] == 0 for r in recovered_live),
                                                       mean_delay=combined(recovered_live, ["live_delay_frames"])["live_delay_frames"])
    counts = {key: sum(r[key] for r in flow) for key in ("newly_visible", "admitted", "admitted_from_shutter")}
    changes = {name: float(np.average([r[f"{name}_change"] for r in flow], weights=[r["newly_visible"] for r in flow]))
               for name in METHODS[1:]}
    return output, dict(**counts, mean_change_from_current=changes)


def picture(path, scores, motion):
    fig, ax = plt.subplots(1, 3, figsize=(14.8, 4.7), constrained_layout=True)
    names = ("Raw", "EMA\n0.5", "Matched\nEMA", "Bounded", "Protected")
    x = np.arange(len(names))
    colors = ("#6d7a7b", "#ab6850", "#a58551", "#356d9a", "#23826e")
    vals = [100 * scores[name]["zoom_held"]["constant_jitter"] for name in METHODS]
    ax[0].bar(x, vals, color=colors)
    ax[0].set(title="Constant depth with visible motion", ylabel="Mean adjacent change (% of prefix range)")
    for i, method in enumerate(METHODS):
        rows = [r for r in motion if r["motion"] == "push" and r["method"] == method and r["anchor_usable"]]
        ax[1].scatter(np.linspace(i - .14, i + .14, len(rows)), [100 * r["ratio_to_true_amplitude"] for r in rows],
                      color=colors[i], s=17, alpha=.83)
    ax[1].axhline(100, color="#384244", lw=1, label="Reference")
    ax[1].axhline(0, color="#999", lw=.8)
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set(title="Camera push: near–far contrast", ylabel="Recovered amplitude (% of reference)")
    denominator = scores["raw"]["shutter"]["usable"]
    immediate = [scores[name]["shutter"]["zero_delay"] for name in METHODS]
    recovered = [scores[name]["shutter"]["recovered"] for name in METHODS]
    ax[2].bar(x, recovered, color="#b8cac9", label="Recovered within 8 frames")
    bars = ax[2].bar(x, immediate, color="#356d9a", width=.47, label="Recovered on first frame")
    ax[2].bar_label(bars, padding=2, fontsize=8)
    ax[2].set_ylim(0, max(recovered) * 1.28)
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].set(title=f"Recovery with fixed reference ({denominator} probes)", ylabel="Probe events")
    for a in ax:
        a.set(xticks=x, xticklabels=names)
        a.grid(axis="y", alpha=.2)
        a.set_axisbelow(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    cfg = document(FUSION_SPEC)["video-fusion-truth"]
    case_file = GEOMETRY / "clips.json"
    cases = [r for r in document(case_file) if r["replay"] and r["gap_m"] is not None]
    paths = [case_file, GEOMETRY / "run.json", PREDICTIONS / "run.json", PREDICTIONS / "model_frames.csv", BOUNDED, PROTECTION]
    pairs = [(GEOMETRY / "clips", document(GEOMETRY / "run.json")),
             (PREDICTIONS / "predictions", document(PREDICTIONS / "run.json"))]
    for folder, receipt in pairs:
        assert receipt["status"] == "completed"
        new = [folder / meta["path"] for case in cases for meta in case["files"].values()]
        for file in new:
            assert dev_core.legacy.sha(file) == receipt["output_sha256"][file.relative_to(ROOT).as_posix()]
        paths.extend(new)
    shutter = PILOTS / f"video-shutter-{cfg['shutter_attempt']:03d}"
    shutter_paths = [shutter / "run.json", shutter / "result.json", shutter / "shutter-predictions.npz"]
    sources = [Path(sys.modules[key].__file__) for key in ("video_shutter", "video_continue", "video_runtime", "video_innovation_runtime")]
    with run("video-fusion-truth", Path(__file__), [*paths, *shutter_paths], sources, FUSION_SPEC) as (folder, cfg):
        import csv
        receipt = document(shutter_paths[0])
        assert receipt["status"] == "completed"
        for file in shutter_paths[1:]:
            assert dev_core.legacy.sha(file) == receipt["output_sha256"][file.relative_to(ROOT).as_posix()]
        bounded, protection = document(BOUNDED)["config"], document(PROTECTION)["config"]
        assert bounded == RECOMMENDED == document(PROTECTION)["base"]
        baseline = defaultdict(list)
        with (PREDICTIONS / "model_frames.csv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["model"] == "VDA" and int(r["frame"]) in (0, 31):
                    baseline[f"{r['case']}-{r['mode']}.npz"].extend([float(r["far_output"]), float(r["near_output"])])
        zoom = defaultdict(list)
        for case in cases:
            zoom[case["appearance"]].append(case)
        for a, b in zoom.values():
            first, second = (load_motion(case["files"]["zoom"]["path"]) for case in (a, b))
            assert all(np.array_equal(x, y) for x, y in zip(first, second, strict=True))
        match_weight, tuning = match_strength(cases, cfg, bounded, protection)
        print(f"Noise-matched simple EMA weight: {match_weight}", flush=True)
        motion, signals = [], []
        for case in cases:
            modes = ("zoom", "push") if case["gap_m"] == .5 else ("push",)
            for mode in modes:
                rows, series = score_motion(case, mode, cfg, bounded, protection, match_weight, baseline)
                motion.extend(rows)
                signals.extend(series)
            print(f"Motion {case['case']} scored", flush=True)
        events, shutter_signals, flow = [], [], []
        with np.load(shutter_paths[2], allow_pickle=False) as data:
            for clip in document(shutter_paths[1])["clips"]:
                scored, traces, support = score_shutter(data, clip, cfg, bounded, protection, match_weight)
                events.extend(scored)
                shutter_signals.extend(traces)
                flow.extend(support)
        scores, gate = summaries(motion, events, flow, cfg)
        for key, entries in (("motion", motion), ("motion-series", signals), ("shutter-events", events),
                             ("shutter-series", shutter_signals), ("shutter-flow", flow), ("ema-calibration", tuning)):
            dev_core.csvout(folder / f"{key}.csv", entries)
        picture(folder / "video-fusion-truth.png", scores, motion)
        dev_core.dump(folder / "result.json", dict(scores=scores, reveal_flow=gate, matched_ema_weight=match_weight,
                      ema_weight=cfg["ema_weight"], match_layouts=cfg["noise_matching_layouts"],
                      motion_unique_clips=len(motion) // len(METHODS), shutter_unique_clips=len({r["clip"] for r in events}),
                      benchmark="Synthetic RGB rendered with known layers, followed by pinned VDA inference. Only scoring uses depth and geometry.",
                      units="Motion jitter: fraction of the initial raw percentile range. Physical amplitude: per metre with one beginning-only raw gauge. Shutter latency: full visible probe patch, two consecutive correct predictions.",
        ))


if __name__ == "__main__":
    main()
