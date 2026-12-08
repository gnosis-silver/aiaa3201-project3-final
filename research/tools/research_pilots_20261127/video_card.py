"""Compare depth fusion and display-state filtering on known card occlusions."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean
import sys

import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from video_fusion_truth import BOUNDED, PILOTS, PROTECTION, RECOMMENDED, flows, normalize, smooth
from video_shutter import shutter_geometry


STAGE = "video-card"
SPEC = Path(__file__).with_name("video_card_spec.json")
DEPTH_METHODS = ("raw", "ema", "bounded", "protected")
STATE_METHODS = ("hysteresis", "confirmation")
METHODS = DEPTH_METHODS + STATE_METHODS


def patches(video, x, y, radius):
    x = np.broadcast_to(x, (len(video), len(y)))
    offset = np.arange(-radius, radius + 1)
    yy = np.asarray(y)[None, :, None, None] + offset[None, None, :, None]
    xx = x[:, :, None, None] + offset[None, None, None, :]
    return video[np.arange(len(video))[:, None, None, None], yy, xx]


def card_reference(edge, y, radius):
    width = 2 * radius + 1
    levels = y[:, None] + np.arange(-radius, radius + 1)
    visible = levels[None, :, :, None] >= edge[:, None, None, None]
    return np.broadcast_to(visible, (len(edge), len(y), width, width)).copy()


def prefix_calibration(raw, centers, depths, edge, radius, cfg):
    shutter_row = cfg["shutter_anchor_row"]
    board_row = cfg["board_anchor_row"]
    assert shutter_row + radius < min(edge) and board_row - radius >= max(edge)
    nearer = int(np.argmin(depths))
    shutter = float(np.median(patches(raw, cfg["card_columns"], [shutter_row] * 2, radius)))
    board = float(np.median(patches(raw, centers[:, nearer, None], [board_row], radius)))
    gap = shutter - board
    usable = gap >= cfg["minimum_anchor_span"]
    fraction = ((1. / cfg["card_depth_m"] - 1. / depths[nearer]) /
                (1. / cfg["shutter_depth_m"] - 1. / depths[nearer]))
    assert 0 < fraction < 1
    return dict(shutter_signal=shutter, nearer_board_signal=board, span=gap,
                nearer_board_depth_m=float(depths[nearer]), shutter_fraction=float(fraction),
                usable=usable, reason="usable" if usable else ("reversed" if gap < 0 else "weak"),
                raw_threshold=board + fraction * gap if usable else None)


def hold_near_threshold(values, threshold, margin):
    display = values <= threshold
    for t, signal in enumerate(values[1:], 1):
        display[t] = np.where(signal <= threshold - margin, True,
                              np.where(signal > threshold + margin, False, display[t - 1]))
    return display


def confirm_switches(proposed, frames):
    display = proposed.copy()
    consecutive = np.zeros(proposed.shape[1:], dtype=int)
    for t, now in enumerate(proposed[1:], 1):
        previous = display[t - 1]
        consecutive = np.where(now != previous, consecutive + 1, 0)
        confirmed = consecutive >= frames
        display[t] = np.where(confirmed, now, previous)
        consecutive[confirmed] = 0
    return display


def event_rows(reference, predicted, prefix, dwell):
    events = np.flatnonzero(reference[1:] != reference[:-1]) + 1
    assert (len(events) == 2 and prefix < events[0]
            and reference[0] and not reference[events[0]] and reference[events[1]])
    boundaries = [prefix, *events.tolist(), len(reference)]
    entries = np.flatnonzero(predicted[1:] != predicted[:-1]) + 1
    rows = []
    for before, event, end in zip(boundaries[:-2], boundaries[1:-1], boundaries[2:], strict=True):
        assert event + dwell <= end
        wanted = reference[event]
        switch = next((int(t) for t in entries if before < t and max(t, event) + dwell <= end
                       and np.all(predicted[t:max(t, event) + dwell] == wanted)), None)
        good = predicted[event:end] == wanted
        held = np.convolve(good.astype(int), np.ones(dwell, dtype=int), mode="valid").max() == dwell
        rows.append(dict(event="reveal" if wanted else "cover", reference_frame=event,
                         next_phase_frame=end, predicted_frame=switch,
                         signed_delay_frames=None if switch is None else switch - event,
                         outcome="matched" if switch is not None else ("no_new_switch" if held else "never_held")))
    return rows


def score_mask(mask, truth, prefix):
    counts = mask.sum(axis=(1, 2))
    reference_counts = truth.sum(axis=(1, 2))
    area = mask.shape[1] * mask.shape[2]
    predicted, reference = counts > area // 2, reference_counts > area // 2
    full = (reference_counts == area) | (reference_counts == 0)
    stable_pairs = full[prefix + 1:] & full[prefix:-1] & (reference[prefix + 1:] == reference[prefix:-1])
    false_switches = stable_pairs & (predicted[prefix + 1:] != predicted[prefix:-1])
    wrong = full[prefix:] & (predicted[prefix:] != reference[prefix:])
    sections = np.flatnonzero(np.diff(np.r_[False, wrong, False]))
    longest = int(np.diff(sections)[::2].max(initial=0))
    assessed_mask, assessed_truth = mask[prefix:], truth[prefix:]
    steady_pixels = assessed_truth[1:] == assessed_truth[:-1]
    metrics = dict(stable_frames=int(full[prefix:].sum()), stable_pairs=int(stable_pairs.sum()),
                   false_switches=int(false_switches.sum()), stable_wrong_frames=int(wrong.sum()),
                   longest_stable_wrong_run=longest, pixels=assessed_mask.size,
                   missed_occluder_pixels=int((assessed_mask & ~assessed_truth).sum()),
                   over_occluded_pixels=int((~assessed_mask & assessed_truth).sum()),
                   stable_pixel_pairs=int(steady_pixels.sum()),
                   false_pixel_switches=int((steady_pixels & (assessed_mask[1:] != assessed_mask[:-1])).sum()))
    return metrics, predicted, reference


def separation(signal, truth, prefix):
    """Check whether the two full states admit any fixed threshold, using labels afterwards."""
    shown = truth[prefix:].all(axis=(1, 2))
    hidden = ~truth[prefix:].any(axis=(1, 2))
    values = np.median(signal[prefix:], axis=(1, 2))
    highest_visible, lowest_hidden = float(values[shown].max()), float(values[hidden].min())
    return dict(maximum_visible_signal=highest_visible, minimum_hidden_signal=lowest_hidden,
                separable_by_fixed_threshold=highest_visible < lowest_hidden)


def timing_summary(events, budgets):
    delays = [r["signed_delay_frames"] for r in events if r["outcome"] == "matched"]
    return dict(events=len(events), early=sum(d < 0 for d in delays), on_time=delays.count(0), late=sum(d > 0 for d in delays),
                no_new_switch=sum(r["outcome"] == "no_new_switch" for r in events),
                never_held=sum(r["outcome"] == "never_held" for r in events),
                within_budget={str(n): sum(abs(d) <= n for d in delays) for n in budgets})


def summarize(cards, events, budgets):
    summed = ("stable_frames", "stable_pairs", "false_switches", "stable_wrong_frames", "pixels", "missed_occluder_pixels",
              "over_occluded_pixels", "stable_pixel_pairs", "false_pixel_switches")
    out = {}
    for method in METHODS:
        rows = [r for r in cards if r["method"] == method]
        totals = {key: sum(r[key] for r in rows) for key in summed}
        out[method] = dict(cards=len(rows), **totals,
                           longest_stable_wrong_run=max((r["longest_stable_wrong_run"] for r in rows), default=0),
                           timing={kind: timing_summary([r for r in events if r["method"] == method and r["event"] == kind], budgets)
                                   for kind in ("cover", "reveal")})
    return out


def equal_timing(cards, events):
    card = {(r["clip"], r["card"], r["method"]): r for r in cards}
    delay = {(r["clip"], r["card"], r["method"], r["event"]): r["signed_delay_frames"] for r in events}
    positions = sorted({(r["clip"], r["card"]) for r in cards})
    rows = []
    for method in STATE_METHODS:
        for comparison in DEPTH_METHODS:
            same = [p for p in positions if all(delay[*p, method, event] is not None
                                               and delay[*p, method, event] == delay[*p, comparison, event]
                                               for event in ("cover", "reveal"))]
            row = dict(method=method, compared_with=comparison, paired_cards=len(same))
            for name in ("false_switches", "stable_wrong_frames", "false_pixel_switches"):
                row[name] = sum(card[*p, method][name] for p in same) if same else None
                row[f"comparison_{name}"] = sum(card[*p, comparison][name] for p in same) if same else None
            rows.append(row)
    return rows


def self_check():
    truth = np.repeat([True, False, True], [6, 5, 5])
    signal = np.where(truth, -1., 1.)
    perturbed = signal.copy()
    perturbed[3] = .02
    assert np.array_equal(hold_near_threshold(perturbed, 0., .05), truth)
    confirmed = confirm_switches(perturbed <= 0., 2)
    assert confirmed[3] and [r["signed_delay_frames"] for r in event_rows(truth, confirmed, 1, 2)] == [1, 1]
    frozen = np.ones_like(truth)
    assert [r["outcome"] for r in event_rows(truth, frozen, 1, 2)] == ["never_held", "no_new_switch"]
    early = np.repeat([True, False, True], [5, 5, 6])
    assert [r["signed_delay_frames"] for r in event_rows(truth, early, 1, 2)] == [-1, -1]


def record_clip(data, meta, cfg, fusion, shutter_cfg, bounded, protection):
    clip = meta["clip"]
    rgb, raw, centers, edge, depths, probe_rows, radius = (
        data[f"{clip}_{k}"] for k in ("rgb", "raw", "board_center_x", "shutter_edge_y", "board_z_m", "probe_y", "patch_radius"))
    assert array_digest(rgb) == meta["rgb_digest"] and array_digest(raw) == meta["raw_digest"]
    assert cfg["shutter_depth_m"] < cfg["card_depth_m"] < min(depths)
    expected = shutter_geometry(meta["layout"], meta["near_side"] == "left", shutter_cfg["speed"], depths, probe_rows, int(radius))
    assert np.array_equal(expected["shutter_edge_y"], edge) and np.array_equal(expected["board_center_x"], centers)
    assert np.array_equal(probe_rows, shutter_cfg["probe_y"]) and radius == shutter_cfg["patch_radius"]
    x = np.repeat(cfg["card_columns"], len(probe_rows))
    y = np.tile(probe_rows, len(cfg["card_columns"]))
    assert np.all(x - radius >= 19) and np.all(x + radius < rgb.shape[2] - 19)
    assert np.all(y - radius >= 42) and np.all(y + radius < 142)
    truth = card_reference(edge, y, radius)
    prefix = cfg["prefix_frames"]
    assert truth[:prefix].all() and truth[-prefix:].all()
    raw, scale = normalize(raw, prefix)
    calibration = prefix_calibration(raw[:prefix], centers[:prefix], depths, edge, radius, cfg)
    clip_id = dict(clip=clip, layout=meta["layout"], near_side=meta["near_side"])
    raw_sites = patches(raw, x, y, radius)
    saved = {"reference": truth, "raw_signal": raw_sites}
    cards, events, diagnostics = [], [], []
    if calibration["usable"]:
        threshold = calibration["raw_threshold"]
        flow = flows(rgb)
        signals = dict(raw=raw_sites, ema=patches(smooth(raw, flow, {"weight": fusion["ema_weight"]}), x, y, radius),
                       bounded=patches(smooth(raw, flow, bounded), x, y, radius),
                       protected=patches(smooth(raw, flow, bounded, protection), x, y, radius))
        predicted = {method: values <= threshold for method, values in signals.items()}
        predicted["hysteresis"] = hold_near_threshold(raw_sites, threshold, cfg["hysteresis_span_fraction"] * calibration["span"])
        predicted["confirmation"] = confirm_switches(predicted["raw"], cfg["confirmation_frames"])
        saved.update({f"{method}_signal": values for method, values in signals.items()})
        saved.update({f"{method}_visible": mask for method, mask in predicted.items()})
        for method, masks in predicted.items():
            assert masks.shape == truth.shape and np.array_equal(masks[0], predicted["raw"][0])
            for site in range(len(x)):
                ident = dict(**clip_id, card=site, x=int(x[site]), y=int(y[site]), method=method)
                metrics, decided, reference = score_mask(masks[:, site], truth[:, site], prefix)
                cards.append(dict(**ident, **metrics))
                events.extend(dict(**ident, **row) for row in event_rows(reference, decided, prefix, cfg["event_dwell_frames"]))
    for site in range(len(x)):
        diagnostics.append(dict(**clip_id, card=site, x=int(x[site]), y=int(y[site]), calibration_usable=calibration["usable"],
                                **separation(raw_sites[:, site], truth[:, site], prefix)))
    return (dict(**clip_id, prefix_p01=scale[0], prefix_p99=scale[1], **calibration), cards, events,
            diagnostics, {f"{clip}/{name}": value for name, value in saved.items()})


def picture(path, summary, arrays, example, budgets, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ("#414852", "#7388a1", "#587573", "#398970", "#ae6641", "#9c7843")
    labels = ("Raw", "Depth EMA", "Bounded depth", "Protected depth", "State hysteresis", "State confirmation")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.05), layout="constrained")
    switches = [summary[m]["false_switches"] for m in METHODS]
    axes[0].barh(labels[::-1], switches[::-1], color=palette[::-1])
    axes[0].set(title="Card switches while geometry is steady", xlabel="False majority switches")
    for method, label, color in zip(METHODS, labels, palette, strict=True):
        data = summary[method]["timing"]
        in_time = [sum(side["within_budget"][str(b)] for side in data.values()) for b in budgets]
        axes[1].plot(budgets, in_time, "o-", ms=3, lw=1.2, label=label, color=color)
    total = sum(row["events"] for row in summary["raw"]["timing"].values())
    axes[1].set(title=f"Timing of cover and reveal ({total} events)", xlabel="Maximum absolute error (frames)",
                ylabel="Events within budget", xticks=budgets, yticks=range(0, total + 1, max(1, total // 4)), ylim=(-.2, max(1, total) + .2))
    axes[1].legend(frameon=False, fontsize=7)
    if example:
        clip, site = example["clip"], example["card"]
        target = arrays[f"{clip}/reference"][:, site].mean(axis=(1, 2))
        ax = axes[2]
        ax.step(np.arange(len(target)), target * 100, where="mid", color="black", lw=2, label="Geometry")
        for method in ("raw", "protected", "hysteresis", "confirmation"):
            i = METHODS.index(method)
            visible = arrays[f"{clip}/{method}_visible"][:, site].mean(axis=(1, 2))
            ax.plot(np.arange(len(target)), visible * 100, ".-", lw=1, ms=3, color=palette[i], label=labels[i])
        ax.axvline(prefix - .5, linestyle=":", color=".5", lw=1)
        ax.set(title=f"{clip}, card {site + 1}: {example['false_switches']} raw false switches", xlabel="Frame",
               ylabel="Visible area (%)", ylim=(-5, 130), yticks=range(0, 101, 20))
        ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    for ax in axes:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def render_example(path, example, shutter_file, arrays, prefix):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    clip, site, x, y = (example[k] for k in ("clip", "card", "x", "y"))
    with np.load(shutter_file, allow_pickle=False) as source:
        rgb = source[f"{clip}_rgb"]
    truth = arrays[f"{clip}/reference"][:, site]
    covered = np.flatnonzero(~truth.any(axis=(1, 2)))
    visible = np.flatnonzero(truth.all(axis=(1, 2)))
    frames = (prefix, int(covered[len(covered) // 2]), int(visible[visible > covered[-1]][0]))
    chosen = ("reference", "raw_visible", "bounded_visible", "confirmation_visible")
    labels = ("Geometry", "Raw depth", "Bounded depth", "Two-frame state")
    stages = ("Before cover", "While covered", "Fully revealed again")
    radius = truth.shape[1] // 2
    view_radius = 15
    fig, axes = plt.subplots(len(chosen), len(frames), figsize=(7, 7.2), layout="constrained")
    for j, (frame, stage) in enumerate(zip(frames, stages, strict=True)):
        axes[0, j].set_title(f"{stage}\nFrame {frame}", fontsize=10)
        for i, kind in enumerate(chosen):
            patch = rgb[frame, y - view_radius:y + view_radius + 1, x - view_radius:x + view_radius + 1].copy()
            left = view_radius - radius
            card = patch[left:left + 2 * radius + 1, left:left + 2 * radius + 1]
            card[arrays[f"{clip}/{kind}"][frame, site]] = (251, 188, 75)
            ax = axes[i, j]
            ax.imshow(patch, interpolation="nearest")
            ax.add_patch(Rectangle((left - .5, left - .5), 2 * radius + 1, 2 * radius + 1,
                                   fill=False, lw=.7, ls=":", ec="white"))
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(labels[i], fontsize=9)
    fig.suptitle(f"{clip}, card {site + 1}   •   Gold shows the visible card", fontsize=12)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return dict(clip=clip, card=site, frames=frames)


def main():
    cfg = document(SPEC)[STAGE]
    shutter = PILOTS / f"video-shutter-{cfg['shutter_attempt']:03d}"
    fused = PILOTS / f"video-fusion-truth-{cfg['fusion_attempt']:03d}"
    shutter_names = ("result.json", "shutter-predictions.npz")
    frozen_spec = shutter / "source_snapshot/video_fusion_spec.json"
    fusion_spec = fused / "source_snapshot/video_fusion_spec.json"
    dependencies = {shutter: shutter_names, fused: ("result.json",)}
    paths = [frozen_spec, fusion_spec, BOUNDED, PROTECTION,
             *(folder / name for folder, names in dependencies.items() for name in (*names, "run.json"))]
    imports = ("video_fusion_truth", "video_shutter", "video_experiment", "video_continue", "video_runtime", "video_innovation_runtime", "protocol")
    sources = [Path(sys.modules[name].__file__) for name in imports]
    shutter_cfg = document(frozen_spec)["video-shutter"]
    fusion = document(fusion_spec)["video-fusion-truth"]
    with run(STAGE, Path(__file__), paths, sources, SPEC) as (out, options):
        hashes = document(out / "run.json")["input_sha256"]
        for folder, names in dependencies.items():
            receipt = document(folder / "run.json")
            assert receipt["status"] == "completed"
            for name in names:
                key = (folder / name).relative_to(ROOT).as_posix()
                assert hashes[key] == receipt["output_sha256"][key]
        assert fusion["shutter_attempt"] == options["shutter_attempt"]
        assert document(fused / "result.json")["ema_weight"] == fusion["ema_weight"]
        bounded, protection = document(BOUNDED), document(PROTECTION)
        assert bounded["config"] == RECOMMENDED == protection["base"]
        opts = dict(**options, **{key: fusion[key] for key in ("prefix_frames", "minimum_anchor_span")})
        self_check()
        roster = document(shutter / "result.json")["clips"]
        assert len(roster) == 2 * len(shutter_cfg["layouts"])
        calibration, cards, events, diagnostics, arrays = [], [], [], [], {}
        with np.load(shutter / "shutter-predictions.npz", allow_pickle=False) as data:
            for clip in roster:
                gauge, rows, changes, separation_rows, saved = record_clip(data, clip, opts, fusion, shutter_cfg,
                                                                           bounded["config"], protection["config"])
                calibration.append(gauge)
                cards.extend(rows)
                events.extend(changes)
                diagnostics.extend(separation_rows)
                arrays.update(saved)
                print(f"{clip['clip']}: prefix span {gauge['span']:+.5f} ({gauge['reason']})", flush=True)
        summary = summarize(cards, events, opts["event_error_budgets_frames"])
        comparison = equal_timing(cards, events)
        for name, rows in (("calibration", calibration), ("card-scores", cards), ("events", events),
                           ("threshold-separation", diagnostics), ("equal-timing", comparison)):
            dev_core.csvout(out / f"{name}.csv", rows)
        np.savez_compressed(out / "card-masks.npz", **arrays)
        example = max((r for r in cards if r["method"] == "raw"), key=lambda r: r["false_switches"], default=None)
        picture(out / "card-visibility.png", summary, arrays, example, opts["event_error_budgets_frames"], opts["prefix_frames"])
        visual = render_example(out / "card-overlay.png", example, shutter / shutter_names[1], arrays, opts["prefix_frames"]) if example else None
        dev_core.dump(out / "result.json", dict(protocol=opts["protocol"], methods=METHODS, clips=len(roster),
                      usable_clips=sum(r["usable"] for r in calibration), candidate_cards=len(diagnostics),
                      tested_cards=summary["raw"]["cards"], separable_cards=sum(r["separable_by_fixed_threshold"] for r in diagnostics),
                      scores=summary, equal_timing=comparison, visual_example=visual))


if __name__ == "__main__":
    main()
