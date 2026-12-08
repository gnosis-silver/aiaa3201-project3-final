"""Freeze RGB-only point labels, then audit causal decisions on stored depth maps."""
from __future__ import annotations

from collections import defaultdict
import csv

import cv2
import numpy as np

from compare_video_depth import load_array, metadata_video_hash, normalize_temporal, read_video_frames, video_info
from nyu_experiments import panel
from protocol import ROOT, dev_core, document, fingerprints
from video_events import classify

VIDEO = ROOT / "outputs/part2/part2b_video"
DEPTH_FILES = {
    "DAv2": VIDEO / "raw_predictions/dav2/part1b-001/predictions.npz",
    "VDA": VIDEO / "baseline-001/raw_depths.npz",
}
METHODS = ("raw_depth", "ema_0.35", "event_hysteresis_2", "hysteresis_depth_only",
           "rgb_template", "always_visible")
COORDINATE_OFFSETS = (-2, 0, 2)


def load_rgb(annotation):
    source = ROOT / annotation["source_video"]
    assert dev_core.legacy.sha(source) == annotation["source_sha256"]
    info = video_info(source)
    assert info["fps"] == annotation["fps"]
    assert info["frames"] == annotation["frames"]
    assert [info["width"], info["height"]] == annotation["source_size"]
    frames = read_video_frames(source, annotation["frames"])
    return source, frames


def label_rows(track, frame_count):
    first = track["frames"][0][0]
    last = track["frames"][-1][0]
    positions = {frame: (x, y, state) for frame, x, y, state in track["frames"]}
    assert sorted(positions) == list(range(first, last+1))
    return [dict(track=track["name"], frame=t, x=positions[t][0], y=positions[t][1],
                 rgb_label=positions[t][2], initialization=t < first+track["initial_visible_frames"])
            if t in positions else dict(track=track["name"], frame=t, x=None, y=None,
                                        rgb_label="unassessed", initialization=False)
            for t in range(frame_count)]


def freeze_labels(run, spec_path):
    annotation = document(spec_path)
    source, frames = load_rgb(annotation)
    assert len(annotation["tracks"]) == 2
    rows = []
    for track in annotation["tracks"]:
        labels = label_rows(track, len(frames))
        rows.extend(labels)
        series = track["frames"]
        first, second = [i for i, item in enumerate(series) if item[3] == "uncertain"]
        choices = sorted({first-2, first-1, first, first+1, second-1, second, second+1, second+2})
        zooms, descriptions = [], []
        for i in choices:
            t, x, y, state = series[i]
            rgb = cv2.cvtColor(frames[t][y-35:y+36, x-52:x+53], cv2.COLOR_BGR2RGB)
            zoom = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.circle(zoom, (105, 71), 7, (93, 242, 233), 1, cv2.LINE_AA)
            zooms.append(zoom)
            descriptions.append(f"{t:02d}   {state}")
        panel(run / f"{track['name']}.png", zooms, descriptions)
    frozen = run / "frozen_labels.json"
    dev_core.dump(frozen, annotation)
    dev_core.csvout(run / "rgb_labels_per_frame.csv", rows)
    return dict(purpose="RGB-only frozen tracks, prior to loading model outputs",
                tracks=[t["name"] for t in annotation["tracks"]], input_sha256=fingerprints([source, spec_path]),
                frozen_labels_sha256=dev_core.legacy.sha(frozen),
                scorer={
                    "frame_patch": "5x5 source-pixel median depth and 9x9 RGB patch",
                    "initialization": "first 3 known visible frames, excluded from evaluation",
                    "normalization": "subtract median initial target score, divide by median full-frame p90-p10 in initialization",
                    "sign": "larger raw relative output means nearer",
                    "rgb": "maximum normalized RGB similarity to any of the 3 initialization patches",
                    "methods": METHODS,
                    "state_rule": "the round-3 alpha, thresholds, and dwell, with unchanged values",
                    "tracked_coordinates": "supplied by the RGB annotation for all methods",
                })


def confirmed_events(states):
    known = [i for i, state in enumerate(states) if state is not None]
    groups = []
    for index in known:
        if not groups or states[index] != states[groups[-1][-1]]:
            groups.append([])
        groups[-1].append(index)
    return [(previous[-1]+1, now[0], now[-1], states[now[0]])
            for previous, now in zip(groups, groups[1:])]


def score_events(states, predicted, first_frame, initialization):
    """A detected switch must persist to a frame with an observable new state."""
    assert len(states) == len(predicted) and states[initialization-1] is False
    switches = np.flatnonzero(predicted[1:] != predicted[:-1])+1
    switches = [int(s) for s in switches if s >= initialization]
    accepted = []
    event_rows = []
    events = confirmed_events(states)
    for earliest, latest, final, state in events:
        possible = [s for s in switches if earliest <= s <= final and bool(predicted[s]) == state
                    and np.all(predicted[s:max(latest, s)+1] == state)]
        detected = possible[0] if possible else None
        if detected is not None:
            accepted.append(detected)
        event_rows.append(dict(event="hide" if state else "reveal",
                               first_plausible_frame=first_frame+earliest,
                               first_confirmed_frame=first_frame+latest,
                               last_confirmed_frame=first_frame+final,
                               switch_frame=None if detected is None else first_frame+detected,
                               delay_lower_frames=None if detected is None else detected-latest,
                               delay_upper_frames=None if detected is None else detected-earliest))
    remaining = [s for s in switches if s not in accepted]
    false = [s for s in remaining if states[s] is not None and states[s-1] is not None]
    known = [i for i, state in enumerate(states) if i >= initialization and state is not None]
    return dict(events=len(events), detected=len(accepted), missed=len(events)-len(accepted),
                false_switches=len(false), unsettled_switches=len(remaining)-len(false),
                predicted_switch_frames=[s+first_frame for s in switches],
                false_switch_frames=[s+first_frame for s in false],
                visible_frames=int(sum(states[i] is False for i in known)),
                occluded_frames=int(sum(states[i] is True for i in known)),
                false_hide_frames=int(sum(states[i] is False and predicted[i] for i in known)),
                missed_hide_frames=int(sum(states[i] is True and not predicted[i] for i in known)),
                scored_frames=len(known)), event_rows


def check_event_accounting():
    labels = [False, False, None, True, True, None, False, False]
    aligned = np.array([False, False, True, True, True, False, False, False])
    result, events = score_events(labels, aligned, 5, 2)
    assert result["detected"] == 2 and result["false_switches"] == 0
    assert events[0]["first_plausible_frame"] == 7 and events[0]["delay_lower_frames"] == -1
    too_early = np.array([False, True, True, True, True, True, False, False])
    assert score_events(labels, too_early, 5, 2)[0]["missed"] == 1
    flicker = np.array([False, False, False, True, False, True, False, True])
    result, _ = score_events(labels, flicker, 5, 2)
    assert result["detected"] == 2 and result["false_switches"] == 2 and result["unsettled_switches"] == 1


def extract_signal(frames, depths, track, dx=0, dy=0):
    depth_patches, rgb_patches, spans = [], [], []
    initial_count = track["initial_visible_frames"]
    for index, (t, x, y, _) in enumerate(track["frames"]):
        x, y = x+dx, y+dy
        height, width = frames[t].shape[:2]
        estimate = depths[t]
        if estimate.shape != (height, width):
            estimate = cv2.resize(estimate, (width, height), interpolation=cv2.INTER_LINEAR)
        depth_patches.append(estimate[y-2:y+3, x-2:x+3])
        rgb_patches.append(frames[t][y-4:y+5, x-4:x+5])
        if index < initial_count:
            q10, q90 = np.quantile(estimate, [.10, .90])
            spans.append(q90-q10)
    patches = np.stack(depth_patches)
    scale = float(np.median(spans))
    assert scale > 0 and patches.shape[1:] == (5, 5)
    base = float(np.median(np.median(patches[:initial_count], axis=(1, 2))))
    color = np.stack(rgb_patches).astype(np.float32)
    similarity = 1.-np.abs(color[:, None] - color[None, :initial_count]).mean(axis=(2,3,4)).min(axis=1)/255.
    return (patches-base)/scale, similarity, base, scale


def replay(patches, similarity, initialization):
    # Start with the point visible. The initial RGB observations and median
    # depth establish the reference; they do not vote for hidden.
    depth = patches.copy()
    rgb = similarity.copy()
    depth[:initialization] = 0.
    rgb[:initialization] = 1.
    prediction = classify(depth, rgb, 0., (2, 2))
    prediction["hysteresis_depth_only"] = classify(
        depth, np.full(len(depth), .93), 0., (2, 2))["event_hysteresis_2"]
    return {method: prediction[method] for method in METHODS}


def read_depth(name, path, annotation):
    meta = document(path.parent / "run.json")
    assert metadata_video_hash(meta).lower() == annotation["source_sha256"]
    array, info = load_array(path, "depths")
    count = annotation["frames"]
    assert info["frame_ids"] is None or info["frame_ids"] == list(range(count))
    depth, layout = normalize_temporal(array, count, name)
    with (path.parent / "frame_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        manifest = list(csv.DictReader(file))
    assert [int(row["source_frame_id"]) for row in manifest] == list(range(count))
    assert [int(row["npz_index"]) for row in manifest] == list(range(count))
    assert np.isfinite(depth).all() and array.dtype == np.float32
    return depth, dict(array_info=info, layout=layout, shape=depth.shape)


def evaluate(run, labels_run):
    check_event_accounting()
    frozen = labels_run / "frozen_labels.json"
    annotation = document(frozen)
    assert document(labels_run / "run.json")["status"] == "completed"
    assert dev_core.legacy.sha(frozen) == document(labels_run / "result.json")["frozen_labels_sha256"]
    source, frames = load_rgb(annotation)
    model_files = [parent for path in DEPTH_FILES.values()
                   for parent in (path, path.parent / "run.json", path.parent / "frame_manifest.csv")]
    bindings = fingerprints([frozen, labels_run / "result.json", source, *model_files])
    dev_core.dump(run / "input_sha256.json", bindings)
    decisions, events, track_scores, sensitivity, model_info = [], [], [], [], {}
    for model, path in DEPTH_FILES.items():
        depth, model_info[model] = read_depth(model, path, annotation)
        for track in annotation["tracks"]:
            n = track["initial_visible_frames"]
            actual = [None if row[3] == "uncertain" else row[3] == "occluded" for row in track["frames"]]
            assert actual[:n] == [False]*n
            identity = dict(model=model, track=track["name"])
            for dx in COORDINATE_OFFSETS:
                for dy in COORDINATE_OFFSETS:
                    patches, rgb, base, scale = extract_signal(frames, depth, track, dx, dy)
                    for method, states in replay(patches, rgb, n).items():
                        summary, event_rows = score_events(actual, states, track["frames"][0][0], n)
                        sensitivity.append(dict(**identity, method=method, dx=dx, dy=dy, **summary))
                        if dx or dy:
                            continue
                        track_scores.append(dict(**identity, method=method, **summary))
                        events.extend(dict(**identity, method=method, **item) for item in event_rows)
                        for index, (t, x, y, label) in enumerate(track["frames"]):
                            decisions.append(dict(**identity, method=method, frame=t, x=x, y=y,
                                                  initialization=index < n, rgb_label=label, predicted_hidden=bool(states[index]),
                                                  normalized_depth_delta=float(np.median(patches[index])),
                                                  rgb_similarity=float(rgb[index]), initial_raw_depth=base, initial_span=scale))
    dev_core.csvout(run / "per_frame.csv", decisions)
    dev_core.csvout(run / "per_track.csv", track_scores)
    dev_core.csvout(run / "events.csv", events)
    dev_core.csvout(run / "coordinate_sensitivity.csv", sensitivity)
    summary = {}
    groups = defaultdict(list)
    totals = ("events", "detected", "missed", "false_switches", "unsettled_switches", "visible_frames",
              "occluded_frames", "false_hide_frames", "missed_hide_frames", "scored_frames")
    for row in track_scores:
        groups[row["model"], row["method"]].append(row)
    for (model, method), rows in groups.items():
        matched = [item for item in events if item["model"] == model and item["method"] == method
                   and item["switch_frame"] is not None]
        delay = [[item[k] for k in ("delay_lower_frames", "delay_upper_frames")] for item in matched]
        offsets = defaultdict(list)
        for item in sensitivity:
            if item["model"] == model and item["method"] == method:
                offsets[item["dx"], item["dy"]].append(item)
        ranges = {}
        for key in ("detected", "false_switches", "missed_hide_frames", "false_hide_frames"):
            values = [sum(row[key] for row in pair) for pair in offsets.values()]
            ranges[key] = [min(values), max(values)]
        summary.setdefault(model, {})[method] = dict(
            **{key: sum(row[key] for row in rows) for key in totals},
            matched_delay_ranges_frames=delay, coordinate_sensitivity_ranges=ranges)
    return dict(video_frames=len(frames), fps=annotation["fps"], models=model_info,
                tracks=[t["name"] for t in annotation["tracks"]], model_method_totals=summary,
                input_sha256=bindings,
                limits="Two annotated 2D traces of the same moving train, with manual approximate coordinates when hidden. "
                       "RGB annotation was frozen before model outputs. Transition delays are intervals; unmatched "
                       "switches adjacent to uncertain labels are recorded separately. Offsets are nine shared-coordinate "
                       "perturbations of the same tracks; the underlying RGB labels are held fixed.")
