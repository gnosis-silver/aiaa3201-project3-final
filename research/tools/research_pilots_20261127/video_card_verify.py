"""Check frozen card placements, display masks, and event timing from the saved inputs."""

import argparse
from collections import Counter
from itertools import groupby
import csv
from pathlib import Path

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints
from protocol import SEED
from video_card import DEPTH_METHODS, METHODS, STAGE
from video_experiment import texture
from video_fusion_truth import BOUNDED, PILOTS, PROTECTION, flows, smooth


def rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def crop(image, x, y, radius):
    return image[y - radius:y + radius + 1, x - radius:x + radius + 1]


def runs(state):
    start = 0
    for status, group in groupby(state):
        end = start + sum(1 for _ in group)
        yield start, end, bool(status)
        start = end


def check_events(ref, predicted, prefix, dwell, logged):
    spans = list(runs(ref))
    assert [g[2] for g in spans] == [True, False, True]
    predictions = list(runs(predicted))
    for old, (reference, end, wanted) in zip(spans[:2], spans[1:], strict=True):
        row = logged["reveal" if wanted else "cover"]
        start = max(old[0], prefix)
        matches = [a for a, b, flag in predictions if flag == wanted and a > start
                   and min(b, end) >= max(a, reference) + dwell]
        held = any(flag == wanted and min(b, end) - max(a, reference) >= dwell for a, b, flag in predictions)
        candidate = matches[0] if matches else None
        expected = "matched" if matches else ("no_new_switch" if held else "never_held")
        assert (int(row["reference_frame"]), int(row["next_phase_frame"]), row["outcome"]) == (reference, end, expected)
        assert row["predicted_frame"] == ("" if candidate is None else str(candidate))
        assert row["signed_delay_frames"] == ("" if candidate is None else str(candidate - reference))


def check_card(mask, ref, row, logged, prefix, dwell):
    actual = np.count_nonzero(ref, axis=(1, 2))
    displayed = np.count_nonzero(mask, axis=(1, 2))
    area = ref[0].size
    actual_majority = actual * 2 > area
    display_majority = displayed * 2 > area
    check_events(actual_majority, display_majority, prefix, dwell, logged)
    steady = np.isin(actual[prefix:], (0, area))
    wrong = steady & (actual_majority[prefix:] != display_majority[prefix:])
    pair = (actual[prefix:-1] == actual[prefix + 1:]) & steady[:-1] & steady[1:]
    actual_pixels, shown_pixels = ref[prefix:], mask[prefix:]
    unchanging = ~np.logical_xor(actual_pixels[1:], actual_pixels[:-1])
    values = dict(stable_frames=steady.sum(), stable_pairs=pair.sum(),
                  false_switches=np.count_nonzero(np.diff(display_majority[prefix:])[pair]),
                  stable_wrong_frames=wrong.sum(), longest_stable_wrong_run=max((b - a for a, b, fail in runs(wrong) if fail), default=0),
                  pixels=actual_pixels.size, missed_occluder_pixels=np.count_nonzero(shown_pixels & ~actual_pixels),
                  over_occluded_pixels=np.count_nonzero(~shown_pixels & actual_pixels), stable_pixel_pairs=unchanging.sum(),
                  false_pixel_switches=np.count_nonzero(np.diff(shown_pixels, axis=0) & unchanging))
    assert all(int(row[k]) == v for k, v in values.items())


def check_summary(result, cards, events, budgets):
    groups = Counter()
    for method, scores in result["scores"].items():
        matching = [row for row in cards.values() if row["method"] == method]
        assert len(matching) == scores["cards"]
        for name, total in scores.items():
            if name not in ("timing", "cards", "longest_stable_wrong_run"):
                assert sum(int(row[name]) for row in matching) == total
        assert max((int(r["longest_stable_wrong_run"]) for r in matching), default=0) == scores["longest_stable_wrong_run"]
        for name, timing in scores["timing"].items():
            selection = [r for r in events.values() if r["method"] == method and r["event"] == name]
            counts = Counter(r["outcome"] for r in selection)
            delays = [int(r["signed_delay_frames"]) for r in selection if r["outcome"] == "matched"]
            assert timing["events"] == len(selection)
            assert [timing[k] for k in ("early", "on_time", "late")] == [sum(d < 0 for d in delays), delays.count(0), sum(d > 0 for d in delays)]
            assert all(timing[status] == counts[status] for status in ("no_new_switch", "never_held"))
            assert timing["within_budget"] == {str(b): sum(-b <= d <= b for d in delays) for b in budgets}
        groups[method] = len(matching)
    equal = result["equal_timing"]
    for entry in equal:
        a, b = entry["method"], entry["compared_with"]
        same = []
        for clip, site, method in cards:
            if method != a:
                continue
            first = [events[clip, site, a, e]["signed_delay_frames"] for e in ("cover", "reveal")]
            second = [events[clip, site, b, e]["signed_delay_frames"] for e in ("cover", "reveal")]
            if all(first) and first == second:
                same.append((clip, site))
        assert len(same) == entry["paired_cards"]
        for name in ("false_switches", "stable_wrong_frames", "false_pixel_switches"):
            for method, key in ((a, name), (b, "comparison_" + name)):
                assert entry[key] == (sum(int(cards[clip, site, method][name]) for clip, site in same) if same else None)
    assert len(set(groups.values())) == 1 and groups["raw"] == result["tested_cards"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = PILOTS / f"{STAGE}-{args.attempt:03d}"
    output = folder.with_name(f"{STAGE}-verification-{args.attempt:03d}.json")
    assert not output.exists()
    receipt = document(folder / "run.json")
    assert receipt["status"] == "completed"
    for key in ("input_sha256", "source_sha256", "output_sha256"):
        assert fingerprints(ROOT / path for path in receipt[key]) == receipt[key], key
    opt = document(folder / "source_snapshot/video_card_spec.json")[STAGE]
    shutter = PILOTS / f"video-shutter-{opt['shutter_attempt']:03d}"
    fusion_folder = PILOTS / f"video-fusion-truth-{opt['fusion_attempt']:03d}"
    cfg = document(fusion_folder / "source_snapshot/video_fusion_spec.json")["video-fusion-truth"]
    prefix = cfg["prefix_frames"]
    bounded, protected = document(BOUNDED)["config"], document(PROTECTION)["config"]
    roster = document(shutter / "result.json")["clips"]
    calibration = {r["clip"]: r for r in rows(folder / "calibration.csv")}
    diagnostics = {(r["clip"], int(r["card"])): r for r in rows(folder / "threshold-separation.csv")}
    cards = {(r["clip"], int(r["card"]), r["method"]): r for r in rows(folder / "card-scores.csv")} if (folder / "card-scores.csv").is_file() else {}
    events = {(r["clip"], int(r["card"]), r["method"], r["event"]): r for r in rows(folder / "events.csv")} if cards else {}
    result = document(folder / "result.json")
    totals = Counter()
    assert set(calibration) == {r["clip"] for r in roster}
    with (np.load(shutter / "shutter-predictions.npz", allow_pickle=False) as source,
          np.load(folder / "card-masks.npz", allow_pickle=False) as cached):
        for item in roster:
            clip = item["clip"]
            rgb, native, centers, depths, y, radius = (source[f"{clip}_{name}"] for name in
                ("rgb", "raw", "board_center_x", "board_z_m", "probe_y", "patch_radius"))
            locations = [(x, int(row)) for x in opt["card_columns"] for row in y]
            low, high = np.quantile(native[:prefix:2, ::2, ::2], (.01, .99))
            raw = (native - np.float32(low)) / np.float32(high - low)
            recorded = calibration[clip]
            near = int(np.argmin(depths))
            shutter_samples = [crop(im, x, opt["shutter_anchor_row"], radius) for im in raw[:prefix] for x in opt["card_columns"]]
            board_samples = [crop(im, centers[i, near], opt["board_anchor_row"], radius) for i, im in enumerate(raw[:prefix])]
            anchor = float(np.median(shutter_samples))
            board = float(np.median(board_samples))
            gap = anchor - board
            usable = gap >= cfg["minimum_anchor_span"]
            assert [float(recorded[k]) for k in ("shutter_signal", "nearer_board_signal", "span")] == [anchor, board, gap]
            assert recorded["usable"] == str(usable) and recorded["reason"] == ("usable" if usable else ("reversed" if gap < 0 else "weak"))
            totals["usable_clips"] += usable
            shutter_rgb = texture(SEED + 88 + item["layout"], (99, 106, 116))
            truth = cached[f"{clip}/reference"]
            raw_sites = cached[f"{clip}/raw_signal"]
            for site, (x, row) in enumerate(locations):
                color = crop(shutter_rgb, x, row, radius)
                visible = np.stack([np.any(crop(frame, x, row, radius) != color, axis=2) for frame in rgb])
                np.testing.assert_array_equal(visible, truth[:, site])
                np.testing.assert_array_equal(raw_sites[:, site], [crop(frame, x, row, radius) for frame in raw])
                totals["geometry_pixels"] += visible.size
                fully_visible = visible[prefix:].reshape(len(raw) - prefix, -1).all(axis=1)
                fully_hidden = ~visible[prefix:].reshape(len(raw) - prefix, -1).any(axis=1)
                values = np.median(raw_sites[prefix:, site], axis=(1, 2))
                separated = any(np.all(values[fully_visible] <= q) and np.all(values[fully_hidden] > q) for q in values)
                row_ = diagnostics[clip, site]
                assert row_["separable_by_fixed_threshold"] == str(separated) and row_["calibration_usable"] == str(usable)
                totals["separable_cards"] += separated
                totals["card_references"] += 1
            if not usable:
                assert recorded["raw_threshold"] == "" and all(f"{clip}/{m}_visible" not in cached for m in METHODS)
                continue
            t = np.interp(1. / opt["card_depth_m"], (1. / depths[near], 1. / opt["shutter_depth_m"]), (board, anchor))
            assert abs(t - float(recorded["raw_threshold"])) <= 1e-12
            masks = {m: cached[f"{clip}/{m}_visible"] for m in METHODS}
            flow = flows(rgb)
            maps = (raw, smooth(raw, flow, {"weight": cfg["ema_weight"]}), smooth(raw, flow, bounded), smooth(raw, flow, bounded, protected))
            for method, depth_map in zip(DEPTH_METHODS, maps, strict=True):
                for site, (x, row) in enumerate(locations):
                    want = np.stack([crop(frame, x, row, radius) for frame in depth_map])
                    signal = cached[f"{clip}/{method}_signal"][:, site]
                    np.testing.assert_array_equal(want, signal)
                    np.testing.assert_array_equal(signal <= t, masks[method][:, site])
                    totals["depth_samples_replayed"] += want.size
            raw_state = masks["raw"]
            margin = opt["hysteresis_span_fraction"] * gap
            dwell = opt["confirmation_frames"]
            for i in range(1, len(raw)):
                previous = masks["hysteresis"][i - 1]
                carry = (raw_sites[i] > t - margin) & (raw_sites[i] <= t + margin)
                np.testing.assert_array_equal(masks["hysteresis"][i], (previous & carry) | (raw_sites[i] <= t - margin))
                since = max(0, i - dwell + 1)
                unanimous = ((raw_state[since:i + 1] == raw_state[i]).all(axis=0) if i + 1 >= dwell else np.zeros_like(raw_state[i]))
                np.testing.assert_array_equal(masks["confirmation"][i], np.where(unanimous, raw_state[i], masks["confirmation"][i - 1]))
            for method, mask in masks.items():
                for site, _ in enumerate(locations):
                    logged = {event: events[clip, site, method, event] for event in ("cover", "reveal")}
                    check_card(mask[:, site], truth[:, site], cards[clip, site, method], logged, prefix, opt["event_dwell_frames"])
                    totals["card_score_rows"] += 1
    assert totals["usable_clips"] == result["usable_clips"]
    assert totals["card_references"] == len(diagnostics) == result["candidate_cards"]
    assert totals["separable_cards"] == result["separable_cards"]
    assert totals["card_score_rows"] == len(cards) and 2 * len(cards) == len(events)
    check_summary(result, cards, events, opt["event_error_budgets_frames"])
    totals["event_rows"] = len(events)
    dev_core.dump(output, dict(status="verified", counts=totals, receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                              verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {totals['geometry_pixels']} geometric pixel observations and {len(events)} event rows.")


if __name__ == "__main__":
    main()
