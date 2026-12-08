"""Verify fourth-round bindings, the card masks and aggregates, and event counts."""
from __future__ import annotations

from collections import defaultdict
import csv

import h5py
import numpy as np

from run import OUTPUT, ROOT, dev_core
from protocol import DATA, document, fingerprints
from nyu_cards import METRICS, METHODS, read_scene

CARD_RUN = OUTPUT / "nyu-cards-001"
SITES = OUTPUT / "nyu-sites-001"
LABELS = OUTPUT / "course-labels-001"
EVENTS = OUTPUT / "course-events-002"
SHA = dev_core.legacy.sha


def table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify_bindings():
    checked = {}
    statuses = {}
    for marker in sorted(OUTPUT.glob("*/run.json")):
        run = marker.parent
        record = document(marker)
        assert record["status"] in ("completed", "failed")
        statuses[run.name] = record["status"]
        for filename, expected in record["source_sha256"].items():
            assert SHA(run / "source_snapshot" / filename) == expected
        if record["status"] == "completed":
            result = document(run / "result.json")
            assert result
            for filename, expected in result.get("data_sha256", result.get("input_sha256", {})).items():
                if filename not in checked:
                    checked[filename] = SHA(ROOT / filename)
                assert checked[filename] == expected, filename
    for run in (SITES, CARD_RUN, LABELS, EVENTS):
        assert statuses[run.name] == "completed"
    assert document(SITES / "run.json")["ended_utc"] < document(CARD_RUN / "run.json")["started_utc"]
    assert document(LABELS / "run.json")["ended_utc"] < document(EVENTS / "run.json")["started_utc"]
    return statuses, checked


def reference_masks(patch):
    center = patch[27, 40]
    valid = np.isfinite(patch) & (patch >= .001) & (patch <= 10.)
    known = valid & (np.abs(patch-center) > .035+.018*center)
    front, back = known & (patch < center), known & (patch > center)
    thin = np.zeros_like(front)
    if not valid[27, 40]:
        return thin, thin.copy()
    for fg, bg, out in ((front, back, thin), (front.T, back.T, thin.T)):
        for row, bits in enumerate(fg):
            starts = np.flatnonzero(~bits[:-1] & bits[1:])+1
            for first in starts:
                after = np.flatnonzero(~bits[first:first+7])
                if len(after):
                    last = first+after[0]
                    if bg[row, first-1] and bg[row, last]:
                        out[row, first:last] = True
    return thin, back


def verify_cards():
    sites = document(SITES / "frozen_clicks.json")["roster"]
    dev_core.legacy.assert_development(list(sites))
    assert len({row["scene"] for row in sites.values()}) == len(sites) == 249
    frozen_places = {(int(image_id), n): site for image_id, row in sites.items()
                     for n, site in enumerate(row["points"])}
    cards = defaultdict(dict)
    for row in table(CARD_RUN / "per_card.csv"):
        key = int(row["id"]), int(row["card"])
        assert row["method"] not in cards[key]
        cards[key][row["method"]] = row
    assert cards.keys() == frozen_places.keys()
    raw_supported = set()
    with h5py.File(DATA, "r") as data:
        scene_patches = {}
        for (image_id, n), methods in cards.items():
            assert set(methods) == set(METHODS)
            point = frozen_places[image_id, n]
            x, y = point["x"], point["y"]
            with np.load(CARD_RUN / "patches" / f"{image_id:04d}-{n}.npz", allow_pickle=False) as patch:
                filled, raw, predictions = patch["filled"], patch["raw"], patch["estimates"]
            assert predictions.shape == (4, 55, 81)
            assert np.isfinite(predictions).all() and (predictions > 0).all()
            if image_id not in scene_patches:
                _, gt, observation = read_scene(data, image_id)
                scene_patches[image_id] = gt, observation
            gt, observation = scene_patches[image_id]
            assert np.array_equal(filled, gt[y-27:y+28, x-40:x+41])
            assert np.array_equal(raw, observation[y-27:y+28, x-40:x+41])
            narrow, back = reference_masks(filled)
            raw_narrow, raw_back = reference_masks(raw)
            shared, background = narrow & raw_narrow, back & raw_back
            assert narrow.sum() >= 12
            assert shared.sum() == point["raw_supported_narrow_pixels"]
            assert background.sum() == point["raw_supported_background_pixels"]
            eligible = bool(shared.sum() >= 12 and background.sum() >= 12)
            if eligible:
                raw_supported.add((image_id, n))
            for name, pred in zip(METHODS, predictions, strict=True):
                row = methods[name]
                assert (int(row["x"]), int(row["y"])) == (x, y)
                predicted_front = pred < pred[27, 40]
                expected = (np.mean(~predicted_front[narrow]), np.mean(predicted_front[back]))
                assert np.isclose(float(row["narrow_cross_section_miss"]), expected[0])
                assert np.isclose(float(row["false_occlusion"]), expected[1])
                assert np.isclose(float(row["narrow_balanced_loss"]), np.mean(expected))
                assert int(row["raw_supported_narrow_pixels"]) == int(shared.sum())
                assert int(row["raw_supported_background_pixels"]) == int(background.sum())
                assert bool(row["raw_supported_narrow_miss"]) == eligible
                if eligible:
                    expected = (np.mean(~predicted_front[shared]), np.mean(predicted_front[background]))
                    assert np.isclose(float(row["raw_supported_narrow_miss"]), expected[0])
                    assert np.isclose(float(row["raw_supported_false_occlusion"]), expected[1])
                    assert np.isclose(float(row["raw_supported_balanced_loss"]), np.mean(expected))
                assert float(row["uncached_processing_ms"]) >= float(row["uncached_inference_ms"])
    result = document(CARD_RUN / "result.json")
    for name in METHODS:
        rows = [r[name] for r in cards.values()]
        create = defaultdict(list)
        for row in rows:
            create[row["scene"]].append(row)
        for field in METRICS:
            values = [float(r[field]) for r in rows if r[field]]
            assert np.isclose(np.mean(values), result["by_card"][name][field], atol=1e-10)
            means = [np.mean(values) for team in create.values() if (values := [float(r[field]) for r in team if r[field]])]
            assert np.isclose(np.mean(means), result["by_scene"][name][field], atol=1e-10)
    assert len(raw_supported) == result["raw_supported_cards"]
    assert len(cards) == result["cards"]
    return dict(cards=len(cards), scenes=result["scenes"], raw_supported=len(raw_supported),
                raw_supported_scenes=len({i for i, _ in raw_supported}))


def verify_events():
    frozen = LABELS / "frozen_labels.json"
    assert SHA(frozen) == document(LABELS / "result.json")["frozen_labels_sha256"]
    annotation = document(frozen)
    assert annotation["frames"] == 70
    labels = table(LABELS / "rgb_labels_per_frame.csv")
    pose = {(r["track"], int(r["frame"])): r for r in labels}
    assert len(pose) == len(labels) == 140
    result = document(EVENTS / "result.json")
    traces = defaultdict(list)
    for row in table(EVENTS / "per_frame.csv"):
        label = pose[row["track"], int(row["frame"])]
        for key in ("rgb_label", "x", "y", "initialization"):
            assert row[key] == label[key]
        traces[row["model"], row["method"], row["track"]].append(row)
    scored_events = defaultdict(list)
    for row in table(EVENTS / "events.csv"):
        scored_events[row["model"], row["method"]].append(row)
        if row["switch_frame"]:
            first, confirmed, last, switch = [int(row[k]) for k in (
                "first_plausible_frame", "first_confirmed_frame", "last_confirmed_frame", "switch_frame")]
            assert first <= switch <= last
            assert int(row["delay_lower_frames"]) == switch-confirmed
            assert int(row["delay_upper_frames"]) == switch-first
    offsets = defaultdict(lambda: defaultdict(list))
    for row in table(EVENTS / "coordinate_sensitivity.csv"):
        offsets[row["model"], row["method"]][int(row["dx"]), int(row["dy"])].append(row)
    for model, methods in result["model_method_totals"].items():
        for method, row in methods.items():
            matched = scored_events[model, method]
            detected = sum(bool(r["switch_frame"]) for r in matched)
            assert len(matched) == row["events"] == 4
            assert detected == row["detected"] and 4-detected == row["missed"]
            scored = [p for (m, a, _), trace in traces.items() if (m, a) == (model, method)
                      for p in trace if p["initialization"] == "False" and p["rgb_label"] != "uncertain"]
            assert len(scored) == row["scored_frames"] == 16
            assert row["false_hide_frames"] == sum(p["rgb_label"] == "visible" and p["predicted_hidden"] == "True" for p in scored)
            assert row["missed_hide_frames"] == sum(p["rgb_label"] == "occluded" and p["predicted_hidden"] == "False" for p in scored)
            trials = offsets[model, method]
            assert len(trials) == 9 and all(len(pair) == 2 for pair in trials.values())
            for key, bounds in row["coordinate_sensitivity_ranges"].items():
                totals = [sum(int(r[key]) for r in pair) for pair in trials.values()]
                assert bounds == [min(totals), max(totals)]
                assert row[key] == sum(int(r[key]) for r in trials[0, 0])
    return dict(source_frames=70, track_count=2, source_events=4, coordinate_offsets=9)


def main():
    runs, bindings = verify_bindings()
    formal = ROOT / "outputs/part2/part2a_nyu/test-frozen-20261114-001"
    audit = document(formal / "QA.json")
    assert audit["sample_count"] == 654
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert SHA(formal / filename) == audit[key]
    for name, digest in document(ROOT / "outputs/part3/round3-20261118/DELIVERY_QA.json")["inputs"]["weights"].items():
        assert SHA(ROOT / "sources/checkpoints/unidepth-v2-vits14" / name) == digest
    artifacts = [run / name for run, names in (
        (SITES, ("frozen_clicks.json",)),
        (CARD_RUN, ("per_card.csv", "per_scene.csv", "result.json")),
        (LABELS, ("frozen_labels.json", "rgb_labels_per_frame.csv")),
        (EVENTS, ("per_frame.csv", "events.csv", "coordinate_sensitivity.csv", "result.json")),
    ) for name in names]
    artifacts.extend(sorted(CARD_RUN.glob("*.png"))+sorted(LABELS.glob("*.png")))
    qa = dict(status="passed", runs=runs, cards=verify_cards(), course=verify_events(),
              frozen_formal_654_plan_and_result_match=True, verified_input_sha256=bindings,
              published_artifact_sha256=fingerprints(artifacts))
    dev_core.dump(OUTPUT / "DELIVERY_QA.json", qa)
    print(f"Verified {len(runs)} runs, {qa['cards']['cards']} card patches and {qa['course']['source_events']} RGB transitions.")


if __name__ == "__main__":
    main()
