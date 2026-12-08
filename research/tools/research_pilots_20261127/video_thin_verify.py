"""Independently check the scored cross-sections and VDA target-frame controls."""

import argparse
import csv
import hashlib
from itertools import groupby
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np


STAGE = "video-thin"
METHODS = ("ordered", "repeat", "dav2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path, keys):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(row[key] for key in keys): row for row in rows}
    assert len(rows) == len(index), path
    return index


def longest(values):
    return max((sum(1 for _ in run) for passed, run in groupby(values) if passed), default=0)


def check_profile(row, profile, distance, span, width, cfg):
    radius, half = cfg["edge_radius_px"], width / 2
    counts = [[], [], []]
    for prediction, offsets in zip(profile, distance, strict=True):
        centre = np.median([z for x, z in zip(offsets, prediction, strict=True) if abs(x) <= max(.65, width*.22)])
        before = np.median([z for x, z in zip(offsets, prediction, strict=True) if -half-7 <= x <= -half-3])
        after = np.median([z for x, z in zip(offsets, prediction, strict=True) if half+3 <= x <= half+7])
        changes = [(float(prediction[j+1]) - float(prediction[j]), (offsets[j+1] + x) / 2) for j, x in enumerate(offsets[:-1])]
        left = max(change for change, x in changes if abs(x+half) <= radius)
        right = max(-change for change, x in changes if abs(x-half) <= radius)
        for column, value in zip(counts, (float(centre) - max(float(before), float(after)), left, right), strict=True):
            column.append(value / span)
    signal, entering, leaving = counts
    edges = [a >= cfg["edge_minimum"] and b >= cfg["edge_minimum"] for a, b in zip(entering, leaving, strict=True)]
    sign = [x > 0 for x in signal]
    required = ceil(len(profile) * cfg["section_fraction"])
    fields = {"sections": len(profile), "ordered_center_sections": sum(sign), "both_edge_sections": sum(edges),
              "both_edge_contiguous": longest(edges), "both_edge_detected": int(longest(edges) >= required),
              "center_order_detected": int(longest(sign) >= required)}
    for name, values in zip(("center", "left", "right"), counts, strict=True):
        assert isclose(float(row[f"median_{name}_pct"]), 100 * median(values), abs_tol=1e-9, rel_tol=0), row
    for threshold in cfg["center_thresholds"]:
        run = longest([(edge and value >= threshold) for edge, value in zip(edges, signal, strict=True)])
        suffix = f"{int(round(threshold * 100)):02}"
        fields[f"joint_run_{suffix}"] = run
        fields[f"joint_{suffix}"] = int(run >= required)
    assert all(int(row[key]) == value for key, value in fields.items()), row


def verify_geometry(case, coords, slots, cfg):
    settings = cfg["sections"]
    h, w = cfg["frame_height"], cfg["frame_width"]
    ys = np.arange(settings["start_y"], settings["last_y"]+1, settings["step"])
    horizontal = np.arange(-settings["half_profile_px"], settings["half_profile_px"] + 1)
    assert max(ys) < h and coords.shape == (len(slots), 4, len(ys), len(horizontal))
    printed = 0
    for j, slot in enumerate(slots):
        travel = case["travel_m"][slot]
        for i, z in enumerate(case["strip_depth_m"]):
            x_world = (case["centers_px"][i] + case["slopes"][i] * (ys - 112) - w / 2) * z / cfg["focal_px"]
            x_img = (x_world - travel) * cfg["focal_px"] / z + w / 2
            expected = np.rint(x_img)[:, None] + horizontal
            np.testing.assert_allclose(coords[j, i], expected - x_img[:, None], rtol=0, atol=1e-10)
            printed += len(ys)
    return printed


def verify_summary(run, result, sizes, cfg, joint):
    frame_keys = ("layout", "size", "method", "strip", "kind")
    main = list(table(run / "per-frame.csv", (*frame_keys, "frame")).values())
    by_strip = table(run / "per-strip.csv", frame_keys)
    for tag, record in by_strip.items():
        observations = sorted((r for r in main if tuple(r[k] for k in frame_keys) == tag), key=lambda r: int(r["frame"]))
        frames = [int(row["frame"]) for row in observations]
        actual = [bool(int(row[joint])) for row in observations]
        assert int(record["target_count"]) == len(actual)
        assert int(record["detections"]) == sum(actual)
        assert (bool(int(record["always_seen"])), bool(int(record["never_seen"]))) == (all(actual), not any(actual))
        if all(b-a == 1 for a, b in zip(frames, frames[1:])):
            assert int(record["flips"]) == sum(a != b for a, b in zip(actual, actual[1:]))
            assert int(record["longest_detected"]) == longest(actual)
            assert int(record["longest_missing"]) == longest([not x for x in actual])
        else:
            assert all(record[k] == "" for k in ("flips", "longest_detected", "longest_missing"))
    anchor_table = table(run / "matched-context.csv", ("layout", "size", "kind"))
    for summary in result["summaries"]:
        ident = {"size": str(summary["size"]), "method": summary["method"], "kind": summary["kind"]}
        group = [r for r in main if all(r[k] == v for k, v in ident.items())]
        strips = [s for s in by_strip.values() if all(s[k] == v for k, v in ident.items())]
        assert len(group) == summary["targets"] and sum(int(r[joint]) for r in group) == summary["detections"]
        assert len(strips) == summary["strips"]
        projections = {"edges_only": "both_edge_detected", "correct_center_sign": "center_order_detected"}
        assert all(summary[k] == sum(int(r[name]) for r in group) for k, name in projections.items())
        for threshold in cfg["center_thresholds"]:
            assert summary["thresholds"][str(threshold)] == sum(int(r[f"joint_{int(round(threshold*100)):02d}"]) for r in group)
        assert all(summary[key] == sum(int(r[key]) for r in strips) for key in ("always_seen", "never_seen"))
        if strips[0]["flips"]:
            assert summary["total_flips"] == sum(int(r["flips"]) for r in strips)
            assert isclose(summary["average_longest_missing"], mean(int(r["longest_missing"]) for r in strips))
    for row in result["common_high_resolution_frames"]:
        key = row["method"], row["kind"]
        tagged = [r for r in main if (r["method"], r["kind"]) == key and int(r["frame"]) in sizes["518"]]
        for size, metric in (("280", "regular"), ("518", "higher")):
            chosen = [r for r in tagged if r["size"] == size]
            assert len(chosen) == row["targets"] and sum(int(r[joint]) for r in chosen) == row[metric]
    for row in result["paired"]:
        name, size, kind = row["compared_to"], str(row["size"]), row["kind"]
        arrays = {}
        for method in ("ordered", name):
            arrays[method] = {(r["layout"], r["strip"], r["frame"]): int(r[joint]) for r in main
                              if (r["size"], r["kind"], r["method"]) == (size, kind, method)}
        assert arrays["ordered"].keys() == arrays[name].keys()
        change = {key: val - arrays[name][key] for key, val in arrays["ordered"].items()}
        assert list(change.values()).count(1) == row["detected_only_ordered"]
        assert list(change.values()).count(-1) == row["detected_only_other"]
        assert all(sum(v for k, v in change.items() if k[0] == layout) == gain for layout, gain in row["layout_differences"].items())
    for row in result["matched_context"]:
        comparison = {layout: (record, anchor_table[(layout, size, "paint")]) for (layout, size, kind), record in anchor_table.items()
                      if kind == "rod" and size == str(row["size"])}
        flags = [(int(a[joint]), int(b[joint])) for a, b in comparison.values()]
        assert len(flags) == row["anchors"]
        assert sum(a for a, _ in flags) == row["rod_detected"] and sum(b for _, b in flags) == row["paint_detected"]
        assert flags.count((1, 0)) == row["rod_only"] and flags.count((0, 1)) == row["paint_only"]
        expected = {layout: float(a["median_center_pct"]) - float(b["median_center_pct"]) for layout, (a, b) in comparison.items()}
        assert all(isclose(expected[k], row["center_difference_by_layout"][k], abs_tol=1e-10) for k in expected)
    return len(by_strip)


def check_render(cfg, metadata):
    search = Path(__file__).resolve().parents[1] / "research_round18_20261120"
    sys.path.append(str(search))
    from video_thin_scene import render

    for case, record in zip(metadata["layouts"], metadata["evidence"], strict=True):
        real, paint = render(case, cfg)
        for array, name in ((real, "rgb_sha256"), (paint, "matched_rgb_sha256")):
            assert hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == record[name]
        assert np.array_equal(real[cfg["anchor_slot"]], paint[cfg["anchor_slot"]])
        assert (np.any(real != paint, axis=-1).sum(axis=(1, 2))).tolist() == record["edited_pixels_by_frame"]


def verify(run, spec, render=False):
    cfg = read(spec)[STAGE]
    receipt = read(run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == STAGE
    assert receipt["source_sha256"][f"tools/research_pilots_20261127/{spec.name}"] == digest(spec)
    for path, sha256 in receipt["output_sha256"].items():
        assert digest(run / Path(path).name) == sha256, path
    meta = read(run / "inputs.json")
    assert len(meta["layouts"]) == cfg["layouts"]
    sizes = cfg["target_slots"]
    key = ("layout", "size", "method", "frame", "strip")
    rows = table(run / "per-frame.csv", key)
    matched = table(run / "matched-context.csv", ("layout", "size", "kind"))
    counts = len(rows), len(matched)
    runtime = table(run / "runtime.csv", ("layout", "size", "method", "target"))
    assert len(runtime) == cfg["layouts"] * sum(2 + 2 * len(slots) for slots in sizes.values())
    verified_sections = 0
    with np.load(run / "profiles.npz", allow_pickle=False) as pack:
        for case, record in zip(meta["layouts"], meta["evidence"], strict=True):
            name, anchor = case["layout"], cfg["anchor_slot"]
            assert name == record["layout"] and record["target_original_sha256"] == record["target_paint_sha256"]
            for size, slots in sizes.items():
                prefix = f"{name}__{size}__"
                target = record["sizes"][size]
                assert target["transformed_target_sha256"][str(anchor)] == target["matched_target_sha256"]
                assert target["full_window_frames"] == cfg["frames"] == 32
                assert len(target["transformed_target_sha256"]) == len(slots)
                depth, span, offsets, times, paint, paint_span = [pack[prefix + k] for k in ("depth", "scales", "offset", "slots", "matched_paint", "matched_scale")]
                assert times.tolist() == slots and depth.shape == (3, *offsets.shape)
                verified_sections += verify_geometry(case, offsets, slots, cfg)
                for m, method in enumerate(METHODS):
                    for j, t in enumerate(slots):
                        if method == "repeat":
                            assert int(runtime[name, size, method, str(t)]["frames"]) == 32
                        for i, width in enumerate(case["strip_width_px"]):
                            row = rows.pop((name, size, method, str(t), str(i)))
                            assert row["kind"] == case["labels"][i] and float(row["width_px"]) == width
                            check_profile(row, depth[m, j, i], offsets[j, i], span[m, j], width, cfg)
                j, i = slots.index(anchor), case["switch"]
                for kind, outputs, scale in (("rod", depth[0, j], span[0, j]), ("paint", paint, float(paint_span))):
                    row = matched.pop((name, size, kind))
                    assert int(row["strip"]) == i and int(row["frame"]) == anchor
                    check_profile(row, outputs[i], offsets[j, i], scale, case["strip_width_px"][i], cfg)
    assert not rows and not matched
    joint = f"joint_{int(round(cfg['primary_threshold'] * 100)):02d}"
    strips = verify_summary(run, read(run / "result.json"), sizes, cfg, joint)
    if render:
        check_render(cfg, meta)
    return dict(status="verified", layouts=len(meta["layouts"]), checked_frame_scores=counts[0], checked_matched_scores=counts[1],
                checked_strip_summaries=strips, checked_geometry_cross_sections=verified_sections,
                checked_calls=len(runtime), rendered_again=bool(render), run_sha256=digest(run / "run.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("video_thin_spec.json"))
    parser.add_argument("--render", action="store_true", help="rerender all original RGB windows using the local renderer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.run, args.spec, args.render), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
