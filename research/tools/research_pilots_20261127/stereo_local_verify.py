"""Independently rebuild stereo scores, check crop geometry and audit timing summaries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from stereo_local_scores import SPEC, STAGE, VARIANTS, digest, doc, read_csv


def keyed(path, keys):
    table = read_csv(path)
    indexed = {tuple(row[k] for k in keys): row for row in table}
    assert len(table) == len(indexed)
    return indexed


def verify_geometry(info, stack, cfg):
    step = cfg["mobile_scale"]
    h, w, left = (info[k] for k in ("native_height", "native_width", "strip_width_native"))
    radius = (cfg["native_window_px"] - 1) // 2
    pad = left + radius
    assert info["archived_full_exact"] is True and info["disparity_width_native"] == left
    assert info["real_window_radius"] == radius and info["reflected_border_width"] == pad
    assert info["ground_truth_sample_start_xy"] == [1, 1] and info["sampling_step"] == step
    y, x = np.indices((h // step, left // step)) * step + 1
    count = 0
    for crop in info["crops"]:
        fwd, rev = (crop[k] for k in ("forward_width", "reverse_width"))
        assert crop["padded_input_pixels"] == 2 * h * (fwd + rev + 2 * pad)
        if crop["variant"] == "full_native":
            assert fwd == rev == w
        else:
            max_left_x = int(x.max())
            # The largest eligible right reference coordinate is no larger than max_left_x.
            max_reverse_left_x = max_left_x + left - 1
            assert fwd >= min(w, max_left_x + radius + 2)
            assert rev >= min(w, max_reverse_left_x + radius + 2)
            assert fwd == rev if crop["variant"] == "shared_crop" else fwd < rev
        disparity = stack[crop["variant"]] * step
        assert ((disparity == -step) | ((disparity > 0) & (disparity <= left))).all()
        used = disparity > 0
        right = x - disparity
        assert ((x[used] >= radius) & (right[used] >= radius) & (right[used] <= w-1-radius)).all()
        assert ((y[used] >= radius) & (y[used] <= h-1-radius)).all()
        assert np.equal(disparity[used] * 16, np.rint(disparity[used] * 16)).all()
        count += int(used.sum())
    return count


def verify_scores(path, metadata, prior, cfg):
    by_scene = keyed(path / "by-scene.csv", ("scene", "domain", "band", "variant"))
    by_overlap = keyed(path / "native-overlap.csv", ("scene", "variant"))
    nrows, overlaps = len(by_scene), len(by_overlap)
    reconstructed = defaultdict(list)
    count = 0
    with np.load(path / "matches.npz", allow_pickle=False) as data, np.load(prior, allow_pickle=False) as old:
        for info in metadata:
            name = info["scene"]
            stack = {k: data[f"{name}__{k}"] for k in VARIANTS}
            np.testing.assert_array_equal(stack["full_native"], old[f"{name}_{cfg['native_window_px']}"])
            count += verify_geometry(info, stack, cfg)
            gt, visible, outside, unresolved = (data[f"{name}__{key}"] for key in
                                               ("reference", "visible", "outside", "inside_unconfirmed"))
            numerator, shift = (info[k] for k in ("focal_baseline_quarter_m_px", "doffs_quarter_px"))
            available = {k: (v > 0) & ((v.astype(float) + shift) > 0) for k, v in stack.items()}
            reference = np.full(gt.shape, np.nan)
            reference[visible] = numerator / (gt[visible].astype(float) + shift)
            published = available["quarter"]
            shared = published & available["full_native"]
            old_error = np.full(gt.shape, np.nan)
            judged = published & visible
            old_error[judged] = 100 * abs(numerator / (stack["quarter"][judged].astype(float) + shift) - reference[judged])
            bounds = [0, *cfg["distance_boundaries_m"], np.inf]
            bands = {f"{lo:g}-{hi:g}m": (lo <= reference) & (reference < hi) for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)}
            bands["all"] = np.ones_like(visible)
            for name_variant in VARIANTS:
                valid = available[name_variant]
                replace = published & valid if name_variant != "quarter" else np.zeros_like(published)
                fresh = np.array(old_error)
                assess = replace & visible
                fresh[assess] = 100 * abs(numerator / (stack[name_variant][assess].astype(float) + shift) - reference[assess])
                for scope, universe in (("quarter_support", published), ("archived_common_visible", shared & visible)):
                    for band, mask in bands.items():
                        included = universe & mask
                        assess = included & visible
                        row = by_scene.pop((name, scope, band, name_variant))
                        counts = dict(outputs=included.sum(), visible_outputs=assess.sum(), replacements=(included & replace).sum(),
                                      outside_outputs=(included & outside).sum(), ambiguous_outputs=(included & unresolved).sum())
                        error = fresh[assess]
                        before = old_error[assess]
                        for cm in cfg["depth_tolerance_cm"]:
                            q = before <= cm
                            ok = error <= cm
                            counts.update({f"good_{cm}cm": ok.sum(), f"fixed_{cm}cm": (ok & ~q).sum(), f"broken_{cm}cm": (~ok & q).sum()})
                        assert all(int(row[k]) == v for k, v in counts.items()), (name, scope, band, name_variant)
                        if len(error):
                            np.testing.assert_allclose([float(row["mean_absolute_cm"]), float(row["p90_absolute_cm"])],
                                                       [error.mean(), np.percentile(error, 90)], atol=1e-12, rtol=0)
                        else:
                            assert row["mean_absolute_cm"] == row["p90_absolute_cm"] == ""
                        reconstructed[scope, band, name_variant].append(counts)
                if name_variant in VARIANTS[2:]:
                    overlap = shared & replace
                    df = abs(stack[name_variant][overlap].astype(float) - stack["full_native"][overlap])
                    row = by_overlap.pop((name, name_variant))
                    numbers = (published.sum(), shared.sum(), replace.sum(), (shared & ~replace).sum(), (replace & ~shared).sum(),
                               overlap.sum(), (df == 0).sum(), (df * cfg["mobile_scale"] > 1).sum())
                    assert [int(row[k]) for k in ("original_outputs", "full_replacements", "local_replacements", "lost_replacements",
                                                 "new_replacements", "common_native", "exact_disparity", "over_one_native_px")] == list(numbers)
    assert not by_scene and not by_overlap
    return reconstructed, nrows, overlaps, count


def verify_totals(folder, sums, cfg):
    result = doc(folder / "result.json")
    totals = result["metrics"]
    rows = result["paired"]
    for row in totals:
        group = sums[row["domain"], row["band"], row["variant"]]
        assert all(row[k] == sum(scene[k] for scene in group) for k in group[0])
        have = [v for v in group if v["visible_outputs"]]
        assert row["scored_scenes"] == len(have)
        for cm in cfg["depth_tolerance_cm"]:
            good = f"good_{cm}cm"
            if have:
                np.testing.assert_allclose([row[f"rate_{cm}cm"], row[f"scene_mean_rate_{cm}cm"]],
                                           [row[good] / row["visible_outputs"], sum(v[good] / v["visible_outputs"] for v in have) / len(have)],
                                           atol=1e-12, rtol=0)
            else:
                assert row[f"rate_{cm}cm"] is row[f"scene_mean_rate_{cm}cm"] is None
    rngs = {}
    for r in rows:
        domain, band, arm, control = (r[k] for k in ("domain", "band", "variant", "control"))
        key = f"good_{r['tolerance_cm']}cm"
        rng = rngs.get((domain, band, arm, control))
        if rng is None:
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            rngs[domain, band, arm, control] = rng
        terms = [(a[key] - b[key], a["visible_outputs"]) for a, b in zip(sums[domain, band, arm], sums[domain, band, control], strict=True)
                 if a["visible_outputs"]]
        assert r["scored_scenes"] == len(terms) and r["pooled_gain"] == sum(i for i, _ in terms)
        if terms:
            n = len(terms)
            differences = np.array([i / j for i, j in terms])
            sim = rng.choice(differences, size=(cfg["bootstrap_repetitions"], n)).mean(axis=1)
            np.testing.assert_allclose([r["mean_paired_gain"], r["ci95_low"], r["ci95_high"]],
                                       [differences.mean(), *np.percentile(sim, [2.5, 97.5])], atol=1e-12, rtol=0)
            assert r["positive_scenes"] == (differences > 0).sum() and r["negative_scenes"] == (differences < 0).sum()
        else:
            assert r["mean_paired_gain"] is r["ci95_low"] is r["ci95_high"] is None
    return len(totals), len(rows)


def verify_time(folder, metadata, cfg):
    rows = keyed(folder / "timings.csv", ("scene", "variant", "repetition"))
    reported = keyed(folder / "timing-by-scene.csv", ("scene", "variant"))
    variants = VARIANTS[1:]
    timings = defaultdict(list)
    for info in metadata:
        scene = info["scene"]
        times = {arm: [] for arm in variants}
        for i in range(1, cfg["timed_repetitions"] + 1):
            order = set()
            for arm in variants:
                value = rows[scene, arm, str(i)]
                times[arm].append(float(value["matching_ms"]))
                order.add(int(value["order_in_repetition"]))
            assert order == {1, 2, 3}
        for arm in variants:
            med = median(times[arm])
            reported_row = reported[scene, arm]
            assert float(reported_row["median_ms"]) == med and med > 0
            np.testing.assert_allclose([float(reported_row[k]) for k in ("p25_ms", "p75_ms", "fraction_of_full_time")],
                                       [*np.percentile(times[arm], [25, 75]), med/median(times["full_native"])], atol=1e-12, rtol=0)
            entry = next(x for x in info["crops"] if x["variant"] == arm)
            assert all(int(reported_row[k]) == entry[k] for k in ("forward_width", "reverse_width", "padded_input_pixels"))
            timings[arm].append((med, entry["padded_input_pixels"]))
    base_ms = sum(x for x, _ in timings["full_native"])
    base_area = sum(x for _, x in timings["full_native"])
    for row in doc(folder / "result.json")["timing"]:
        after_ms, after_area = map(sum, zip(*timings[row["variant"]], strict=True))
        np.testing.assert_allclose([row["summed_scene_medians_ms"], row["fraction_of_full_time"], row["padded_input_fraction"]],
                                   [after_ms, after_ms / base_ms, after_area / base_area], atol=1e-12, rtol=0)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--archived-native", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    folder = args.run
    run = doc(folder / "run.json")
    assert run["stage"] == STAGE and run["status"] == "completed"
    for name, value in run["output_sha256"].items():
        assert digest(folder / Path(name).name) == value, name
    cfg = doc(SPEC)[STAGE]
    prior_name = f"outputs/part3/research-pilots-20261127/stereo-metric-resolution-{cfg['native_attempt']:03d}/native-on-reference-grid.npz"
    assert digest(args.archived_native) == run["input_sha256"][prior_name]
    metadata = doc(folder / "scenes.json")["scenes"]
    assert len(metadata) == 11
    scores, n, overlap, positions = verify_scores(folder, metadata, args.archived_native, cfg)
    totals, paired = verify_totals(folder, scores, cfg)
    measured = verify_time(folder, metadata, cfg)
    result = dict(status="passed", run_sha256=digest(folder / "run.json"), output_hashes=len(run["output_sha256"]),
                  exact_whole_scene_replays=len(metadata), native_output_positions_checked=positions,
                  scoring_rows=n, overlap_rows=overlap, summary_rows=totals, paired_rows=paired, timing_rows=measured)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
