"""Compare boundary-related occlusion errors at the previously frozen card placements."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

from nyu_boundary_audit import (
    BOUNDARY_SPEC, DEPTH_METHODS, FROZEN_CV, adjacent, color_gradient, confirmed_links,
    dilate, field, interval, load_maps, mean_by_scene, pixels, reference_maps,
)
from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import DATA, DEVELOPMENT, OLD_INPUTS, cv_tables

import cv2
import h5py
import numpy as np

sys.path.append(str(TOOLS / "research_round34_20261120"))
from card_inputs import CAMERA, CROP, FIXED_DISTANCES, REFERENCE_TIE, intrinsics
from metric_card import placement


OLD_CARDS = ROOT / "outputs/part3/round34-20261120"
REGIONS = ("card_crossing", "other_sensor_confirmed", "other_filled", "rgb_edge_on_flat_depth", "remaining_interior")
SELECTIONS = ("random_expected", "near_card_depth", "rgb_edges", "prediction_edges", "prediction_crossings")


def straddles(depth, limit):
    return tuple((np.minimum(a, b) < limit - REFERENCE_TIE) & (np.maximum(a, b) > limit + REFERENCE_TIE)
                 for a, b in adjacent(depth))


def crossing_band(depth, good_links, z, radius):
    crossing = tuple(keep & between for keep, between in zip(good_links, straddles(depth, z), strict=True))
    return dilate(pixels(crossing, depth.shape), radius)


def window_strength(field_set, shape, radius):
    horizontal, vertical = (np.abs(values).astype(np.float32) for values in field_set)
    peak = np.zeros(shape, dtype=np.float32)
    for target, source in ((peak[:, :-1], horizontal), (peak[:, 1:], horizontal),
                           (peak[:-1, :], vertical), (peak[1:, :], vertical)):
        np.maximum(target, source, out=target)
    return cv2.dilate(peak, np.ones((2 * radius + 1,) * 2, np.uint8))


def select_points(prediction, error, supported, rgb_score, edge_score, crossing, z, budget, tiebreak):
    distance = np.abs(np.log(prediction.ravel() / z))
    choices = [np.lexsort((tiebreak, distance))]
    choices.extend(np.lexsort((tiebreak, distance, -score.ravel().astype(np.float32)))
                   for score in (rgb_score, edge_score, crossing))
    expected = budget / prediction.size
    yield "random_expected", float(error.sum() * expected), float(supported.sum() * expected)
    for name, selected in zip(SELECTIONS[1:], choices, strict=True):
        chosen = selected[:budget]
        yield name, float(error.ravel()[chosen].sum()), float(supported.ravel()[chosen].sum())


def use_card(idx, scene, name, point, operation, camera, sensor, baseline, bands, priorities, budget_fraction, random, saved):
    z, _, (x0, y0, x1, y1) = placement(baseline["raw"], point, operation, camera)
    left, top, right, bottom = CROP
    x0, y0, x1, y1 = max(x0, left), max(y0, top), min(x1, right), min(y1, bottom)
    roi = np.s_[y0-top:y1-top, x0-left:x1-left]
    ref = sensor[roi]
    valid = dev_core.valid_gt(ref)
    eligible = valid & (np.abs(ref - z) > REFERENCE_TIE)
    hidden = ref < z
    budget = int(np.floor(budget_fraction * ref.size))
    tie = random.permutation(ref.size)
    labels = bands[roi]
    assert int(saved["candidate_pixels"]) == ref.size
    assert int(saved["reference_area_pixels"]) == int(eligible.sum())
    assert int(saved["reference_hidden"]) == int((eligible & hidden).sum())
    summary, inspections, example = [], [], None
    for method, depth in baseline.items():
        tile = dev_core.crop(depth)[roi]
        blocked = tile < z
        miss, over = eligible & hidden & ~blocked, eligible & ~hidden & blocked
        error = miss | over
        assert [int(mask.sum()) for mask in (miss, over, error)] == [int(saved[f"{method}_{key}"]) for key in ("miss", "over", "occ_wrong")]
        common = dict(id=idx, scene=scene, click=name, z=z, method=method, score_pixels=int(eligible.sum()),
                      footprint_pixels=ref.size, all_wrong=int(error.sum()))
        for code, region in enumerate(REGIONS):
            select = eligible & (labels == code)
            summary.append(dict(**common, region=region, area=int(select.sum()), miss=int((miss & select).sum()), over=int((over & select).sum())))
        rgb_score, edge_score, predicted_crossing = priorities[method]
        for selection, captured, supported in select_points(tile, error, eligible, rgb_score[roi], edge_score[roi], predicted_crossing[roi],
                                                           z, budget, tie):
            inspections.append(dict(**common, selection=selection, budget=budget, wrong_captured=captured, valid_selected=supported))
        if method == "strict" and float(eligible.mean()) >= .8 and (labels == 0).any():
            example = (dict(id=idx, scene=scene, click=name, z=z, box_xyxy=[x0,y0,x1,y1],
                            boundary_error=int((error & (labels == 0)).sum()), total_error=int(error.sum()),
                            valid=int(eligible.sum())),
                       dict(eligible=eligible, geometry=labels, depth=tile, measured=ref, error=error))
    return summary, inspections, example


def summarize_regions(ledger, cfg):
    output = {}
    for z in cfg["distances_m"]:
        by_distance = output[f"{z:g}"] = {}
        for method in DEPTH_METHODS:
            method_rows = [row for row in ledger if row["z"] == z and row["method"] == method]
            basis = [row for row in method_rows if row["region"] == REGIONS[0] and row["score_pixels"]]
            basis_scenes = [r["scene"] for r in basis]
            baseline = mean_by_scene([r["all_wrong"] / r["score_pixels"] for r in basis], basis_scenes)
            with_errors = sum(row["all_wrong"] > 0 for row in basis)
            all_regions = {}
            for region in REGIONS:
                items = [r for r in method_rows if r["region"] == region and r["score_pixels"]]
                assert [(r["id"], r["click"]) for r in items] == [(r["id"], r["click"]) for r in basis]
                count = np.array([r["score_pixels"] for r in items])
                numbers = np.array([[r["area"], r["miss"], r["over"]] for r in items])
                area, miss, extra = mean_by_scene(numbers / count[:, None], basis_scenes).T
                error = miss + extra
                expected_random = mean_by_scene([r["all_wrong"] * r["area"] / (r["score_pixels"] ** 2) for r in items], basis_scenes)
                all_regions[region] = dict(area=float(area.mean()), error_contribution=float(error.mean()),
                                           share_of_errors=float(error.mean() / baseline.mean()),
                                           miss_contribution=float(miss.mean()), over_contribution=float(extra.mean()),
                                           oracle_contribution_above_same_area_random=interval(error - expected_random, cfg),
                                           applicable_clicks=sum(r["area"] > 0 for r in items),
                                           atlas_pixels=numbers.sum(axis=0))
            assert np.isclose(sum(r["error_contribution"] for r in all_regions.values()), baseline.mean())
            assert np.isclose(sum(r["area"] for r in all_regions.values()), 1)
            by_distance[method] = dict(error=float(baseline.mean()), scenes=len(baseline), scored_clicks=len(basis),
                                       clicks_with_errors=with_errors, regions=all_regions)
    return output


def summarize_inspection(ledger, cfg):
    output = {}
    for z in cfg["distances_m"]:
        by_distance = output[f"{z:g}"] = {}
        for method in DEPTH_METHODS:
            methods = {name: [r for r in ledger if r["z"] == z and r["method"] == method and r["selection"] == name
                              and r["score_pixels"]] for name in SELECTIONS}
            names = [r["scene"] for r in methods[SELECTIONS[0]]]
            by_scene = {name: mean_by_scene([r["wrong_captured"] / r["score_pixels"] for r in rows], names) for name, rows in methods.items()}
            denominators = mean_by_scene([r["all_wrong"] / r["score_pixels"] for r in methods[SELECTIONS[0]]], names)
            by_distance[method] = {}
            for name, rows in methods.items():
                by_distance[method][name] = dict(
                    wrong_capture_fraction=float(by_scene[name].mean() / denominators.mean()),
                    valid_read_fraction=float(mean_by_scene([r["valid_selected"] / r["budget"] for r in rows], names).mean()),
                    reduction=interval(by_scene[name], cfg),
                    change_from_random=interval(by_scene[name] - by_scene["random_expected"], cfg),
                    change_from_near_depth=interval(by_scene[name] - by_scene["near_card_depth"], cfg),
                )
    return output


def plot(path, stats, inspection, z):
    import matplotlib.pyplot as plt

    colors = ("#187a83", "#709faf", "#3b5364", "#ca8348", "#979c9c")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    regions = stats[f"{z:g}"]["strict"]["regions"]
    labels = ("Measured card-crossing edge", "Other sensor-backed edge", "Other reference edge", "RGB edge with flat depth", "Rest of footprint")
    offset = np.zeros(2)
    for region, color, label in zip(REGIONS, colors, labels, strict=True):
        item = regions[region]
        width = 100 * np.array([item["area"], item["share_of_errors"]])
        axes[0].barh((1, 0), width, left=offset, color=color, label=label, height=.49)
        offset += width
    axes[0].set(title="Where 2 m card errors occur", xlabel="Share (%)", xlim=(0, 100), yticks=(1, 0), yticklabels=("Area", "Errors"))
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncols=2, frameon=False, fontsize=7.5)
    compare = inspection[f"{z:g}"]["strict"]
    capture = [100 * compare[k]["wrong_capture_fraction"] for k in SELECTIONS]
    bars = axes[1].barh(np.arange(len(capture)), capture, color=["#979c9c", "#248594", "#ca8348", "#709faf", "#3b5364"], height=.55)
    axes[1].bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    axes[1].margins(x=.18)
    axes[1].set(title="Errors reached using 10% of footprint", xlabel="Captured error share (%)", yticks=np.arange(len(capture)),
                yticklabels=("Random", "Near 2 m", "RGB contrast", "Predicted edges", "Predicted crossings"))
    axes[1].invert_yaxis()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    cfg = document(BOUNDARY_SPEC)["nyu-boundary-audit"]
    roster_path, scored_path = OLD_CARDS / "cards-lock-002/card_roster.json", OLD_CARDS / "card-001/scores.csv"
    roster = document(roster_path)
    ids, groups, folds, models, _ = cv_tables()
    assert len(roster) == len({r["scene"] for r in roster}) == 125
    assert all(r["id"] in ids and r["scene"] == groups[r["id"]] and r["fold"] == folds[r["id"]] for r in roster)
    with scored_path.open(encoding="utf-8", newline="") as f:
        saved = {(int(r["id"]), r["click"], r["operation"]): r for r in csv.DictReader(f) if r["operation"] in FIXED_DISTANCES}
    paths = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, FROZEN_CV / "outer_models.json", FROZEN_CV / "risk_strict.csv",
             CAMERA, CAMERA.with_name("source.json"), roster_path, scored_path]
    paths.extend(DEVELOPMENT / "raw_predictions" / f"{r['id']:04}.npy" for r in roster)
    modules = ("protocol", "calibration_models", "dev_core", "evaluate_nyu", "card_inputs", "metric_card", "nyu_boundary_audit")
    sources = [Path(sys.modules[name].__file__) for name in modules] + [Path(dev_core.legacy.__file__)]
    with run("nyu-boundary-card", Path(__file__), paths, sources, BOUNDARY_SPEC) as (folder, card_cfg):
        camera = intrinsics()
        operations = {z: key for key, z in FIXED_DISTANCES.items()}
        assert set(card_cfg["distances_m"]) <= set(operations)
        radius, tolerance = cfg["main_radius_px"], cfg["edge_match_px"]
        jump = np.log1p(cfg["relative_edge_thresholds"][0])
        rng = np.random.default_rng(card_cfg["bootstrap_seed"])
        ledger, inspections, largest = [], [], None
        with h5py.File(DATA, "r") as file:
            for row in roster:
                idx, scene, fold = (row[k] for k in ("id", "scene", "fold"))
                rgb_full, raw, strict, filled, sensor = load_maps(file, idx, models[str(fold)]["risk_strict"])
                rgb, gt, direct = (dev_core.crop(value) for value in (rgb_full, filled, sensor))
                _, _, ref_field, raw_field, flat_rgb = reference_maps(gt, direct, rgb, cfg)
                baseline = dict(raw=raw, strict=strict)
                raw_steps = confirmed_links(raw_field, ref_field, jump, tolerance)
                backed = dilate(pixels(confirmed_links(ref_field, raw_field, jump, tolerance), gt.shape), radius)
                filled_band = dilate(pixels(tuple(np.abs(a) >= jump for a in ref_field), gt.shape), radius)
                depth_fields = {m: field(dev_core.crop(depth), np.ones(gt.shape, dtype=bool)) for m, depth in baseline.items()}
                model_support = {m: tuple(np.abs(a) >= jump for a in depths) for m, depths in depth_fields.items()}
                depth_peaks = {m: window_strength(depths, gt.shape, radius) for m, depths in depth_fields.items()}
                rgb_peaks = cv2.dilate(color_gradient(rgb), np.ones((2 * radius + 1,) * 2, np.uint8))
                for z in card_cfg["distances_m"]:
                    operation = operations[z]
                    crossings = crossing_band(direct, raw_steps, z, radius)
                    labels = np.select((crossings, backed, filled_band, flat_rgb), (0, 1, 2, 3), default=4)
                    priority = {m: (rgb_peaks, depth_peaks[m], crossing_band(dev_core.crop(depth), model_support[m], z, radius))
                                for m, depth in baseline.items()}
                    for key, point in row["clicks"].items():
                        a, b, example = use_card(idx, scene, key, point, operation, camera, direct, baseline, labels, priority,
                                                 card_cfg["area_budget_fraction"], rng, saved[idx, key, operation])
                        ledger.extend(a)
                        inspections.extend(b)
                        if z == card_cfg["primary_distance_m"] and example and (largest is None or
                                example[0]["boundary_error"] > largest[0]["boundary_error"]):
                            x0, y0, x1, y1 = example[0]["box_xyxy"]
                            largest = (example[0], dict(**example[1], rgb=rgb_full[y0:y1, x0:x1]))
        checked_cases = len(roster) * 3 * len(card_cfg["distances_m"])
        assert checked_cases == len(saved) == len(ledger) // (len(DEPTH_METHODS) * len(REGIONS))
        for name, rows in (("card-regions", ledger), ("equal-budget", inspections)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        areas = summarize_regions(ledger, card_cfg)
        scores = summarize_inspection(inspections, card_cfg)
        plot(folder / "card-boundary-impact.png", areas, scores, card_cfg["primary_distance_m"])
        if largest:
            np.savez_compressed(folder / "card-example.npz", **largest[1])
        dev_core.dump(folder / "result.json", dict(checked_cases=checked_cases, scenes=len(roster), regions=areas, equal_budget=scores,
                      example=largest[0] if largest else None,
                      scope="Frozen round 34 click sites. Fixed 24 by 16 cm cards. Direct depth excluding 3 cm ties. "
                            "For inspection, rank all footprint pixels with input-only cues and then score the selected usable readings. "
                            "Recovered errors are a perfect-read diagnostic at the selected coordinates."))


if __name__ == "__main__":
    main()
