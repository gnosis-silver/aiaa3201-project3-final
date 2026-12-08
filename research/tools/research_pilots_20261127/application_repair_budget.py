"""Compare equal-depth-error repairs at measure endpoints, card thresholds, edges and planar interiors."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, TOOLS, document, dev_core, run
from nyu_boundary_audit import BOUNDARY_SPEC, FROZEN_CV, confirmed_links, dilate, load_maps, pixels, reference_maps
from nyu_boundary_card import CAMERA, CROP, FIXED_DISTANCES, REFERENCE_TIE, intrinsics, placement
from protocol import DATA, DEVELOPMENT, OLD_INPUTS, calibration, cv_tables

STAGE = "application-repair-budget"
SPEC = Path(__file__).with_name("application_repair_budget_spec.json")
ROSTER = ROOT / "outputs/part3/round34-20261120/cards-lock-002/card_roster.json"

REGIONS = ("endpoints", "threshold", "edge", "plane")


def length_cm(xy, depth, camera):
    x, y = xy.T
    rays = np.column_stack(((x - camera["cx"]) / camera["fx"], (y - camera["cy"]) / camera["fy"], np.ones(len(x))))
    first, last = rays * depth[:, None]
    return 100 * float(np.linalg.norm(first - last))


def matching_pool(mask, reference, residual, target_z, amount, cfg):
    coords = np.flatnonzero(mask)
    difference = abs(reference[coords] - target_z) / cfg["depth_tolerance_m"]
    repair_difference = abs(residual[coords] - amount) / cfg["relative_error_tolerance"]
    keep = (difference <= 1) & (repair_difference <= 1)
    ordered = np.argsort((difference + repair_difference)[keep], kind="stable")
    return coords[keep][ordered]


def match_pair(mask, reference, residual, ends, cfg):
    pools = [matching_pool(mask, reference, residual, reference[p], residual[p], cfg)[:2] for p in ends]
    pairs = [(int(a), int(b)) for a in pools[0] for b in pools[1] if a != b]
    if pairs:
        return np.asarray(min(pairs, key=lambda pair: float(
            (abs(reference[list(pair)] - reference[ends]) / cfg["depth_tolerance_m"]
             + abs(residual[list(pair)] - residual[ends]) / cfg["relative_error_tolerance"]).sum()
        )), dtype=int)
    return None


def scores_for_prediction(values, reference, card_valid, z, endpoint_ids, endpoints_xy, camera):
    near = reference < z
    predicts_near = values < z
    miss = card_valid & near & ~predicts_near
    over = card_valid & ~near & predicts_near
    length = length_cm(endpoints_xy, values[endpoint_ids], camera)
    return miss, over, length


def plot(folder, summary):
    main = [row for row in summary if row["distance"] == "all" and row["support"] == "fully_matched"
            and row["region"] in REGIONS]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), constrained_layout=True)
    palette = ["#2b6072", "#569a94", "#dfa060", "#ab7777"]
    lookup = {r["region"]: r for r in main}
    for ax, metric, title in ((axes[0], "length_gain_cm", "Length error reduced (cm)"),
                               (axes[1], "card_gain_each", "Occlusion pixels fixed per two repairs")):
        for i, region in enumerate(REGIONS):
            result = lookup[region][metric]
            container = ax.bar(i, result["mean"], color=palette[i], width=.65,
                               yerr=[[max(0, result["mean"] - result["lo"])], [max(0, result["hi"] - result["mean"])]],
                               capsize=3)
            ax.bar_label(container, fmt="%.2f", padding=6, fontsize=9)
        ax.axhline(0, color="#777777", lw=.5)
        ax.set(title=title, xticks=range(4), xticklabels=("Endpoints", "Near  threshold", "Depth edge", "Plane"))
        ax.margins(y=.26)
    fig.savefig(folder / "matched-repairs.png", dpi=150)
    plt.close(fig)


def summarize(rows, cfg):
    collected = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for level, use in (("pairwise", True), ("fully_matched", row["fully_matched"])):
            if use:
                for distance in ("all", row["distance"]):
                    collected[level, distance, row["region"]][row["scene"]].append(row)
    summary = []
    for (support, distance, region), groups in sorted(collected.items(), key=lambda p: str(p[0])):
        by_metric = {}
        for key in ("length_gain_cm", "card_gain_each", "absrel_error_removed", "reference_span_m"):
            vector = np.array([np.mean([row[key] for row in subset]) for subset in groups.values()])
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            boot = vector[rng.integers(len(vector), size=(cfg["bootstrap_repetitions"], len(vector)))].mean(axis=1)
            lo, hi = np.quantile(boot, (.025, .975)).tolist()
            by_metric[key] = dict(mean=float(vector.mean()), lo=lo, hi=hi)
        summary.append(dict(support=support, distance=distance, region=region, scenes=len(groups),
                            cases=sum(map(len, groups.values())), **by_metric))
    return summary


def main():
    roster = document(ROSTER)
    _, groups, folds, models, _ = cv_tables()
    cfg_ref = document(BOUNDARY_SPEC)["nyu-boundary-audit"]
    paths = [DATA, ROSTER, OLD_INPUTS, dev_core.legacy.SPLITS, FROZEN_CV / "outer_models.json",
             FROZEN_CV / "risk_strict.csv", CAMERA, CAMERA.with_name("source.json"), BOUNDARY_SPEC]
    paths.extend(DEVELOPMENT / "raw_predictions" / f"{r['id']:04}.npy" for r in roster)
    needed = ("nyu_boundary_audit", "nyu_boundary_card", "metric_card", "card_inputs", "protocol", "calibration_models")
    with run(STAGE, Path(__file__), paths, [Path(sys.modules[m].__file__) for m in needed], SPEC) as (out, cfg):
        camera = intrinsics()
        shape = (480, 640)
        yy, xx = np.indices(shape)
        l, t, r, b = CROP
        cropped = (yy >= t) & (yy < b) & (xx >= l) & (xx < r)
        decisions = []
        natural = []
        attempted = 0
        available = 0
        jump = np.log1p(cfg_ref["relative_edge_thresholds"][0])
        with h5py.File(DATA, "r") as file:
            for row in roster:
                idx, scene = row["id"], row["scene"]
                assert groups[idx] == scene and folds[idx] == row["fold"]
                setup = models[str(folds[idx])]["risk_strict"]
                rgb, raw, strict, filled, sensor = load_maps(file, idx, setup)
                curve = calibration.curve_raw(raw, setup["base"]).clip(.001, 10.)
                raw = raw.clip(.001, 10.)
                strict = strict.clip(.001, 10.)
                _, valid, ref, observed, _ = reference_maps(filled, sensor, rgb, cfg_ref)
                valid &= cropped
                edges = dilate(pixels(confirmed_links(ref, observed, jump, cfg_ref["edge_match_px"]), shape), 3)
                kernel = np.ones((9, 9), np.uint8)
                fully_observed = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)
                spread = cv2.dilate(sensor, kernel) - cv2.erode(sensor, kernel)
                flat = fully_observed & (spread <= 0.05 * sensor) & ~edges
                reference, base = sensor.ravel(), raw.ravel()
                useful = reference > 0
                error = np.divide(abs(base-reference), reference, out=np.zeros_like(base), where=useful)
                actual = {}
                for method, estimate in (("raw", raw), ("global_curve", curve), ("strict003", strict)):
                    full_error = np.mean(abs(estimate[valid] - sensor[valid]) / sensor[valid])
                    actual[method] = (estimate.ravel(), float(full_error))
                for click, xy in row["clicks"].items():
                    for distance in cfg["card_distances_m"]:
                        attempted += len(cfg["endpoint_offsets_xy"])
                        op = next(k for k, z in FIXED_DISTANCES.items() if z == distance)
                        z, _, (x0, y0, x1, y1) = placement(raw, xy, op, camera)
                        footprint = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
                        score_mask = (footprint & valid & (abs(sensor - z) > REFERENCE_TIE)).ravel()
                        support = int(score_mask.sum())
                        if support < cfg["minimum_card_support"]:
                            continue
                        near = (abs(sensor - z) <= cfg["near_gate_m"]).ravel()
                        for index, offsets in enumerate(cfg["endpoint_offsets_xy"]):
                            endpoints = np.asarray(offsets) + np.asarray(xy)
                            end = np.ravel_multi_index((endpoints[:, 1], endpoints[:, 0]), shape)
                            if not score_mask[end].all():
                                continue
                            available += 1
                            baseline_miss, baseline_over, reference_length = scores_for_prediction(reference, reference, score_mask, z, end, endpoints, camera)
                            assert not baseline_miss.any() and not baseline_over.any()
                            miss, over, raw_length = scores_for_prediction(base, reference, score_mask, z, end, endpoints, camera)
                            raw_loss = abs(raw_length - reference_length)
                            pool = score_mask.copy()
                            pool[end] = False
                            domains = dict(threshold=pool & near, edge=pool & edges.ravel() & ~near,
                                           plane=pool & flat.ravel() & ~near)
                            chosen = {name: match_pair(mask, reference, error, end, cfg) for name, mask in domains.items()}
                            chosen["endpoints"] = end
                            full = all(p is not None for p in chosen.values())
                            tags = dict(id=idx, scene=scene, click=click, distance=distance, orientation=index,
                                        score_pixels=support, fully_matched=full)
                            for name, locations in chosen.items():
                                if locations is None:
                                    continue
                                locations = np.asarray(locations)
                                repaired_length = reference_length if name == "endpoints" else raw_length
                                fixed_miss, fixed_over = int(miss[locations].sum()), int(over[locations].sum())
                                undo = error[locations]
                                decisions.append(dict(**tags, region=name, pixel_a=int(locations[0]), pixel_b=int(locations[1]),
                                    reference_a=float(reference[locations[0]]), reference_b=float(reference[locations[1]]),
                                    before_a=float(base[locations[0]]), before_b=float(base[locations[1]]),
                                    baseline_length_error_cm=raw_loss, length_gain_cm=raw_loss-abs(repaired_length-reference_length),
                                    card_gain_each=fixed_miss+fixed_over, fixed_miss=fixed_miss, fixed_over=fixed_over,
                                    absrel_error_removed=float(undo.sum()),
                                    reference_span_m=float(abs(reference[locations] - reference[end]).sum())))
                            for method, (estimate, all_error) in actual.items():
                                em, eo, length = scores_for_prediction(estimate, reference, score_mask, z, end, endpoints, camera)
                                natural.append(dict(**tags, method=method, full_image_raw_reference_absrel=all_error,
                                                    length_error_cm=abs(length-reference_length),
                                                    miss_count=int(em.sum()), over_count=int(eo.sum())))
        assert attempted >= available > 0
        for item in decisions:
            assert item["pixel_a"] != item["pixel_b"]
        result = summarize(decisions, cfg)
        dev_core.csvout(out / "matched-pixels.csv", decisions)
        dev_core.csvout(out / "actual-methods.csv", natural)
        dev_core.dump(out / "result.json", dict(attempts=attempted, valid_endpoint_cases=available,
                      full_cases=sum(r["fully_matched"] for r in decisions if r["region"] == "endpoints"),
                      summary=result))
        if {r["region"] for r in result if r["support"] == "fully_matched"} == set(REGIONS):
            plot(out, result)


if __name__ == "__main__":
    main()
