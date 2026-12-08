"""Measure centimeter error and equal-count selection on the archived stereo left strips."""

from collections import defaultdict
from pathlib import Path
import sys

from pilot_io import dev_core, document, run
from stereo import consistency, match, usable
from stereo_border_control import BASE, image_pair, inputs_for
from stereo_border_support import BORDER_SPEC, read_pfm
from stereo_refill import SPEC as REFILL_SPEC, photometric_cost

import cv2
import numpy as np


SPEC = Path(__file__).with_name("stereo_metric_spec.json")
COHORTS = ("trainQ", "mobile")
POOLS = ("real_window", "column_additions")
RANKS = ("pixels", "centimeters", "centimeters_same_depth_mix", "near_only", "photo")
TOTALS = ("locked", "reflect", "column", "reflect_additions", "column_additions", "locked_with_column")


def depth(disparity, camera):
    q = np.asarray(disparity, dtype=np.float64) + camera["doffs"]
    f_times_b = camera["focal_px"] * camera["baseline"] / 1000
    return np.divide(f_times_b, q, out=np.full(q.shape, np.nan), where=np.isfinite(q) & (q > 0))


def depth_risk(forward, lr, sampled, camera):
    q_left = forward.astype(np.float64) + camera["doffs"]
    q_right = sampled.astype(np.float64) + camera["doffs"]
    return 100 * camera["focal_px"] * camera["baseline"] / 1000 * lr / (q_left * q_right)


def remap_error(left, right, forward, calibration, padding):
    reverse, _ = match(right[:, ::-1].copy(), left[:, ::-1].copy(), calibration, padding)
    width = forward.shape[1]
    back = np.ascontiguousarray(reverse[:, ::-1][:, :width])
    error, _, available = consistency(forward, back, left[:, :width], right[:, :width], calibration)
    y, x = np.indices(forward.shape, dtype=np.float32)
    reverse_at_projection = cv2.remap(back, x - forward, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1000)
    assert np.array_equal(error[available], np.abs(reverse_at_projection[available] - forward[available]))
    return error, reverse_at_projection, available


def real_window(forward, left_shape, radius):
    y, x = np.indices(forward.shape, dtype=np.float32)
    h, w = left_shape
    second = x - forward
    return (x >= radius) & (x <= w - 1 - radius) & (second >= radius) & (second <= w - 1 - radius) & (y >= radius) & (y <= h - 1 - radius)


def range_reference(scene, reference, visible, camera, mobile_scale):
    if scene["cohort"] == "trainQ":
        return None
    location = inputs_for(scene)[-1].parent / "disp0.pfm"
    native = read_pfm(location).squeeze()
    width = reference.shape[1]
    four = np.stack([native[y::mobile_scale, x::mobile_scale][:, :width] / mobile_scale for y in (1, 2) for x in (1, 2)])
    assert np.array_equal(four[0][visible], reference[visible])
    assert np.isfinite(four[:, visible]).all() and (four[:, visible] > 0).all()
    best, worst = four.max(axis=0), four.min(axis=0)
    return depth(best, camera), depth(worst, camera)


def make_score(stored, prediction, calib, reference_range):
    visible, outside, unconfirmed = (stored[name].ravel() for name in ("visible", "outside", "inside_unconfirmed"))
    assert np.all(visible.astype(np.uint8) + outside + unconfirmed <= 1)
    ref = stored["reference"].ravel().astype(np.float64)
    flat = prediction.ravel().astype(np.float64)
    valid = usable(flat, calib)
    cmp = visible & valid
    estimate, truth = depth(np.where(valid, flat, np.nan), calib), depth(np.where(visible, ref, np.nan), calib)
    miss = np.full(len(flat), np.nan)
    miss[cmp] = np.abs(flat[cmp] - ref[cmp])
    abs_cm = 100 * np.abs(estimate - truth)
    data = dict(visible=visible, outside=outside, unconfirmed=unconfirmed, truth_m=truth, predicted_m=estimate, diff_px=miss, diff_cm=abs_cm)
    if reference_range is not None:
        low, high = (a.ravel() for a in reference_range)
        data["best_cm"] = 100 * np.maximum(0, np.maximum(low - estimate, estimate - high))
        data["worst_cm"] = 100 * np.maximum(np.abs(low - estimate), np.abs(high - estimate))
        assert np.all(data["best_cm"][cmp] <= abs_cm[cmp]) and np.all(data["worst_cm"][cmp] >= abs_cm[cmp])
    return data


def measures(data, chosen, cfg):
    vis = data["visible"][chosen]
    n = int(vis.sum())
    outside = int(data["outside"][chosen].sum())
    unconfirmed = int(data["unconfirmed"][chosen].sum())
    cm = data["diff_cm"][chosen]
    px = data["diff_px"][chosen]
    assert np.isfinite(cm[vis]).all() and np.isfinite(px[vis]).all() and not np.isfinite(cm[~vis]).any()
    row = dict(outputs=int(len(chosen)), visible=n, outside=outside, unconfirmed=unconfirmed,
               unlabeled=int(len(chosen)-n-outside-unconfirmed), good_1px=int((px <= 1.).sum()),
               absolute_error_cm_sum=float(cm[vis].sum()),
               mean_selected_predicted_z_m=float(np.mean(data["predicted_m"][chosen])) if len(chosen) else None,
               median_error_cm=float(np.median(cm[vis])) if n else None, p90_error_cm=float(np.quantile(cm[vis], .90)) if n else None)
    for threshold in cfg["depth_tolerance_cm"]:
        row[f"good_{threshold}cm"] = int((cm <= threshold).sum())
        row[f"px_pass_cm_fail_{threshold}cm"] = int(((px <= 1.) & (cm > threshold)).sum())
        row[f"cm_pass_px_fail_{threshold}cm"] = int(((px > 1.) & (cm <= threshold)).sum())
        if "best_cm" in data:
            row[f"all_reference_range_{threshold}cm"] = int((vis & (data["worst_cm"][chosen] <= threshold)).sum())
            row[f"some_reference_range_{threshold}cm"] = int((vis & (data["best_cm"][chosen] <= threshold)).sum())
    return row


def photo_ranks(left, right, forward, indices, cfg_photo, cfg):
    limit = cfg["photo_batch_size"]
    pieces = [photometric_cost(left, right, forward, indices[i:i+limit], cfg_photo)
              for i in range(0, len(indices), limit)]
    if not pieces:
        return np.empty(0), np.empty(0)
    values, counts = zip(*pieces, strict=True)
    return np.concatenate(values), np.concatenate(counts)


def rank_pool(label, forward, props, scoring, left, right, cfg, cfg_photo, camera, tie):
    residual, sampled, base = props
    ids = np.flatnonzero(base)
    if len(ids):
        assert usable(forward.ravel()[ids], camera).all() and usable(sampled.ravel()[ids], camera).all()
    lrp = residual.ravel()[ids]
    crm = depth_risk(forward.ravel()[ids], lrp.astype(np.float64), sampled.ravel()[ids], camera)
    pos = scoring["predicted_m"][ids]
    assert np.isfinite(crm).all() and np.isfinite(pos).all() and (pos > 0.).all()
    photo, count = photo_ranks(left, right, forward, ids, cfg_photo, cfg)
    pivot = tie[ids]
    orders = dict(pixels=np.lexsort((pivot, lrp)), centimeters=np.lexsort((pivot, crm)),
                  near_only=np.lexsort((pivot, pos)), photo=np.lexsort((pivot, -count, photo)))
    strata = np.empty(len(ids), dtype=np.uint8)
    for group, subset in enumerate(np.array_split(orders["near_only"], cfg["predicted_depth_strata"])):
        strata[subset] = group
    metric_order = orders["centimeters"]
    by_depth = [metric_order[strata[metric_order] == i] for i in range(cfg["predicted_depth_strata"])]
    accepted = np.count_nonzero(lrp <= 1.)
    assert np.all(lrp[orders["pixels"][:accepted]] <= 1.)
    rows, gates, selections = [], [], {}
    common = dict(**label, candidates=len(ids), old_pixel_gate=accepted, visible_reference=int(scoring["visible"].sum()),
                  outside_reference=int(scoring["outside"].sum()))
    for fraction in cfg["retained_gate_fractions"]:
        n = int(np.ceil(fraction * accepted))
        picked = {k: order[:n] for k, order in orders.items()}
        quotas = np.bincount(strata[picked["pixels"]], minlength=cfg["predicted_depth_strata"])
        by_stratum = np.concatenate([by_depth[i][:nb] for i, nb in enumerate(quotas)])
        np.testing.assert_array_equal(np.bincount(strata[by_stratum], minlength=len(quotas)), quotas)
        picked["centimeters_same_depth_mix"] = by_stratum
        for method, choice in picked.items():
            selected = ids[choice]
            assert len(selected) == n
            rows.append(dict(**common, budget_fraction=fraction, method=method, **measures(scoring, selected, cfg)))
            if fraction == 1:
                selections[method] = selected.astype(np.int32)
    for name, active in (("pixel_1", lrp <= 1), *((f"centimeter_{cm}", crm <= cm) for cm in cfg["depth_tolerance_cm"])):
        gates.append(dict(**common, gate=name, **measures(scoring, ids[active], cfg)))
    zero = (lrp == 0) & scoring["visible"][ids]
    selected = ids[zero]
    bad = scoring["diff_cm"][selected] > cfg["headline_tolerance_cm"]
    bad_px = scoring["diff_px"][selected] > 1.
    signed_p = forward.ravel()[selected] - scoring["reference_disp"][selected]
    consensus = dict(**label, zero_lr_visible=len(selected), zero_lr_wrong_cm=int(bad.sum()),
                     zero_lr_wrong_px=int(bad_px.sum()), zero_lr_wrong_both=int((bad & bad_px).sum()),
                     zero_lr_wrong_cm_small_disp_bias=int((bad & ~bad_px).sum()),
                     wrong_cm_signed_disparity_over=int((bad & (signed_p > 0)).sum()))
    return rows, gates, selections, consensus


def geometry_rows(info, gt, visible, camera, data, choice, cfg):
    near = depth(gt + 1, camera)
    far = depth(gt - 1, camera)
    truth = data["truth_m"]
    minimum = np.floor(gt.astype(np.float64) * 16) / 16
    ceil = np.ceil(gt.astype(np.float64) * 16) / 16
    lower_z = depth(np.where(minimum > 0, minimum, np.nan), camera)
    upper_z = depth(np.where(ceil > 0, ceil, np.nan), camera)
    grid_error = 100 * np.fmin(np.abs(lower_z - truth), np.abs(upper_z - truth))
    reference_limits = [-np.inf, *cfg["distance_band_upper_m"], np.inf]
    out = []
    for lo, hi in zip(reference_limits[:-1], reference_limits[1:], strict=True):
        region = visible & (truth >= lo) & (truth < hi)
        tested = choice[region[choice]]
        f = far[region]
        ns = near[region]
        z = truth[region]
        high_cm = np.where(np.isfinite(f), 100 * np.abs(f - z), np.inf)
        low_cm = 100 * np.abs(ns - z)
        finite_high = high_cm[np.isfinite(high_cm)]
        counts = {f"one_px_can_exceed_{k}cm": int((high_cm > k).sum()) for k in cfg["depth_tolerance_cm"]}
        counts.update({f"quantization_can_block_{k}cm": int((grid_error[region] > k).sum()) for k in cfg["depth_tolerance_cm"]})
        out.append(dict(**info, min_m=float(lo) if np.isfinite(lo) else None, max_m=float(hi) if np.isfinite(hi) else None,
                        reference=int(region.sum()), median_depth_m=float(np.median(z)) if len(z) else None,
                        median_minus_1px_error_cm=float(np.median(finite_high)) if len(finite_high) else None,
                        median_plus_1px_error_cm=float(np.median(low_cm)) if len(low_cm) else None,
                        unbounded_one_px=int((~np.isfinite(high_cm)).sum()), **counts, **measures(data, tested, cfg)))
    return out


def summarize_totals(rows, grouping):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in grouping)].append(row)
    summary = []
    keep = ("outputs", "visible", "outside", "unconfirmed", "unlabeled", "absolute_error_cm_sum", "zero_lr", "old_pixel_gate", "candidates",
            "visible_reference", "outside_reference", "reference")
    for key, items in groups.items():
        columns = [h for h in items[0] if h in keep or h.startswith(("good_", "px_pass_", "cm_pass_", "quantization_", "one_px_", "all_reference_", "some_reference_"))]
        values = {k: sum(r[k] for r in items) for k in columns}
        summary.append(dict(zip(grouping, key, strict=True), scenes=len(items), **values))
    return summary


def summarize_effects(rows, cfg):
    lookup = {(r["cohort"], r["pool"], r["budget_fraction"], r["scene"], r["method"]): r for r in rows}
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    stats = []
    headline = cfg["headline_tolerance_cm"]
    for cohort in COHORTS:
        for pool in POOLS:
            for fraction in cfg["retained_gate_fractions"]:
                base = [row for row in rows if (row["cohort"], row["pool"], row["budget_fraction"], row["method"]) ==
                        (cohort, pool, fraction, "pixels") and row["outputs"] > 0]
                families = sorted({r["family"] for r in base})
                examples = rng.integers(0, len(families), size=(cfg["bootstrap_repetitions"], len(families)))
                for method in RANKS[1:]:
                    groups = defaultdict(list)
                    for row in base:
                        comp = lookup[cohort, pool, fraction, row["scene"], method]
                        assert comp["outputs"] == row["outputs"]
                        good = f"good_{headline}cm"
                        mix = comp[good] - row[good]
                        groups[row["family"]].append([mix / row["outputs"], (comp["outside"] - row["outside"]) / row["outputs"],
                                                       (comp["visible"] - row["visible"]) / row["outputs"]])
                    values = np.array([np.mean(groups[key], axis=0) for key in families])
                    intervals = np.quantile(values[examples].mean(axis=1), [.025, .975], axis=0).T
                    stats.append(dict(cohort=cohort, pool=pool, budget_fraction=fraction, method=method, families=len(families),
                                      effects={k: dict(mean=float(mean), CI95=ci) for k, mean, ci in
                                               zip(("accurate_outputs", "out_of_view_outputs", "visible_outputs"), values.mean(axis=0), intervals, strict=True)}))
    return stats


def old_checks(old_main, old_column, old_refill, whole):
    tables = {key: [(r["cohort"], r["scene"], r["method"]) for r in table] for key, table in
              (("old_main", old_main), ("old_column", old_column), ("old_refill", old_refill))}
    source = {name: dict(zip(tables[name], rows, strict=True)) for name, rows in
              (("old_main", old_main), ("old_column", old_column), ("old_refill", old_refill))}
    entries = {"locked": ("old_main", "reflect_full"), "reflect": ("old_main", "reflect"), "column": ("old_column", "variable_sgbm"),
               "column_additions": ("old_refill", "variable_pool"), "reflect_additions": ("old_refill", "removed_reflect_pool")}
    checks = 0
    for row in whole:
        method = row["method"]
        if method not in entries:
            continue
        table, key = entries[method]
        previous = source[table].get((row["cohort"], row["scene"], key))
        if previous is None and table != "old_refill":
            assert row["visible_reference"] == row["visible"] == row["good_1px"] == 0
        else:
            a = "visible" if table == "old_refill" else "predicted"
            assert int(previous[a]) == row["visible"] and int(previous["correct"]) == row["good_1px"], (row, previous)
            if table == "old_refill":
                assert int(previous["added"]) == row["outputs"] and int(previous["outside"]) == row["outside"]
        checks += 1
    return checks


def main():
    import csv

    command = document(SPEC)["stereo-metric"]
    border = BASE / f"stereo-border-{command['border_attempt']:03d}"
    column = BASE / f"stereo-border-control-{command['column_attempt']:03d}"
    refill = BASE / f"stereo-refill-{command['refill_attempt']:03d}"
    registered = document(border / "result.json")
    refs = (border, column, refill)
    ledger_paths = (border / "per-scene.csv", column / "per-scene.csv", refill / "pools.csv")
    staged = [BORDER_SPEC, REFILL_SPEC, *ledger_paths, *(d / n for d in refs for n in ("result.json", "run.json"))]
    for row in registered["scenes"]:
        staged.extend([border / row["output"], column / row["output"], *inputs_for(row)])
        if row["cohort"] == "mobile":
            staged.append(inputs_for(row)[-1].parent / "disp0.pfm")
    sources = [Path(sys.modules[name].__file__) for name in ("stereo", "stereo_border_control", "stereo_border_support", "stereo_refill", "stereo_pilots")]
    with run("stereo-metric", Path(__file__), staged, sources, SPEC) as (folder, cfg):
        manifest = document(folder / "run.json")["input_sha256"]
        for source in refs:
            previous = document(source / "run.json")
            assert previous["status"] == "completed"
            for mapping in (previous["input_sha256"], previous["output_sha256"]):
                assert all(manifest[k] == v for k, v in mapping.items() if k in manifest)
        team = [Path(sys.modules[n].__file__) for n in ("aiaa3201_depth.part1_stereo", "aiaa3201_depth.common")]
        team_hash = {p.name: dev_core.legacy.sha(p) for p in team}
        assert team_hash == registered["team_source_sha256"]
        prior = document(BORDER_SPEC)["stereo-border"]
        cfg_photo = document(REFILL_SPEC)["stereo-refill"]
        assert prior["left_right_threshold_px"] == 1.
        original_tables = []
        for i, source in enumerate(ledger_paths):
            with source.open(encoding="utf-8", newline="") as file:
                original_tables.append([r for r in csv.DictReader(file) if i == 2 or (r["band"] == "visible" and r["filter"] == "lr")])
        rng = np.random.default_rng(cfg["tie_seed"])
        whole, ranking, gates, bands, consensus, calibration_list, selections = [], [], [], [], [], [], {}
        for row in registered["scenes"]:
            info = {key: row[key] for key in ("cohort", "scene", "family")}
            left, right, params = image_pair(row, prior)
            camera = params.copy()
            pixel_scale = prior["mobile_scale"] if row["cohort"] == "mobile" else 1
            camera["focal_px"] /= pixel_scale
            assert camera["focal_px"] > 0 and camera["baseline"] > 0.
            with np.load(border / row["output"], allow_pickle=False) as source:
                arrays = {k: source[k] for k in ("reference", "visible", "outside", "inside_unconfirmed", "reflect_forward", "reflect_lr", "reflect_full_lr")}
            with np.load(column / row["output"], allow_pickle=False) as source:
                column_raw, column_checked = source["raw"], source["lr"]
            visible, ref, reflected = arrays["visible"], arrays["reference"], arrays["reflect_forward"]
            reflect_checked, locked = arrays["reflect_lr"], arrays["reflect_full_lr"]
            lr, back, can_reflect = remap_error(left, right, reflected, camera, "reflect101")
            var_lr, var_back, can_column = remap_error(left, right, column_raw, camera, "none")
            shape = reflected.shape
            full = real_window(reflected, left.shape, prior["window"] // 2) & can_reflect
            assert np.array_equal(np.where(can_reflect & (lr <= 1), reflected, -1), reflect_checked)
            assert np.array_equal(np.where(full & (lr <= 1), reflected, -1), locked)
            assert np.array_equal(np.where(can_column & (var_lr <= 1), column_raw, -1), column_checked)
            occupied = usable(locked, camera)
            rows = dict(locked=(locked, occupied), reflect=(reflect_checked, usable(reflect_checked, camera)),
                        column=(column_checked, usable(column_checked, camera)),
                        reflect_additions=(reflect_checked, usable(reflect_checked, camera) & ~occupied),
                        column_additions=(column_checked, usable(column_checked, camera) & ~occupied),
                        locked_with_column=(np.where(occupied, locked, column_checked), occupied | usable(column_checked, camera)))
            ref_range = range_reference(row, ref, visible, camera, pixel_scale)
            met = dict(**info, visible_reference=int(visible.sum()), outside_reference=int(arrays["outside"].sum()))
            for method, (forward, use) in rows.items():
                values = make_score(arrays, forward, camera, ref_range)
                choice = np.flatnonzero(use)
                whole.append(dict(**met, method=method, **measures(values, choice, cfg)))
                if method == "locked":
                    bands.extend(geometry_rows(info, ref.ravel(), visible.ravel(), camera, values, choice, cfg))
            tie = rng.permutation(reflected.size)
            pools = {"real_window": (reflected, (lr, back, full)), "column_additions": (column_raw, (var_lr, var_back, can_column & ~occupied))}
            for name, (forward, props) in pools.items():
                data = make_score(arrays, forward, camera, ref_range)
                data["reference_disp"] = ref.ravel()
                records, gate_rows, nested, zeros = rank_pool(dict(**info, pool=name), forward, props, data,
                                                              left, right, cfg, cfg_photo, camera, tie)
                ranking.extend(records); gates.extend(gate_rows); consensus.append(zeros)
                field = f"{row['cohort']}-{row['scene']}-{name}"
                selections.update({f"{field}_{m}": indices for m, indices in nested.items()})
                selections[f"{field}_lr"] = props[0][props[2]].astype(np.float32)
                selections[f"{field}_back"] = props[1][props[2]].astype(np.float32)
                selections[f"{field}_pool"] = np.flatnonzero(props[2]).astype(np.int32)
            calibration_list.append(dict(**info, focal_working_px=camera["focal_px"], doffs_working_px=camera["doffs"],
                                         baseline_mm=camera["baseline"], scale=pixel_scale, shape=shape))
            print(f"{row['cohort']} {row['scene']}: {int(occupied.sum()):,} retained at 1 px", flush=True)
        repeated = old_checks(*original_tables, whole)
        assert repeated == 5 * len(registered["scenes"])
        assert team_hash == {p.name: dev_core.legacy.sha(p) for p in team}
        for name, rows in (("prior-recovery", whole), ("equal-output", ranking), ("fixed-gates", gates), ("geometry-bands", bands),
                           ("zero-consistency", consensus), ("calibration", calibration_list)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        np.savez_compressed(folder / "selection.npz", **selections)
        dev_core.dump(folder / "result.json", dict(scenes=len(registered["scenes"]), verified_prior_counts=repeated,
                      prior_recovery=summarize_totals(whole, ("cohort", "method")),
                      equal_output=summarize_totals(ranking, ("cohort", "pool", "budget_fraction", "method")),
                      fixed_gates=summarize_totals(gates, ("cohort", "pool", "gate")),
                      distance_bands=summarize_totals(bands, ("cohort", "min_m", "max_m")),
                      equal_output_effects=summarize_effects(ranking, cfg), team_source_sha256=team_hash,
                      scope="One fixed set of proposals per pool and the existing left-strip GT support. Budget counts all outputs before reference masks. "
                            "Centimeter gates use forward/reverse depth disagreement as a score. Both views can make shared mistakes. "
                            "Depth uncertainty from the four source samples is a change-of-reference sensitivity check."))


if __name__ == "__main__":
    main()
