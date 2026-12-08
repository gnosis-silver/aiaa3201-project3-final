"""Independently replay archived centimeter counts and compare resolution at common points."""

from collections import defaultdict
from pathlib import Path
import re
import sys

from pilot_io import ROOT, dev_core, document, fingerprints, run
from nyu_residual_verify import check_receipt, rows
from stereo_border_control import BASE, inputs_for

import numpy as np


SPEC = Path(__file__).with_name("stereo_metric_verify_spec.json")


def source_calibration(scene):
    path = inputs_for(scene)[-1]
    entries = dict(line.strip().split("=", maxsplit=1) for line in path.read_text(encoding="ascii").splitlines() if "=" in line)
    focal = float(re.search(r"\[\s*([.\d+-]+)", entries["cam0"])[1])
    grid = 1 if scene["cohort"] == "trainQ" else 4
    return focal * (float(entries["baseline"]) / 1000) / grid, float(entries["doffs"]) / grid


def calculate(disparity, gt, indices, calibr, visible, outside, unconfirmed):
    bf, offset = calibr
    g = gt.ravel()[indices].astype(np.float64)
    pred = disparity.ravel()[indices].astype(np.float64)
    can_score = visible.ravel()[indices]
    assert np.isfinite(pred).all() and (pred > 0).all()
    difference = np.abs(pred[can_score] - g[can_score])
    d_cm = 100 * bf * difference / ((pred[can_score] + offset) * (g[can_score] + offset))
    category = [mask.ravel()[indices].sum() for mask in (visible, outside, unconfirmed)]
    return dict(outputs=len(indices), visible=int(category[0]), outside=int(category[1]), unconfirmed=int(category[2]),
                unlabeled=int(len(indices) - sum(category)), good_1px=int((difference <= 1).sum()),
                **{f"good_{cm}cm": int((d_cm <= cm).sum()) for cm in (2, 5, 10)}, absolute_error_cm_sum=d_cm.sum())


def assert_counts(want, saved):
    for key, amount in want.items():
        if key == "absolute_error_cm_sum":
            np.testing.assert_allclose(amount, float(saved[key]), rtol=2e-12, atol=1e-7)
        else:
            assert amount == int(saved[key]), (saved["scene"], key, amount, saved[key])


def lookup(path, fields):
    record = rows(path)
    table = {tuple(row[label] for label in fields): row for row in record}
    assert len(table) == len(record)
    return table


def check_metric(data, border, column, scenes, cfg):
    totals = lookup(data / "prior-recovery.csv", ("cohort", "scene", "method"))
    equal = lookup(data / "equal-output.csv", ("cohort", "scene", "pool", "budget_fraction", "method"))
    limit = lookup(data / "fixed-gates.csv", ("cohort", "scene", "pool", "gate"))
    scene_bands = rows(data / "geometry-bands.csv")
    verified = dict(prior_recovery_rows=0, matched_ranks_rows=0, fixed_gate_rows=0, old_quantization_bands=0)
    rng = np.random.default_rng(cfg["tie_seed"])
    with np.load(data / "selection.npz", allow_pickle=False) as order:
        for scene in scenes:
            cohort, label = (scene[k] for k in ("cohort", "scene"))
            bf, offset = source_calibration(scene)
            calib = bf, offset
            with np.load(border / scene["output"], allow_pickle=False) as original:
                final, reflect, ref, vis, outside, undetermined, proposal = (original[k] for k in
                    ("reflect_full_lr", "reflect_lr", "reference", "visible", "outside", "inside_unconfirmed", "reflect_forward"))
            with np.load(column / scene["output"], allow_pickle=False) as other:
                variable, validated = other["raw"], other["lr"]
            is_valid = np.isfinite(final) & (final > 0)
            truth = (ref, calib, vis, outside, undetermined)
            cases = dict(locked=(final, is_valid), reflect=(reflect, reflect > 0), column=(validated, validated > 0),
                         reflect_additions=(reflect, (reflect > 0) & ~is_valid), column_additions=(validated, (validated > 0) & ~is_valid),
                         locked_with_column=(np.where(is_valid, final, validated), is_valid | (validated > 0)))
            for name, (value, use) in cases.items():
                test = calculate(value, ref, np.flatnonzero(use), *truth[1:])
                assert_counts(test, totals[cohort, label, name])
                verified["prior_recovery_rows"] += 1
            ref_valid = ref[vis].astype(np.float64)
            truth_depth = bf / (ref_valid + offset)
            quant_m = bf / (np.stack([np.floor(ref_valid * 16), np.ceil(ref_valid * 16)]) / 16 + offset)
            ideal = 100 * np.abs(quant_m - truth_depth).min(axis=0)
            limits = [-np.inf, *cfg["distance_band_upper_m"], np.inf]
            saved = [r for r in scene_bands if (r["cohort"], r["scene"]) == (cohort, label)]
            for row, lo, hi in zip(saved, limits[:-1], limits[1:], strict=True):
                mask = (truth_depth >= lo) & (truth_depth < hi)
                assert int(row["reference"]) == int(mask.sum())
                for cm in cfg["depth_tolerance_cm"]:
                    assert int(row[f"quantization_can_block_{cm}cm"]) == int((mask & (ideal > cm)).sum())
                verified["old_quantization_bands"] += 1

            ties = rng.permutation(final.size)
            for pool, values in (("real_window", proposal), ("column_additions", variable)):
                prefix = f"{cohort}-{label}-{pool}"
                ids, residual, reverse = (order[f"{prefix}_{k}"] for k in ("pool", "lr", "back"))
                proposed = values.ravel()[ids].astype(np.float64)
                metric = np.abs(bf / (proposed + offset) - bf / (reverse.astype(np.float64) + offset)) * 100
                assert np.array_equal(residual, np.abs(proposed - reverse))
                assert np.all(residual >= 0.)
                # Division-based depth differences and analytic differences agree at the fixed decisions.
                decisions = {"pixel_1": residual <= 1, **{f"centimeter_{cm}": metric <= cm for cm in (2, 5, 10)}}
                for name, passed in decisions.items():
                    reconstructed = calculate(values, ref, ids[passed], *truth[1:])
                    assert_counts(reconstructed, limit[cohort, label, pool, name])
                    verified["fixed_gate_rows"] += 1
                budget = int(decisions["pixel_1"].sum())
                pixel_order = ids[np.lexsort((ties[ids], residual))]
                same = order[f"{prefix}_centimeters_same_depth_mix"]
                assert len(same) == len(np.unique(same)) == budget
                assert np.array_equal(order[f"{prefix}_pixels"], pixel_order[:budget])
                for budget_fraction in cfg["retained_gate_fractions"]:
                    size = int(np.ceil(budget_fraction * budget))
                    for method in ("pixels", "centimeters", "centimeters_same_depth_mix", "near_only", "photo"):
                        saved = equal[cohort, label, pool, str(budget_fraction), method]
                        assert int(saved["outputs"]) == size
                        if method == "pixels":
                            selection = pixel_order[:size]
                        elif budget_fraction == 1.:
                            selection = order[f"{prefix}_{method}"]
                        else:
                            continue
                        assert len(selection) == len(np.unique(selection)) == size
                        assert np.isin(selection, ids).all()
                        assert_counts(calculate(values, ref, selection, *truth[1:]), saved)
                        verified["matched_ranks_rows"] += 1
    return verified


def check_resolution(resolution, border, scenes):
    table = lookup(resolution / "per-scene.csv", ("scene", "window_px", "band", "method", "positions"))
    metrics, checked = document(resolution / "result.json"), 0
    with np.load(resolution / "native-on-reference-grid.npz", allow_pickle=False) as new:
        for scene in scenes:
            if scene["cohort"] != "mobile":
                continue
            label = scene["scene"]
            with np.load(border / scene["output"], allow_pickle=False) as old:
                ref, q, vis, outside, undecided = (old[k] for k in ("reference", "reflect_full_lr", "visible", "outside", "inside_unconfirmed"))
            calib = source_calibration(scene)
            for window in metrics["native_variants"]:
                p = new[f"{label}_{window}"]
                # One 1/16 native step occupies 1/64 of a quarter pixel.
                assert np.allclose(p[p > 0] * 64, np.rint(p[p > 0] * 64), rtol=0, atol=0)
                low = np.where(p > 0, np.rint(16 * p) / 16, -1)
                supported = (q > 0) & (p > 0)
                for name, predicted in (("quarter", q), ("native", p), ("native_quantized_to_quarter", low)):
                    output = predicted > 0
                    for key, support in (("common", supported), ("all_output", output), ("unique", output & ~supported)):
                        actual = calculate(predicted, ref, np.flatnonzero(support), calib, vis, outside, undecided)
                        assert_counts(actual, table[label, str(window), "all", name, key])
                        checked += 1
    return checked


def coverage_preserving_mix(resolution, border, scenes, cfg):
    window = cfg["primary_native_window_px"]
    ledger = []
    with np.load(resolution / "native-on-reference-grid.npz", allow_pickle=False) as high:
        for scene in scenes:
            if scene["cohort"] != "mobile":
                continue
            label = scene["scene"]
            with np.load(border / scene["output"], allow_pickle=False) as old:
                gt, quarter, visible, outside, ambiguous = (old[k] for k in ("reference", "reflect_full_lr", "visible", "outside", "inside_unconfirmed"))
            native = high[f"{label}_{window}"]
            published = quarter > 0
            replacement = published & (native > 0)
            blended = np.where(replacement, native, quarter)
            assert np.array_equal(blended > 0, published)
            points = np.flatnonzero(published)
            common = np.flatnonzero(replacement)
            c = source_calibration(scene)
            with_before, mixed, original_same, native_same = (calculate(est, gt, idx, c, visible, outside, ambiguous) for est, idx in
                ((quarter, points), (blended, points), (quarter, common), (native, common)))
            row = dict(scene=label, outputs=len(points), both_output=len(common), visible=int((published & visible).sum()),
                       total_reference_visible=int(visible.sum()), outside=int((published & outside).sum()))
            shared = replacement & visible
            f_times_b, offset = c
            target = f_times_b / (gt[shared].astype(float) + offset)
            for cm in cfg["depth_tolerance_cm"]:
                key = f"good_{cm}cm"
                was_good, now_good = (np.abs(f_times_b / (v[shared].astype(float) + offset) - target) * 100 <= cm
                                      for v in (quarter, native))
                fixed = int((now_good & ~was_good).sum())
                broken = int((was_good & ~now_good).sum())
                assert fixed - broken == native_same[key] - original_same[key] == mixed[key] - with_before[key]
                row.update({f"quarter_{key}": with_before[key], f"mix_{key}": mixed[key], f"fixed_{cm}cm": fixed, f"broken_{cm}cm": broken})
            ledger.append(row)
    summary = {k: sum(r[k] for r in ledger) for k in ledger[0] if k != "scene"}
    summary["native_window_px"] = window
    return ledger, summary


def plots(folder, metric, resolution, cfg, resolution_cfg):
    import matplotlib.pyplot as plt

    pairs = rows(metric / "calibration.csv")
    scores = document(metric / "result.json")
    high = document(resolution / "result.json")
    good = f"good_{cfg['headline_tolerance_cm']}cm"
    bins = scores["distance_bands"]
    scenes = ("Playtable", "bandsaw1", "podium1")
    colors = ("#287389", "#328d74", "#a35c3d")
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.8), layout="constrained")
    for name, shade in zip(scenes, colors, strict=True):
        row = next(row for row in pairs if row["scene"] == name)
        zmin, zmax = {"Playtable": (1.2, 4.5), "bandsaw1": (4.0, 13.0), "podium1": (6.0, 17.0)}[name]
        df = np.linspace(zmin, zmax, 200)
        f = float(row["focal_working_px"]) * float(row["baseline_mm"]) / 1000
        # Error after one working pixel of underestimation in disparity.
        err = 100 * df * df / (f - df)
        ax[0].plot(df, err, color=shade, label=name)
    ax[0].axhline(cfg["headline_tolerance_cm"], c="#777", ls="--", lw=.9)
    ax[0].set(title="One working pixel in centimeters", xlabel="Reference axial depth (m)", ylabel="Depth error (cm)", ylim=(0, 110))
    ax[0].legend(frameon=False, fontsize=8)
    for idx, cohort in enumerate(("trainQ", "mobile")):
        items = [r for r in bins if r["cohort"] == cohort and r["visible"]]
        x = np.arange(len(items)) + idx*.22 - .11
        values = [100 * r["px_pass_cm_fail_5cm"] / r["good_1px"] for r in items]
        ax[1].bar(x, values, width=.20, color=colors[idx], label=("trainQ" if idx == 0 else "2021 quarter"))
    ax[1].set(title="Within 1 px, outside 5 cm", xlabel="Reference depth band (m)", ylabel="Share of ≤1 px matches (%)",
              xticks=np.arange(5), xticklabels=("<2", "2–4", "4–8", "8–16", "≥16"), ylim=(0, 100))
    ax[1].legend(frameon=False, fontsize=8)
    window = resolution_cfg["primary_native_window_px"]
    measure = [r for r in high["metrics"] if r["window_px"] == window and r["band"] == "all"]
    methods = ("quarter", "native_quantized_to_quarter", "native")
    vals = {name: next(r[good] for r in measure if r["positions"] == "common" and r["method"] == name) for name in methods}
    pool = next(r["visible"] for r in measure if r["positions"] == "common" and r["method"] == "quarter")
    bars = ax[2].bar(range(3), [100*v/pool for v in vals.values()], color=("#8b979d", "#5e9d8a", "#328d74"), width=.64)
    ax[2].bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax[2].set(title=f"Accuracy on the same {pool:,} points", ylabel="Within 5 cm (%)", ylim=(0, 80), xticks=range(3),
              xticklabels=("Quarter\nmatching", "Native, rounded\nto quarter steps", "Native\nmatching"))
    for axis in ax:
        axis.grid(axis="y", alpha=.18)
    fig.savefig(folder / "stereo-pixels-and-centimeters.png", dpi=157)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for axis, cohort in zip(axes, ("trainQ", "mobile"), strict=True):
        for method, color, name in (("pixels", "#5e707c", "Pixel residual"), ("centimeters", "#287389", "Depth residual"),
                                    ("centimeters_same_depth_mix", "#328d74", "Depth residual, matched depth mix"),
                                    ("near_only", "#a35c3d", "Nearest predicted depth")):
            choices = [r for r in scores["equal_output"] if (r["cohort"], r["pool"], r["method"]) ==
                       (cohort, "real_window", method)]
            axis.plot([100*r["budget_fraction"] for r in choices], [100*r[good]/r["outputs"] for r in choices], "o-", color=color, label=name)
        axis.set(title="TrainQ left strip" if cohort == "trainQ" else "2021 left strip, quarter scale", xlabel="Share of original output count (%)",
                 ylabel="Within 5 cm / all outputs (%)", xticks=[25, 50, 75, 100])
        axis.grid(alpha=.19)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "equal-output-stereo.png", dpi=154)
    plt.close(fig)


def main():
    stages = document(SPEC)["stereo-metric-review"]
    metric = BASE / f"stereo-metric-{stages['metric_attempt']:03d}"
    resolution = BASE / f"stereo-metric-resolution-{stages['resolution_attempt']:03d}"
    metric_cfg = document(metric / "source_snapshot/stereo_metric_spec.json")["stereo-metric"]
    res_cfg = document(resolution / "source_snapshot/stereo_metric_resolution_spec.json")["stereo-metric-resolution"]
    assert res_cfg["metric_attempt"] == stages["metric_attempt"]
    border = BASE / f"stereo-border-{metric_cfg['border_attempt']:03d}"
    column = BASE / f"stereo-border-control-{metric_cfg['column_attempt']:03d}"
    scenes = document(border / "result.json")["scenes"]
    names = [metric / f"{name}.csv" for name in ("prior-recovery", "equal-output", "fixed-gates", "geometry-bands", "calibration")]
    bindings = [*names, metric / "selection.npz", resolution / "native-on-reference-grid.npz", resolution / "per-scene.csv",
                metric / "source_snapshot/stereo_metric_spec.json", resolution / "source_snapshot/stereo_metric_resolution_spec.json"]
    for directory in (metric, resolution, border, column):
        bindings.extend((directory / "run.json", directory / "result.json"))
    for row in scenes:
        bindings.extend([border / row["output"], column / row["output"], inputs_for(row)[-1]])
    sources = [Path(sys.modules[key].__file__) for key in ("nyu_residual_verify", "stereo_border_control")]
    with run("stereo-metric-review", Path(__file__), bindings, sources, SPEC) as (folder, _):
        inputs = document(folder / "run.json")["input_sha256"]
        receipt_checks = []
        for directory in (metric, resolution):
            receipt = check_receipt(directory)
            assert all(inputs[key] == value for field in ("input_sha256", "output_sha256") for key, value in receipt[field].items() if key in inputs)
            receipt_checks.append(len(receipt["output_sha256"]))
        verification = check_metric(metric, border, column, scenes, metric_cfg)
        verification["native_resolution_rows"] = check_resolution(resolution, border, scenes)
        mixture, hybrid = coverage_preserving_mix(resolution, border, scenes, res_cfg)
        dev_core.csvout(folder / "coverage-preserving-mix.csv", mixture)
        plots(folder, metric, resolution, metric_cfg, res_cfg)
        dev_core.dump(folder / "result.json", dict(**verification, source_outputs_checked=sum(receipt_checks),
                      exploratory_coverage_preserving_mix=hybrid,
                      stage_receipts=fingerprints([metric / "run.json", resolution / "run.json"])))


if __name__ == "__main__":
    main()
