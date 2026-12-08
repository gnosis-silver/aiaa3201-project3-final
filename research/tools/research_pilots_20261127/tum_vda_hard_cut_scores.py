"""Rescore the frozen TUM cut experiment on CPU, using held-out sensor positions."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints, run


SPEC = Path(__file__).with_name("tum_vda_hard_cut_spec.json")
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
AXIAL_UNIT = 5000.0
CORE_ARMS = ("continuous", "cross_1", "repeat_first", "fresh_start")
LABELS = {
    "continuous": "Continuous history",
    "cross_1": "Other scene A",
    "cross_2": "Other scene B",
    "repeat_first": "Repeat first new frame",
    "fresh_start": "Start a new window",
    "overlap_first": "First window",
    "overlap_new": "Switch to second window",
    "overlap_blend": "Upstream blend",
}
METRICS = ("shape_mae", "shape_difference", "late_units_mae", "adjacent_change_mae", "old_units_mae")


def inverse_sensor(samples, fit_grid, limits, minimum):
    depth = samples.astype(np.float64) / AXIAL_UNIT
    valid = (depth >= limits[0]) & (depth <= limits[1])
    inverse = np.divide(1., depth, where=valid, out=np.zeros_like(depth))
    have_both = ((valid & fit_grid).sum(axis=1) >= minimum) & ((valid & ~fit_grid).sum(axis=1) >= minimum)
    return inverse, valid & fit_grid, valid & ~fit_grid, have_both


def fit_affine(prediction, reference):
    x = prediction.astype(np.float64)
    center = x - x.mean()
    spread = center @ center
    gain = max(0., float(center @ (reference - reference.mean()) / spread)) if spread > 0 else 0.
    return gain, float(reference.mean() - gain * x.mean())


def calibrated(values, parameters):
    gain, offset = parameters
    return gain * values.astype(np.float64) + offset


def late_fit(arm, reference, fit_mask, observed, start):
    registration = fit_mask[start:] & observed[start:, None]
    assert registration.any()
    return fit_affine(arm[start:][registration], reference[start:][registration])


def score_case(case, data, settings, scoring):
    key = case["case"]
    arms = {arm: data[f"{key}/{arm}"] for arm in case["arms"]}
    if f"{key}/overlap_first" in data:
        arms["overlap_first"] = data[f"{key}/overlap_first"]
        assert np.array_equal(arms["overlap_blend"][4:], arms["overlap_new"][4:])

    grid = data["fit"]
    limits, minimum = settings["sensor_range_m"], scoring["minimum_points_per_split"]
    ref, fit, audit, observed = inverse_sensor(data[f"{key}/reference"], grid, limits, minimum)
    old_ref, old_fit, old_audit, old_observed = inverse_sensor(
        data[f"{key}/donor_reference"], grid, limits, minimum)
    previous = data[f"{key}/previous"]
    known = old_fit[:8] & old_observed[:8, None]
    assert known.any()
    donor_units = fit_affine(previous[:8][known], old_ref[:8][known])
    old_camera = {arm: calibrated(data[f"{key}/{arm}"], donor_units)
                  for arm in ("cross_1", "cross_1_aligned")}
    start = scoring["late_anchor_start"]
    locked = {arm: late_fit(values, ref, fit, observed, start)
              for arm, values in arms.items() if arm != "overlap_first"}
    locked["overlap_first"] = locked.get("overlap_new")
    if "overlap_blend" in arms:
        locked["overlap_blend"] = locked["overlap_new"]
    per_frame_reference = np.zeros_like(ref)
    for age in np.flatnonzero(observed):
        x = arms["continuous"][age]
        per_frame_reference[age] = calibrated(x, fit_affine(x[fit[age]], ref[age][fit[age]]))

    base = {k: case[k] for k in ("clip", "sequence", "size")}
    ledger = []
    for arm, values in arms.items():
        assert np.isfinite(values).all()
        locked_values = calibrated(values, locked[arm])
        ages = range(4) if arm.startswith("overlap_") else range(len(values))
        for age in ages:
            if not observed[age]:
                continue
            valid = audit[age]
            pred = values[age]
            adjusted = calibrated(pred, fit_affine(pred[fit[age]], ref[age][fit[age]]))
            change, old_error = None, None
            if age and observed[age - 1]:
                common = valid & audit[age - 1]
                if common.sum() >= minimum:
                    delta = locked_values[age] - locked_values[age - 1] - (ref[age] - ref[age - 1])
                    change = float(np.abs(delta[common]).mean())
            if arm in old_camera:
                old_error = float(np.abs(old_camera[arm][age, valid] - ref[age, valid]).mean())
            ledger.append(dict(**base, arm=arm, region="new", age=age, points=int(valid.sum()),
                               shape_mae=float(np.abs(adjusted[valid] - ref[age, valid]).mean()),
                               shape_difference=float(np.abs(
                                   adjusted[valid] - per_frame_reference[age, valid]).mean()),
                               late_units_mae=float(np.abs(locked_values[age, valid] - ref[age, valid]).mean()),
                               adjacent_change_mae=change, old_units_mae=old_error))
    past = {"previous": previous[8:], "previous_blended": data[f"{key}/previous_blended"]}
    for arm, values in past.items():
        pred = calibrated(values, donor_units)
        assert len(pred) == 8
        for i in range(8):
            if old_observed[i + 8]:
                valid = old_audit[i + 8]
                if i and old_observed[i + 7]:
                    common = valid & old_audit[i + 7]
                    step = pred[i] - pred[i - 1] - (old_ref[i + 8] - old_ref[i + 7])
                    change = float(np.abs(step[common]).mean()) if common.sum() >= minimum else None
                else:
                    change = None
                error = float(np.abs(pred[i, valid] - old_ref[i + 8, valid]).mean())
                ledger.append(dict(**base, arm=arm, region="old", age=i - 8, points=int(valid.sum()),
                                   shape_mae=None, shape_difference=None, late_units_mae=None,
                                   adjacent_change_mae=change, old_units_mae=error))
    return ledger


def summarize_group(rows):
    values = {}
    for metric in METRICS:
        clips = defaultdict(list)
        for row in rows:
            if row[metric] is not None:
                clips[(row["sequence"], row["clip"])].append(row[metric])
        recordings = defaultdict(list)
        for (sequence, _), scores in clips.items():
            recordings[sequence].append(np.mean(scores))
        values[metric] = float(np.mean([np.mean(scores) for scores in recordings.values()])) if recordings else None
    return dict(frames=len(rows), clips=len({row["clip"] for row in rows}),
                recordings=len({row["sequence"] for row in rows}), **values)


def summary_tables(ledger, fastest):
    by_age, by_period = defaultdict(list), defaultdict(list)
    for row in ledger:
        base = tuple(row[k] for k in ("size", "region", "arm"))
        age = row["age"]
        period = "before" if age < 0 else "early" if age < 4 else "middle" if age < 14 else "late"
        by_age[(*base, age)].append(row)
        by_period[(*base, period, "all")].append(row)
        by_period[(*base, period, row["sequence"])].append(row)
        if row["size"] == 280 and row["clip"] in fastest:
            by_period[(*base, period, "fastest_turn")].append(row)
    curves = [dict(size=size, region=region, arm=arm, age=age, **summarize_group(rows))
              for (size, region, arm, age), rows in sorted(by_age.items())]
    summary = [dict(size=size, region=region, arm=arm, period=period, group=group, **summarize_group(rows))
               for (size, region, arm, period, group), rows in sorted(by_period.items())]
    return curves, summary


def recovery_table(ledger, scoring, ages):
    history = defaultdict(dict)
    for row in ledger:
        if row["arm"] in (*CORE_ARMS[1:], "cross_2"):
            key = tuple(row[k] for k in ("size", "sequence", "clip", "arm"))
            history[key][row["age"]] = row["shape_difference"]
    rows = []
    consecutive = scoring["recovery_consecutive_frames"]
    for (size, sequence, clip, arm), times in sorted(history.items()):
        for limit in scoring["recovery_limits_per_m"]:
            first = next((a for a in range(ages - consecutive + 1)
                          if all(times.get(i, np.inf) <= limit for i in range(a, a + consecutive))), None)
            rows.append(dict(size=size, sequence=sequence, clip=clip, arm=arm, limit=limit,
                             observed_frames=len(times), consecutive=consecutive, first_age=first))
    return rows


def write_scores(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def draw(curves, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {"continuous": "#347285", "cross_1": "#B84B49", "cross_2": "#CF8244",
               "repeat_first": "#5E822F", "fresh_start": "#694D90",
               "overlap_first": "#B84B49", "overlap_new": "#347285", "overlap_blend": "#694D90"}
    figure, plots = plt.subplots(2, 2, figsize=(11.5, 7.4), layout="constrained")
    panels = [
        (plots[0, 0], (*CORE_ARMS, "cross_2"), "shape_mae", "Depth shape on matched target frames"),
        (plots[0, 1], CORE_ARMS, "shape_difference", "Difference from continuous history after affine fit"),
        (plots[1, 0], CORE_ARMS, "adjacent_change_mae", "Error in consecutive inverse-depth changes"),
        (plots[1, 1], ("overlap_first", "overlap_new", "overlap_blend"), "shape_mae",
         "Cut inside the upstream blend"),
    ]
    for axis, arms, metric, title in panels:
        for arm in arms:
            selected = [r for r in curves if r["size"] == 280 and r["region"] == "new"
                        and r["arm"] == arm and r[metric] is not None]
            axis.plot([r["age"] for r in selected], [r[metric] for r in selected],
                      color=palette[arm], label=LABELS[arm], linewidth=1.8,
                      marker="o" if arm.startswith("overlap") else None)
        axis.set(title=title, xlabel="Frame index after cut", ylabel="Inverse-depth MAE (1/m)")
        axis.set_xticks([0, 1, 2, 3] if axis is plots[1, 1] else [0, 4, 8, 12, 16, 21])
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    figure.suptitle("VDA Small on TUM RGB-D   |   280 px, four recordings weighted equally")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main():
    spec = document(SPEC)
    cfg = spec["tum-vda-hard-cut-scores"]
    prediction = PILOTS / f"tum-vda-hard-cut-{cfg['prediction_attempt']:03d}"
    inputs = [prediction / name for name in ("samples.npz", "cases.json", "result.json")]
    receipt_path = prediction / "run.json"
    receipt = document(receipt_path)
    assert receipt["status"] == "completed"
    assert all(receipt["output_sha256"][name] == digest for name, digest in fingerprints(inputs).items())
    cases = document(prediction / "cases.json")
    result = document(prediction / "result.json")
    assert len(cases) == result["cases"] and result["target_frames"] == 22
    fastest = set(result["fastest_turn_clip_by_recording"].values())
    with run("tum-vda-hard-cut-scores", Path(__file__), [receipt_path, *inputs], (), SPEC) as (folder, cfg):
        ledger = []
        with np.load(prediction / "samples.npz", allow_pickle=False) as frozen:
            grid_points = len(frozen["fit"])
            for case in cases:
                ledger.extend(score_case(case, frozen, spec["tum-vda-hard-cut"], cfg))
        curves, summary = summary_tables(ledger, fastest)
        recovery = recovery_table(ledger, cfg, result["target_frames"])
        write_scores(folder / "per-frame.csv", ledger)
        write_scores(folder / "time-curves.csv", curves)
        write_scores(folder / "summary.csv", summary)
        write_scores(folder / "recovery.csv", recovery)
        draw(curves, folder / "vda-hard-cut.png")
        dev_core.dump(folder / "result.json", dict(
            cases=len(cases), frame_scores=len(ledger), time_curves=len(curves), summaries=len(summary),
            recovery_rows=len(recovery), grid_points_per_frame=grid_points,
            fastest_turn_clip_by_recording=result["fastest_turn_clip_by_recording"],
            data_scope="Controlled cuts between recorded TUM shots. The first two cross-shot windows "
                       "are analyzed, with one target clip per recording repeated at 518 px.",
            error_unit="inverse axial metres (1/m)",
        ))


if __name__ == "__main__":
    main()
