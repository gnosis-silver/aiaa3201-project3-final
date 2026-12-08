"""Compute paired scene results and render the reading study diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import COVERAGES, METRICS, OLD_SCORES, OUTPUT, ROOT, close, csv_rows, dev_core, document, fingerprints, scene_means


def grouped(rows, *fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def weighted(rows, field):
    return fmean(scene_means(rows, field).values())


def scale_summary(rows):
    previous = {(r["condition"], r["id"]): float(r["error"]) for r in rows if r["policy"] == "0.0"}
    output = []
    full = grouped(rows, "condition", "policy")
    sensor = grouped([r for r in rows if r["condition"] == "projected_sensor" and r["available_trials"] == "1"],
                     "condition", "policy")
    for subset, groups in (("all", full), ("sensor_present", sensor)):
        for (condition, policy), samples in groups.items():
            delta = [float(r["error"]) - previous[condition, r["id"]] for r in samples]
            current = dict(cohort=subset, condition=condition, policy=policy, images=len(samples),
                           scenes=len({r["scene"] for r in samples}),
                           **{k: weighted(samples, k) for k in METRICS},
                           more_than_5pp=sum(d > .05 for d in delta), more_than_10pp=sum(d > .10 for d in delta))
            output.append(current)
    return output, full


def deferral_summary(rows):
    groups = grouped(rows, "condition", "coverage_pct", "decision", "rule")
    sensor = grouped([r for r in rows if r["condition"] == "projected_sensor" and r["available_trials"] == "1"],
                     "condition", "coverage_pct", "decision", "rule")
    output = []
    for subset, by_rule in (("all", groups), ("sensor_present", sensor)):
        for (condition, coverage, policy, rule), samples in by_rule.items():
            metrics = {k: weighted(samples, k) for k in ("error", "false_include", "false_exclude")}
            diagnostics = []
            for entry in samples:
                a, d = int(entry["answered"]), int(entry["deferred"])
                wrong, swapped = float(entry["deferred_wrong"]), float(entry["swapped_from_distance"])
                diagnostics.append(dict(scene=entry["scene"], wrong_among_deferred=wrong/d,
                                        retained_error_per_all_pixels=float(entry["error"])*a/(a+d),
                                        answer_locations_changed=swapped/(a+d),
                                        flips_among_deferred=float(entry["deferred_flips"])/d))
            output.append(dict(cohort=subset, condition=condition, coverage_pct=int(coverage), decision=policy, rule=rule,
                               images=len(samples), scenes=len({r["scene"] for r in samples}), **metrics,
                               **{k: weighted(diagnostics, k) for k in diagnostics[0] if k != "scene"}))
    return output, groups


def interval(reference, alternative, metric, rng):
    ref, alt = scene_means(reference, metric), scene_means(alternative, metric)
    assert ref.keys() == alt.keys()
    delta = np.array([alt[k]-ref[k] for k in ref])
    resample = rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1)
    low, high = np.percentile(resample, [2.5, 97.5])
    return dict(mean=delta.mean(), lower_95=low, upper_95=high, scenes=len(delta),
                scene_better=int(np.count_nonzero(delta < -1e-10)), scene_worse=int(np.count_nonzero(delta > 1e-10)))


def contrasts(scales, deferred):
    rng = np.random.default_rng(32011120)
    output = []
    for condition in dict.fromkeys(k[0] for k in scales):
        for a, b in (("0.0", "held_partial"), ("1.0", "held_partial"), ("0.0", "1.0"), ("0.5", "held_partial")):
            for metric in ("error", "AbsRel"):
                output.append(dict(comparison="scale", condition=condition, coverage_pct=100, decision="",
                                   reference=a, alternative=b, metric=metric,
                                   **interval(scales[condition, a], scales[condition, b], metric, rng)))
        for pct in map(str, COVERAGES):
            for decision in ("full", "held_partial"):
                a = deferred[condition, pct, decision, "distance"]
                b = deferred[condition, pct, decision, "flip_first"]
                output.append(dict(comparison="deferral", condition=condition, coverage_pct=int(pct), decision=decision,
                                   reference="distance", alternative="flip_first", metric="error",
                                   **interval(a, b, "error", rng)))
    return output


def examples(scales):
    rows = {policy: {r["id"]: r for r in scales["ideal", policy]} for policy in ("0.0", "1.0", "held_partial")}
    reads = {r["id"]: r for r in csv_rows(OLD_SCORES/"readings.csv") if r["base"] == "existing_calibration"
             and r["policy"] == "median_depth" and r["reading_source"] == "filled" and r["dx"] == r["dy"] == "0"
             and float(r["noise_m"]) == 0.}
    observed = {}
    for i, base in rows["0.0"].items():
        score = {p: float(by_id[i]["error"]) for p, by_id in rows.items()}
        observed[i] = score["0.0"], score["1.0"], score["held_partial"]
    helped = [i for i, (base, full, _) in observed.items() if full - base > .10]
    under = [i for i, (base, full, _) in observed.items() if base - full > .10]
    restored = max(helped, key=lambda i: observed[i][1] - observed[i][2])
    missed = max(under, key=lambda i: observed[i][2] - observed[i][1])
    chosen = {}
    for case, i in (("largest_recovery_from_large_harm", restored), ("largest_lost_gain_from_large_improvement", missed),
                    ("previous_failure", "52"), ("previous_positive_case", "264")):
        read = reads[i]
        chosen[case] = dict(id=int(i), scene=rows["0.0"][i]["scene"], alpha=float(rows["held_partial"][i]["alpha"]),
                            measurement_m=float(read["measurement_m"]), predicted_m=float(read["predicted_m"]),
                            reading_factor=float(read["factor"]), no_read=observed[i][0], full=observed[i][1],
                            held_partial=observed[i][2])
    return chosen


def chart(path, scales, deferrals):
    palette = {"ideal": "#155c83", "combined": "#b05b27", "projected_sensor": "#167d62"}
    labels = {"ideal": "Ideal", "combined": "Noise + misalignment", "projected_sensor": "Projected sensor"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#263745", "text.color": "#263745"})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), layout="constrained")
    for condition, color in palette.items():
        rows = [r for r in scales if r["cohort"] == "all" and r["condition"] == condition]
        fixed = sorted([r for r in rows if r["policy"] != "held_partial"], key=lambda r: float(r["policy"]))
        x = [float(r["policy"]) for r in fixed]
        axes[0].plot(x, [100*r["error"] for r in fixed], marker="o", color=color, label=labels[condition])
        axes[1].plot(x, [r["more_than_10pp"] for r in fixed], marker="o", color=color)
    for ax in axes[:2]:
        ax.set(xticks=[0., .25, .50, .75, 1.], xlabel="Fraction of log-scale correction")
        ax.grid(axis="y", color="#dfebef", linewidth=.8)
    axes[0].set_title("2 m decision error")
    axes[0].set_ylabel("Scene-weighted error (%)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title("Large regressions")
    axes[1].set_ylabel("Images with >10 pp more error")
    items = [r for r in deferrals if r["condition"] == "ideal" and r["decision"] == "held_partial"]
    full = next(r for r in scales if r["cohort"] == "all" and r["condition"] == "ideal" and r["policy"] == "held_partial")
    for rule, label, marker in (("distance", "Closest to 2 m", "o"), ("flip_first", "Changed by reading first", "s")):
        line = sorted([r for r in items if r["rule"] == rule], key=lambda r: r["coverage_pct"])
        axes[2].plot([r["coverage_pct"] for r in line]+[100], [100*r["error"] for r in line]+[100*full["error"]],
                     marker=marker, label=label)
    axes[2].set(title="Deferral after partial correction", xlabel="Answered pixels (%)", xticks=[90,95,100],
                ylabel="Error among answered (%)")
    axes[2].grid(axis="y", color="#dfebef", linewidth=.8)
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--score-attempt", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.score_attempt) < 1:
        parser.error("attempt numbers must be positive")
    score = OUTPUT/f"score-{args.score_attempt:03}"
    record = document(score/"run.json")
    assert record["status"] == "completed"
    receipt = fingerprints([ROOT/f for f in record["output_sha256"]])
    assert receipt == record["output_sha256"]
    dest = OUTPUT/f"analysis-{args.attempt:03}"
    dest.mkdir()
    scales, by_scale = scale_summary(csv_rows(score/"per_image_scale.csv"))
    deferrals, by_rule = deferral_summary(csv_rows(score/"per_image_deferral.csv"))
    selected = document(score/"result.json")["selected_by_fold"]
    dev_core.csvout(dest/"scale_summary.csv", scales)
    dev_core.csvout(dest/"deferral_summary.csv", deferrals)
    dev_core.csvout(dest/"paired_intervals.csv", contrasts(by_scale, by_rule))
    dev_core.dump(dest/"examples.json", examples(by_scale))
    chart(dest/"scale_and_coverage.png", scales, deferrals)
    source_path = Path(__file__).resolve()
    source = fingerprints([source_path, source_path.with_name("experiment.py")])
    dev_core.dump(dest/"result.json", dict(status="completed", selected_by_fold=selected,
                  scale_groups=len(scales), deferral_groups=len(deferrals),
                  input_sha256={**receipt, **fingerprints([score/"run.json", OLD_SCORES/"readings.csv"])},
                  source_sha256=source, output_sha256=fingerprints(sorted(dest.iterdir()))))
    print(f"Summarized {len(scales)} scale groups and {len(deferrals)} deferral groups.")


if __name__ == "__main__":
    main()
