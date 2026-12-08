"""Summarize paired length errors and render two sensor-supported counterexamples."""
from __future__ import annotations

import numpy as np

from experiment import CLASSES, nyu

TYPES = {"near_planar": "Near-planar", "depth_step": "Across a depth step"}


def summarize(rows):
    columns = {}
    for key in ("id", "group", "sensor_support"):
        columns[key] = np.array([row[key] for row in rows])
    for source in ("reference", "sensor"):
        names = [f"{source}_{end}" for end in ("a", "b")]
        names.append(f"{source}_length_m")
        for method in ("original", "calibrated"):
            names.extend((f"{method}_a", f"{method}_b"))
            names.extend(f"{source}_{method}_{key}_m"
                         for key in ("signed_error", "endpoint_a", "endpoint_b", "common", "differential"))
        for key in names:
            columns[key] = np.array([row.get(key, np.nan) for row in rows], dtype=np.float64)

    summaries, diagnostics, reversals = [], [], {}
    examples = {}
    for source in ("reference", "sensor"):
        length = columns[f"{source}_length_m"]
        depth = .5*(columns[f"{source}_a"] + columns[f"{source}_b"])
        old_length, new_length = [np.abs(columns[f"{source}_{method}_signed_error_m"])
                                  for method in ("original", "calibrated")]
        old_a, old_b, new_a, new_b = [
            np.abs(columns[f"{method}_{end}"]-columns[f"{source}_{end}"])
            for method in ("original", "calibrated") for end in ("a", "b")
        ]
        both = (old_a > new_a+1e-9) & (old_b > new_b+1e-9)
        both_cm = (old_a-new_a >= .01) & (old_b-new_b >= .01)
        worsen = new_length - old_length
        reverse = both & (worsen > 1e-9)
        strict = both_cm & (worsen >= .01)
        reversals[source] = strict
        support = columns["sensor_support"] if source == "sensor" else np.ones(len(rows), dtype=bool)
        cohorts = (("raw_supported", support),) if source == "sensor" else (("all", support),
                                                                  ("raw_supported", columns["sensor_support"]))
        for cohort, can_use in cohorts:
            for name in ("all", *CLASSES):
                members = can_use if name == "all" else can_use & (columns["group"] == name)
                slices = [("all", "all", members)]
                if source == "reference" and cohort == "all":
                    for axis, values, cutoffs, labels in (
                        ("length", length, (.2, .5), ("<0.20", "0.20–0.50", "≥0.50")),
                        ("depth", depth, (2., 3.5), ("<2", "2–3.5", "≥3.5")),
                    ):
                        bins = np.digitize(values, cutoffs)
                        slices.extend((axis, label, members & (bins == index))
                                      for index, label in enumerate(labels))
                for axis, label, keep in slices:
                    n = int(keep.sum())
                    if n == 0:
                        continue
                    # Pairs share endpoints within scenes. Average within scenes before bootstrap.
                    _, ids = np.unique(columns["id"][keep], return_inverse=True)
                    scene_n = np.bincount(ids)
                    delta = np.bincount(ids, weights=worsen[keep])/scene_n
                    interval = None
                    if len(delta) > 1:
                        rng = np.random.default_rng(320115)
                        boot = rng.integers(len(delta), size=(4000, len(delta)))
                        interval = (100*np.quantile(delta[boot].mean(axis=1), [.025, .975])).tolist()
                    summaries.append(dict(
                        source=source, cohort=cohort, group=name, slice_axis=axis, slice_value=label,
                        pairs=n, scenes=len(scene_n),
                        original_depth_mae_cm=50*float(np.mean(old_a[keep]+old_b[keep])),
                        calibrated_depth_mae_cm=50*float(np.mean(new_a[keep]+new_b[keep])),
                        original_length_mae_cm=100*float(np.mean(old_length[keep])),
                        calibrated_length_mae_cm=100*float(np.mean(new_length[keep])),
                        original_length_median_cm=100*float(np.median(old_length[keep])),
                        calibrated_length_median_cm=100*float(np.median(new_length[keep])),
                        original_length_gt_2cm=int((old_length[keep] > .02).sum()),
                        calibrated_length_gt_2cm=int((new_length[keep] > .02).sum()),
                        original_length_gt_5cm=int((old_length[keep] > .05).sum()),
                        calibrated_length_gt_5cm=int((new_length[keep] > .05).sum()),
                        both_endpoints_better=int(both[keep].sum()),
                        both_endpoints_better_by_1cm=int(both_cm[keep].sum()),
                        length_worse_among_both_better=int(reverse[keep].sum()),
                        strict_reversal=int(strict[keep].sum()),
                        scene_equal_length_delta_cm=100*float(delta.mean()),
                        scene_bootstrap_95_low_cm=None if interval is None else interval[0],
                        scene_bootstrap_95_high_cm=None if interval is None else interval[1],
                    ))
        for name in CLASSES:
            members = support & (columns["group"] == name)
            for method in ("original", "calibrated"):
                a, b, mean, differential = [columns[f"{source}_{method}_{key}_m"]
                                             for key in ("endpoint_a", "endpoint_b", "common", "differential")]
                diagnostics.append(dict(
                    source=source, group=name, method=method,
                    pairs=int(members.sum()), opposed_endpoint_contributions=int((a[members]*b[members] < 0).sum()),
                    mean_cancellation_cm=100*float(np.mean(
                        np.abs(a[members])+np.abs(b[members])-np.abs(a[members]+b[members])
                    )),
                    mean_abs_common_contribution_cm=100*float(np.mean(np.abs(mean[members]))),
                    mean_abs_differential_contribution_cm=100*float(np.mean(np.abs(differential[members]))),
                ))

    for name in CLASSES:
        members = columns["group"] == name
        dual = np.flatnonzero(members & reversals["reference"] & reversals["sensor"])
        examples[name] = dict(reference_and_raw_reversals=len(dual),
                              raw_supported_pairs=int((members & columns["sensor_support"]).sum()))
        if len(dual):
            original, calibrated = [np.abs(np.column_stack([
                columns[f"{source}_{method}_signed_error_m"] for source in ("reference", "sensor")
            ])) for method in ("original", "calibrated")]
            # Input order gives a stable tie rule by image then pair ID.
            index = dual[np.argmax((calibrated[dual]-original[dual]).min(axis=1))]
            examples[name]["pair"] = rows[index]
    return summaries, diagnostics, examples


def draw_examples(folder, examples):
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [(name, info["pair"]) for name, info in examples.items() if "pair" in info]
    if not entries:
        return
    fig, axes = plt.subplots(len(entries), 2, squeeze=False, figsize=(9.8, 3.5*len(entries)),
                             layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    with h5py.File(nyu.DATA, "r") as dataset:
        for (name, row), (image_axis, chart_axis) in zip(entries, axes, strict=True):
            rgb = dataset["images"][row["id"]].transpose(2,1,0)
            x = [row["u_a"], row["u_b"]]
            y = [row["v_a"], row["v_b"]]
            image_axis.imshow(rgb)
            image_axis.plot(x, y, color="#FEF7DC", linewidth=2)
            image_axis.scatter(x, y, s=100, c=["#00867A", "#D56635"], edgecolors="white", linewidths=1.5)
            for letter, u, v in zip("AB", x, y, strict=True):
                image_axis.annotate(letter, (u, v), xytext=(0, 13), textcoords="offset points", color="white",
                                    ha="center", weight="bold", bbox=dict(fc="#202830", ec="none", pad=2))
            image_axis.set_title(f"{TYPES[name]} · NYUv2 image {row['id']}")
            image_axis.set_axis_off()
            original = [100*abs(row[f"original_{end}"]-row[f"reference_{end}"]) for end in ("a","b")]
            corrected = [100*abs(row[f"calibrated_{end}"]-row[f"reference_{end}"]) for end in ("a","b")]
            original.append(100*abs(row["reference_original_signed_error_m"]))
            corrected.append(100*abs(row["reference_calibrated_signed_error_m"]))
            positions = np.arange(3)
            one = chart_axis.bar(positions-.18, original, .36, color="#627785", label="Original")
            two = chart_axis.bar(positions+.18, corrected, .36, color="#B95637", label="Calibrated")
            chart_axis.bar_label(one, fmt="%.1f", padding=3, fontsize=9)
            chart_axis.bar_label(two, fmt="%.1f", padding=3, fontsize=9)
            chart_axis.set_xticks(positions, ["Depth at A", "Depth at B", "3D length"])
            chart_axis.set_ylabel("Absolute error (cm)")
            chart_axis.set_ylim(0, 1.28*max(*original, *corrected))
            chart_axis.grid(axis="y", color="#E1E5E8")
            chart_axis.set_axisbelow(True)
            chart_axis.spines[["top","right"]].set_visible(False)
    axes[0,1].legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    fig.savefig(folder/"reversal_examples.png", dpi=170, facecolor="white")
    plt.close(fig)


def write(folder, records):
    summary, terms, examples = summarize(records)
    nyu.dev_core.csvout(folder/"summary.csv", summary)
    nyu.dev_core.csvout(folder/"mechanism.csv", terms)
    nyu.dev_core.dump(folder/"examples.json", examples)
    draw_examples(folder, examples)
    return dict(summary_rows=len(summary), mechanism_rows=len(terms),
                example_count=sum("pair" in entry for entry in examples.values()))
