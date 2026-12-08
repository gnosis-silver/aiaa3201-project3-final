"""Plot mean measurement error alongside large changes in either direction."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import OUTPUT, ROOT, nyu, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    folder = OUTPUT/f"mean-{args.attempt:03}"
    qa_path = OUTPUT/"DELIVERY_QA.json"
    qa = nyu.document(qa_path)
    assert qa["status"] == "passed" and qa["selected_run"] == folder.name
    source = folder/"summary.csv"
    assert nyu.dev_core.legacy.sha(source) == qa["output_sha256"][source.relative_to(ROOT).as_posix()]
    stats = {(row["group"], row["method"]): row for row in read_csv(source)
             if row["reference"] == "raw" and row["axis"] == "all"}
    methods = ("original", "calibrated", "mean_only", "difference_only")
    labels = ("Original", "Full\ncorrection", "Mean\nonly", "Difference\nonly")
    colors = ("#8496A6", "#BC6943", "#13867C", "#586696")
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), layout="constrained")
    for axis, group, title in zip(axes[:2], ("near_planar", "depth_step"),
                                  ("Near-planar pairs", "Across a depth step"), strict=True):
        values = [float(stats[group, method]["length_mae_cm"]) for method in methods]
        bars = axis.bar(range(4), values, color=colors, width=.64)
        axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=3, fontsize=9)
        axis.set(title=title, ylabel="Mean absolute error (cm)", ylim=(0, max(values)*1.22))
        axis.set_xticks(range(4), labels, fontsize=8)

    audit = qa["depth_step_raw_supported_shift_check"]["effect_on_raw_length_error"]
    better = [audit[method]["better_by_5cm"] for method in methods[1:]]
    worse = [audit[method]["worse_by_5cm"] for method in methods[1:]]
    positions = np.arange(3)
    axes[2].bar_label(axes[2].bar(positions-.17, better, .34, color=colors[2], label="Improved"),
                      padding=2, fontsize=9)
    axes[2].bar_label(axes[2].bar(positions+.17, worse, .34, color=colors[1], label="Worsened"),
                      padding=2, fontsize=9)
    axes[2].set(title="Across a step\nError change of 5 cm or more", ylabel="Pairs versus original",
                ylim=(0, 53))
    axes[2].set_xticks(positions, labels[1:], fontsize=8)
    axes[2].legend(frameon=False, loc="upper left", ncols=2, fontsize=8, borderaxespad=.2)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DFE4E8", linewidth=.8)
    result = OUTPUT/f"comparison-{args.attempt:03}.png"
    figure.savefig(result, dpi=185, facecolor="white")
    plt.close(figure)
    nyu.dev_core.dump(OUTPUT/f"comparison-{args.attempt:03}.json", dict(
        source_sha256=nyu.fingerprints([Path(__file__).resolve(), source, qa_path]),
        output_sha256=nyu.fingerprints([result]),
    ))


if __name__ == "__main__":
    main()
