"""Check why the six observed clear outcomes were initially unknown."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import analyze

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/part3/round14-20261119"
REFERENCE = ROOT / "outputs/part3/round11-20261119/score-006/per_view.csv"
SCORES = ("open_fraction", "first_view_valid_fraction", "through_support_fraction")


def diagnostics(pose_path):
    left_reference = {
        (row["scene"], row["query_id"]): row
        for row in analyze.read_csv(REFERENCE)
        if row["view"] == "left" and row["tolerance_m"] == "0.02"
    }
    unknowns = []
    for row in analyze.read_csv(pose_path):
        if row["tolerance_m"] != "0.02" or row["left_state"] != "unknown":
            continue
        scene, query_id = row["scene"], row["query_id"]
        left = left_reference[(scene, query_id)]
        total, through, missing = (int(left["supported_"+field])
                                   for field in ("rays", "clear_pixels", "invalid_pixels"))
        if not (0 <= through < total and 0 <= missing <= total-through):
            raise ValueError(f"Invalid counts from left-view ledger for {(scene, query_id)}")
        unknowns.append(dict(
            row, left_rays=total, left_through_rays=through, left_missing_rays=missing,
            left_other_rays=total-through-missing,
        ))
    missing_only = [row for row in unknowns if row["left_other_rays"] == 0 and row["left_through_rays"] > 0]
    clear_cases = [row for row in unknowns if row["new_clear"] == "True"]
    comparison = []
    for score in SCORES:
        scene_areas = []
        captured = 0.0
        for scene in sorted({row["scene"] for row in missing_only}):
            group = [row for row in missing_only if row["scene"] == scene]
            area = analyze.auc([row["new_clear"] == "True" for row in group],
                               [float(row[score]) for row in group])
            if area is not None:
                scene_areas.append(area)
            captured += analyze.top_fraction(group, score, "new_clear")["captured"]
        comparison.append(dict(score=score, macro_auc=mean(scene_areas), top10_clear=captured))
    return dict(
        tolerance_m=0.02, left_unknown=len(unknowns), some_through_rest_missing=len(missing_only),
        all_left_rays_missing=sum(row["left_missing_rays"] == row["left_rays"] for row in unknowns),
        other_left_returns=sum(row["left_other_rays"] > 0 for row in unknowns),
        new_clear=len(clear_cases), new_clear_from_some_through_rest_missing=sum(
            row["left_other_rays"] == 0 and row["left_through_rays"] > 0 for row in clear_cases
        ),
        missing_only_comparison=comparison,
        clear_cases=[{field: row[field] for field in (
            "scene", "query_id", "left_rays", "left_through_rays", "left_missing_rays",
            "left_other_rays", "through_support_fraction",
        )} for row in clear_cases],
    )


def plot(synthetic, real, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#54646F", "#087870")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    for score, label, color in zip(
        ("open_fraction", "through_support_fraction"), ("Unoccluded rays", "Projected through-depth"), colors,
        strict=True,
    ):
        ys = [100*mean(row["policy_mean_evidence_fraction"] for row in synthetic
                       if row["goal"] == "clear" and row["score"] == score and row["missing_rate"] == rate)
              for rate in (0, 0.2, 0.4)]
        ax.plot([0, 20, 40], ys, color=color, marker="o", linewidth=2, label=label)
    ax.set(title="Synthetic: choose one viewpoint", xlabel="Random depth dropout (%)",
           ylabel="Measured rays past the box (%)", ylim=(0, 105), xticks=[0, 20, 40])
    ax.legend(loc="lower left", frameon=False, fontsize=9)

    scores = [row for row in real if row["tolerance_m"] == 0.02 and row["goal"] == "clear"]
    values = {row["score"]: row["top10_events_tie_aware"] for row in scores}
    heights = [values[key] for key in SCORES]
    bars = bx.bar(range(3), heights, width=0.55, color=[colors[0], "#8299A1", colors[1]])
    bx.bar_label(bars, [f"{value:.2f}" if value % 1 else str(int(value)) for value in heights], padding=3)
    bx.set(title="Middlebury: prioritize recorded queries", ylabel="New clear results in top 10% per scene",
           ylim=(0, 7), xticks=[0, 1, 2])
    bx.set_xticklabels(["Unoccluded\nrays", "First-view\ndepth coverage", "Projected\nthrough-depth"], fontsize=9)
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(target, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    pose_path = OUTPUT / f"real-{args.attempt:03}/real_per_pose.csv"
    analysis_path = OUTPUT / f"analysis-{args.attempt:03}/analysis.json"
    data = json.loads(analysis_path.read_text(encoding="utf-8"))
    result = diagnostics(pose_path)
    folder = OUTPUT / f"diagnostic-{args.attempt:03}"
    folder.mkdir()
    figure_path = folder / "clearance_comparison.png"
    plot(data["synthetic_summary"], data["real_summary"], figure_path)

    result["source_and_evidence_sha256"] = {}
    for path in (Path(__file__).resolve(), Path(analyze.__file__).resolve(), pose_path, analysis_path,
                 REFERENCE, figure_path):
        with path.open("rb") as stream:
            result["source_and_evidence_sha256"][path.relative_to(ROOT).as_posix()] = file_digest(
                stream, "sha256"
            ).hexdigest()
    (folder / "diagnostic.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("left_unknown", "some_through_rest_missing",
                                                  "new_clear_from_some_through_rest_missing")}))


if __name__ == "__main__":
    main()
