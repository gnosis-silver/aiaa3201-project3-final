"""Summarize ranking performance for observed right-camera information gains."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOLERANCES = (0.02, 0.05)


def csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def bool_value(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Invalid boolean {value!r}")


def auc(labels: list[bool], scores: list[float]) -> float | None:
    positives = [score for label, score in zip(labels, scores, strict=True) if label]
    negatives = [score for label, score in zip(labels, scores, strict=True) if not label]
    if not positives or not negatives:
        return None
    concordant = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives for negative in negatives
    )
    return concordant / (len(positives) * len(negatives))


def average_precision_grouped(labels: list[bool], scores: list[float]) -> float | None:
    positives = sum(labels)
    if positives == 0:
        return None
    groups: dict[float, list[bool]] = defaultdict(list)
    for label, score in zip(labels, scores, strict=True):
        groups[score].append(label)
    seen = 0
    true_positives = 0
    accumulated = 0.0
    for score in sorted(groups, reverse=True):
        group = groups[score]
        seen += len(group)
        true_positives += sum(group)
        recall_increment = sum(group) / positives
        accumulated += recall_increment * (true_positives / seen)
    return accumulated


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2.0
        for offset in range(start, stop):
            ranks[order[offset]] = rank
        start = stop
    return ranks


def spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_rank = np.asarray(average_ranks(left), dtype=np.float64)
    right_rank = np.asarray(average_ranks(right), dtype=np.float64)
    if np.ptp(left_rank) == 0.0 or np.ptp(right_rank) == 0.0:
        return None
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def top_fraction(rows: list[dict], fraction: float = 0.10):
    ranked = sorted(rows, key=lambda row: (-float(row["predicted_unoccluded_fraction"]),
                                           int(row["query_id"])))
    count = max(1, math.ceil(len(ranked) * fraction)) if ranked else 0
    cutoff = float(ranked[count - 1]["predicted_unoccluded_fraction"]) if ranked else None
    above = [row for row in ranked if float(row["predicted_unoccluded_fraction"]) > cutoff] if ranked else []
    tied = [row for row in ranked if float(row["predicted_unoccluded_fraction"]) == cutoff] if ranked else []
    tie_weight = (count - len(above)) / len(tied) if tied else 0.0
    weights = {id(row): 1.0 for row in above}
    weights.update({id(row): tie_weight for row in tied})
    selected_events = sum(weights.get(id(row), 0.0) * bool_value(row["left_unknown_right_resolved"])
                          for row in ranked)
    return ranked, count, cutoff, len(tied), weights, selected_events


def summarize(rows: list[dict[str, str]], tolerance: float):
    selected = [row for row in rows if float(row["tolerance_m"]) == tolerance]
    unknown = [row for row in selected if row["left_state"] == "unknown"]
    resolved = [row for row in unknown if bool_value(row["left_unknown_right_resolved"])]
    labels = [bool_value(row["left_unknown_right_resolved"]) for row in unknown]
    scores = [float(row["predicted_unoccluded_fraction"]) for row in unknown]
    by_scene: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in unknown:
        by_scene[row["scene"]].append(row)

    scene_results = []
    ranked_rows = []
    scene_auc_values = []
    stratified_pairs = 0
    stratified_concordance = 0.0
    expected_top_resolutions = 0.0
    top_resolved = 0
    top_count = 0
    for scene in sorted({row["scene"] for row in selected}):
        scene_unknown = by_scene.get(scene, [])
        scene_resolved = [row for row in scene_unknown
                          if bool_value(row["left_unknown_right_resolved"])]
        scene_hits = [row for row in scene_unknown if bool_value(row["new_collision"])]
        scene_clear = [row for row in scene_unknown if bool_value(row["new_clear"])]
        scene_ranked, scene_top_count, scene_cutoff, scene_tie_count, scene_top_weights, scene_top_resolved = \
            top_fraction(scene_unknown)
        scene_auc = auc(
            [bool_value(row["left_unknown_right_resolved"]) for row in scene_unknown],
            [float(row["predicted_unoccluded_fraction"]) for row in scene_unknown],
        )
        if scene_auc is not None:
            positives = [float(row["predicted_unoccluded_fraction"]) for row in scene_unknown
                         if bool_value(row["left_unknown_right_resolved"])]
            negatives = [float(row["predicted_unoccluded_fraction"]) for row in scene_unknown
                         if not bool_value(row["left_unknown_right_resolved"])]
            pair_count = len(positives) * len(negatives)
            stratified_pairs += pair_count
            stratified_concordance += scene_auc * pair_count
            scene_auc_values.append(scene_auc)
        expected_top_resolutions += (scene_top_count * len(scene_resolved) / len(scene_unknown)
                                     if scene_unknown else 0.0)
        top_resolved += scene_top_resolved
        top_count += scene_top_count

        for rank, row in enumerate(scene_ranked, 1):
            ranked_rows.append(dict(
                scene=scene,
                query_id=row["query_id"],
                tolerance_m=row["tolerance_m"],
                within_scene_rank=rank,
                within_scene_unknown_count=len(scene_unknown),
                top_decile_weight=scene_top_weights.get(id(row), 0.0),
                predicted_unoccluded_fraction=row["predicted_unoccluded_fraction"],
                resolved=bool_value(row["left_unknown_right_resolved"]),
                new_collision=bool_value(row["new_collision"]),
                new_clear=bool_value(row["new_clear"]),
            ))
        scene_results.append(dict(
            tolerance_m=tolerance,
            scene=scene,
            left_unknown=len(scene_unknown),
            resolved=len(scene_resolved),
            new_collision=len(scene_hits),
            new_clear=len(scene_clear),
            unresolved=len(scene_unknown) - len(scene_resolved),
            resolved_score_mean=float(np.mean([float(row["predicted_unoccluded_fraction"])
                                               for row in scene_resolved])) if scene_resolved else None,
            unresolved_score_mean=float(np.mean([float(row["predicted_unoccluded_fraction"])
                                                 for row in scene_unknown if row not in scene_resolved]))
            if len(scene_unknown) > len(scene_resolved) else None,
            scene_auc=scene_auc,
            collision_auc=auc(
                [bool_value(row["new_collision"]) for row in scene_unknown],
                [float(row["predicted_unoccluded_fraction"]) for row in scene_unknown],
            ),
            clear_auc=auc(
                [bool_value(row["new_clear"]) for row in scene_unknown],
                [float(row["predicted_unoccluded_fraction"]) for row in scene_unknown],
            ),
            top_decile_count=scene_top_count,
            top_decile_cutoff_score=scene_cutoff,
            top_decile_cutoff_tie_count=scene_tie_count,
            top_decile_resolved_tie_aware=scene_top_resolved,
        ))

    global_ranked, global_top_count, global_cutoff, global_tie_count, global_weights, global_top_resolved = \
        top_fraction(unknown)
    global_auc = auc(labels, scores)
    resolved_scores = [float(row["predicted_unoccluded_fraction"]) for row in resolved]
    unresolved_rows = [row for row in unknown if not bool_value(row["left_unknown_right_resolved"])]
    collision_rows = [row for row in unknown if bool_value(row["new_collision"])]
    clear_rows = [row for row in unknown if bool_value(row["new_clear"])]
    collision_labels = [bool_value(row["new_collision"]) for row in unknown]
    clear_labels = [bool_value(row["new_clear"]) for row in unknown]
    collision_scene_aucs = [row["collision_auc"] for row in scene_results if row["collision_auc"] is not None]
    clear_scene_aucs = [row["clear_auc"] for row in scene_results if row["clear_auc"] is not None]
    summary = dict(
        tolerance_m=tolerance,
        total_queries=len(selected),
        left_unknown=len(unknown),
        added_collision=len(collision_rows),
        added_clear=len(clear_rows),
        resolved=len(resolved),
        still_unknown=len(unknown) - len(resolved),
        resolution_prevalence=len(resolved) / len(unknown) if unknown else None,
        pooled_resolution_auc=global_auc,
        pooled_resolution_average_precision=average_precision_grouped(labels, scores),
        pooled_new_collision_auc=auc(collision_labels, scores),
        pooled_new_clear_auc=auc(clear_labels, scores),
        within_scene_auc_macro=float(np.mean(scene_auc_values)) if scene_auc_values else None,
        within_scene_auc_pooled_pairs=(stratified_concordance / stratified_pairs
                                      if stratified_pairs else None),
        scenes_with_rankable_positive=len(scene_auc_values),
        scenes_with_resolution=len({row["scene"] for row in resolved}),
        within_scene_collision_auc_macro=float(np.mean(collision_scene_aucs)) if collision_scene_aucs else None,
        within_scene_clear_auc_macro=float(np.mean(clear_scene_aucs)) if clear_scene_aucs else None,
        scenes_with_rankable_collision=len(collision_scene_aucs),
        scenes_with_rankable_clear=len(clear_scene_aucs),
        resolved_score_mean=float(np.mean(resolved_scores)) if resolved_scores else None,
        unresolved_score_mean=float(np.mean([float(row["predicted_unoccluded_fraction"])
                                             for row in unresolved_rows])) if unresolved_rows else None,
        collision_score_mean=float(np.mean([float(row["predicted_unoccluded_fraction"])
                                            for row in collision_rows])) if collision_rows else None,
        clear_score_mean=float(np.mean([float(row["predicted_unoccluded_fraction"])
                                        for row in clear_rows])) if clear_rows else None,
        within_scene_top_decile_count=top_count,
        within_scene_top_decile_resolved_tie_aware=top_resolved,
        within_scene_top_decile_expected_random=expected_top_resolutions,
        within_scene_top_decile_lift=(top_resolved / expected_top_resolutions
                                      if expected_top_resolutions else None),
        pooled_top_decile_count=global_top_count,
        pooled_top_decile_resolved_tie_aware=global_top_resolved,
        pooled_top_decile_cutoff_score=global_cutoff,
        pooled_top_decile_cutoff_tie_count=global_tie_count,
        pooled_top_decile_score_min=global_cutoff,
        score_at_one_count=sum(score == 1.0 for score in scores),
        spearman_open_fraction_vs_right_valid_fraction=spearman(
            [float(row["predicted_unoccluded_fraction"]) for row in selected],
            [float(row["right_reference_valid_fraction"]) for row in selected],
        ),
        spearman_open_fraction_vs_right_valid_fraction_left_unknown=spearman(
            scores,
            [float(row["right_reference_valid_fraction"]) for row in unknown],
        ),
        scene_positive_counts={
            scene:sum(bool_value(row["left_unknown_right_resolved"]) for row in values)
            for scene, values in sorted(by_scene.items())
        },
    )
    return summary, scene_results, ranked_rows


def plot_scores(rows: list[dict[str, str]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    selected = [row for row in rows if float(row["tolerance_m"]) == 0.02 and row["left_state"] == "unknown"]
    scenes = sorted({row["scene"] for row in selected})
    generator = np.random.default_rng(320113)
    figure, axis = plt.subplots(figsize=(11.0, 4.6), layout="constrained")
    for index, scene in enumerate(scenes):
        group = [row for row in selected if row["scene"] == scene]
        jitter = generator.uniform(-0.18, 0.18, size=len(group))
        scores = [float(row["predicted_unoccluded_fraction"]) for row in group]
        axis.scatter(index + jitter, scores, s=14, alpha=0.26, color="#68747D",
                     linewidths=0, rasterized=True)
        for row, offset in zip(group, jitter, strict=True):
            score = float(row["predicted_unoccluded_fraction"])
            if bool_value(row["new_collision"]):
                axis.scatter(index + offset, score, marker="x", s=54, linewidths=2,
                             color="#C64A32", zorder=4)
            elif bool_value(row["new_clear"]):
                axis.scatter(index + offset, score, marker="s", s=38, edgecolors="#167D6B",
                             facecolors="none", linewidths=1.7, zorder=4)
    axis.set_xticks(range(len(scenes)), scenes, rotation=30, ha="right")
    axis.set_ylim(-0.04, 1.04)
    axis.set_ylabel("Predicted unoccluded fraction")
    axis.set_title("Observed right-view outcomes at 2 cm tolerance")
    axis.grid(axis="y", color="#DCE1E4", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#68747D", markeredgecolor="none",
               markersize=6, alpha=0.55, label="Left-view unknown"),
        Line2D([0], [0], marker="x", linestyle="", color="#C64A32", markersize=8,
               markeredgewidth=2, label="New collision"),
        Line2D([0], [0], marker="s", linestyle="", markerfacecolor="none", markeredgecolor="#167D6B",
               markersize=7, markeredgewidth=1.7, label="New clear"),
    ], loc="lower right", frameon=False, ncol=3)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = ROOT / f"outputs/part3/round13-20261119/observed-right-{args.attempt:03}"
    score_run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if score_run["status"] != "completed":
        raise ValueError("Score run is not complete")

    analysis_run_path = folder / "analysis_run.json"
    analysis_run = dict(status="running", stage="analysis", started_utc=datetime.now(timezone.utc).isoformat(),
                        source_sha256={}, input_sha256={}, output_sha256={})
    analysis_run_path.write_text(json.dumps(analysis_run, indent=2) + "\n", encoding="utf-8")
    source = HERE / "analyze.py"
    snapshot = folder / "source_snapshot" / source.relative_to(ROOT)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, snapshot)

    rows = csv_rows(folder / "per_pose.csv")
    summaries = []
    scene_results = []
    ranked_rows = []
    for tolerance in TOLERANCES:
        summary, per_scene, ranks = summarize(rows, tolerance)
        summaries.append(summary)
        scene_results.extend(per_scene)
        ranked_rows.extend(ranks)

    import hashlib

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    input_path = folder / "per_pose.csv"
    analysis = dict(
        status="completed",
        selected_run=folder.name,
        input_sha256={input_path.relative_to(ROOT).as_posix(): digest(input_path)},
        protocol_tolerances=list(TOLERANCES),
        summaries=summaries,
    )
    per_scene_path = folder / "per_scene.csv"
    ranked_path = folder / "ranked_unknown.csv"
    plot_path = folder / "score_vs_outcome.png"
    import csv

    for path, values in ((per_scene_path, scene_results), (ranked_path, ranked_rows)):
        if not values:
            continue
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    plot_scores(rows, plot_path)
    analysis_path = folder / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_hash = digest(source)
    analysis_run.update(
        status="completed",
        source_sha256={source.relative_to(ROOT).as_posix(): source_hash},
        input_sha256={input_path.relative_to(ROOT).as_posix(): digest(input_path)},
        output_sha256={path.relative_to(ROOT).as_posix(): digest(path)
                       for path in (analysis_path, per_scene_path, ranked_path, plot_path)},
        ended_utc=datetime.now(timezone.utc).isoformat(),
    )
    analysis_run_path.write_text(json.dumps(analysis_run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "summaries": summaries}, ensure_ascii=False))


if __name__ == "__main__":
    main()
