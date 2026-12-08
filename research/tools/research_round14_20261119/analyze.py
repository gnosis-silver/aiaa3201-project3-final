"""Summarize task-specific scores and leave-one-physical-scene-out diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIELDS_BY_GOAL = {
    "clear": ("open_fraction", "through_support_fraction"),
    "collision": ("open_fraction", "released_fraction", "released_edge_fraction"),
}
REAL_FIELDS_BY_GOAL = {
    "clear": (*FIELDS_BY_GOAL["clear"], "first_view_valid_fraction"),
    "collision": FIELDS_BY_GOAL["collision"],
}
GOAL_FIELD = {"clear": "new_clear", "collision": "new_collision"}
SUCCESS_STATE = {"clear": "clear", "collision": "hit"}


def read_csv(path: Path):
    import csv
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def is_true(value) -> bool:
    return value is True or value == "True" or value == 1


def auc(labels: list[bool], scores: list[float]):
    positives = [score for label, score in zip(labels, scores, strict=True) if label]
    negatives = [score for label, score in zip(labels, scores, strict=True) if not label]
    if not positives or not negatives:
        return None
    wins = sum(1.0 if pos > neg else .5 if pos == neg else 0.0
               for pos in positives for neg in negatives)
    return wins/(len(positives)*len(negatives))


def top_fraction(rows: list[dict], score_field: str, event_field: str, fraction: float = .10):
    ranked = sorted(rows, key=lambda row:(-float(row[score_field]), int(row["query_id"])
                                           if "query_id" in row else row["candidate"]))
    count = max(1, math.ceil(len(ranked)*fraction)) if ranked else 0
    cutoff = float(ranked[count-1][score_field]) if ranked else None
    higher = [row for row in ranked if float(row[score_field]) > cutoff] if ranked else []
    tied = [row for row in ranked if float(row[score_field]) == cutoff] if ranked else []
    tie_weight = (count-len(higher))/len(tied) if tied else 0.0
    captured = sum(is_true(row[event_field]) for row in higher) + tie_weight*sum(
        is_true(row[event_field]) for row in tied
    )
    return dict(count=count, cutoff=cutoff, tied=len(tied), captured=captured)


def rank_correlation(scores, evidence):
    if len(scores) < 2 or len(set(scores)) == 1 or len(set(evidence)) == 1:
        return None
    return float(spearmanr(scores, evidence).statistic)


def synthetic_analysis(folder: Path):
    states = read_csv(folder / "candidate_states.csv")
    policies = read_csv(folder / "policy_outcomes.csv")
    grouped_states = defaultdict(list)
    for row in states:
        key = (row["condition"], row["pattern"], row["replicate"], row["occupied"])
        grouped_states[key].append(row)

    conditions = sorted({(row["condition"], float(row["missing_rate"])) for row in states},
                        key=lambda item:(item[1], item[0]))
    by_condition = []
    for condition, missing_rate in conditions:
        for goal in ("clear", "collision"):
            occupied = goal == "collision"
            event_field = "state"
            target_state = SUCCESS_STATE[goal]
            for score_field in FIELDS_BY_GOAL[goal]:
                group_aucs = []
                intact_aucs = []
                coverage_correlations = []
                top_success = 0.0
                top_count = 0
                top_rows = 0
                for (row_condition, pattern, replicate, row_occupied), case_rows in grouped_states.items():
                    if row_condition != condition or row_occupied != str(occupied):
                        continue
                    labels = [row[event_field] == target_state for row in case_rows]
                    scores = [float(row[score_field]) for row in case_rows]
                    value = auc(labels, scores)
                    if value is not None:
                        group_aucs.append(value)
                    intact_auc = auc([row["target_complete_state"] == target_state for row in case_rows], scores)
                    if intact_auc is not None:
                        intact_aucs.append(intact_auc)
                    pixel_field = "clear_pixels" if goal == "clear" else "hit_pixels"
                    coverage = [int(row[pixel_field])/int(row["query_rays"]) for row in case_rows]
                    correlation = rank_correlation(scores, coverage)
                    if correlation is not None:
                        coverage_correlations.append(correlation)
                    # State labels are task-specific and tied to this pair's truth.
                    ranked = sorted(case_rows, key=lambda row:(-float(row[score_field]), row["candidate"]))
                    k = max(1, math.ceil(len(ranked)*.10))
                    cutoff = float(ranked[k-1][score_field])
                    above = [row for row in ranked if float(row[score_field]) > cutoff]
                    tied = [row for row in ranked if float(row[score_field]) == cutoff]
                    tie_weight = (k-len(above))/len(tied) if tied else 0.0
                    top_success += sum(row["state"] == target_state for row in above)
                    top_success += tie_weight*sum(row["state"] == target_state for row in tied)
                    top_count += k
                    top_rows += 1
                policy = [row for row in policies if row["condition"] == condition and row["goal"] == goal]
                policy = [row for row in policy if row["policy"] == score_field]
                fixed = [row for row in policies if row["condition"] == condition and row["goal"] == goal
                         and row["policy"] == "fixed_parallel_0.40"]
                oracle = [row for row in policies if row["condition"] == condition and row["goal"] == goal
                          and row["policy"] == "candidate_oracle"]
                by_condition.append(dict(
                    condition=condition,
                    missing_rate=missing_rate,
                    goal=goal,
                    score=score_field,
                    pair_replicates=len(policy),
                    rankable_pattern_replicates=len(group_aucs),
                    candidate_macro_auc=float(np.mean(group_aucs)) if group_aucs else None,
                    complete_target_macro_auc=float(np.mean(intact_aucs)) if intact_aucs else None,
                    evidence_coverage_macro_spearman=(float(np.mean(coverage_correlations))
                                                      if coverage_correlations else None),
                    top10_candidate_success=top_success,
                    top10_candidate_count=top_count,
                    top10_pair_replicates=top_rows,
                    policy_top1_success=sum(is_true(row["success"]) for row in policy),
                    policy_cases=len(policy),
                    policy_top1_rate=(sum(is_true(row["success"]) for row in policy)/len(policy)
                                      if policy else None),
                    policy_mean_evidence_fraction=(float(np.mean([float(row["target_evidence_fraction"])
                                                                   for row in policy])) if policy else None),
                    policy_false_clear=sum(is_true(row["false_clear"]) for row in policy),
                    fixed_success=sum(is_true(row["success"]) for row in fixed),
                    fixed_cases=len(fixed),
                    fixed_mean_evidence_fraction=(float(np.mean([float(row["target_evidence_fraction"])
                                                                  for row in fixed])) if fixed else None),
                    oracle_success=sum(is_true(row["success"]) for row in oracle),
                    oracle_cases=len(oracle),
                    oracle_mean_evidence_fraction=(float(np.mean([float(row["target_evidence_fraction"])
                                                                   for row in oracle])) if oracle else None),
                    mean_first_valid_fraction=(float(np.mean([float(row["first_view_valid_fraction"])
                                                               for row in policy])) if policy else None),
                    mean_selected_view_valid_fraction=(float(np.mean([float(row["target_view_valid_fraction"])
                                                                      for row in policy])) if policy else None),
                ))
    return by_condition


def real_scene_metrics(rows: list[dict[str, str]]):
    scene_results = []
    summaries = []
    folds = []
    for tolerance in (.02, .05):
        selected = [row for row in rows if float(row["tolerance_m"]) == tolerance and is_true(row["left_unknown"])]
        by_scene = defaultdict(list)
        for row in selected:
            by_scene[row["scene"]].append(row)
        per_scene = []
        for scene in sorted({row["scene"] for row in rows}):
            group = by_scene.get(scene, [])
            for goal in ("clear", "collision"):
                event_field = GOAL_FIELD[goal]
                for score_field in REAL_FIELDS_BY_GOAL[goal]:
                    auc_value = auc([is_true(row[event_field]) for row in group],
                                    [float(row[score_field]) for row in group])
                    top = top_fraction(group, score_field, event_field) if group else dict(
                        count=0, cutoff=None, tied=0, captured=0.0
                    )
                    count = sum(is_true(row[event_field]) for row in group)
                    per_scene.append(dict(
                        tolerance_m=tolerance,
                        scene=scene,
                        goal=goal,
                        score=score_field,
                        left_unknown=len(group),
                        events=count,
                        scene_auc=auc_value,
                        top10_count=top["count"],
                        top10_cutoff=top["cutoff"],
                        top10_ties=top["tied"],
                        top10_events=top["captured"],
                        random_top10_expected=(top["count"]*count/len(group) if group else 0.0),
                        score_mean=float(np.mean([float(row[score_field]) for row in group])) if group else None,
                        evidence_coverage_spearman=rank_correlation(
                            [float(row[score_field]) for row in group],
                            [float(row["right_clear_evidence_fraction"] if goal == "clear" else
                                   row["right_hit_evidence_fraction"]) for row in group],
                        ),
                        first_view_valid_fraction=(float(np.mean([float(row["first_view_valid_fraction"])
                                                                 for row in group])) if group else None),
                    ))
        for goal in ("clear", "collision"):
            event_field = GOAL_FIELD[goal]
            for score_field in REAL_FIELDS_BY_GOAL[goal]:
                applicable = [row for row in per_scene if row["tolerance_m"] == tolerance and
                              row["goal"] == goal and row["score"] == score_field]
                auc_rows = [row for row in applicable if row["scene_auc"] is not None]
                pooled_auc = auc([is_true(row[event_field]) for row in selected],
                                 [float(row[score_field]) for row in selected])
                pair_count = sum(row["events"]*(row["left_unknown"]-row["events"]) for row in auc_rows)
                pair_wins = sum(row["scene_auc"]*row["events"]*(row["left_unknown"]-row["events"])
                                for row in auc_rows)
                top_count = sum(row["top10_count"] for row in applicable)
                top_events = sum(row["top10_events"] for row in applicable)
                random_expected = sum(row["random_top10_expected"] for row in applicable)
                correlations = [row["evidence_coverage_spearman"] for row in applicable
                                if row["evidence_coverage_spearman"] is not None]
                summaries.append(dict(
                    tolerance_m=tolerance,
                    goal=goal,
                    score=score_field,
                    left_unknown=len(selected),
                    events=sum(is_true(row[event_field]) for row in selected),
                    pooled_auc=pooled_auc,
                    scenes_with_auc=len(auc_rows),
                    positive_scenes=sum(row["events"] > 0 for row in applicable),
                    scene_macro_auc=float(np.mean([row["scene_auc"] for row in auc_rows])) if auc_rows else None,
                    scene_pooled_pair_auc=pair_wins/pair_count if pair_count else None,
                    evidence_coverage_macro_spearman=float(np.mean(correlations)) if correlations else None,
                    scenes_with_evidence_coverage_correlation=len(correlations),
                    top10_count=top_count,
                    top10_events_tie_aware=top_events,
                    top10_random_expected=random_expected,
                    top10_lift=top_events/random_expected if random_expected else None,
                ))

        for goal in ("clear", "collision"):
            event_field = GOAL_FIELD[goal]
            goal_scenes = [row for row in per_scene if row["goal"] == goal]
            for heldout in sorted({row["scene"] for row in rows}):
                train_scenes = [scene for scene in sorted({row["scene"] for row in rows}) if scene != heldout]
                train_auc = {}
                for score_field in FIELDS_BY_GOAL[goal]:
                    fold_aucs = [row["scene_auc"] for row in goal_scenes
                                 if row["scene"] != heldout and row["score"] == score_field
                                 and row["scene_auc"] is not None]
                    train_auc[score_field] = float(np.mean(fold_aucs)) if fold_aucs else None
                valid = [score for score in FIELDS_BY_GOAL[goal] if train_auc[score] is not None]
                selected_score = max(valid, key=train_auc.__getitem__) if valid else "open_fraction"
                test_rows = by_scene.get(heldout, [])
                test_auc = auc([is_true(row[event_field]) for row in test_rows],
                               [float(row[selected_score]) for row in test_rows])
                top = top_fraction(test_rows, selected_score, event_field)
                events = sum(is_true(row[event_field]) for row in test_rows)
                folds.append(dict(
                    tolerance_m=tolerance,
                    goal=goal,
                    heldout_scene=heldout,
                    train_scenes=len(train_scenes),
                    train_auc_open=train_auc.get("open_fraction"),
                    train_auc_through=train_auc.get("through_support_fraction"),
                    train_auc_release=train_auc.get("released_fraction"),
                    train_auc_edge=train_auc.get("released_edge_fraction"),
                    selected_score=selected_score,
                    heldout_left_unknown=len(test_rows),
                    heldout_events=events,
                    heldout_auc=test_auc,
                    heldout_top10_count=top["count"],
                    heldout_top10_events=top["captured"],
                    heldout_top10_random_expected=(top["count"]*events/len(test_rows) if test_rows else 0.0),
                ))
        scene_results.extend(per_scene)
    return summaries, scene_results, folds


def heldout_summary(folds):
    results = []
    for tolerance in (.02, .05):
        for goal in FIELDS_BY_GOAL:
            group = [row for row in folds if row["tolerance_m"] == tolerance and row["goal"] == goal]
            informative = [row for row in group if row["heldout_auc"] is not None]
            results.append(dict(
                tolerance_m=tolerance, goal=goal, scene_folds=len(group),
                informative_folds=len(informative),
                heldout_macro_auc=float(np.mean([row["heldout_auc"] for row in informative]))
                if informative else None,
                heldout_top10_events=sum(row["heldout_top10_events"] for row in group),
                heldout_top10_random_expected=sum(row["heldout_top10_random_expected"] for row in group),
                formulas_on_informative_folds={row["heldout_scene"]: row["selected_score"]
                                               for row in informative},
            ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = ROOT / f"outputs/part3/round14-20261119/synthetic-{args.attempt:03}"
    real_folder = ROOT / f"outputs/part3/round14-20261119/real-{args.attempt:03}"
    synthetic_run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    real_run = json.loads((real_folder / "run.json").read_text(encoding="utf-8"))
    if synthetic_run["status"] != "completed" or real_run["status"] != "completed":
        raise ValueError("Both scoring stages must complete before analysis")
    analysis_folder = ROOT / f"outputs/part3/round14-20261119/analysis-{args.attempt:03}"
    analysis_folder.mkdir(parents=True)
    analysis_run_path = analysis_folder / "analysis_run.json"
    analysis_run = dict(status="running", stage="analysis", started_utc=datetime.now(timezone.utc).isoformat())
    analysis_run_path.write_text(json.dumps(analysis_run, indent=2) + "\n", encoding="utf-8")
    source = HERE / "analyze.py"
    snapshot = analysis_folder / "source_snapshot" / source.relative_to(ROOT)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, snapshot)

    synthetic_rows = synthetic_analysis(folder)
    real_pose = read_csv(real_folder / "real_per_pose.csv")
    real_summary, real_scene, real_folds = real_scene_metrics(real_pose)
    write_csv(analysis_folder / "synthetic_summary.csv", synthetic_rows)
    write_csv(analysis_folder / "real_summary.csv", real_summary)
    write_csv(analysis_folder / "real_per_scene.csv", real_scene)
    write_csv(analysis_folder / "real_loso.csv", real_folds)

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    inputs = [folder / "candidate_scores.csv", folder / "candidate_states.csv", folder / "policy_outcomes.csv",
              real_folder / "real_per_pose.csv", folder / "run.json", real_folder / "run.json"]
    analysis = dict(
        status="completed",
        synthetic_run=folder.name,
        real_run=real_folder.name,
        synthetic_summary=synthetic_rows,
        real_summary=real_summary,
        real_loso_summary=heldout_summary(real_folds),
        synthetic_input_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in inputs[:3]},
        real_input_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in inputs[3:4]},
        selected_score_precedence=FIELDS_BY_GOAL,
        heldout_policy="11-fold scene-level score-family selection with no fitted numeric parameters",
    )
    analysis_path = analysis_folder / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    products = [analysis_path, analysis_folder / "synthetic_summary.csv", analysis_folder / "real_summary.csv",
                analysis_folder / "real_per_scene.csv", analysis_folder / "real_loso.csv"]
    analysis_run.update(
        status="completed",
        source_sha256={source.relative_to(ROOT).as_posix(): digest(source)},
        input_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        output_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in products},
        ended_utc=datetime.now(timezone.utc).isoformat(),
    )
    analysis_run_path.write_text(json.dumps(analysis_run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "synthetic_rows": len(synthetic_rows),
                      "real_rows": len(real_summary), "scene_folds": len(real_folds)}))


if __name__ == "__main__":
    main()
