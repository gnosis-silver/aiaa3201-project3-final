"""Verify round 14 score runs, paired masks, scene labels, and held-out summaries."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import analyze

ROUND11 = ROOT / "outputs/part3/round11-20261119"
STAGES = ROOT / "outputs/part3/round14-20261119"
CONDITIONS = {"complete": 0.0}
CONDITIONS.update({f"mcar20_r{i}": .20 for i in range(5)})
CONDITIONS.update({f"mcar40_r{i}": .40 for i in range(5)})


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    import csv
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def is_true(value) -> bool:
    return value is True or value == "True" or value == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    output = STAGES
    checks = 0

    def verify(condition: bool, name: str) -> None:
        nonlocal checks
        if not condition:
            raise AssertionError(f"Failed check: {name}")
        checks += 1

    run_folders = {stage: output / f"{stage}-{args.attempt:03}" for stage in ("synthetic", "real")}
    for stage, folder in run_folders.items():
        run = read_json(folder / "run.json")
        verify(run["status"] == "completed", f"{stage} stage completed")
        verify(run["stage"] == stage, f"{stage} stage label")
        for relative, expected in run["source_sha256"].items():
            source = ROOT / relative
            snapshot = folder / "source_snapshot" / relative
            verify(digest(source) == expected, f"{stage} current source {relative}")
            verify(digest(snapshot) == expected, f"{stage} source snapshot {relative}")
        for relative, expected in run["input_sha256"].items():
            verify(digest(ROOT / relative) == expected, f"{stage} input {relative}")
        for relative, expected in run["output_sha256"].items():
            verify(digest(ROOT / relative) == expected, f"{stage} output {relative}")

    synthetic_dir = run_folders["synthetic"]
    real_dir = run_folders["real"]
    score_rows = read_csv(synthetic_dir / "candidate_scores.csv")
    candidate_rows = read_csv(synthetic_dir / "candidate_states.csv")
    policy_rows = read_csv(synthetic_dir / "policy_outcomes.csv")
    verify(len(score_rows) == 2112, "synthetic candidate score rows")
    verify(len(candidate_rows) == 4224, "synthetic candidate state rows")
    verify(len(policy_rows) == 1056, "synthetic selected-policy rows")
    verify(len({row["condition"] for row in score_rows}) == 11, "synthetic dropout conditions")
    verify({float(row["missing_rate"]) for row in score_rows} == {0.0, .2, .4}, "synthetic missing rates")

    score_by_key = {}
    pair_masks = defaultdict(list)
    for row in score_rows:
        key = (row["pattern"], row["condition"], row["candidate"])
        verify(key not in score_by_key, f"unique synthetic score {key}")
        score_by_key[key] = row
        pair_masks[(row["pattern"], row["condition"])].append(row)
        verify(row["first_view_state"] == "unknown", f"first-view unknown {key}")
        verify(row["first_rgb_sha256"] != "" and row["first_depth_sha256"] != "",
               f"first-view hashes present {key}")
        verify(0.0 <= float(row["open_fraction"]) <= 1.0, f"open score range {key}")
        verify(0.0 <= float(row["through_support_fraction"]) <= float(row["open_fraction"]),
               f"through support score range {key}")
        verify(math.isclose(float(row["through_support_fraction"]),
                            int(row["projected_through_rays"])/int(row["target_rays"])),
               f"through support score arithmetic {key}")
        verify(0.0 <= float(row["released_fraction"]) <= float(row["open_fraction"]), f"release score range {key}")
        verify(0.0 <= float(row["released_edge_fraction"]) <= 1.0, f"edge score range {key}")
        verify(0.0 <= float(row["first_view_valid_fraction"]) <= 1.0, f"validity fraction range {key}")
    for key, group in pair_masks.items():
        verify(len(group) == 24, f"24 candidates per first observation {key}")
        verify(len({row["first_rgb_sha256"] for row in group}) == 1, f"shared first RGB {key}")
        verify(len({row["first_depth_sha256"] for row in group}) == 1, f"shared first depth {key}")
        verify(len({row["left_mask_sha256"] for row in group}) == 1, f"shared source mask {key}")
        verify(len({row["target_mask_sha256"] for row in group}) == 1, f"shared target mask {key}")

    states_by_key = {}
    states_by_pair = defaultdict(list)
    for row in candidate_rows:
        key = (row["pattern"], row["condition"], row["occupied"], row["candidate"])
        verify(key not in states_by_key, f"unique candidate state {key}")
        states_by_key[key] = row
        states_by_pair[(row["pattern"], row["condition"], row["occupied"])].append(row)
        verify(is_true(row["hit_block_2x2"]) == (row["state"] == "hit"), f"hit support state {key}")
        verify(0.0 <= float(row["valid_fraction"]) <= 1.0, f"target validity fraction {key}")
        verify(row["state"] in {"hit", "clear", "unknown"}, f"valid state name {key}")
    for key, group in states_by_pair.items():
        verify(len(group) == 24, f"24 candidate states for pair member {key}")

    for row in candidate_rows:
        score = score_by_key[(row["pattern"], row["condition"], row["candidate"])]
        verify(math.isclose(float(row["open_fraction"]), float(score["open_fraction"]), abs_tol=1e-12),
               "state/score open join")
        verify(row["through_support_fraction"] == score["through_support_fraction"],
               "state/score through support join")
        verify(math.isclose(float(row["released_fraction"]), float(score["released_fraction"]), abs_tol=1e-12),
               "state/score release join")
        verify(math.isclose(float(row["released_edge_fraction"]),
                            float(score["released_edge_fraction"]), abs_tol=1e-12), "state/score edge join")
        full_key = (row["pattern"], "complete", row["occupied"], row["candidate"])
        verify(row["target_complete_state"] == states_by_key[full_key]["state"],
               "complete-target comparison")

    policy_keys = set()
    for row in policy_rows:
        key = (row["pattern"], row["condition"], row["goal"], row["policy"])
        verify(key not in policy_keys, f"unique policy result {key}")
        policy_keys.add(key)
        verify(row["goal"] in {"clear", "collision"}, f"policy goal {key}")
        verify(is_true(row["success"]) == (row["state"] == ("clear" if row["goal"] == "clear" else "hit")),
               f"policy success state {key}")
        verify(0.0 <= float(row["target_evidence_fraction"]) <= 1.0, f"policy evidence fraction {key}")
        goal = row["goal"]
        all_scores = pair_masks[(row["pattern"], row["condition"])]
        if row["policy"] not in ("fixed_parallel_0.40", "candidate_oracle"):
            selected = min(all_scores, key=lambda item: (
                -float(item[row["policy"]]), float(item["radius_m"]), float(item["azimuth_deg"])
            ))
            verify(row["selected_candidate"] == selected["candidate"], f"top-scoring candidate {key}")
        if row["policy"] != "fixed_parallel_0.40":
            state = states_by_key[(row["pattern"], row["condition"], str(goal == "collision"),
                                   row["selected_candidate"])]
            verify(state["state"] == row["state"], f"selected candidate state {key}")
            pixels = state["hit_pixels" if goal == "collision" else "clear_pixels"]
            verify(math.isclose(float(row["target_evidence_fraction"]), int(pixels)/int(state["query_rays"])),
                   f"selected candidate measured coverage {key}")
    verify(len(policy_keys) == 1056, "all score/fixed/oracle policy outcomes")

    real_rows = read_csv(real_dir / "real_per_pose.csv")
    verify(len(real_rows) == 1782, "real pose/tolerance rows")
    verify(len({(row["scene"], row["query_id"], row["tolerance_m"]) for row in real_rows}) == 1782,
           "unique real pose/tolerance keys")
    paired_rows = read_csv(ROUND11 / "score-006/paired_views.csv")
    per_view_rows = read_csv(ROUND11 / "score-006/per_view.csv")
    paired = {(row["scene"], row["query_id"], row["tolerance_m"]): row for row in paired_rows}
    per_view = {(row["scene"], row["query_id"], row["tolerance_m"], row["view"]): row
                for row in per_view_rows}
    round13 = ROOT / "outputs/part3/round13-20261119/observed-right-003/per_pose.csv"
    old_scores = {(row["scene"], row["query_id"], row["tolerance_m"]):
                  float(row["predicted_unoccluded_fraction"]) for row in read_csv(round13)}
    for row in real_rows:
        key = (row["scene"], row["query_id"], row["tolerance_m"])
        pair = paired[key]
        left = per_view[(*key, "left")]
        right = per_view[(*key, "right")]
        verify(row["left_state"] == pair["left_state"] == left["supported_state"], f"real left state {key}")
        verify(row["right_state"] == pair["right_state"] == right["supported_state"], f"real right state {key}")
        verify(is_true(row["new_collision"]) == (row["left_state"] == "unknown" and row["right_state"] == "hit"),
               f"real collision label {key}")
        verify(is_true(row["new_clear"]) == (row["left_state"] == "unknown" and row["right_state"] == "clear"),
               f"real clear label {key}")
        for score in ("open_fraction", "released_edge_fraction"):
            verify(0.0 <= float(row[score]) <= 1.0, f"real score range {score}/{key}")
        verify(float(row["open_fraction"]) == old_scores[key], f"round 13 baseline reproduced {key}")
        verify(0.0 <= float(row["through_support_fraction"]) <= float(row["open_fraction"]),
               f"real through support range {key}")
        verify(0.0 <= float(row["released_fraction"]) <= float(row["open_fraction"]), f"real release range {key}")
        for evidence, field in (("clear", "supported_clear_pixels"), ("hit", "supported_hit_pixels")):
            verify(math.isclose(float(row[f"right_{evidence}_evidence_fraction"]),
                                int(right[field])/int(right["supported_rays"])),
                   f"real {evidence} evidence coverage {key}")

    qa_dir = ROOT / "outputs/part2/part2a_nyu/test-frozen-20261114-001"
    official = read_json(qa_dir / "QA.json")
    verify(official["sample_count"] == 654, "654 official test count")
    verify(digest(qa_dir / "FROZEN_PLAN.json") == official["plan_sha256"], "official test plan receipt")
    verify(digest(qa_dir / "RESULTS.json") == official["result_sha256"], "official test result receipt")

    analysis_dir = STAGES / f"analysis-{args.attempt:03}"
    analysis_run = read_json(analysis_dir / "analysis_run.json")
    verify(analysis_run["status"] == "completed", "analysis run completed")
    for relative, expected in analysis_run["source_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis source {relative}")
        verify(digest(analysis_dir / "source_snapshot" / relative) == expected,
               f"analysis source snapshot {relative}")
    for relative, expected in analysis_run["input_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis input {relative}")
    for relative, expected in analysis_run["output_sha256"].items():
        verify(digest(ROOT / relative) == expected, f"analysis output {relative}")

    analysis_doc = read_json(analysis_dir / "analysis.json")
    recomputed_synthetic = analyze.synthetic_analysis(synthetic_dir)
    recomputed_real, recomputed_scenes, recomputed_folds = analyze.real_scene_metrics(real_rows)
    verify(len(analysis_doc["synthetic_summary"]) == len(recomputed_synthetic), "synthetic summary rows")
    verify(len(analysis_doc["real_summary"]) == len(recomputed_real), "real summary rows")
    verify(analysis_doc["synthetic_summary"] == recomputed_synthetic, "synthetic summary recomputed")
    verify(analysis_doc["real_summary"] == recomputed_real, "real summary recomputed")
    verify(analysis_doc["real_loso_summary"] == analyze.heldout_summary(recomputed_folds), "fold summary recomputed")
    verify(analysis_doc["heldout_policy"].startswith("11-fold scene-level"), "held-out policy disclosure")
    for filename, expected_rows in (("real_per_scene.csv", recomputed_scenes), ("real_loso.csv", recomputed_folds)):
        table = read_csv(analysis_dir / filename)
        verify(len(table) == len(expected_rows), f"row count in {filename}")
        for index, (observed, expected) in enumerate(zip(table, expected_rows, strict=True)):
            verify(observed == {key: "" if value is None else str(value) for key, value in expected.items()},
                   f"recomputed {filename} row {index}")

    # Cross-check the published ROC statistics with rank sums, independent of the pairwise scorer.
    from scipy.stats import rankdata
    real_by_scene = defaultdict(list)
    for row in real_rows:
        if is_true(row["left_unknown"]):
            real_by_scene[(row["scene"], float(row["tolerance_m"]))].append(row)
    for record in recomputed_scenes:
        group = real_by_scene[(record["scene"], record["tolerance_m"])]
        positives = [is_true(row[analyze.GOAL_FIELD[record["goal"]]]) for row in group]
        n, p = len(group), sum(positives)
        if 0 < p < n:
            ranks = rankdata([float(row[record["score"]]) for row in group], method="average")
            area = (sum(ranks[positives])-p*(p+1)/2)/(p*(n-p))
            verify(math.isclose(area, record["scene_auc"], abs_tol=1e-14), "rank-sum AUC")
        else:
            verify(record["scene_auc"] is None, "undefined AUC for single-class scene")

    qa = {
        "status": "passed",
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_attempt": args.attempt,
        "checks_passed": checks,
        "synthetic": {
            "scene_pairs": 8,
            "candidate_views": 24,
            "score_rows": len(score_rows),
            "candidate_state_rows": len(candidate_rows),
            "policy_outcome_rows": len(policy_rows),
            "dropout_conditions": sorted(CONDITIONS.items(), key=lambda item:(item[1], item[0])),
        },
        "real": {
            "scenes": 11,
            "poses": 891,
            "rows": len(real_rows),
            "source_scores_use_left_reference_only": True,
            "outcomes_from_round11_ledger": True,
            "scene_level_heldout_folds": len(recomputed_folds),
            "round13_baseline_reproduced": True,
        },
        "official_654_receipt_verified": True,
        "round13_score_table_sha256": digest(round13),
        "analysis_record_sha256": digest(analysis_dir / "analysis_run.json"),
        "synthetic_run_sha256": digest(run_folders["synthetic"] / "run.json"),
        "real_run_sha256": digest(run_folders["real"] / "run.json"),
        "synthetic_output_sha256": read_json(run_folders["synthetic"] / "run.json")["output_sha256"],
        "real_output_sha256": read_json(run_folders["real"] / "run.json")["output_sha256"],
        "analysis_output_sha256": analysis_run["output_sha256"],
    }
    qa_path = STAGES / "DELIVERY_QA.json"
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "checks_passed": checks, "qa": str(qa_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
