"""Verify saved inputs, vote counts, unchanged observations and target metrics."""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np

from run import FIFTH, OUTPUT, ROOT, SIXTH
from protocol import dev_core, document, fingerprints
from score_votes import reference
from stereo_audit import load_arrays, read_table
from stereo_experiment import DATASET
from transfer import FILLS
from votes import POLICIES, SEEDS

SHA = dev_core.legacy.sha
DEFAULTS = {"assets": 1, "train-predict": 2, "mobile-predict": 4, "train-score": 3, "mobile-score": 3}


def verify_receipts(selected):
    runs, digests = {}, {}
    for file in sorted(OUTPUT.glob("*/run.json")):
        record = document(file)
        runs[file.parent.name] = record["status"]
        assert record["status"] in ("completed", "failed")
        for name, digest in record.get("source_sha256", {}).items():
            assert SHA(file.parent/"source_snapshot"/name) == digest
        if record["status"] == "completed":
            r = document(file.parent/"result.json")
            for key in ("input_sha256", "array_sha256", "assets_sha256"):
                for name, digest in r.get(key, {}).items():
                    if name not in digests:
                        digests[name] = SHA(ROOT/name)
                    assert digests[name] == digest
    assert all(runs[path.name] == "completed" for path in selected.values())
    for name in ("train", "mobile"):
        pred = selected[f"{name}-predict"]
        scored = selected[f"{name}-score"]
        assert document(pred/"run.json")["ended_utc"] <= document(scored/"run.json")["started_utc"]
        assert not any("disp0" in n or "mask0nocc" in n for n in document(pred/"result.json")["input_sha256"])
    for stage in ("train-predict", "mobile-predict", "train-score", "mobile-score"):
        p = selected[stage]
        historical = FIFTH/"stereo-inputs-002/source_snapshot/team_common.py"
        assert SHA(p/"source_snapshot/team_common.py") == SHA(historical)
    old = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    info = document(old/"QA.json")
    assert info["sample_count"] == 654
    assert SHA(old/"FROZEN_PLAN.json") == info["plan_sha256"]
    assert SHA(old/"RESULTS.json") == info["result_sha256"]
    return runs, len(digests)


def verify_scores(cohort, prediction, scores):
    result = document(scores/"result.json")
    rows = read_table(scores/"per_scene.csv")
    lookup = {(r["scene"],r["mode"],r["method"],r["subset"]):r for r in rows}
    vote_lookup = {(r["scene"], r["mode"], r["method"]):r for r in read_table(scores/"vote_counts.csv")}
    totals = defaultdict(int)
    for file in sorted((prediction/"arrays").glob("*.npz")):
        scene = file.stem
        a = load_arrays(file)
        anchors = a["anchors"]
        truth, stable = reference(scene, cohort, anchors.shape)
        holes = a["initial"] <= 0
        finite_holes = holes & np.isfinite(truth) & (truth > 0)
        extended = cv2.dilate(anchors.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        scored = finite_holes & ~extended
        fills = [a[f"fill_{key}"] for key in FILLS]
        gt = truth[scored]
        orig = fills[0][scored]
        start_err = abs(orig.astype(float)-gt)
        total_holes = int(finite_holes.sum())
        totals["labelled_holes"] += total_holes
        totals["outside_vote_windows"] += len(gt)
        totals["original_labelled_votes"] += int(np.count_nonzero(anchors & finite_holes))
        totals["scene_count"] += 1
        assert np.all(~anchors | holes)
        assert np.array_equal(holes, a["whole_labels"] > 0)
        assert all(np.isfinite(f).all() and np.all(f > 0) and np.array_equal(f[~holes], a["initial"][~holes])
                   for f in fills)
        if cohort == "train":
            published = load_arrays(SIXTH/"predict-001/arrays"/file.name)
            assert np.array_equal(published["anchors"], a["anchors"])
            assert np.array_equal(published["pointwise"], a["pointwise"])
        for mode in ("whole","surface"):
            region = a[f"{mode}_labels"]
            supports = dict(zip(POLICIES, a[f"{mode}_supports"], strict=True))
            choices = dict(zip(POLICIES, a[f"{mode}_choices"], strict=True))
            group_count = lambda mask: np.bincount(region[mask], minlength=int(region.max())+1)
            expected_joint = group_count(supports["window"])
            expected_six = group_count(supports["spaced6"])
            assert np.array_equal(supports["original"], anchors)
            assert np.array_equal(supports["window"], a["window_agree"])
            assert set(np.unique(expected_six)) <= {0, 6}
            assert np.array_equal(group_count(supports["top6"]), expected_six)
            for i in range(len(SEEDS)):
                assert np.array_equal(group_count(supports[f"window_random_{i}"]), expected_joint)
                assert np.array_equal(group_count(supports[f"random6_{i}"]), expected_six)
            for method, votes in supports.items():
                assert np.all(~votes | anchors)
                decisions = choices[method]
                assert np.array_equal(decisions[anchors], a["pointwise"][anchors])
                assert not np.any(decisions[~holes])
                r = vote_lookup[scene, mode, method]
                assert int(r["votes"]) == int(votes.sum())
                assert int(r["labelled_votes"]) == int((votes & finite_holes).sum())
                assert int(r["correct_votes"]) == int((votes & finite_holes & (abs(a["match"]-truth) <= 1.5)).sum())
                output = np.choose(decisions[scored], [f[scored] for f in fills])
                error = abs(output.astype(float)-gt)
                row = lookup[scene, mode, method, "outside_11"]
                assert int(row["pixels"]) == len(gt)
                if len(gt):
                    assert abs(float(row["mae"])-np.mean(error)) < 1e-10
                    assert int(row["edited"]) == np.count_nonzero(output!=orig)
                    assert int(row["new_bad3"]) == np.count_nonzero((error > 3) & (start_err <= 3))
            if cohort == "train":
                assert np.array_equal(choices["original"], published[mode])
            if stable is not None:
                assert int(lookup[scene,mode,"current","outside_11_stable_reference"]["pixels"]) == int((scored&stable).sum())
    for mode, subsets in result["by_scope"].items():
        for subset, methods in subsets.items():
            for name, values in methods.items():
                groups = defaultdict(list)
                for r in rows:
                    if (r["mode"], r["subset"], r["method"]) == (mode, subset, name) and int(r["pixels"]):
                        groups[r["family"]].append(float(r["mae"]))
                assert len(groups) == values["families"]
                assert abs(np.mean([np.mean(v) for v in groups.values()])-values["mae"]) < 1e-10
    pair_table = read_table(scores/"pair_errors.csv")
    for mode, totals_by_mode in result["matched_pairs"].items():
        kept = [r for r in pair_table if r["mode"] == mode]
        assert len(kept) == totals_by_mode["components"]
        for key in ("compared", "first_wrong", "near_both_wrong", "far_both_wrong"):
            assert sum(int(r[key]) for r in kept) == totals_by_mode[key]
    if cohort == "train":
        assert totals["scene_count"] == 15 and totals["labelled_holes"] == 1092449
        t = document(scores/"pipes_271.json")
        assert t["original_votes"] == 7 and t["joint_votes"] == 4
    else:
        assert totals["scene_count"] == 11
        assert result["mismatched_calibration_dimensions"] == ["ladder1"]
        ex = document(scores/"traproom_58.json")
        assert ex["labelled_votes"] == ex["correct_votes"] == 9
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for stage, index in DEFAULTS.items():
        parser.add_argument(f"--{stage}-attempt", type=int, default=index)
    args = parser.parse_args()
    chosen = {stage:OUTPUT/f"{stage}-{getattr(args,stage.replace('-','_')+'_attempt'):03}" for stage in DEFAULTS}
    runs, checks = verify_receipts(chosen)
    cohorts = {name:verify_scores(name, chosen[f"{name}-predict"], chosen[f"{name}-score"]) for name in ("train","mobile")}
    artifacts = [p for directory in chosen.values() for p in directory.iterdir() if p.is_file()]
    original = all(chosen[k].name == f"{k}-{v:03}" for k,v in DEFAULTS.items())
    destination = OUTPUT if original else chosen["mobile-score"]
    dev_core.dump(destination/"DELIVERY_QA.json", dict(status="passed", runs=runs,
                  selected_runs={k:p.name for k,p in chosen.items()}, checksummed_inputs=checks,
                  cohorts=cohorts, frozen_nyu_654_receipt_verified=True,
                  published_sha256=fingerprints(sorted(artifacts))))
    print(f"Verified {len(runs)} run records and {sum(r['scene_count'] for r in cohorts.values())} stereo pairs.")


if __name__ == "__main__":
    main()

