"""Verify the stereo receipts, independently recount masks, and audit value changes."""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from run import OUTPUT, ROOT, dev_core
from protocol import document, fingerprints
from stereo_audit import load_arrays, load_reference, read_table
from stereo_experiment import family, usable
from stereo_inputs import CONFIRMED_PRECISION, FIXED, GRIDS, HISTORICAL_AUDIT, TOLERANCE

INPUTS = OUTPUT/"stereo-inputs-002"
AUDIT = OUTPUT/"stereo-audit-002"
SHA = dev_core.legacy.sha


def verify_receipts():
    runs, verified = {}, {}
    for marker in sorted(OUTPUT.glob("*/run.json")):
        run = marker.parent
        receipt = document(marker)
        runs[run.name] = receipt["status"]
        assert receipt["status"] in ("completed", "failed")
        for name, digest in receipt["source_sha256"].items():
            assert SHA(run/"source_snapshot"/name) == digest, (run, name)
        if receipt["status"] == "completed":
            result = document(run/"result.json")
            for name, digest in {**result.get("input_sha256", {}), **result.get("array_sha256", {})}.items():
                if name not in verified:
                    verified[name] = SHA(ROOT/name)
                assert verified[name] == digest, name
    assert runs[INPUTS.name] == runs[AUDIT.name] == "completed"
    assert SHA((OUTPUT/"stereo-inputs-002")/"source_snapshot/tools/research_round5_20261118/PROTOCOL.md") == SHA(
        OUTPUT/"stereo-audit-001/source_snapshot/tools/research_round5_20261118/PROTOCOL.md")
    formal = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    old = document(formal/"QA.json")
    assert old["sample_count"] == 654 and old["status"] == "passed"
    assert SHA(formal/"FROZEN_PLAN.json") == old["plan_sha256"]
    assert SHA(formal/"RESULTS.json") == old["result_sha256"]
    return runs, len(verified)


def verify_training():
    table = read_table(AUDIT/"training_counts.csv")
    choices = {}
    families = {row["family"] for row in table}
    for record in document(AUDIT/"held_family_margins.json"):
        held, matcher = record["held_family"], record["matcher"]
        training = families-{held}
        assert training == set(record["training_families"]) and len(training) == 11
        assert [row["margin"] for row in record["grid"]] == list(GRIDS[matcher])
        eligible = []
        for row in record["grid"]:
            cohort = [x for x in table if x["family"] in training and x["matcher"] == matcher
                      and float(x["margin"]) == row["margin"]]
            buckets = defaultdict(list)
            for x in cohort:
                buckets[x["family"]].append([int(x[k]) for k in ("accepted", "correct", "total")])
            values = np.asarray([np.sum(a, axis=0) for a in buckets.values()])
            assert len(values) == 11
            a, c, n = values.T
            use = a > 0
            precision = float(np.mean(c[use]/a[use])) if use.any() else None
            coverage = float(np.mean(a/n))
            assert row["supporting_families"] == use.sum()
            assert precision == row["precision"] or abs(precision-row["precision"]) < 1e-12
            assert abs(coverage-row["coverage"]) < 1e-12
            if use.sum() >= 6 and precision >= CONFIRMED_PRECISION:
                eligible.append((coverage, -row["margin"]))
        selected = record["selected"]
        assert bool(selected) == bool(eligible)
        if selected:
            assert selected["margin"] == -max(eligible)[1]
        choices[held, matcher] = selected["margin"] if selected else np.inf
    assert len(choices) == 24
    return choices


def verify_summary(rows, result):
    observations = defaultdict(list)
    for row in rows:
        observations[row["method"], row["family"]].append(row)
    for method, published in result["by_family"].items():
        means = {}
        for key in ("mae", "bad3", "delta_mae"):
            group = {f: float(np.mean([float(a[key]) for a in rr]))
                     for (m, f), rr in observations.items() if m == method}
            assert len(group) == 12
            assert abs(np.mean(list(group.values()))-published[key]) < 1e-10
            means[key] = group
        delta = means["delta_mae"]
        assert all(abs(published["family_delta"][f]-value) < 1e-10 for f, value in delta.items())
        assert published["improved_families"] == sum(d < -1e-6 for d in delta.values())
        assert published["worse_families"] == sum(d > 1e-6 for d in delta.values())


def add_change_group(rows, scene, stratum, region, changed, close, current, raw, restricted):
    for outcome, agrees in (("within_1.5px", close), ("beyond_1.5px", ~close)):
        selected = region & changed & agrees
        baseline, direct, selected_old = (err[selected] for err in (current, raw, restricted))
        record = dict(scene=scene, family=family(scene), region=stratum, match_accuracy=outcome,
                      n=int(selected.sum()), current_abs_error=float(baseline.sum()),
                      direct_abs_error=float(direct.sum()), restricted_abs_error=float(selected_old.sum()),
                      direct_new_bad3=int(np.count_nonzero((direct > 3) & (baseline <= 3))),
                      restricted_new_bad3=int(np.count_nonzero((selected_old > 3) & (baseline <= 3))))
        rows.append(record)


def verify_pixels(choices):
    rows = read_table(AUDIT/"per_scene_methods.csv")
    stats = {(r["scene"], r["method"]): r for r in rows}
    tally = {(r["scene"], r["matcher"], r["policy"], r["region"]): r
             for r in read_table(AUDIT/"per_scene_evidence.csv")}
    exact = read_table(AUDIT/"changed_pixel_controls.csv")
    components = read_table(AUDIT/"per_component.csv")
    published = document(AUDIT/"result.json")
    legacy = {r["scene"]: r for r in document(HISTORICAL_AUDIT/"result.json")["evidence"]}
    verify_summary(rows, published)
    assert len(components) == published["component_count"] == 4356
    assert len(exact) == 60 and len(tally) == 240
    decomposition = []
    for file in sorted((INPUTS/"arrays").glob("*.npz")):
        scene = file.stem
        a = load_arrays(file)
        gt, label = load_reference(scene)
        hole = ~np.isfinite(a["initial"]) | (a["initial"] <= 0)
        all_holes = hole & np.isfinite(gt) & (gt > 0)
        pos = np.arange(gt.shape[1])[None, :]-gt
        boundary = (pos < 0) | (pos > gt.shape[1]-1)
        masks = {"all": all_holes, "outside_right": all_holes & boundary,
                 "in_frame_not_shared": all_holes & ~boundary & (label != 255),
                 "shared": all_holes & ~boundary & (label == 255)}
        assert sum(int(m.sum()) for k, m in masks.items() if k != "all") == int(all_holes.sum())
        assert sum(int(r["pixels"]) for r in components if r["scene"] == scene) == legacy[scene]["holes"]
        fill_base = a["current"]
        current = abs(fill_base.astype(np.float64)-gt)
        for matcher in FIXED:
            match = a[f"{matcher}_match"]
            raw = abs(match.astype(np.float64)-gt)
            close = raw <= TOLERANCE
            for policy, margin in (("fixed", FIXED[matcher]), ("held_family", choices[family(scene), matcher])):
                accept = hole & (a[f"{matcher}_strength"] >= margin)
                for name, mask in masks.items():
                    saved = tally[scene, matcher, policy, name]
                    assert int(saved["reference_pixels"]) == mask.sum()
                    assert int(saved["accepted"]) == np.count_nonzero(accept & mask)
                    assert int(saved["accepted_correct"]) == np.count_nonzero(accept & close & mask)
                if matcher == "difference" and policy == "fixed":
                    assert int(tally[scene, matcher, policy, "all"]["accepted"]) == legacy[scene]["right_supported"]
                distances = [abs(a[k]-match) for k in ("current", "simple", "residual")]
                use_simple = (distances[1] < distances[0]) & (distances[1] <= distances[2])
                use_residual = (distances[2] < distances[0]) & (distances[2] < distances[1])
                predicted = np.where(use_simple, a["simple"], np.where(use_residual, a["residual"], fill_base))
                apply = accept & (match > 0) & (distances[0] > TOLERANCE)
                switched = apply & (predicted != fill_base)
                alternatives = {"restricted": np.where(switched, predicted, fill_base),
                                "direct_same_sites": np.where(switched, match, fill_base),
                                "direct": np.where(apply, match, fill_base)}
                for name, estimate in alternatives.items():
                    row = stats[scene, f"{name}_{matcher}_{policy}"]
                    err = abs(estimate.astype(np.float64)-gt)
                    assert np.array_equal(estimate[~hole], a["initial"][~hole])
                    assert usable(estimate, {"doffs": 0.}).all()
                    assert int(row["changed"]) == np.count_nonzero(estimate != fill_base)
                    assert abs(np.mean(err[all_holes])-float(row["mae"])) < 1e-9
                    assert np.count_nonzero(all_holes & (err > 3) & (current <= 3)) == int(row["new_bad3"])
                for left, right in (("direct", "matched_photo"), ("restricted", "photo_old_same_sites"),
                                    ("restricted", "photo_old_matched"), ("restricted", "direct_same_sites")):
                    first = stats[scene, f"{left}_{matcher}_{policy}"]
                    second = stats[scene, f"{right}_{matcher}_{policy}"]
                    assert first["changed"] == second["changed"]
                if matcher == "correlation" and policy == "held_family":
                    restricted = abs(alternatives["restricted"].astype(np.float64)-gt)
                    for name, mask in masks.items():
                        add_change_group(decomposition, scene, name, mask, switched, close, current, raw, restricted)
    return published, decomposition


def main():
    global INPUTS, AUDIT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-attempt", type=int, default=2)
    parser.add_argument("--audit-attempt", type=int, default=2)
    args = parser.parse_args()
    if min(args.input_attempt, args.audit_attempt) < 1:
        parser.error("attempt numbers must be positive")
    INPUTS = OUTPUT/f"stereo-inputs-{args.input_attempt:03}"
    AUDIT = OUTPUT/f"stereo-audit-{args.audit_attempt:03}"
    published = args.input_attempt == args.audit_attempt == 2
    runs, input_files = verify_receipts()
    selected = verify_training()
    stereo, decomposition = verify_pixels(selected)
    details = OUTPUT/"same_site_error_breakdown.csv" if published else AUDIT/"same_site_error_breakdown.csv"
    dev_core.csvout(details, decomposition)
    totals = defaultdict(lambda: defaultdict(dict))
    for row in decomposition:
        summary = totals[row["region"]][row["match_accuracy"]]
        for k in ("n", "current_abs_error", "direct_abs_error", "restricted_abs_error", "direct_new_bad3",
                  "restricted_new_bad3"):
            summary[k] = summary.get(k, 0)+row[k]
    artifacts = [path for path in AUDIT.iterdir() if path.is_file()]
    artifacts.extend([details, INPUTS/"result.json", INPUTS/"timing.csv"])
    destination = OUTPUT/"DELIVERY_QA.json" if published else AUDIT/"DELIVERY_QA.json"
    dev_core.dump(destination, dict(
        status="passed", runs=runs, unique_input_hashes_checked=input_files, scenes=stereo["scenes"],
        families=stereo["scene_families"], components=stereo["component_count"],
        reference_holes=stereo["match_evidence"]["difference"]["fixed"]["all"]["reference_pixels"],
        frozen_nyu_654_receipt_verified=True, same_site_error_breakdown=totals,
        published_sha256=fingerprints(sorted(artifacts))))
    print(f"Verified {len(runs)} runs, {stereo['scenes']} scenes, {stereo['component_count']} holes, and {len(selected)} held-family selections.")


if __name__ == "__main__":
    main()
