"""Check frozen prediction receipts and independently rebuild key pixel scores."""
from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np

from run import INPUTS, OUTPUT, ROOT
from protocol import dev_core, document, fingerprints
from stereo_audit import load_arrays, load_reference, read_table
from transfer import FILLS, METHODS, RADIUS

SHA = dev_core.legacy.sha


def check_receipts(primary):
    runs, checked = {}, {}
    previous = document(INPUTS.parent/"DELIVERY_QA.json")
    for marker in sorted(OUTPUT.glob("*/run.json")):
        folder = marker.parent
        receipt = document(marker)
        runs[folder.name] = receipt["status"]
        assert receipt["status"] in ("completed", "failed")
        for file, digest in receipt.get("source_sha256", {}).items():
            assert SHA(folder/"source_snapshot"/file) == digest
        if receipt["status"] == "completed":
            saved = document(folder/"result.json")
            for file, digest in {**saved.get("input_sha256", {}), **saved.get("array_sha256", {})}.items():
                if file not in checked:
                    checked[file] = SHA(ROOT/file)
                assert checked[file] == digest, file
                if file in previous["published_sha256"]:
                    assert checked[file] == previous["published_sha256"][file]
    assert all(runs[folder.name] == "completed" for folder in primary)
    assert not any("mask0nocc" in file or "disp0GT" in file
                   for folder in (primary[0], primary[3]) for file in document(folder/"result.json")["input_sha256"])
    for before, after in ((primary[0], primary[1]), (primary[0], primary[2]), (primary[3], primary[4])):
        assert document(before/"run.json")["ended_utc"] <= document(after/"run.json")["started_utc"]
    old = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    qa = document(old/"QA.json")
    for filename, key in (("FROZEN_PLAN.json", "plan_sha256"), ("RESULTS.json", "result_sha256")):
        assert SHA(old/filename) == qa[key]
    return runs, len(checked)


def close(row, count, estimate, old, y):
    assert int(row["pixels"]) == count
    assert int(row["edited"]) == np.count_nonzero(estimate != old)
    if not count:
        assert not row["mae"]
        return
    err, old_err = abs(estimate.astype(float)-y), abs(old.astype(float)-y)
    assert abs(float(row["mae"])-err.mean()) < 1e-10
    assert abs(float(row["delta_mae"])-(err-old_err).mean()) < 1e-10
    assert int(row["new_bad3"]) == np.count_nonzero((err > 3) & (old_err <= 3))
    assert int(row["fixed_bad3"]) == np.count_nonzero((err <= 3) & (old_err > 3))


def index_rows(path):
    return {(r["scene"], r["subset"], r["method"]): r for r in read_table(path)}


def check_pixel_scores(primary):
    predicted, scored, controlled, proposed, offset_scored = primary
    srows = index_rows(scored/"per_scene.csv")
    crows = index_rows(controlled/"same_site_controls.csv")
    orows = index_rows(offset_scored/"per_scene.csv")
    totals = defaultdict(int)
    for path in sorted((predicted/"arrays").glob("*.npz")):
        scene = path.stem
        cached, a, added = [load_arrays(folder/"arrays"/path.name) for folder in (predicted, INPUTS, proposed)]
        y, mask = load_reference(scene)
        hole = a["initial"] <= 0
        anchors = cached["anchors"]
        truth = hole & np.isfinite(y) & (y > 0)
        assert np.all(~anchors | hole)
        nearby_anchor = cv2.dilate(anchors.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        blind, strict = truth & ~anchors, truth & ~nearby_anchor
        totals["all_holes"] += int(truth.sum())
        totals["unmatched"] += int(blind.sum())
        totals["outside_vote_windows"] += int(strict.sum())
        totals["labelled_votes"] += int(np.count_nonzero(anchors & truth))
        original = a["current"]
        fills = np.stack([a[k] for k in FILLS])
        estimates = {}
        for method in METHODS:
            chosen = cached[method]
            estimates[method] = np.choose(chosen, fills)
            assert np.all(chosen[~hole] == 0)
            assert np.array_equal(estimates[method][~hole], a["initial"][~hole])
            assert np.array_equal(chosen[anchors], cached["pointwise"][anchors])
        whole, surface = estimates["whole"], estimates["surface"]
        assert np.array_equal(estimates["pointwise"][blind], original[blind])
        assert not np.any((cached["near_whole"] != 0) & ~anchors & (cached["distance"] > RADIUS))
        assert not np.any((cached["surface"] != 0) & ~anchors & (cached["surface_distance"] > RADIUS))
        mask_sets = {"all_holes": truth, "unmatched": blind, "outside_vote_windows": strict,
                     "surface_selected_sites": blind & (surface != original),
                     "both_methods_edit": blind & (surface != original) & (whole != original),
                     "both_edit_disagree": blind & (surface != original) & (whole != original) & (surface != whole)}
        for block, target in mask_sets.items():
            for method, estimate in dict(current=original, **estimates).items():
                close(srows[scene, block, method], int(target.sum()), estimate[target], original[target], y[target])
        target = strict & (whole != original)
        for method, estimate in (("current", original), ("whole", whole), ("fixed_simple", fills[1]),
                                 ("fixed_residual", fills[2])):
            close(crows[scene, "outside_vote_windows", method], int(target.sum()),
                  estimate[target], original[target], y[target])
        shift = added["shift"][cached["surface_labels"]]
        sites = added["sites"]
        assert np.all(~sites | (hole & ~anchors & (abs(shift) <= 4) & (cached["surface_distance"] <= RADIUS)))
        result = np.where(sites, original+shift, surface)
        for block, target in (("unmatched", blind), ("offset_sites", sites & blind), ("outside_vote_windows", strict)):
            close(orows[scene, block, "offset"], int(target.sum()), result[target], original[target], y[target])
        totals["offset_sites"] += int(np.count_nonzero(sites & blind))
        totals["scenes"] += 1
        assert mask.shape == y.shape
    assert totals["scenes"] == 15
    assert totals["all_holes"] == 1092449 and totals["labelled_votes"] == 55176
    old = document(scored/"result.json")
    assert len(old["historical_reversals"]) == 4
    for k in ("all_holes", "unmatched", "outside_vote_windows"):
        assert totals[k] == old["by_subset"][k]["current"]["pixels"]
    return dict(totals)


def check_family_means(path, name):
    lookup = defaultdict(list)
    for row in read_table(path/name):
        if int(row["pixels"]):
            lookup[row["subset"], row["method"], row["family"]].append(float(row["mae"]))
    measurements = document(path/"result.json")["by_subset"]
    for subset, rows in measurements.items():
        for method, scores in rows.items():
            groups = [float(np.mean(values)) for (key, variant, _), values in lookup.items()
                      if key == subset and variant == method]
            assert len(groups) == scores["families"]
            assert abs(np.mean(groups)-scores["mae"]) < 1e-12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {"predict": 1, "score": 3, "controls": 3, "offset-predict": 1, "offset-score": 1}
    for stage, index in defaults.items():
        parser.add_argument(f"--{stage}-attempt", type=int, default=index)
    args = parser.parse_args()
    indexes = {stage: getattr(args, stage.replace("-", "_")+"_attempt") for stage in defaults}
    chosen = [OUTPUT/f"{stage}-{index:03}" for stage, index in indexes.items()]
    runs, checked = check_receipts(chosen)
    counts = check_pixel_scores(chosen)
    for folder, name in ((chosen[1], "per_scene.csv"), (chosen[2], "same_site_controls.csv"),
                         (chosen[4], "per_scene.csv")):
        check_family_means(folder, name)
    products = sorted(file for folder in chosen for file in folder.iterdir() if file.is_file())
    destination = OUTPUT if indexes == defaults else chosen[1]
    dev_core.dump(destination/"DELIVERY_QA.json", dict(status="passed", runs=runs,
                  selected_runs=[folder.name for folder in chosen], input_hashes_checked=checked,
                  audited_counts=counts, frozen_nyu_654_receipt_verified=True,
                  published_sha256=fingerprints(products)))
    print(f"Verified {len(runs)} runs, {counts['scenes']} scenes and {counts['outside_vote_windows']} pixels outside vote windows.")


if __name__ == "__main__":
    main()

