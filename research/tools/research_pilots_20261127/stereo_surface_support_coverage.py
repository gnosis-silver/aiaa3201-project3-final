"""Compare the RGB window with full-window filtering at the same scene coverage."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

from pilot_io import ROOT, dev_core, document, fingerprints
from stereo_surface_support import OUT, PREVIOUS, STAGE


def edge_rows(folder, name, method):
    with (folder / name).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["cohort"] != "synthetic" and row["region"] == "depth_edge" and row["method"] == method:
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    output = OUT / f"{STAGE}-coverage-{args.attempt:03d}.json"
    assert not output.exists()
    receipt = document(folder / "run.json")
    prior_attempt = document(folder / "result.json")["settings"]["previous_attempt"]
    prior = OUT / f"{PREVIOUS}-{prior_attempt:03d}"
    old = document(prior / "run.json")
    verify_path = OUT / f"{STAGE}-verification-{args.attempt:03d}.json"
    verification = document(verify_path)
    assert all(r["status"] == "completed" for r in (receipt, old)) and verification["status"] == "verified"
    assert dev_core.legacy.sha(folder / "run.json") == verification["receipt_sha256"]
    inputs = fingerprints([folder / "run.json", folder / "point-comparisons.csv", verify_path,
                           prior / "run.json", prior / "point-scores.csv"])
    for run, file in ((receipt, folder / "point-comparisons.csv"), (old, prior / "point-scores.csv")):
        key = file.relative_to(ROOT).as_posix()
        assert inputs[key] == run["output_sha256"][key]

    before, after = defaultdict(dict), defaultdict(dict)
    for r in edge_rows(prior, "point-scores.csv", "zncc7"):
        key, point = (r["cohort"], r["scene"]), (int(r["y"]), int(r["x"]))
        assert point not in before[key]
        before[key][point] = r
    for r in edge_rows(folder, "point-comparisons.csv", "rgb_side"):
        key, point = (r["cohort"], r["scene"]), (int(r["y"]), int(r["x"]))
        assert point not in after[key]
        after[key][point] = r
    assert before.keys() == after.keys()
    scene = []
    missing_margin = 0
    for (cohort, name), full_rows in sorted(before.items()):
        rgb_rows = after[cohort, name]
        assert full_rows.keys() == rgb_rows.keys()
        ranked = []
        for point, row in full_rows.items():
            if row["lr_pass"] == "True":
                gap = row["alternative_gap"]
                missing_margin += not gap
                turn = abs(int(row["winner"]) - int(row["reverse"]))
                ranked.append((point, float(gap) if gap else 0., turn, row["correct"] == "True"))
        kept_rgb = [r for r in rgb_rows.values() if r["correct_kept"] == "True" or r["wrong_kept"] == "True"]
        budget = len(kept_rgb)
        assert budget <= len(ranked)
        by_gap = sorted(ranked, key=lambda r: (-r[1], r[0]))
        by_roundtrip = sorted(ranked, key=lambda r: (r[2], -r[1], r[0]))
        scene.append(dict(cohort=cohort, scene=name, sample=len(full_rows), budget=budget,
                          rgb_right=sum(r["correct_kept"] == "True" for r in kept_rgb),
                          gap_right=sum(r[-1] for r in by_gap[:budget]),
                          roundtrip_right=sum(r[-1] for r in by_roundtrip[:budget])))
    summary = []
    for cohort in sorted({r["cohort"] for r in scene}):
        subset = [r for r in scene if r["cohort"] == cohort]
        measures = {name: fmean(r[name] / r["sample"] for r in subset)
                    for name in ("budget", "rgb_right", "gap_right", "roundtrip_right")}
        wins = sum(r["rgb_right"] > r["gap_right"] for r in subset)
        summary.append(dict(cohort=cohort, scenes=len(subset), rgb_wins_over_gap=wins, **measures))
    dev_core.dump(output, dict(input_sha256=inputs, source_sha256=dev_core.legacy.sha(Path(__file__)),
                               missing_margin=missing_margin, scenes=scene, summary=summary))
    print(f"Matched RGB coverage against two original-window rankings in {len(scene)} scenes.")


if __name__ == "__main__":
    main()
