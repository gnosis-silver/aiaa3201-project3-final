"""Check the published RGB ruler counts and recompute its paired centimeter errors on CPU."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean, median

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path, key_fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {tuple(row[key] for key in key_fields): row for row in rows}
    assert len(rows) == len(records)
    return records


def counts_and_scores(parent, tracking, n, cfg, width):
    coverage = defaultdict(Counter)
    sums = defaultdict(Counter)
    names = ("rgb", "normalized")
    terminal = {name: {} for name in names}
    for i, clip in enumerate(parent["clip"]):
        times = parent["frame_indices"][i] - parent["frame_indices"][i, 0]
        keys = ("all", str(parent["kind"][i]), str(parent["orientation"][i]))
        reference = median(dist(*pair) * 100 for pair in (parent["rays"][i] * parent["sensor"][i, ..., None])[1:])
        for tracker, name in enumerate(names):
            accepted, correct = [], []
            for t, delta in enumerate(times):
                projected = parent["uv"][i, t]
                computed = tracking["track_uv"][tracker, i, t]
                failures = tracking["failure"][tracker, i]
                on = all(f == -1 or f > delta for f in failures)
                distances = [dist(a, b) for a, b in zip(projected, computed, strict=True)]
                agrees = on and max(distances) <= cfg["endpoint_tolerance_px"]
                sensor = parent["sensor"][i, t]
                tracked_z = tracking["sensor_at_track"][tracker, i, t]
                different = on and any(d > cfg["endpoint_tolerance_px"] and
                                       abs(a - b) > max(cfg["surface_depth_gap_m"], cfg["surface_depth_gap_fraction"] * a)
                                       for a, b, d in zip(sensor, tracked_z, distances, strict=True))
                accepted.append(on)
                correct.append(agrees)
                good_window = t >= width - 1 and all(correct[-width:])
                row = dict(lines=1, emitted=int(on), both_correct=int(agrees), off_target=int(on and not agrees),
                           depth_discrepancy=int(different), verified_window=int(good_window))
                for key in keys:
                    coverage[name, str(clip), key, str(t + 1)].update(row)
                if t == n - 1:
                    terminal[name][i] = on, tuple(distances), different
            for domain in ("emitted", "verified"):
                use = [accepted[t] if domain == "emitted" else all(correct[t - width + 1:t + 1])
                       for t in range(width - 1, n)]
                for position in ("rgb_position", "reference_position"):
                    for source in ("raw", "strict003"):
                        if position == "rgb_position":
                            positions = tracking["track_rays"][tracker, i] * tracking[f"pred_{source}"][tracker, i, ..., None]
                        else:
                            positions = parent["rays"][i] * parent[source][i, ..., None]
                        readings = [dist(*pair) * 100 for pair in positions]
                        latest = readings[width - 1:]
                        middle = [median(readings[t - width + 1:t + 1]) for t in range(width - 1, n)]
                        moves = [use[t] and use[t - 1] for t in range(1, len(use))]
                        row = dict(windows=sum(use), steps=sum(moves),
                                   sum_latest_abs_cm=sum(abs(x - reference) for x, ok in zip(latest, use) if ok),
                                   sum_median_abs_cm=sum(abs(x - reference) for x, ok in zip(middle, use) if ok),
                                   sum_latest_step_cm=sum(abs(latest[t] - latest[t - 1]) for t, ok in enumerate(moves, 1) if ok),
                                   sum_median_step_cm=sum(abs(middle[t] - middle[t - 1]) for t, ok in enumerate(moves, 1) if ok))
                        for key in keys:
                            sums[name, str(clip), key, domain, position, source].update(row)
    return coverage, sums, terminal


def verify(run, parent_file, spec, parent_spec):
    study = read(spec)["tum-ruler-rgb"]
    cfg = read(parent_spec)["tum-ruler"]
    recorded = read(run / "result.json")
    receipt = read(run / "run.json")
    assert receipt["status"] == "completed"
    assert receipt["source_sha256"][f"tools/research_pilots_20261127/{spec.name}"] == sha(spec)
    assert receipt["input_sha256"][f"outputs/part3/research-pilots-20261127/tum-ruler-{study['ruler_attempt']:03d}/samples.npz"] == sha(parent_file)
    for path, expected in receipt["output_sha256"].items():
        assert sha(run / Path(path).name) == expected, path
    with np.load(parent_file, allow_pickle=False) as a, np.load(run / "tracked-samples.npz", allow_pickle=False) as b:
        parent, tracking = dict(a), dict(b)
    assert len(parent["clip"]) == recorded["segments"]
    n = parent["uv"].shape[1]
    assert n == recorded["observation_slots"] and cfg["causal_observations"] == recorded["causal_observations"]
    assert np.array_equal(tracking["reason"] == 0, tracking["failure"] == -1)
    coverage, scores, final = counts_and_scores(parent, tracking, n, study, cfg["causal_observations"])
    given_coverage = table(run / "coverage.csv", ("tracker", "clip", "group", "observation"))
    given_scores = table(run / "length-scores.csv", ("tracker", "clip", "group", "domain", "position", "source"))
    assert coverage.keys() == given_coverage.keys() and scores.keys() == given_scores.keys()
    total_counts = defaultdict(Counter)
    for (tracker, clip, group, t), row in coverage.items():
        assert all(int(given_coverage[tracker, clip, group, t][key]) == value for key, value in row.items())
        total_counts[tracker, group, t].update(row)
    for (tracker, group, t), totals in total_counts.items():
        assert all(recorded["coverage"][tracker][group][int(t)-1][key] == value for key, value in totals.items())
    by_group = defaultdict(lambda: defaultdict(list))
    names = ("latest_mae_cm", "median_mae_cm", "latest_step_cm", "median_step_cm")
    for key, row in scores.items():
        saved = given_scores[key]
        assert all(isclose(float(saved[column]), value, rel_tol=0., abs_tol=1e-8) for column, value in row.items())
        tracker, _, group, domain, position, source = key
        for metric, sums, count in zip(names,
                ("sum_latest_abs_cm", "sum_median_abs_cm", "sum_latest_step_cm", "sum_median_step_cm"),
                ("windows", "windows", "steps", "steps"), strict=True):
            if row[count]:
                by_group[tracker, domain, group, position, source, metric][saved["sequence"]].append(row[sums] / row[count])
    for (tracker, domain, group, position, source, metric), recordings in by_group.items():
        value = recorded["measurements"][tracker][domain][group][position][source][metric]
        assert isclose(value, mean(map(mean, recordings.values())), rel_tol=0., abs_tol=1e-9)
    common = {i for i in final["rgb"] if final["rgb"][i][0] and final["normalized"][i][0]}
    tolerance = {name: {str(limit): sum(on and max(distance) <= limit for on, distance, _ in endings.values())
                        for limit in (1., 1.5, 2., 3.)} for name, endings in final.items()}
    paired = {name: {"accurate": sum(max(endings[i][1]) <= study["endpoint_tolerance_px"] for i in common),
                     "depth_discrepancy": sum(endings[i][2] for i in common)} for name, endings in final.items()}
    return dict(status="verified", certified_segments=recorded["segments"], checked_coverage_rows=len(coverage),
                checked_score_rows=len(scores), checked_aggregate_metrics=len(by_group),
                final_ends_within_px=tolerance, final_common_emitted=len(common), same_line_final_comparison=paired,
                run_sha256=sha(run / "run.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ruler-samples", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("tum_ruler_rgb_spec.json"))
    parser.add_argument("--ruler-spec", type=Path, default=Path(__file__).with_name("tum_ruler_spec.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.run, args.ruler_samples, args.spec, args.ruler_spec), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
