"""Independently verify the published TUM line measurements and recording averages."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import dist, isclose
from pathlib import Path
from statistics import mean, median

import numpy as np


def verify(run, spec):
    cfg = json.loads(spec.read_text(encoding="utf-8-sig"))["tum-ruler"]
    saved = json.loads((run / "result.json").read_text(encoding="utf-8"))
    receipt = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "completed"
    for path, digest in receipt["output_sha256"].items():
        assert hashlib.sha256((run / Path(path).name).read_bytes()).hexdigest() == digest, path
    with (run / "per-segment.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(int(row["pair"]), row["source"], row["method"]): row for row in rows}
    assert len(index) == len(rows)
    fields = ("mae_cm", "seed_mae_cm", "step_cm", "bad_fraction", "persistently_wrong")
    checked = 0
    grouped = defaultdict(lambda: defaultdict(list))
    with np.load(run / "samples.npz", allow_pickle=False) as archive:
        data = dict(archive)
    window = cfg["causal_observations"]
    tolerance = cfg["large_error_cm"]
    for i, rays in enumerate(data["rays"]):
        reference_sizes = [dist(*pair) * 100 for pair in rays * data["sensor"][i, ..., None]]
        reference, seed = median(reference_sizes[1:]), reference_sizes[0]
        assert all(abs(ref - seed) <= max(100 * cfg["reference_agreement_m"], cfg["reference_agreement_fraction"] * seed)
                   for ref in reference_sizes[1:])
        rotations, centers = data["rotation"][i], data["center"][i]
        for source in ("raw", "strict003", "sensor"):
            z = data[source][i]
            xyz = rays * z[..., None]
            world = [rotations[t] @ xyz[t].T + centers[t, :, None] for t in range(len(z))]
            readings = defaultdict(list)
            for current in range(window - 1, len(z)):
                history = range(current - window + 1, current + 1)
                axial_in_latest = [(rotations[current].T @ (world[t] - centers[current, :, None]))[2] for t in history]
                usual = [median(z[t, end] for t in history) for end in (0, 1)]
                moved = [median(depths[end] for depths in axial_in_latest) for end in (0, 1)]
                readings["latest"].append(dist(*xyz[current]) * 100)
                readings["median_length"].append(median(dist(*xyz[t]) for t in history) * 100)
                readings["median_depth"].append(dist(rays[current, 0] * usual[0], rays[current, 1] * usual[1]) * 100)
                readings["pose_compensated"].append(dist(rays[current, 0] * moved[0], rays[current, 1] * moved[1]) * 100)
            for method, lengths in readings.items():
                row = index[i, source, method]
                assert all(row[key] == data[key][i] for key in ("sequence", "clip", "kind", "orientation"))
                assert isclose(float(row["reference_cm"]), reference, abs_tol=1e-10)
                errors = [length - reference for length in lengths]
                actual = (mean(map(abs, errors)), mean(abs(length - seed) for length in lengths),
                          mean(abs(b - a) for a, b in zip(lengths, lengths[1:])),
                          mean(abs(error) > tolerance for error in errors),
                          all(error > tolerance for error in errors) or all(error < -tolerance for error in errors))
                for field, value in zip(fields, actual, strict=True):
                    assert isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-10), (i, source, method, field)
                    for group in ("all", row["kind"], row["orientation"]):
                        grouped[group, source, method, field][row["sequence"], row["clip"]].append(float(value))
                checked += 1
    assert checked == len(index) and saved["pairs"] == len(data["rays"])
    for (group, source, method, field), clips in grouped.items():
        by_recording = defaultdict(list)
        for (sequence, _), values in clips.items():
            by_recording[sequence].append(mean(values))
        calculated = {key: mean(values) for key, values in by_recording.items()}
        report = saved["metrics"][group][source][method]
        assert isclose(report[field], mean(calculated.values()), abs_tol=1e-10)
        assert set(report["by_recording"]) == set(calculated)
        for key, value in calculated.items():
            assert isclose(report["by_recording"][key][field], value, abs_tol=1e-10)
    return dict(status="verified", segments=saved["pairs"], windows=saved["paired_windows"], checked_score_rows=checked,
                checked_aggregate_metrics=len(grouped), run_sha256=hashlib.sha256((run / "run.json").read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("tum_ruler_spec.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.run, args.spec), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
