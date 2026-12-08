"""Check the NYUv2 exposure summary and remeasure cases from the saved depth arrays."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np


STAGE = "nyu-exposure"
REGIONS = ("course", "direct", "near", "middle", "far", "clip_area", "outside_clip_area")
BUNDLED = ("per-image.csv", "depth-changes.csv", "photometry.csv", "cache-replay.csv", "roster.json", "result.json",
           "score-audit.npz", "exposure-contrast.png")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            checksum.update(block)
    return checksum.hexdigest()


def equal(observed, expected, message=""):
    assert isclose(float(observed), float(expected), rel_tol=0, abs_tol=1e-9), (message, observed, expected)


def verify_unsaturated_codes(gain):
    values = np.arange(256)
    def linearize(code):
        x = code / 255
        return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)

    def quantized(linear):
        x = np.minimum(linear, 1.)
        v = np.where(x <= .0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - .055)
        return np.rint(v * 255).astype(int)

    boosted = linearize(values) * gain
    unaffected = boosted <= 1.
    reverse = quantized(linearize(quantized(boosted)) / gain)
    np.testing.assert_array_equal(reverse[unaffected], values[unaffected])
    return int(unaffected.sum())


def region_reference(filled, sensor, affected):
    a, b = ((np.isfinite(ref) & (ref >= .001) & (ref <= 10.)) for ref in (filled, sensor))
    return {"course": (filled, a), "direct": (sensor, b), "near": (sensor, b & (sensor < 2.)),
            "middle": (sensor, b & (2. <= sensor) & (sensor < 4.)), "far": (sensor, b & (sensor >= 4.)),
            "clip_area": (sensor, b & affected), "outside_clip_area": (sensor, b & ~affected)}


def verify_depth(prediction, reference, ledger, cfg):
    for label, (target, mask) in reference.items():
        n = int(np.count_nonzero(mask))
        assert int(ledger[f"{label}_pixels"]) == n
        if n < cfg["minimum_region_pixels"]:
            assert all(ledger[f"{label}_{key}"] == "" for key in ("absrel", "signed", "rmse", "delta1"))
            continue
        z, t = (v[mask].astype(np.float64) for v in (prediction, target))
        error = z - t
        measures = dict(absrel=np.sum(np.abs(error) / t) / n, signed=np.sum(error / t) / n,
                        rmse=np.linalg.norm(error) / np.sqrt(n), delta1=np.count_nonzero(np.maximum(t / z, z / t) < 1.25) / n)
        for key, value in measures.items():
            equal(ledger[f"{label}_{key}"], value, (ledger["image_id"], ledger["condition"], label, key))


def check_summary(data, per_image, changes, cfg):
    matches, difference = defaultdict(list), defaultdict(list)
    for row in per_image:
        matches[row["method"], row["condition"]].append(row)
    for row in changes:
        difference[row["method"], row["condition"]].append(row)
        equal(row["total_log_mse"], float(row["residual_log_mse"]) + float(row["scale_log"]) ** 2)
    assert len(matches) == len(data["summary"])
    for row in data["summary"]:
        values = matches[row["method"], row["condition"]]
        assert len(values) == row["scenes"] == data["scenes"]
        for group in (*REGIONS, "confirmed_edge"):
            fields = ("absrel", "signed", "rmse", "delta1") if group != "confirmed_edge" else ("confirmed_recall",)
            for key in fields:
                column = key if group == "confirmed_edge" else f"{group}_{key}"
                valid = [float(item[column]) for item in values if item[column] != ""]
                if valid:
                    equal(row[column], mean(valid), column)
                else:
                    assert row[column] is None
                if key in ("absrel", "confirmed_recall"):
                    assert row[f"{group}_scenes"] == len(valid)
        hits = sum(int(item["correct_predicted_edges"]) for item in values)
        predictions = sum(int(item["predicted_edges"]) for item in values)
        equal(row["precision"], hits / predictions)

    def paired_delta(method, arm, original):
        a, b = matches[method, arm], matches[method, original]
        assert [r["image_id"] for r in a] == [r["image_id"] for r in b]
        return np.asarray([float(r["course_absrel"]) - float(s["course_absrel"]) for r, s in zip(a, b, strict=True)])

    rng = np.random.default_rng(cfg["inference_seed"])
    for curve in data["comparisons"]:
        delta = paired_delta(curve["method"], curve["condition"], curve["baseline"])
        indices = rng.integers(0, len(delta), size=(cfg["bootstrap_repetitions"], len(delta)))
        equal(curve["delta_absrel"], np.sum(delta) / len(delta))
        np.testing.assert_allclose([curve["ci_low"], curve["ci_high"]], np.quantile(np.mean(delta[indices], axis=1), [.025, .975]), rtol=0, atol=1e-10)
        assert curve["worse_scenes"] == int(np.count_nonzero(delta > 0))
        bank = difference[curve["method"], curve["condition"]]
        for output, key in (("rms_log_change", "total_log_mse"), ("rms_log_after_scale", "residual_log_mse"),
                            ("rms_log_outside_clip", "outside_clip_log_mse")):
            samples = [float(item[key]) for item in bank if item[key] != ""]
            equal(curve[output], mean(samples) ** .5)
    for row in data["correction_interactions"]:
        a = paired_delta("strict003", row["condition"], row["baseline"])
        b = paired_delta("raw", row["condition"], row["baseline"])
        delta = a - b
        indices = rng.integers(0, len(delta), size=(cfg["bootstrap_repetitions"], len(delta)))
        equal(row["delta_of_deltas"], mean(delta))
        np.testing.assert_allclose([row["ci_low"], row["ci_high"]], np.quantile(np.mean(delta[indices], axis=1), [.025, .975]), rtol=0, atol=1e-10)
    rng = np.random.default_rng(cfg["inference_seed"] + 1)
    for row in data["recovery_pairs"]:
        method, key = row["method"], row["metric"]
        before = {r["image_id"]: r[key] for r in matches[method, row["baseline"]]}
        after = {r["image_id"]: r[key] for r in matches[method, row["condition"]]}
        assert before.keys() == after.keys()
        delta = np.array([float(after[i]) - float(v) for i, v in before.items() if v and after[i]])
        assert len(delta) == row["scenes"]
        equal(row["delta"], mean(delta))
        indices = rng.integers(len(delta), size=(cfg["bootstrap_repetitions"], len(delta)))
        np.testing.assert_allclose([row["ci_low"], row["ci_high"]], np.quantile(np.mean(delta[indices], axis=1), [.025, .975]), rtol=0, atol=1e-10)


def full_recompute(run, ledger, photo, roster, hashes, cfg):
    import h5py
    from pilot_io import ROOT, dev_core
    from protocol import CI, DATA, calibration, cv_tables
    from nyu_precision_resolution import boundary_scores, reference_edges

    ids, _, folds, models, _ = cv_tables()
    threshold = 1. / cfg["gain_up"]
    code_limit = 255. * (threshold * 12.92 if threshold <= .0031308 else 1.055 * threshold ** (1 / 2.4) - .055)
    pixels = 0
    with h5py.File(DATA, "r") as data:
        for row in roster:
            i = row["image_id"]
            assert i in ids and row["fold"] == folds[i]
            rgb = data["images"][i].transpose(2, 1, 0)
            affected = np.any(rgb[CI] > code_limit, axis=2)
            equal(photo[i]["clip_fraction"], affected.mean())
            filled, sensor = (data[key][i].T[CI] for key in ("depths", "rawDepths"))
            references = region_reference(filled, sensor, affected)
            valid, edges, backed, _ = reference_edges(filled, sensor, cfg)
            path = run / f"{i:04d}.npz"
            assert sha(path) == hashes[path.relative_to(ROOT).as_posix()]
            with np.load(path, allow_pickle=False) as stored:
                for name in stored.files:
                    if not name.startswith("depth_"):
                        continue
                    arm = name.removeprefix("depth_")
                    depth = stored[name]
                    if arm == "original" and photo[i]["exact"] == "True":
                        np.testing.assert_array_equal(depth, dev_core.legacy.pred(i))
                    fixed = calibration.apply(depth, models[str(folds[i])]["risk_strict"])
                    for method, prediction in (("raw", depth), ("strict003", fixed)):
                        clipped = np.clip(prediction[CI], .001, 10)
                        recorded = ledger[i, arm, method]
                        verify_depth(clipped, references, recorded, cfg)
                        counts = boundary_scores(clipped, edges, backed, valid, cfg)
                        assert all(count == int(recorded[key]) for key, count in counts.items())
                        pixels += 1
    return pixels


def verify(run, spec, full):
    cfg = read(spec)[STAGE]
    receipt = read(run / "run.json")
    assert receipt["status"] == "completed"
    assert receipt["source_sha256"][f"tools/research_pilots_20261127/{spec.name}"] == sha(spec)
    expected = {Path(path).name: digest for path, digest in receipt["output_sha256"].items()}
    for name in BUNDLED:
        assert sha(run / name) == expected[name], name
    data, sample = (read(run / name) for name in ("result.json", "roster.json"))
    roster = sample["evaluation"]
    assert len(roster) == len({row["scene"] for row in roster}) == cfg["scene_count"]
    assert not {r["scene"] for r in roster} & {r["scene"] for r in sample["anchors"]}
    equal(sample["gain_target"], np.median([row["median_linear_luma"] for row in sample["anchors"]]))
    records, changes, picture, replay = (rows(run / name) for name in ("per-image.csv", "depth-changes.csv", "photometry.csv", "cache-replay.csv"))
    bank = {(int(r["image_id"]), r["condition"], r["method"]): r for r in records}
    assert len(bank) == len(records) == 2 * data["evaluations"]
    assert data["fixed_rays_checked"] == len(roster) * 3
    assert sum(r["exact"] == "True" for r in replay) == data["exact_clean_replays"]
    check_summary(data, records, changes, cfg)
    np.testing.assert_allclose(data["clip_fraction_p10_median_p90"], np.quantile([float(r["clip_fraction"]) for r in picture], [.1, .5, .9]), rtol=0, atol=1e-10)
    assert all(int(r["bright_restore_changed_outside_clip"]) == 0 for r in picture)
    reversible = verify_unsaturated_codes(cfg["gain_up"])
    with np.load(run / "score-audit.npz", allow_pickle=False) as audit:
        i = int(audit["image_id"])
        assert i == roster[0]["image_id"]
        partition = region_reference(audit["filled"], audit["sensor"], audit["affected"])
        audited = 0
        for arm in ("original", "dark", "bright_clip", "dark_recovered", "bright_recovered"):
            for method in ("raw", "strict003"):
                verify_depth(audit[f"{arm}_{method}"], partition, bank[i, arm, method], cfg)
                audited += 1
    result = dict(status="verified", sample_count=len(roster), checked_per_image_rows=len(records),
                  checked_log_change_rows=len(changes), checked_summary_rows=len(data["summary"]),
                  checked_contrasts=len(data["comparisons"]), checked_interactions=len(data["correction_interactions"]),
                  checked_recovery_pairs=len(data["recovery_pairs"]),
                  audit_scene=i, audited_depth_rows=audited, exact_unsaturated_input_codes=reversible, run_sha256=sha(run / "run.json"))
    if full:
        photometry = {int(a["image_id"]): {**a, **b} for a, b in zip(picture, replay, strict=True)}
        count = full_recompute(run.resolve(), bank, photometry, roster, receipt["output_sha256"], cfg)
        assert count == len(records)
        result["full_cached_depth_and_edge_recomputations"] = count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("nyu_exposure_spec.json"))
    parser.add_argument("--full", action="store_true", help="read all saved local depth maps and original development references")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(verify(args.run, args.spec, args.full), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
