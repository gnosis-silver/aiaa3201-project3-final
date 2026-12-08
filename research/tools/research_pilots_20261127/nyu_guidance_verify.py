"""Check all ledgers and independently re-score selected NYUv2 maps."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

import cv2
import h5py
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from nyu_guidance import ARMS, CI, DATA, FLAT_REGIONS, OUT, PAIRS, ROOT, STAGE, TRUE_REGIONS
from nyu_guidance import check_input_bindings, dev_core, document, filter_outputs, input_paths, read_image, roster
from pilot_io import fingerprints
from nyu_residual_verify import check_receipt


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, *columns):
    out = {tuple(r[c] for c in columns): r for r in rows}
    assert len(rows) == len(out)
    return out


def compare(value, expected):
    if expected is None:
        assert value == ""
    else:
        assert isclose(float(value), expected, rel_tol=1e-11, abs_tol=1e-11), (value, expected)


def limits(array, size):
    return maximum_filter(array, size, mode="nearest") - minimum_filter(array, size, mode="nearest")


def independent_masks(fill, raw, gray, cfg):
    valid = (fill >= .001) & (fill <= 10.) & (raw >= .001) & (raw <= 10.)
    clean = [np.log(np.where(valid, depth, 1.).astype(float)) for depth in (fill, raw)]
    window = 2 * cfg["flat_radius_px"] + 1
    flat = minimum_filter(valid, window, mode="constant", cval=False)
    for depth in clean:
        flat &= limits(depth.astype(np.float32), window) <= np.log(cfg["flat_max_depth_ratio"])
    edges = [abs(np.diff(gray, axis=axis)) >= cfg["rgb_jump"] for axis in (1, 0)]
    h, v = edges
    ink = np.pad(h, ((0, 0), (1, 0))) | np.pad(h, ((0, 0), (0, 1)))
    ink |= np.pad(v, ((1, 0), (0, 0))) | np.pad(v, ((0, 1), (0, 0)))
    plain = flat & ~maximum_filter(ink, 2 * cfg["plain_exclusion_px"] + 1)
    results = []
    for axis, color in zip((1, 0), edges, strict=True):
        a, b = [np.diff(depth, axis=axis) for depth in clean]
        both = np.diff(valid.astype(int), axis=axis) == 0
        both &= np.take(valid, range(a.shape[axis]), axis=axis)
        sure = both & (abs(a) >= np.log(cfg["edge_ratio"])) & (abs(b) >= np.log(cfg["edge_ratio"])) & (a * b > 0)
        near = maximum_filter(color, 5)
        flat_links, plain_links = [np.take(mask, range(a.shape[axis]), axis=axis) &
                                   np.take(mask, range(1, a.shape[axis] + 1), axis=axis) for mask in (flat, plain)]
        results.append((np.where(sure, np.sign(b), 0), b, (sure, sure & near, sure & ~near, flat_links & color, plain_links)))
    return results


def distances(gradient, sign, jump):
    result = np.full(gradient.shape, 3, dtype=np.uint8)
    for direction in (-1, 1):
        to_edge = cv2.distanceTransform((gradient * direction < jump).astype(np.uint8), cv2.DIST_C, 3)
        result[sign == direction] = np.minimum(to_edge[sign == direction], 3).astype(np.uint8)
    return result


def replay_subset(cases, ledger, budgets, cfg):
    checked = 0
    jump, weak = np.log([cfg["edge_ratio"], cfg["weak_edge_ratio"]])
    with h5py.File(DATA, "r") as source:
        for case in cases:
            image_id = case["id"]
            gray, depth, fill, raw = read_image(source, image_id)
            references = independent_masks(fill, raw, gray[CI], cfg)
            base = np.log(depth[CI].astype(float))
            originals = [np.diff(base, axis=axis) for axis in (1, 0)]
            original_distance = [distances(a, sign, jump) for a, (sign, _, _) in zip(originals, references, strict=True)]
            proposals = filter_outputs(depth, gray, cfg)
            differences = {name: np.log(array[CI].astype(float) / depth[CI].astype(float)) for name, array in proposals.items()}
            keep = (fill >= .001) & (fill <= 10.)
            for fraction in cfg["budget_fractions"]:
                for arm in ARMS:
                    key = (str(image_id), str(fraction), arm)
                    record = budgets[key]
                    if arm == "original":
                        changed = base
                    else:
                        delta = differences[arm]
                        compare(record["native"], np.mean(abs(delta)))
                        changed = base + float(record["mix"]) * delta
                        compare(record["pixels_over_1pct"], np.count_nonzero(abs(changed - base) >= np.log(1.01)))
                    compare(record["course_absrel"], np.mean(abs(np.exp(changed[keep]) / fill[keep] - 1.)))
                    after = [np.diff(changed, axis=axis) for axis in (1, 0)]
                    shifted = [distances(a, sign, jump) for a, (sign, _, _) in zip(after, references, strict=True)]
                    for i, name in enumerate((*TRUE_REGIONS, *FLAT_REGIONS)):
                        row = ledger[(*key, name)]
                        masks = [entry[2][i] for entry in references]
                        compare(row["links"], sum(m.sum() for m in masks))
                        if name in TRUE_REGIONS:
                            compare(row["jump_error_sum"], sum(abs(a[m] - ref[1][m]).sum()
                                                              for a, ref, m in zip(after, references, masks, strict=True)))
                            prior, new = (np.concatenate([a[m] for a, m in zip(part, masks, strict=True)])
                                          for part in (original_distance, shifted))
                            both = (prior <= 2) & (new <= 2)
                            expected = dict(found=(new <= 2).sum(), exact=(new == 0).sum(),
                                            gained=((prior == 3) & (new <= 2)).sum(),
                                            lost=((prior <= 2) & (new == 3)).sum(),
                                            closer=(both & (new < prior)).sum(), farther=(both & (new > prior)).sum())
                        else:
                            prior, new = (np.concatenate([abs(a[m]) for a, m in zip(part, masks, strict=True)])
                                          for part in (originals, after))
                            expected = dict(gradient_sum=new.sum())
                            for suffix, t in (("10", jump), ("05", weak)):
                                expected[f"edge_{suffix}"] = (new >= t).sum()
                                expected[f"added_{suffix}"] = ((prior < t) & (new >= t)).sum()
                                expected[f"removed_{suffix}"] = ((prior >= t) & (new < t)).sum()
                        for metric, expected_value in expected.items():
                            compare(row[metric], expected_value)
                        checked += 1
    return checked


def check_ledgers(folder, cases, cfg):
    per_scene = records(folder / "per-scene.csv")
    ledger = index(per_scene, "id", "fraction", "arm", "region")
    budgets = index(records(folder / "depth-budgets.csv"), "id", "fraction", "arm")
    assert len(budgets) == len(cases) * len(ARMS) * len(cfg["budget_fractions"])
    assert len(ledger) == len(budgets) * (len(TRUE_REGIONS) + len(FLAT_REGIONS))
    grouped = defaultdict(list)
    for case in cases:
        for fraction in cfg["budget_fractions"]:
            key = str(case["id"]), str(fraction)
            control = budgets[(*key, "original")]
            assert float(control["actual"]) == float(control["target"]) == 0.
            cap = min(float(budgets[(*key, arm)]["native"]) for arm in ARMS[1:])
            for arm in ARMS:
                r = budgets[(*key, arm)]
                assert all(r[k] == str(v) for k, v in case.items())
                compare(r["actual"], cap * fraction if arm != "original" else 0.)
                compare(r["actual"], float(r["mix"]) * float(r["native"]))
                assert 0. <= float(r["mix"]) <= 1.
                for region in (*TRUE_REGIONS, *FLAT_REGIONS):
                    old, row = (ledger[(*key, a, region)] for a in ("original", arm))
                    assert all(row[k] == str(v) for k, v in case.items())
                    assert row["links"] == old["links"]
                    if region in TRUE_REGIONS:
                        compare(row["found"], int(old["found"]) + int(row["gained"]) - int(row["lost"]))
                        assert 0 <= int(row["exact"]) <= int(row["found"]) <= int(row["links"])
                    else:
                        for suffix in ("05", "10"):
                            compare(row[f"edge_{suffix}"], int(old[f"edge_{suffix}"]) + int(row[f"added_{suffix}"]) - int(row[f"removed_{suffix}"]))
                        assert 0 <= int(row["edge_10"]) <= int(row["edge_05"]) <= int(row["links"])
                    if int(row["links"]) >= cfg["minimum_links_per_scene"]:
                        for cohort in ("all249", "holdout169") if row["cohort"] == "holdout169" else ("all249",):
                            grouped[cohort, str(fraction), region, arm].append(row)
    values = {}
    summary = records(folder / "summary.csv")
    for row in summary:
        key = tuple(row[k] for k in ("cohort", "fraction", "region", "arm"))
        m = row["metric"]
        group = grouped[key]
        assert len({r["scene"] for r in group}) == len(group)
        numbers = {r["id"]: float(r[m]) / int(r["links"]) for r in group}
        values[(*key, m)] = numbers
        compare(row["scenes"], len(numbers))
        compare(row["links"], sum(int(r["links"]) for r in group))
        compare(row["total"], sum(float(r[m]) for r in group))
        compare(row["scene_mean"], fmean(numbers.values()) if numbers else None)
    pairs = records(folder / "paired.csv")
    assert len(summary) == len(values) == 560 and len(pairs) == 700
    for row in pairs:
        key = tuple(row[k] for k in ("cohort", "fraction", "region"))
        arm, control, m = (row[k] for k in ("arm", "control", "metric"))
        assert (arm, control) in PAIRS
        a, b = values[(*key, arm, m)], values[(*key, control, m)]
        assert a.keys() == b.keys()
        delta = np.array([a[i] - b[i] for i in a])
        n = len(delta)
        compare(row["scenes"], n)
        compare(row["mean_delta"], fmean(delta) if n else None)
        draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_repetitions"], n)) if n >= 5 else None
        lo, hi = np.quantile(delta[draws].mean(axis=1), (.025, .975)) if draws is not None else (None, None)
        compare(row["ci_low"], lo)
        compare(row["ci_high"], hi)
    return ledger, budgets


def check_synthetic(folder, cfg, result):
    rows = records(folder / "synthetic.csv")
    profiles = records(folder / "synthetic-profiles.csv")
    spec = cfg["synthetic"]
    assert len(rows) == result["synthetic_rows"] == len(ARMS) * len(spec["ramp_amplitudes_log"]) * len(spec["ramp_widths_px"]) * len(spec["texture_shifts_px"])
    assert result["constant_prediction_max_change_m"] < 1e-5
    data = index(profiles, "shift", "arm", "x")
    assert len(data) == len(ARMS) * len(spec["texture_shifts_px"]) * (spec["width"] - 1)
    for row in profiles:
        if row["arm"] != "rgb_luma":
            compare(row["ratio"], float(data[("0", row["arm"], row["x"])]["ratio"]))
    return len(rows), len(profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    receipt = check_receipt(folder)
    for key in ("input_sha256", "source_sha256"):
        assert receipt[key] == fingerprints([ROOT / name for name in receipt[key]])
    cases, source = roster()
    predictions, _ = input_paths(cases)
    check_input_bindings(receipt["input_sha256"], source, predictions)
    cfg = document(folder / "source_snapshot/nyu_guidance_spec.json")[STAGE]
    result = document(folder / "result.json")
    assert result["protocol"] == cfg and result["scenes"] == len(cases) and result["holdout_scenes"] == 169
    ledger, budgets = check_ledgers(folder, cases, cfg)
    assert (len(ledger), len(budgets)) == (result["scores"], result["budget_rows"])
    sample = [case for group in ("previous80", "holdout169") for fold in range(5)
              for case in [r for r in cases if r["cohort"] == group and r["fold"] == fold][:2]]
    checked = replay_subset(sample, ledger, budgets, cfg)
    synthetic, profiles = check_synthetic(folder, cfg, result)
    dev_core.dump(OUT / f"{STAGE}-verification-{args.attempt:03d}.json",
                  dict(status="verified", ledger_rows=len(ledger), budget_rows=len(budgets),
                       independently_rescored_scenes=len(sample), independently_rescored_rows=checked,
                       summary_rows=560, paired_rows=700, synthetic_rows=synthetic, profile_rows=profiles,
                       receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                       verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Checked {len(ledger)} rows, {len(budgets)} edit budgets and {checked} independent regional replays.")


if __name__ == "__main__":
    main()
