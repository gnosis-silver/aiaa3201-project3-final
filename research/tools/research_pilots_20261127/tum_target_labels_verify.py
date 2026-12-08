"""Validate few-label budgets, record separation, fitted maps, and held-out scores."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, fingerprints
from protocol import CI, calibration
from nyu_residual_verify import check_receipt, rows
from tum_target_labels import BASELINES, BANDS, METRICS, MODES, OUT, STAGE, TARGETS, related_runs
from tum_camera_refit import load_roster


def close(got, expected):
    assert abs(got - float(expected)) <= 1e-11, (got, expected)


def numeric(value):
    return None if value is None or value == "" else float(value)


def reference_mask(depth, cfg):
    low, high = cfg["reference_range_m"]
    return (depth >= low) & (depth <= high)


def map_depth(raw, model):
    action = model["kind"]
    if action == "scale":
        output = np.float32(model["scale"]) * raw
    elif action == "curve":
        x, y = (np.asarray(model[k]) for k in ("knots", "values"))
        i = np.searchsorted(x, raw, side="right") - 1
        i = np.clip(i, 0, len(x) - 2)
        output = y[i] + (raw - x[i]) * (np.diff(y) / np.diff(x))[i]
    else:
        assert action == "identity"
        output = raw
    return np.clip(output, .001, 10).astype(np.float32)


def check_score(truth, result, band_masks, minimum, row):
    signed = (result.astype(float) - truth) / truth
    for k, v in (("absrel", np.abs(signed)), ("signed", signed)):
        close(float(v.mean()), row[k])
        for band, mask in zip(BANDS, band_masks, strict=True):
            entry = row[f"{band}_{k}"]
            if mask.sum() >= minimum:
                close(float(v[mask].mean()), entry)
            else:
                assert entry == ""


def check_map(sample_p, sample_z, row, cfg):
    ratio = (sample_z / sample_p).ravel()
    weights = (sample_p / sample_z).ravel()
    order = np.argsort(ratio)
    half = np.cumsum(weights[order]) >= np.sum(weights) / 2
    candidate = float(np.clip(ratio[order[np.argmax(half)]], .65, 1.35))
    close(candidate, row["models"]["target_scale"]["scale"])
    model = row["models"]["target_curve"]
    details = row["diagnostics"]
    if model["kind"] == "identity":
        assert not (details["success"] and details["feasible"])
        return 1
    assert details["success"] and details["feasible"] and model["knots"] == cfg["knots"]
    x, y = (np.asarray(model[key]) for key in ("knots", "values"))
    slopes = np.diff(y) / np.diff(x)
    assert np.all(y >= .75 * x - 1e-6) and np.all(y <= 1.15 * x + 1e-6)
    assert slopes.min() >= .35 - 1e-6 and slopes.max() <= 1.4 + 1e-6 and np.max(np.abs(np.diff(slopes))) <= .45 + 1e-6
    is_far = sample_z >= 4.
    step = 20. / details["bins"]
    binned = np.linspace(0., 20., details["bins"] + 1)[np.clip(np.rint(sample_p / step).astype(int), 0, details["bins"])]
    key_mask = is_far.any(axis=1)
    counts = is_far.sum(axis=1)[key_mask]
    corrected = np.clip(np.interp(binned, x, y), .001, 10.)
    raw = np.clip(binned, .001, 10.)
    for which, values in (("binned_far", corrected), ("binned_raw_far", raw)):
        err = np.abs(values / sample_z - 1.)
        per_frame = np.where(is_far, err, 0.).sum(axis=1)[key_mask] / counts
        close(fmean(per_frame) if len(per_frame) else 0., details[which])
    assert details["binned_far"] <= (1 + cfg["tolerance"]) * details["binned_raw_far"] + 2e-6
    return 0


def check_aggregates(result, recorded, score_rows, harm):
    record_groups = defaultdict(list)
    score_index = {}
    for r in score_rows:
        record_groups[r["mode"], r["images"], r["method"], r["sequence"]].append(r)
        key = (r["sequence"], r["frame"], r["mode"], r["images"], r["draw"], r["method"])
        score_index[key] = numeric(r["absrel"])
    assert len(score_index) == len(score_rows)
    verified = defaultdict(list)
    for r in recorded:
        key = (r["mode"], r["images"], r["method"])
        entries = record_groups.pop((*key, r["sequence"]))
        assert int(r["draws"]) == len({item["draw"] for item in entries})
        for metric in METRICS:
            selection = [numeric(item[metric]) for item in entries if item[metric]]
            if selection:
                close(fmean(selection), r[metric])
            else:
                assert r[metric] == ""
        verified[key].append(r)
    assert not record_groups
    for target in result["means"]:
        values = verified.pop((target["mode"], str(target["images"]), target["method"]))
        assert len(values) == target["recordings"]
        for metric in METRICS:
            selection = [float(item[metric]) for item in values if item[metric]]
            if selection:
                close(fmean(selection), target[metric])
            else:
                assert target[metric] is None
    assert not verified
    for r in result["paired_absrel_changes"]:
        n, mode, method, control = str(r["images"]), r["mode"], r["method"], r["control"]
        by_seq, by_rep = defaultdict(list), defaultdict(list)
        for (seq, i, m, budget, draw, a), value in score_index.items():
            if (m, budget, a) != (mode, n, method):
                continue
            base_n, base_rep = ("0", "-1") if control == "raw" else (n, draw)
            difference = value - score_index[seq, i, mode, base_n, base_rep, control]
            by_seq[seq].append(difference)
            by_rep[draw].append(difference)
        assert set(by_seq) == set(r["recording_changes"])
        for seq, values in by_seq.items():
            close(fmean(values), r["recording_changes"][seq])
        averages = [fmean(values) for values in by_rep.values()]
        close(fmean(averages), r["mean_change"])
        close(min(averages), r["draw_range"][0])
        close(max(averages), r["draw_range"][1])
        assert sum(v < 0. for v in averages) == r["improving_draws"]
        assert sum(d > harm for group in by_rep.values() for d in group) == r["harmed_frame_draws"]
        assert sum(map(len, by_rep.values())) == r["frame_draws"] and len(averages) == r["draws"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    delivery = folder.with_name(f"{STAGE}-verification-{args.attempt:03d}.json")
    assert not delivery.exists()
    receipt = check_receipt(folder)
    for key in ("input_sha256", "source_sha256"):
        assert fingerprints([ROOT / path for path in receipt[key]]) == receipt[key]
    spec = document(folder / "source_snapshot/tum_target_labels_spec.json")[STAGE]
    transfer, prepared, nyu, _, curve_spec, camera_cfg = related_runs(spec)
    curve_cfg = document(curve_spec)["camera-overlap"]["curve"]
    roster = document(prepared / "roster.json")
    data = load_roster(prepared, roster, transfer)
    result = document(folder / "result.json")
    fit_rows = document(folder / "fitted-maps.json")
    per_frame = rows(folder / "held-out-scores.csv")
    check_aggregates(result, rows(folder / "by-recording.csv"), per_frame, camera_cfg["frame_harm_threshold_absrel"])
    score_index = {(r["sequence"], int(r["frame"]), r["mode"], int(r["images"]), int(r["draw"]), r["method"]): r for r in per_frame}
    selections = {(r["sequence"], int(r["draw"]), int(r["images"])): r for r in rows(folder / "training-views.csv")}
    coverage = {(r["sequence"], int(r["frame"])): r for r in rows(folder / "reference-coverage.csv")}
    plan = document(FORMAL / "FROZEN_PLAN.json")
    entry = next(r for r in plan["methods"] if r["id"] == plan["primary_method"])
    assert dev_core.legacy.sha(ROOT / entry["source"]) == entry["sha256"]
    frozen = document(ROOT / entry["source"])["model"]
    overlap = document(nyu / "fitted-maps.json")["models"]
    matched = {"auto": overlap["auto"]["curve"], "given": overlap["nominal"]["curve"]}
    counts = defaultdict(int)
    rng = np.random.default_rng(spec["sampling_seed"])
    minimum = camera_cfg["minimum_band_pixels"]
    sample, matrices, colors = {}, {}, {}
    with np.load(folder / "training-pixels.npz", allow_pickle=False) as saved:
        for seq, arrays in data.items():
            with np.load(prepared / f"{seq}.npz", allow_pickle=False) as original:
                matrices[seq] = original["input_camera"]
                colors[seq] = original["rgb"]
            expected = np.stack([rng.choice(np.flatnonzero(reference_mask(depth[CI], camera_cfg)),
                                                 spec["samples_per_training_frame"], replace=False) for depth in arrays["depth"]])
            np.testing.assert_array_equal(saved[seq], expected)
            sample[seq] = {k: np.stack([frame[CI].ravel()[i] for frame, i in zip(values, expected, strict=True)]).astype(float)
                           for k, values in arrays.items()}
            counts["training_coordinates_checked"] += expected.size
    for held, train in result["paired_train_recordings"].items():
        assert held != train and result["paired_train_recordings"][train] == held
        np.testing.assert_array_equal(matrices[held], matrices[train])
        assert len([k for k, m in matrices.items() if np.array_equal(m, matrices[held])]) == 2
        names = [{r[k] for r in roster[seq]} for seq in (held, train) for k in ("rgb_time", "depth_time")]
        assert names[0].isdisjoint(names[2]) and names[1].isdisjoint(names[3])
        block = {r["frame"]: r["block"] for r in roster[train]}
        for draw in range(12):
            views = []
            for n in spec["images_per_fit"]:
                logged = selections[held, draw, n]
                v = [int(i) for i in logged["fit_frames"].split()]
                labels = sample[train]["depth"][v]
                assert logged["training_sequence"] == train and len(v) == len(set(v)) == n
                assert set(block[i] // (12 // n) for i in v) == set(range(n))
                assert int(logged["fit_pixels"]) == labels.size and int(logged["far_fit_pixels"]) == (labels >= 4.).sum()
                views.append(set(v))
                counts["fit_selections"] += 1
            assert views[0] < views[1] < views[2] and block[next(iter(views[0]))] == draw
    assert counts["fit_selections"] == len(selections)
    for fit in fit_rows:
        selection = selections[fit["sequence"], fit["draw"], fit["images"]]
        train, indices = fit["training_sequence"], fit["fit_frames"]
        assert train == selection["training_sequence"] and indices == [int(i) for i in selection["fit_frames"].split()]
        counts["fallbacks_checked"] += check_map(sample[train][fit["mode"]][indices], sample[train]["depth"][indices], fit, curve_cfg)
    assert len(fit_rows) == result["fitted_models"] and counts["fallbacks_checked"] == result["solver_fallbacks"]
    for seq, arrays in data.items():
        fit = [r for r in fit_rows if r["sequence"] == seq]
        far_frames = [r["frame"] for r in roster[seq] if int(coverage[seq, r["frame"]]["far_pixels"]) >= minimum]
        recount = {0, 6, 12, 18, 23, *far_frames[:1]}
        band_frames = defaultdict(int)
        for index, depth in enumerate(arrays["depth"]):
            mask = reference_mask(depth[CI], camera_cfg)
            truth = depth[CI][mask].astype(float)
            lo, hi = camera_cfg["near_far_cutoffs_m"]
            bands = truth < lo, (truth >= lo) & (truth < hi), truth >= hi
            ref = coverage[seq, index]
            assert len(truth) == int(ref["pixels"])
            for band, area in zip(BANDS, bands, strict=True):
                assert int(ref[f"{band}_pixels"]) == area.sum()
                band_frames[band] += area.sum() >= minimum
            for mode in MODES:
                raw = arrays[mode][index]
                baseline = (raw, calibration.apply(raw, frozen, colors[seq][index]), map_depth(raw, matched[mode]))
                for method, value in zip(BASELINES, baseline, strict=True):
                    check_score(truth, np.clip(value[CI][mask], .001, 10.), bands, minimum, score_index[seq, index, mode, 0, -1, method])
                    counts["baseline_scores_recomputed"] += 1
            if index in recount:
                for r in fit:
                    mode = r["mode"]
                    raw = arrays[mode][index][CI][mask]
                    for action in TARGETS:
                        score = score_index[seq, index, mode, r["images"], r["draw"], action]
                        check_score(truth, map_depth(raw, r["models"][action]), bands, minimum, score)
                        counts["few_label_scores_recomputed"] += 1
            counts["scoring_frames_checked"] += 1
        assert dict(band_frames) == result["bands"][seq]
    assert counts["scoring_frames_checked"] == len(coverage) == result["test_frames"]
    assert len(per_frame) == result["score_rows"]
    dev_core.dump(delivery, dict(status="verified", counts=counts, fitted_models_checked=len(fit_rows), all_rows_in_aggregates=len(per_frame),
                                 run_sha256=dev_core.legacy.sha(folder / "run.json"), verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {len(fit_rows)} fits, {len(per_frame)} rows in the summaries, and {counts['few_label_scores_recomputed']} replayed few-label scores.")


if __name__ == "__main__":
    main()
