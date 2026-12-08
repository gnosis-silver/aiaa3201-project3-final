"""Recompute TUM transfer scores from cached depth, selected RGB and registered readings."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from nyu_residual_verify import check_receipt, rows
from pilot_io import FORMAL, dev_core, document, fingerprints
from protocol import CI, DATA, calibration, cv_tables
from tum_camera_inputs import OUT, SHAPE
from tum_camera_transfer import BANDS, DOMAINS, METHODS, PRIMARY


def own_score(reference, clipped):
    error = clipped - reference
    return {
        "absrel": np.mean(np.abs(error) / reference),
        "signed": np.mean(error / reference),
        "rmse": np.sqrt(np.sum(error * error) / len(error)),
        "delta1": np.count_nonzero((clipped / reference < 1.25) & (reference / clipped < 1.25)) / len(reference),
    }


def masks(raw, cfg):
    m1, m2 = [np.less_equal(lo, raw) & np.less_equal(raw, hi)
              for lo, hi in (cfg["reference_range_m"], cfg["range_sensitivity_m"])]
    s = cfg["smooth_support_window_px"]
    near = minimum_filter(m1, size=s, mode="constant", cval=False)
    relative = maximum_filter(raw, size=s) - minimum_filter(raw, size=s)
    cap = np.maximum(cfg["smooth_support_absolute_span_m"], raw * cfg["smooth_support_relative_span"])
    ok = near & (relative <= cap)
    return {name: v[CI] for name, v in zip(DOMAINS, (m1, ok, m2), strict=True)}


def verify_rows(results, records, forest, archive, sequence, cfg, frozen, exponent):
    rgb, registered, k = (forest[key] for key in ("rgb", "depth_uint16", "input_camera"))
    cached = {key: archive[key] for key in archive.files}
    assert rgb.shape == (len(records), *SHAPE, 3) and rgb.dtype == np.uint8
    assert registered.dtype == np.uint16 and registered.shape == (len(records), *SHAPE)
    assert len({r["rgb_file"] for r in records}) == len({r["depth_file"] for r in records}) == len(records)
    assert all(r["frame"] == i and r["sequence"] == sequence for i, r in enumerate(records))
    assert np.all(np.diff([r["rgb_time"] for r in records]) > 0.)
    max_diff = 0.
    for i, row in enumerate(records):
        assert row["skew_s"] == abs(row["rgb_time"] - row["depth_time"])
        values = registered[i].astype(np.float32) / 5000
        auto, given, focal_only, auto_matrix = (cached[key][i] for key in ("auto_raw", "given_raw", "focal_only_raw", "auto_intrinsics"))
        assert np.isfinite(auto).all() and np.isfinite(given).all() and np.isfinite(focal_only).all()
        fx, fy = auto_matrix.diagonal()[:2].astype(np.float64)
        ratio = float(np.sqrt((k[0, 0] * k[1, 1]) / (fx * fy)))
        estimates = dict(zip(METHODS, (auto, calibration.apply(auto, frozen, rgb[i]), given,
                                       calibration.apply(given, frozen, rgb[i]), focal_only, auto * ratio, auto * (ratio ** exponent)), strict=True))
        for domain, use in masks(values, cfg).items():
            reference = values[CI][use].astype(np.float64)
            a, b = cfg["near_far_cutoffs_m"]
            band = dict(zip(BANDS, (reference < a, (reference >= a) & (reference < b), reference >= b), strict=True))
            for method, pred in estimates.items():
                clipped = np.clip(pred[CI][use], .001, 10).astype(np.float64)
                scored = results[sequence, i, domain, method]
                assert len(clipped) == len(reference) == int(scored["pixels"])
                metrics = own_score(reference, clipped)
                for name, local in band.items():
                    n = int(local.sum())
                    assert int(scored[f"{name}_pixels"]) == n
                    if n < cfg["minimum_band_pixels"]:
                        assert scored[f"{name}_absrel"] == scored[f"{name}_signed"] == ""
                    else:
                        subset = own_score(reference[local], clipped[local])
                        metrics.update({f"{name}_{k}": subset[k] for k in ("absrel", "signed")})
                max_diff = max(max_diff, *(abs(float(scored[k]) - value) for k, value in metrics.items()))
    return max_diff


def check_contrasts(summary, roster, scores):
    for domain, output in summary["domains"].items():
        effects = []
        for sequence, records in roster.items():
            arr = np.array([[float(scores[sequence, row["frame"], domain, method]["absrel"]) for method in PRIMARY] for row in records])
            pairs = arr.mean(axis=0)
            for method, mean in zip(PRIMARY, pairs, strict=True):
                assert np.isclose(mean, output["metrics_by_recording"][sequence][method]["absrel"], rtol=0, atol=1e-12)
            delta = float(np.mean(arr @ np.array([1, -1, -1, 1])))
            assert np.isclose(delta, output["paired_absrel_changes"]["interaction"]["means_by_recording"][sequence], rtol=0, atol=1e-12)
            effects.append(delta)
        assert np.isclose(np.mean(effects), output["paired_absrel_changes"]["interaction"]["mean"], rtol=0, atol=1e-12)


def verify_refits(prepared, transfer, refit, roster, cfg):
    receipt = check_receipt(refit)
    spec = document(refit / "source_snapshot/tum_camera_refit_spec.json")["tum-camera-refit"]
    nyu_path = OUT / f"camera-overlap-{spec['nyu_overlap_attempt']:03d}" / "fitted-maps.json"
    nyu = document(nyu_path)["models"]
    nyu = dict(auto=nyu["auto"], given=nyu["nominal"])
    maps = document(refit / "fitted-maps.json")
    score_rows = rows(refit / "per-frame.csv")
    points = {(r["sequence"], int(r["frame"]), r["mode"], r["action"]): r for r in score_rows}
    n = spec["samples_per_training_frame"]
    largest_score_gap = 0.
    with np.load(refit / "crop_flat_indices.npz", allow_pickle=False) as chosen:
        for seq, records in roster.items():
            with np.load(prepared / f"{seq}.npz", allow_pickle=False) as view, np.load(transfer / f"{seq}-predictions.npz", allow_pickle=False) as backup:
                sensor = view["depth_uint16"].astype(np.float32) / 5000
                candidates = {name: backup[name + "_raw"] for name in ("auto", "given")}
            cohort = maps[seq]
            assert set(cohort["fit_sequences"]) == set(roster) - {seq}
            assert cohort["fit_frames"] == sum(len(roster[other]) for other in cohort["fit_sequences"])
            assert cohort["samples_per_frame"] == n
            assert all(model["fit_info"]["success"] and model["fit_info"]["feasible"] for model in cohort["models"].values())
            ids = chosen[seq]
            for i, truth in enumerate(sensor):
                eligible = masks(truth, cfg)["all"]
                assert len(np.unique(ids[i])) == n and eligible.ravel()[ids[i]].all()
                ref = truth[CI][eligible].astype(np.float64)
                for mode, raw in candidates.items():
                    pred = raw[i][CI][eligible]
                    for fit_name, model in (("nyu", nyu[mode]), ("tum", cohort["models"][mode])):
                        multiplier = model["scale"]["scale"]
                        curve = model["curve"]
                        assert np.max(pred) <= curve["knots"][-1]
                        mapped = np.interp(pred, curve["knots"], curve["values"])
                        for action, scored in (("scale", pred * multiplier), ("curve", mapped)):
                            expected = own_score(ref, np.clip(scored, .001, 10).astype(np.float32).astype(np.float64))
                            old = points[seq, i, mode, f"{fit_name}_{action}"]
                            assert int(old["pixels"]) == len(ref)
                            largest_score_gap = max(largest_score_gap, *(abs(float(old[k]) - val) for k, val in expected.items()))
    assert largest_score_gap < 1e-10 and len(points) == len(score_rows) == 10 * sum(len(items) for items in roster.values())
    return dict(records=len(score_rows), checked_mapped_records=8 * sum(len(x) for x in roster.values()),
                largest_metric_difference=largest_score_gap, fit_recordings_exclude_all_scored_frames=True,
                output_fingerprints_checked=len(receipt["output_sha256"]))


def matched_crosscheck(matched, transfer_summary):
    import h5py
    import matplotlib.pyplot as plt

    receipt = check_receipt(matched)
    cfg = document(matched / "source_snapshot/tum_camera_matched_spec.json")["tum-camera-matched-nyu"]
    prior = OUT / f"camera-overlap-{cfg['nyu_overlap_attempt']:03d}"
    transfer = OUT / f"tum-camera-transfer-{cfg['tum_transfer_attempt']:03d}"
    scoring = document(transfer / "source_snapshot/tum_camera_spec.json")["tum-camera-transfer"]
    report = document(matched / "result.json")
    listing = rows(matched / "per-frame.csv")
    lookup = defaultdict(dict)
    for row in listing:
        key = (row["domain"], f"{row['mode']}_{row['action']}")
        idx = int(row["id"])
        assert idx not in lookup[key]
        lookup[key][idx] = row
    all_ids = list(lookup["all", "auto_raw"])
    dev_core.legacy.assert_development(all_ids)
    assert len(all_ids) == 80 and len(listing) == 1920
    for domain, results in report["domains"].items():
        estimates = {}
        for method, stored in results["methods"].items():
            raw = lookup[domain, method]
            assert list(raw) == all_ids
            estimates[method] = np.array([float(r["absrel"]) for r in raw.values()])
            assert np.isclose(estimates[method].mean(), stored, rtol=0, atol=1e-12)
        for action, effects in results["paired"].items():
            a, b = [estimates[f"{mode}_{action}"] - estimates[f"{mode}_raw"] for mode in ("auto", "given")]
            assert np.isclose((b - a).mean(), effects["interaction"]["mean"], rtol=0, atol=1e-12)
    selected = all_ids[2::7]
    _, _, fold, calibration_bank, _ = cv_tables()
    with h5py.File(DATA, "r") as h5, np.load(prior / "nominal-depths.npz", allow_pickle=False) as nominal:
        for idx in selected:
            sensor = h5["rawDepths"][idx].T.astype(np.float32)
            rgb = h5["images"][idx].transpose(2, 1, 0)
            model = calibration_bank[str(fold[idx])]["risk_strict"]
            for mode, base in (("auto", dev_core.legacy.pred(idx)), ("given", nominal[f"nominal_{idx}"])):
                corrected = calibration.apply(base, model, rgb)
                for domain, support in masks(sensor, scoring).items():
                    target = sensor[CI][support].astype(np.float64)
                    for label, value in (("raw", base), ("strict", corrected)):
                        prediction = np.clip(value[CI][support], .001, 10).astype(np.float64)
                        got = own_score(target, prediction)["absrel"]
                        saved = lookup[domain, f"{mode}_{label}"][idx]
                        assert int(saved["pixels"]) == len(target) and np.isclose(float(saved["absrel"]), got, rtol=0, atol=1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), layout="constrained")
    names = ("NYUv2", "TUM")
    nyu = report["domains"]["all"]
    tum = transfer_summary["domains"]["all"]
    main = (nyu["methods"], {key: row["absrel"] for key, row in tum["equal_recording_mean"].items()})
    for x, mode, color in ((0, "auto", "#286e83"), (1, "given", "#267e6b")):
        start = .15 + x * .20
        for k, method in enumerate(("raw", "strict")):
            loc = np.arange(2) + start + k * .075
            vals = [100 * block[f"{mode}_{method}"] for block in main]
            name = ("Auto K" if mode == "auto" else "Known K") + (" + NYU map" if k else "")
            axes[0].bar(loc, vals, width=.064, color=color, alpha=1 if k else .55, label=name)
    axes[0].set(title="Same direct-depth support rules", xticks=np.arange(2) + .30, xticklabels=names, ylabel="Mean AbsRel (%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, ncols=2)
    axes[0].set_ylim(0, max(r[f"{m}_strict"] for r in main for m in ("auto", "given")) * 124)
    for i, (effect, label, color) in enumerate((("known", "Supply camera intrinsics", "#267e6b"), ("interact", "Change in map effect", "#286e83"))):
        metrics = (nyu["known_vs_auto"], tum["paired_absrel_changes"]["camera_on_raw"]) if effect == "known" else (
            nyu["paired"]["strict"]["interaction"], tum["paired_absrel_changes"]["interaction"])
        for j, row in enumerate(metrics):
            center = 100 * row["mean"]
            lo, hi = (100 * q for q in row["CI95"])
            axes[1].errorbar(center, j + (i - .5) * .24, xerr=[[center - lo], [hi - center]], color=color, fmt="o", capsize=3,
                             label=label if j == 0 else None)
    axes[1].axvline(0, color="#777", lw=.8)
    axes[1].set(title="Paired changes", xlabel="AbsRel change (percentage points)", yticks=(0, 1), yticklabels=names, ylim=(1.55, -.55))
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    figure_path = OUT / f"{matched.name}-comparison.png"
    fig.savefig(figure_path, dpi=158)
    plt.close(fig)
    return dict(records=len(listing), independently_replayed_nyu_development_ids=selected,
                output_fingerprints_checked=len(receipt["output_sha256"]), figure_sha256=fingerprints([figure_path]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer-attempt", type=int, required=True)
    parser.add_argument("--refit-attempt", type=int)
    parser.add_argument("--matched-nyu-attempt", type=int)
    args = parser.parse_args()
    transfer = OUT / f"tum-camera-transfer-{args.transfer_attempt:03d}"
    complete = check_receipt(transfer)
    inputs_cfg = document(transfer / "source_snapshot/tum_camera_spec.json")
    cfg = inputs_cfg["tum-camera-transfer"]
    prepared = OUT / f"tum-camera-inputs-{cfg['input_attempt']:03d}"
    frozen_inputs = check_receipt(prepared)
    roster_path = prepared / "roster.json"
    roster = document(roster_path)
    listed = rows(transfer / "per-frame.csv")
    scores = {(r["sequence"], int(r["frame"]), r["domain"], r["method"]): r for r in listed}
    assert len(listed) == len(scores) == len(METHODS) * len(DOMAINS) * sum(len(items) for items in roster.values())
    summary = document(transfer / "result.json")
    metadata = document(FORMAL / "FROZEN_PLAN.json")
    primary = next(m for m in metadata["methods"] if m["id"] == metadata["primary_method"])
    assert complete["input_sha256"][primary["source"]] == summary["frozen_nyu_map_sha256"] == primary["sha256"]
    pinned = FORMAL / primary["artifact"]
    assert dev_core.legacy.sha(pinned) == primary["sha256"]
    formal = fingerprints([FORMAL / "FROZEN_PLAN.json", FORMAL / "RESULTS.json"])
    assert all(complete["input_sha256"][name] == frozen_inputs["input_sha256"][name] == value for name, value in formal.items())
    frozen = document(pinned)["model"]
    maximum = 0.
    for sequence, records in roster.items():
        with np.load(prepared / f"{sequence}.npz", allow_pickle=False) as pack, np.load(transfer / f"{sequence}-predictions.npz", allow_pickle=False) as predictions:
            difference = verify_rows(scores, records, pack, predictions, sequence, cfg, frozen, summary["frozen_nyu_focal_exponent"])
        maximum = max(maximum, difference)
    assert maximum < 1e-10, maximum
    check_contrasts(summary, roster, scores)
    focus = rows(transfer / "focal-response.csv")
    expected = {(seq, row["frame"]) for seq, records in roster.items() for row in records
                if row["slot"] == 0 and row["block"] % cfg["focal_check_every_blocks"] == 0}
    assert {(r["sequence"], int(r["frame"])) for r in focus} == expected and len(focus) == len(expected)
    for row in focus:
        for name in ("center", "outer", "whole"):
            assert abs(float(row[f"{name}_axial"]) - float(row[f"{name}_radius"]) - float(row[f"{name}_ray_z"])) < 5e-7
    refit = None
    inputs = [prepared / "run.json", transfer / "run.json", Path(__file__)]
    if args.refit_attempt is not None:
        refit_folder = OUT / f"tum-camera-refit-{args.refit_attempt:03d}"
        refit = verify_refits(prepared, transfer, refit_folder, roster, cfg)
        inputs.append(refit_folder / "run.json")
    suffix = f"-refit-{args.refit_attempt:03d}" if args.refit_attempt is not None else ""
    matched = None
    if args.matched_nyu_attempt is not None:
        source = OUT / f"tum-camera-matched-nyu-{args.matched_nyu_attempt:03d}"
        assert document(source / "source_snapshot/tum_camera_matched_spec.json")["tum-camera-matched-nyu"]["tum_transfer_attempt"] == args.transfer_attempt
        matched = matched_crosscheck(source, summary)
        inputs.append(source / "run.json")
        suffix += f"-matched-nyu-{args.matched_nyu_attempt:03d}"
    target = OUT / f"tum-camera-verification-{args.transfer_attempt:03d}{suffix}.json"
    dev_core.dump(target, dict(status="verified", frames=summary["frames"], records=len(listed), largest_metric_difference=maximum,
                              focal_decompositions=len(focus), output_fingerprints_checked=len(complete["output_sha256"]) + len(frozen_inputs["output_sha256"]),
                              sequence_interactions_checked=len(DOMAINS)*len(roster), frozen_nyu_primary_sha256=primary["sha256"],
                              refit=refit, matched_nyu=matched, receipt_sha256=fingerprints(inputs),
                              formal_test_receipts=formal))
    print(target)


if __name__ == "__main__":
    main()
