"""Evaluate fixed few-label calibration budgets on other TUM recordings."""

from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean
import sys

from pilot_io import ROOT, dev_core, document, run
from protocol import CI
from depth_curve import apply_map, fit_curve, fit_scale
from tum_camera_inputs import OUT
from tum_camera_refit import MODES, load_roster, sample
from tum_camera_transfer import BANDS, reference_masks

import numpy as np


STAGE = "tum-target-labels"
SPEC = Path(__file__).with_name("tum_target_labels_spec.json")
BASELINES = ("raw", "nyu_frozen", "nyu_matched_curve")
TARGETS = ("target_scale", "target_curve")
METRICS = ("absrel", "signed", *(f"{b}_{name}" for b in BANDS for name in ("absrel", "signed")))


def related_runs(cfg):
    transfer = OUT / f"tum-camera-transfer-{cfg['transfer_attempt']:03d}"
    config = transfer / "source_snapshot/tum_camera_spec.json"
    camera_cfg = document(config)["tum-camera-transfer"]
    images = OUT / f"tum-camera-inputs-{camera_cfg['input_attempt']:03d}"
    nyu = OUT / f"camera-overlap-{cfg['nyu_overlap_attempt']:03d}"
    curve_spec = nyu / "source_snapshot/camera_overlap_spec.json"
    return transfer, images, nyu, config, curve_spec, camera_cfg


def pairs_by_calibration(folder, roster):
    calibration = {}
    for seq in roster:
        with np.load(folder / f"{seq}.npz", allow_pickle=False) as file:
            calibration[seq] = file["input_camera"]
    pairs = {}
    for held, camera in calibration.items():
        train, = [seq for seq, other in calibration.items() if seq != held and np.array_equal(camera, other)]
        pairs[held] = train
    assert len(pairs) == 4 and all(pairs[train] == held for held, train in pairs.items())
    return pairs


def training_views(records, rng):
    """Twelve nested draws with separate temporal strata at each image budget."""
    by_block = defaultdict(list)
    for row in records:
        by_block[row["block"]].append(row["frame"])
    blocks = [by_block[block] for block in range(12)]
    assert set(by_block) == set(range(12)) and all(len(x) == 2 for x in blocks)
    for block in range(len(blocks)):
        first = int(rng.choice(blocks[block]))
        six = [int(rng.choice(blocks[g] + blocks[g + 1])) for g in range(0, len(blocks), 2)]
        six[block // 2] = first
        three = [int(rng.choice(six[g:g + 2])) for g in range(0, len(six), 2)]
        three[block // 4] = first
        yield block, {1: [first], 3: sorted(three), 6: sorted(six)}


def prepare_frame(arrays, row, cfg):
    i = row["frame"]
    depth = arrays["depth"][i]
    selected = reference_masks(depth, cfg)["all"]
    truth = depth[CI][selected].astype(np.float64)
    bands = np.searchsorted(cfg["near_far_cutoffs_m"], truth, side="right")
    counts = np.bincount(bands, minlength=len(BANDS))
    predictions = {name: arrays[name][i][CI][selected] for name in MODES}
    kept = dict(pixels=len(truth), **{f"{b}_pixels": int(n) for b, n in zip(BANDS, counts, strict=True)})
    return dict(frame=i, block=row["block"], truth=truth, bands=bands, counts=counts,
                predictions=predictions, coverage=kept)


def measures(estimate, frame, minimum):
    signed = estimate.astype(np.float64) / frame["truth"] - 1.
    output = {}
    for name, local in (("absrel", np.abs(signed)), ("signed", signed)):
        output[name] = float(local.mean())
        sums = np.bincount(frame["bands"], weights=local, minlength=len(BANDS))
        for b, total, count in zip(BANDS, sums, frame["counts"], strict=True):
            output[f"{b}_{name}"] = float(total / count) if count >= minimum else None
    return output


def evaluate(model, frame, mode, minimum):
    depth = apply_map(frame["predictions"][mode][None, :], model)[0]
    return measures(depth, frame, minimum)


def stored_baseline(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {(r["sequence"], int(r["frame"]), r["method"]): r for r in csv.DictReader(handle)
                if r["domain"] == "all" and r["method"] in {f"{m}_{k}" for m in MODES for k in ("raw", "strict")}}


def baseline_rows(sequence, frames, maps, previous, minimum):
    for mode in MODES:
        for frame in frames:
            index = frame["frame"]
            raw = evaluate({"kind": "identity"}, frame, mode, minimum)
            strict = previous[sequence, index, f"{mode}_strict"]
            original = previous[sequence, index, f"{mode}_raw"]
            for old in (original, strict):
                assert all(int(old[key]) == val for key, val in frame["coverage"].items())
            for k, v in raw.items():
                assert original[k] == "" if v is None else abs(float(original[k]) - v) < 1e-12
            frozen = {key: float(strict[key]) if strict[key] else None for key in METRICS}
            matched = evaluate(maps[mode]["curve"], frame, mode, minimum)
            for method, scores in zip(BASELINES, (raw, frozen, matched), strict=True):
                yield dict(sequence=sequence, frame=index, block=frame["block"], mode=mode,
                           method=method, images=0, draw=-1, **scores)


def fit_models(sampled, ids, mode, curve_cfg):
    prediction, truth = sampled[mode][ids], sampled["depth"][ids]
    scale = dict(kind="scale", scale=fit_scale(prediction, truth))
    curve, info = fit_curve(prediction, truth, **curve_cfg)
    if not (info["success"] and info["feasible"]):
        curve = {"kind": "identity"}
    return dict(target_scale=scale, target_curve=curve), info


def average_metrics(rows):
    scores = {}
    for key in METRICS:
        finite = [r[key] for r in rows if r[key] is not None]
        scores[key] = fmean(finite) if finite else None
    return scores


def summaries(rows):
    recording_groups = defaultdict(list)
    for row in rows:
        key = (row["mode"], row["method"], row["images"], row["sequence"])
        recording_groups[key].append(row)
    groups = defaultdict(list)
    individual = []
    for (mode, action, budget, seq), items in sorted(recording_groups.items()):
        entry = dict(mode=mode, method=action, images=budget, sequence=seq,
                     draws=len({r["draw"] for r in items}), **average_metrics(items))
        individual.append(entry)
        groups[mode, action, budget].append(entry)
    overall = [dict(mode=mode, method=action, images=budget, recordings=len(items), **average_metrics(items))
               for (mode, action, budget), items in sorted(groups.items())]
    return individual, overall


def paired_changes(rows, threshold):
    scores = {(r["sequence"], r["frame"], r["mode"], r["images"], r["draw"], r["method"]): r["absrel"] for r in rows}
    groups = defaultdict(list)
    for row in rows:
        sequence, i, mode, n, draw, method = (row[k] for k in ("sequence", "frame", "mode", "images", "draw", "method"))
        if method in TARGETS:
            delta = row["absrel"] - scores[sequence, i, mode, 0, -1, "raw"]
            groups[mode, n, method, "raw"].append((sequence, draw, delta))
        if method == "target_curve":
            delta = row["absrel"] - scores[sequence, i, mode, n, draw, "target_scale"]
            groups[mode, n, method, "target_scale"].append((sequence, draw, delta))
    results = []
    for (mode, n, action, control), items in sorted(groups.items()):
        by_seq, by_draw = defaultdict(list), defaultdict(list)
        for seq, draw, change in items:
            by_seq[seq].append(change)
            by_draw[draw].append(change)
        sequence_means = {seq: fmean(v) for seq, v in by_seq.items()}
        draw_means = [fmean(v) for v in by_draw.values()]
        results.append(dict(mode=mode, images=n, method=action, control=control, mean_change=fmean(sequence_means.values()),
                            recording_changes=sequence_means, improving_draws=sum(v < 0. for v in draw_means),
                            draws=len(draw_means), draw_range=[min(draw_means), max(draw_means)],
                            harmed_frame_draws=sum(v > threshold for _, _, v in items), frame_draws=len(items)))
    return results


def plot(out, scores, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_scores = {(r["mode"], r["method"], r["images"]): r for r in scores}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained", sharey=True)
    for mode, label, ax in zip(("given", "auto"), ("Given intrinsics", "Automatic intrinsics"), axes, strict=True):
        for method, name, color in (("raw", "Raw", "#676e77"), ("nyu_frozen", "Frozen NYU map", "#a37a56")):
            ax.axhline(100 * all_scores[mode, method, 0]["absrel"], ls="--", lw=1.2, label=name, color=color)
        for method, name, color in (("target_scale", "Target scale", "#176e83"), ("target_curve", "Target curve", "#348561")):
            values = [100 * all_scores[mode, method, n]["absrel"] for n in budgets]
            ax.plot(budgets, values, "o-", lw=1.5, ms=4, label=name, color=color)
        ax.set(title=label, xlabel="Labeled training views", xticks=budgets)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Held-recording AbsRel (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    transfer, images, nyu, old_spec, curve_spec, camera_cfg = related_runs(cfg)
    roster = document(images / "roster.json")
    dependency = {
        images: ["roster.json", *(f"{s}.npz" for s in roster)],
        transfer: ["per-frame.csv", *(f"{s}-predictions.npz" for s in roster)],
        nyu: ["fitted-maps.json"],
    }
    files = [old_spec, curve_spec, *(folder / file for folder, names in dependency.items() for file in (*names, "run.json"))]
    extra = [Path(sys.modules[key].__file__) for key in ("depth_curve", "protocol", "tum_camera_refit", "tum_camera_transfer", "tum_camera_inputs")]
    with run(STAGE, Path(__file__), files, extra, SPEC) as (out, cfg):
        hashed = document(out / "run.json")["input_sha256"]
        for folder, names in dependency.items():
            as_run = document(folder / "run.json")
            assert as_run["status"] == "completed"
            for name in names:
                key = (folder / name).relative_to(ROOT).as_posix()
                assert hashed[key] == as_run["output_sha256"][key]
        columns = cfg["images_per_fit"]
        assert columns == [1, 3, 6] and all(len(r) == 24 for r in roster.values())
        pairs = pairs_by_calibration(images, roster)
        data = load_roster(images, roster, transfer)
        samples, indices = sample(data, cfg, camera_cfg)
        np.savez_compressed(out / "training-pixels.npz", **indices)
        prior = stored_baseline(transfer / "per-frame.csv")
        maps = document(nyu / "fitted-maps.json")["models"]
        nyu_maps = {"auto": maps["auto"], "given": maps["nominal"]}
        curve_cfg = document(curve_spec)["camera-overlap"]["curve"]
        rng = np.random.default_rng(cfg["frame_seed"])
        minimum = camera_cfg["minimum_band_pixels"]
        scores, coverage, selections, fitted = [], [], [], []
        for held, train in pairs.items():
            frames = [prepare_frame(data[held], row, camera_cfg) for row in roster[held]]
            coverage.extend(dict(sequence=held, frame=f["frame"], **f["coverage"]) for f in frames)
            scores.extend(baseline_rows(held, frames, nyu_maps, prior, minimum))
            draws = list(training_views(roster[train], rng))
            for draw, budgets in draws:
                for n, chosen in budgets.items():
                    chosen_truth = samples[train]["depth"][chosen]
                    far_count = int((chosen_truth >= camera_cfg["near_far_cutoffs_m"][-1]).sum())
                    selections.append(dict(sequence=held, training_sequence=train, draw=draw, images=n,
                                           fit_frames=" ".join(str(x) for x in chosen),
                                           fit_pixels=chosen_truth.size, far_fit_pixels=far_count))
                    for mode in MODES:
                        models, diagnostics = fit_models(samples[train], chosen, mode, curve_cfg)
                        fitted.append(dict(sequence=held, training_sequence=train, draw=draw, images=n, mode=mode,
                                           fit_frames=chosen, models=models, diagnostics=diagnostics))
                        for method, model in models.items():
                            scores.extend(dict(sequence=held, frame=frame["frame"], block=frame["block"], mode=mode,
                                               method=method, images=n, draw=draw, **evaluate(model, frame, mode, minimum))
                                          for frame in frames)
            print(f"Fit on {train}; scored {held} on all {len(frames)} sampled views", flush=True)
        per_recording, overall = summaries(scores)
        changes = paired_changes(scores, camera_cfg["frame_harm_threshold_absrel"])
        for name, items in (("held-out-scores", scores), ("reference-coverage", coverage), ("training-views", selections),
                            ("by-recording", per_recording)):
            dev_core.csvout(out / f"{name}.csv", items)
        dev_core.dump(out / "fitted-maps.json", fitted)
        plot(out / "few-label-transfer.png", overall, columns)
        band_frames = {seq: {b: sum(r["sequence"] == seq and r[f"{b}_pixels"] >= minimum for r in coverage) for b in BANDS} for seq in pairs}
        dev_core.dump(out / "result.json", dict(protocol=cfg["protocol"], paired_train_recordings=pairs, test_frames=len(coverage),
                      budgets=columns, repetitions=12, bands=band_frames, score_rows=len(scores), fitted_models=len(fitted),
                      solver_fallbacks=sum(r["models"]["target_curve"]["kind"] != "curve" for r in fitted),
                      means=overall, paired_absrel_changes=changes))


if __name__ == "__main__":
    main()
