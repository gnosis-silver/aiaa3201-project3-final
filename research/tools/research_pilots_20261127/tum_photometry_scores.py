"""Separate endpoint selection, rejection, and depth response on fixed TUM tracks."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from tum_photometry_replay import MODELS, OUT, SPEC, STAGE as REPLAY, allowed, csv_rows, edit_frame, pair_key, sources_for
from tum_video_geometry import bilinear
from tum_video_truth import by_clip, recording_means


STAGE = "tum-photometry-scores"
FLOW_METRICS = ("inside", "epe_px", "raw_close", "cycle_close", "kept", "kept_close", "kept_wrong")


def flow_metrics(values, distance, mask, limit):
    points, distance = values[mask], distance[mask]
    inside = points[:, 4] > 0
    close = inside & (distance <= limit)
    cycle = inside & (points[:, 2] < 1.5)
    kept = allowed(points)
    result = dict(inside=inside.mean(), epe_px=distance.mean(), raw_close=close.mean(),
                  cycle_close=(close & cycle).mean(), kept=kept.mean(), kept_close=(kept & close).mean(),
                  kept_wrong=(kept & ~close).mean())
    if points.shape[1] == 6:
        counterfactual = cycle & (points[:, 5] < 20)
        result.update(clean_photo_close=(counterfactual & close).mean(), clean_photo_wrong=(counterfactual & ~close).mean())
    return result


def mean_error(value, target, mask):
    return float(np.mean(abs(value[mask] - target[mask])))


def motion_metrics(first, last_old, first_new, last_new, track, of, ef, gain, domains, minimum):
    xy = track[:, :2].astype(int)
    x, y = xy.T
    geom = track[:, 2:4]
    actual = 1. / track[:, 5] - 1. / track[:, 4]
    sensor = 1. / track[:, 6] - 1. / track[:, 4]
    initial, updated_initial = first[y, x].astype(float), first_new[y, x].astype(float)
    end_original, end_changed = bilinear(last_old, geom), bilinear(last_new, geom)
    pred_original = gain * (end_original - initial)
    pred_changed = gain * (end_changed - updated_initial)
    terminal_only = gain * (end_changed - initial)
    for area, mask in domains.items():
        if mask.sum() < minimum:
            continue
        yield dict(domain=area, points=int(mask.sum()), reference_motion_abs=float(abs(actual[mask]).mean()),
                   geom_original=mean_error(pred_original, actual, mask), geom_edit=mean_error(pred_changed, actual, mask),
                   sensor_original=mean_error(pred_original, sensor, mask), sensor_edit=mean_error(pred_changed, sensor, mask),
                   geom_terminal_only=mean_error(terminal_only, actual, mask),
                   initial_depth_drift=float(gain * abs(updated_initial[mask] - initial[mask]).mean()),
                   terminal_depth_drift=float(gain * abs(end_changed[mask] - end_original[mask]).mean()),
                   signed_change_drift=float((pred_changed[mask] - pred_original[mask]).mean()))

    common = (of[:, 4] > 0) & (ef[:, 4] > 0)
    jointly_kept = allowed(of) & allowed(ef)
    if common.sum() < minimum:
        return
    actual = actual[common]
    ones = np.ones(len(actual), dtype=bool)
    old_uv, changed_uv = of[common, :2], ef[common, :2]
    a, b = initial[common], updated_initial[common]
    changes = np.stack((gain * (bilinear(last_old, old_uv) - a), gain * (bilinear(last_old, changed_uv) - a),
                        gain * (bilinear(last_new, old_uv) - b), gain * (bilinear(last_new, changed_uv) - b)))
    for domain, mask in (("common_in_bounds", ones), ("common_passes_checks", jointly_kept[common])):
        if mask.sum() < minimum:
            continue
        e00, e10, e01, e11 = [mean_error(p, actual, mask) for p in changes]
        yield dict(domain=domain, points=int(mask.sum()), reference_motion_abs=float(abs(actual[mask]).mean()),
                   flow_baseline=e00, flow_only=e10, depth_only=e01, both=e11,
                   flow_effect=.5 * ((e10 - e00) + (e11 - e01)),
                   depth_effect=.5 * ((e01 - e00) + (e11 - e10)), interaction=e11 - e10 - e01 + e00)


def summarize(rows, keys, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, members in grouped.items():
        for kind in ("all", "push", "rotation"):
            part = [r for r in members if kind == "all" or r["kind"] == kind]
            if not part:
                continue
            values = {}
            for metric in metrics:
                means = recording_means(by_clip([(r, r[metric]) for r in part if r.get(metric) is not None]))
                if means:
                    values[metric] = dict(mean=float(np.mean(list(means.values()))), by_recording=means)
            output.append(dict(zip(keys, key, strict=True), kind=kind, pairs=len(part),
                               recordings=len({r["sequence"] for r in part}), points=sum(r["points"] for r in part), metrics=values))
    return output


GEOM_METRICS = ("reference_motion_abs", "geom_original", "geom_edit", "sensor_original", "sensor_edit", "geom_terminal_only",
                "initial_depth_drift", "terminal_depth_drift", "signed_change_drift")
PATH_METRICS = ("flow_baseline", "flow_only", "depth_only", "both", "flow_effect", "depth_effect", "interaction")
EDIT_METRICS = tuple(prefix + k for prefix in ("original_", "edit_") for k in FLOW_METRICS)


def render(path, flow, motion, conditions, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    labels = ["Original", "Global affine", "Clipped gain", "Shading"]
    x = np.arange(len(labels))
    for row, lag in zip(axes, (1, 15), strict=True):
        ax, depth_ax = row
        flow_rows = {r["condition"]: r for r in flow if r["lag"] == lag and r["kind"] == "all" and r["domain"] == "geometry"}
        baseline = flow_rows[conditions[0]]["metrics"]
        for offset, name, caption, color in ((-.16, "raw_close", "Correct candidate", "#357a8b"),
                                             (.16, "kept_close", "Correct and accepted", "#d08149")):
            values = [baseline["original_" + name]["mean"], *[flow_rows[c]["metrics"]["edit_" + name]["mean"] for c in conditions]]
            ax.bar(x + offset, 100 * np.asarray(values), .28, label=caption, color=color)
        ax.set(title=f"Optical flow · lag {lag}", ylabel="Reference points within 1.5 px (%)", ylim=(0, 100))
        depth_rows = {(r["model"], r["condition"]): r for r in motion
                      if r["size"] == size and r["lag"] == lag and r["kind"] == "all" and r["domain"] == "geometry"}
        for model, color in zip(MODELS, ("#963e69", "#26856b"), strict=True):
            y = [depth_rows[model, conditions[0]]["metrics"]["geom_original"]["mean"],
                 *[depth_rows[model, c]["metrics"]["geom_edit"]["mean"] for c in conditions]]
            depth_ax.plot(x, y, "o-", color=color, label=model)
        depth_ax.set(title=f"Depth at verified endpoints · lag {lag}", ylabel="Inverse-depth change MAE (m⁻¹)", ylim=(0, None))
        for item in row:
            item.set_xticks(x, labels)
            item.grid(axis="y", alpha=.22)
    for ax in axes[0]:
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    spec = document(SPEC)
    cfg = spec[REPLAY]
    sc = spec[STAGE]
    replay = OUT / f"{REPLAY}-{sc['replay_attempt']:03d}"
    frozen_cfg = document(replay / "source_snapshot/tum_photometry_spec.json")[REPLAY]
    assert cfg == frozen_cfg
    truth, images, models, _ = sources_for(cfg)
    plan = document(replay / "plan.json")
    attached = {
        replay: [replay / name for name in ("plan.json", "result.json", "replays.csv", "flow-samples.npz")],
        truth: [truth / name for name in ("tracks.npz", "calibration.csv", "model-pairs.csv")],
        images: [], models: [],
    }
    by_case = defaultdict(list)
    for p in plan:
        by_case[p["clip"]].append(p)
    for folder in (replay, images, models):
        attached[folder].extend(folder / f"{clip}.npz" for clip in by_case)
    refs = [p for base, files in attached.items() for p in (base / "run.json", *files)]
    deps = [Path(sys.modules[name].__file__) for name in ("tum_photometry_replay", "tum_video_truth", "tum_video_geometry", "camera_math")]
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), refs, deps, SPEC) as (out, sc):
        bound = document(out / "run.json")["input_sha256"]
        for base, files in attached.items():
            prior = document(base / "run.json")
            assert prior["status"] == "completed"
            for p in files:
                key = p.relative_to(ROOT).as_posix()
                assert bound[key] == prior["output_sha256"][key]
        gains = {(r["clip"], int(r["input_size"]), r["model"]): float(r["gain"]) for r in csv_rows(truth / "calibration.csv")}
        old_scores = {(r["clip"], int(r["first"]), int(r["last"]), int(r["input_size"]), r["model"]): r
                      for r in csv_rows(truth / "model-pairs.csv") if r["domain"] == "geometry"}
        minimum = sc["minimum_subset_points"]
        flow_scores, depth_scores = [], []
        restored = set()
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks, np.load(replay / "flow-samples.npz", allow_pickle=False) as flow:
            for clip, cases in by_case.items():
                with (np.load(images / f"{clip}.npz", allow_pickle=False) as raw,
                      np.load(models / f"{clip}.npz", allow_pickle=False) as clean,
                      np.load(replay / f"{clip}.npz", allow_pickle=False) as predictions):
                    rgb = raw["rgb"]
                    clean_depth = {k: clean[k] for k in clean.files}
                    for pair in cases:
                        i, j = pair["first"], pair["last"]
                        tag = pair_key(pair)
                        ident = {k: pair[k] for k in ("clip", "sequence", "kind", "lag", "first", "last")}
                        track = tracks[tag]
                        ordinary = flow[tag + "/original"]
                        old_epe = np.linalg.norm(ordinary[:, :2] - track[:, 2:4], axis=1)
                        actual = 1. / track[:, 5] - 1. / track[:, 4]
                        sensor = 1. / track[:, 6] - 1. / track[:, 4]
                        low_change = cfg["reference_low_motion_inverse_m"]
                        entire = np.ones(len(track), dtype=bool)
                        for condition, recipe in cfg["conditions"].items():
                            changed = flow[tag + "/" + condition]
                            new_epe = np.linalg.norm(changed[:, :2] - track[:, 2:4], axis=1)
                            domains = {"geometry": entire, "low_true_change": (abs(actual) <= low_change) & (abs(sensor) <= low_change)}
                            if condition == "clipped_gain":
                                _, clipped = edit_frame(rgb[j], recipe)
                                width = sc["local_clipping_window_px"]
                                local = cv2.boxFilter(clipped.astype(np.float64), cv2.CV_64F, (width, width),
                                                      borderType=cv2.BORDER_REFLECT101)
                                shares = bilinear(local, track[:, 2:4])
                                domains.update(no_local_clipping=shares == 0., heavy_local_clipping=shares >= sc["local_clipping_fraction"])
                            for domain, mask in domains.items():
                                if mask.sum() < minimum:
                                    continue
                                results = {}
                                for label, p, d in (("original", ordinary, old_epe), ("edit", changed, new_epe)):
                                    values = flow_metrics(p, d, mask, cfg["reference_pixel_tolerance"])
                                    results.update({label + "_" + k: v for k, v in values.items()})
                                flow_scores.append(dict(**ident, condition=condition, domain=domain, points=int(mask.sum()), **results))
                            smaller = pair["conditions_by_size"].get(str(cfg["sensitivity_size"]), [])
                            for number, conditions in pair["conditions_by_size"].items():
                                size = int(number)
                                if condition not in conditions:
                                    continue
                                a_last, b_first, b_last = predictions[f"{tag}/{size}/{condition}"]
                                for model in MODELS:
                                    old = clean_depth[f"{size}_{model}"]
                                    new_i, new_j = (old[i], a_last) if model == "DAv2" else (b_first, b_last)
                                    key = clip, i, j, size, model
                                    for v in motion_metrics(old[i], old[j], new_i, new_j, track, ordinary, changed, gains[clip, size, model], domains, minimum):
                                        if v["domain"] == "geometry":
                                            hist = old_scores[key]
                                            assert int(hist["points"]) == v["points"]
                                            assert abs(v["geom_original"] - float(hist["physical_error"])) <= 1e-12
                                            assert abs(v["sensor_original"] - float(hist["sensor_error"])) <= 1e-12
                                            restored.add(key)
                                        depth_scores.append(dict(**ident, condition=condition, size=size, model=model,
                                                                 in_size_comparison=condition in smaller, **v))
                print(f"{clip}: scored the common reference and the two output paths", flush=True)
        flow_summary = summarize(flow_scores, ("lag", "condition", "domain"), (*EDIT_METRICS, "edit_clean_photo_close", "edit_clean_photo_wrong"))
        keys = ("size", "lag", "condition", "model", "domain")
        motion_summary = summarize(depth_scores, keys, (*GEOM_METRICS, *PATH_METRICS))
        sensitivity = summarize([r for r in depth_scores if r["in_size_comparison"]], keys, (*GEOM_METRICS, *PATH_METRICS))
        expected = {(p["clip"], p["first"], p["last"], int(size), model)
                    for p in plan for size in p["conditions_by_size"] for model in MODELS}
        assert restored == expected
        dev_core.csvout(out / "flow-by-pair.csv", flow_scores)
        dev_core.csvout(out / "motion-by-pair.csv", depth_scores)
        render(out / "brightness-paths.png", flow_summary, motion_summary, list(cfg["conditions"]), cfg["primary_size"])
        dev_core.dump(out / "result.json", dict(scope=cfg["protocol"], replay=replay.name,
                      aggregation="Points within pairs, pairs within clips, clips within recordings, then recordings weighted equally.",
                      reproduced_original_depth_rows=len(restored), flow_rows=len(flow_scores), motion_rows=len(depth_scores),
                      flow=flow_summary, motion=motion_summary, matched_input_size_comparison=sensitivity))


if __name__ == "__main__":
    main()
