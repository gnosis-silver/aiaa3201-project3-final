"""Compare camera input and frozen NYU calibration on synchronized TUM sensor depths."""

from collections import defaultdict
from pathlib import Path
import os
import subprocess
import sys

from pilot_io import FORMAL, ROOT, dev_core, document, fingerprints, run
from protocol import CI, calibration
from nyu import CHECKPOINT, MANIFEST, REPOSITORY, inference
from focal_response import FOCAL_SPEC, ray_and_radius, replay_camera, split_response
from tum_camera_inputs import OUT, SPECIFICATION

import cv2
import numpy as np


PRIMARY = ("auto_raw", "auto_strict", "given_raw", "given_strict")
METHODS = (*PRIMARY, "focal_only_raw", "focal_ratio_raw", "frozen_power_raw")
DOMAINS = ("all", "smooth", "wider")
BANDS = ("near", "middle", "far")
COMPARISONS = {
    "camera_on_raw": ("given_raw", "auto_raw"),
    "correction_on_auto": ("auto_strict", "auto_raw"),
    "correction_on_given": ("given_strict", "given_raw"),
    "given_vs_corrected_auto": ("given_raw", "auto_strict"),
    "known_focal_at_auto_center": ("focal_only_raw", "auto_raw"),
    "known_center_after_focal": ("given_raw", "focal_only_raw"),
    "full_focal_ratio": ("focal_ratio_raw", "auto_raw"),
    "nyu_frozen_focal_power": ("frozen_power_raw", "auto_raw"),
}


def reference_masks(depth, config):
    low, high = config["reference_range_m"]
    wide_low, wide_high = config["range_sensitivity_m"]
    inclusive = (depth >= low) & (depth <= high)
    wide = (depth >= wide_low) & (depth <= wide_high)
    win = config["smooth_support_window_px"]
    element = np.ones((win, win), dtype=np.uint8)
    continuous = cv2.erode(inclusive.astype(np.uint8), element, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    span = cv2.dilate(depth, element) - cv2.erode(depth, element)
    limit = np.maximum(config["smooth_support_absolute_span_m"], config["smooth_support_relative_span"] * depth)
    return dict(all=inclusive[CI], smooth=(continuous & (span <= limit))[CI], wider=wide[CI])


def score(depth, prediction, mask, config):
    reference = depth[CI][mask].astype(np.float64)
    pred = np.clip(prediction[CI][mask], .001, 10).astype(np.float64)
    assert len(pred) > 400 and np.isfinite(pred).all()
    signed = pred / reference - 1
    error = np.abs(signed)
    ratio = np.maximum(pred / reference, reference / pred)
    bounds = (-np.inf, *config["near_far_cutoffs_m"], np.inf)
    out = dict(pixels=len(pred), absrel=float(error.mean()), signed=float(signed.mean()),
               rmse=float(np.sqrt(np.square(pred - reference).mean())), delta1=float(np.mean(ratio < 1.25)))
    for name, (low, high) in zip(BANDS, zip(bounds[:-1], bounds[1:], strict=True), strict=True):
        choose = (reference >= low) & (reference < high)
        count = int(choose.sum())
        needed = config["minimum_band_pixels"]
        out[f"{name}_pixels"] = count
        out[f"{name}_absrel"] = float(error[choose].mean()) if count >= needed else None
        out[f"{name}_signed"] = float(signed[choose].mean()) if count >= needed else None
    assert sum(out[f"{name}_pixels"] for name in BANDS) == out["pixels"]
    return out


def cases_for_frame(model, rgb, camera, frozen, exponent):
    auto, camera_estimated = inference(model, rgb)
    known, _ = inference(model, rgb, camera)
    focal_matrix = camera_estimated.copy()
    focal_matrix[0, 0], focal_matrix[1, 1] = camera[0, 0], camera[1, 1]
    focal, _ = inference(model, rgb, focal_matrix)
    focal_ratio = float(np.sqrt((camera[0, 0] * camera[1, 1]) / (float(camera_estimated[0, 0]) * float(camera_estimated[1, 1]))))
    temp = dict(auto_raw=auto, auto_strict=calibration.apply(auto, frozen, rgb),
                given_raw=known, given_strict=calibration.apply(known, frozen, rgb), focal_only_raw=focal,
                focal_ratio_raw=auto * focal_ratio, frozen_power_raw=auto * (focal_ratio ** exponent))
    return temp, camera_estimated, focal_ratio


def read_response(model, rgb, camera, sample, cfg):
    native = {}
    hook = model.pixel_decoder.register_forward_hook(lambda module, args, output: ray_and_radius(module, args, output, native))
    try:
        lo, hi = cfg["focal_factors"]
        results = []
        for scale in (lo, hi):
            variant = camera.copy()
            variant[0, 0] *= scale
            variant[1, 1] *= scale
            results.append(replay_camera(model, rgb, variant, native))
    finally:
        hook.remove()
    a, b = results
    yy, xx = np.indices(a["ray_z"].shape, dtype=np.float32)
    centered = np.hypot((yy + .5) / yy.shape[0] - .5, (xx + .5) / xx.shape[1] - .5)
    interior = (xx >= .07 * xx.shape[1]) & (xx < .93 * xx.shape[1]) & (yy >= .10 * xx.shape[0]) & (yy < .90 * xx.shape[0])
    masks = {"whole": interior, "center": interior & (centered <= .15), "outer": interior & (centered >= .35)}
    log_shift = np.log(hi / lo)
    pieces = {f"{region}_{term}": effect for region, use in masks.items()
              for term, effect in split_response(a, b, use, log_shift).items()}
    output_response = np.log(b["z"][CI][sample] / a["z"][CI][sample]) / log_shift
    return dict(**pieces, z_sensor_domain_median=float(np.median(output_response)),
                z_sensor_domain_q10=float(np.quantile(output_response, .1)), z_sensor_domain_q90=float(np.quantile(output_response, .9)))


def average_equal_recordings(array_by_recording):
    return float(np.mean([np.mean(values) for values in array_by_recording.values()]))


def paired_interval(diffs, info, cfg):
    recordings = defaultdict(lambda: defaultdict(list))
    for delta, row in zip(diffs, info, strict=True):
        recordings[row["sequence"]][int(row["block"])].append(delta)
    blocks = {seq: np.array([np.mean(vals) for _, vals in sorted(group.items())]) for seq, group in recordings.items()}
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    band = [(values[rng.integers(0, len(values), (cfg["bootstrap_repetitions"], len(values)))].mean(axis=1)) for values in blocks.values()]
    spread = np.mean(band, axis=0)
    return dict(mean=average_equal_recordings(blocks), CI95=np.quantile(spread, [.025, .975]),
                means_by_recording={seq: float(vals.mean()) for seq, vals in blocks.items()},
                frames=int(len(info)), blocks_by_recording={seq: len(vals) for seq, vals in blocks.items()},
                worsened=int((diffs > 0).sum()), improved=int((diffs < 0).sum()),
                worsened_by_more_than_2pp=int((diffs > cfg["frame_harm_threshold_absrel"]).sum()))


def summarize(rows, cfg):
    out = {}
    for domain in DOMAINS:
        values = [row for row in rows if row["domain"] == domain]
        keys = list(dict.fromkeys((r["sequence"], r["frame"]) for r in values))
        methods = {name: {(r["sequence"], r["frame"]): r for r in values if r["method"] == name} for name in METHODS}
        assert all(set(v) == set(keys) for v in methods.values())
        info = [methods["auto_raw"][key] for key in keys]
        recordings = list(dict.fromkeys(row["sequence"] for row in info))
        groups = {seq: np.array([row["sequence"] == seq for row in info]) for seq in recordings}
        counts = {seq: {region: sum(row[f"{region}_pixels"] >= cfg["minimum_band_pixels"] for row in info if row["sequence"] == seq)
                        for region in BANDS} for seq in recordings}
        metrics = ("absrel", "rmse", "delta1", "signed", *(f"{band}_{k}" for band in BANDS for k in ("absrel", "signed")))
        pack = {metric: {method: np.array([r[key][metric] for key in keys], dtype=np.float64) for method, r in methods.items()} for metric in metrics}
        mean = {seq: {} for seq in recordings}
        for seq, inside in groups.items():
            for method in METHODS:
                mean[seq][method] = {}
                for metric, values in pack.items():
                    use = inside & np.isfinite(values[method])
                    mean[seq][method][metric] = float(values[method][use].mean()) if use.any() else None
        error = pack["absrel"]
        effects = {effect: paired_interval(error[method] - error[control], info, cfg)
                   for effect, (method, control) in COMPARISONS.items()}
        interaction = (error["given_strict"] - error["given_raw"]) - (error["auto_strict"] - error["auto_raw"])
        effects["interaction"] = paired_interval(interaction, info, cfg)
        aggregate = {}
        for method in METHODS:
            aggregate[method] = {}
            for metric in metrics:
                finite = [scores[method][metric] for scores in mean.values() if scores[method][metric] is not None]
                aggregate[method][metric] = float(np.mean(finite)) if finite else None
        out[domain] = dict(frame_count=len(info), metrics_by_recording=mean, equal_recording_mean=aggregate,
                           band_frame_counts=counts, paired_absrel_changes=effects)
    return out


def mechanism(row, cases, truth_mask, ratio, estimated, camera):
    base, known, focal = (cases[key][CI][truth_mask].astype(np.float64) for key in ("auto_raw", "given_raw", "focal_only_raw"))
    k_change = known / base
    median = float(np.median(k_change))
    ideal_unif = k_change / median
    return {**{k: row[k] for k in ("sequence", "block", "frame", "slot")},
            "given_to_auto_focal_ratio": ratio, "given_to_auto_depth_scale": median,
            "focal_only_to_auto_depth_scale": float(np.median(focal / base)),
            "after_uniform_rescale_pixel_p90": float(np.quantile(np.abs(ideal_unif - 1), .90)),
            "given_vs_focal_only_pixel_p90": float(np.quantile(np.abs(known / focal - 1), .90)),
            "auto_fx": float(estimated[0, 0]), "auto_fy": float(estimated[1, 1]),
            "auto_cx": float(estimated[0, 2]), "auto_cy": float(estimated[1, 2]),
            "known_fx": float(camera[0, 0]), "known_fy": float(camera[1, 1])}


def draw(path, result, response):
    import matplotlib.pyplot as plt

    main = result["all"]
    seqs = list(main["metrics_by_recording"])
    names = ("F1 xyz", "F1 desk", "F3 near structure", "F3 long office")
    labels = ("Auto K", "Auto K + NYU map", "Known K", "Known K + NYU map")
    colors = ("#687c88", "#226b83", "#a1a477", "#39927c")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1.0, 1.15]})
    axis = axes[0]
    for index, (method, label, color) in enumerate(zip(PRIMARY, labels, colors, strict=True)):
        centers = np.arange(len(names)) + (index - 1.5) * .19
        data = [100 * main["metrics_by_recording"][seq][method]["absrel"] for seq in seqs]
        axis.bar(centers, data, width=.175, color=color, label=label)
    axis.set(title="Same RGB and measured pixels", ylabel="Mean AbsRel (%)", xticks=np.arange(len(names)), xticklabels=names)
    axis.tick_params(axis="x", labelrotation=19, labelsize=8)
    axis.legend(frameon=False, fontsize=8, ncols=2)
    axis = axes[1]
    effects = main["paired_absrel_changes"]
    for i, (key, label, color) in enumerate((("correction_on_auto", "Auto K", colors[1]), ("correction_on_given", "Known K", colors[3]))):
        means = [100 * effects[key]["means_by_recording"][seq] for seq in seqs]
        axis.plot(means, np.arange(len(seqs)) + (i - .5) * .16, "o", color=color, label=label)
    axis.set(title="Adding the same NYU calibration", xlabel="AbsRel change (percentage points)", yticks=np.arange(len(seqs)), yticklabels=names)
    axis.axvline(0, color="#777", lw=.8); axis.invert_yaxis(); axis.legend(frameon=False, fontsize=8)
    axis = axes[2]
    for seq, label, color in zip(seqs, names, colors, strict=True):
        each = [row for row in response if row["sequence"] == seq]
        axis.scatter([row["center_radius"] for row in each], [row["outer_ray_z"] for row in each], label=label, color=color, s=22)
    axis.set(title="Focal sweep at fixed principal point", xlabel="Center ray-distance response", ylabel="Outer axial-direction response")
    axis.legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.18)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    cfg = document(SPECIFICATION)["tum-camera-transfer"]
    inputs_dir = OUT / f"tum-camera-inputs-{cfg['input_attempt']:03d}"
    roster_path = inputs_dir / "roster.json"
    roster = document(roster_path)
    matrices = [inputs_dir / f"{sequence}.npz" for sequence in roster]
    receipt = document(inputs_dir / "run.json")
    assert receipt["status"] == "completed"
    assert all(receipt["output_sha256"][path] == digest for path, digest in fingerprints([roster_path, *matrices]).items())
    plan = document(FORMAL / "FROZEN_PLAN.json")
    entry = next(r for r in plan["methods"] if r["id"] == plan["primary_method"])
    frozen_path = ROOT / entry["source"]
    assert plan["primary_method"] == "strict003" and dev_core.legacy.sha(frozen_path) == entry["sha256"]
    frozen = document(frozen_path)["model"]
    checkpoints = [CHECKPOINT / k for k in ("model.safetensors", "config.json")]
    inputs = [*matrices, roster_path, inputs_dir / "run.json", MANIFEST, frozen_path, FOCAL_SPEC, *checkpoints]
    source = [Path(sys.modules[name].__file__) for name in
              ("nyu", "focal_response", "protocol", "calibration_models", "tum_camera_inputs")]
    source.extend([REPOSITORY / f"unidepth/models/unidepthv2/{name}.py" for name in ("unidepthv2", "decoder")])
    source.append(REPOSITORY / "unidepth/utils/camera.py")
    with run("tum-camera-transfer", Path(__file__), inputs, source, SPECIFICATION) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        for path, name in zip(checkpoints, ("checkpoint", "checkpoint_config"), strict=True):
            key = path.relative_to(ROOT).as_posix()
            assert bound[key] == plan["inputs"][name]["sha256"], name
        git = ["git", "-C", str(REPOSITORY)]
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        assert commit == document(MANIFEST)["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        assert not hasattr(model, "resolution_level")
        exponent = document(FOCAL_SPEC)["camera"]["frozen_response_exponent"]
        scores, response, camera_changes = [], [], []
        for sequence, records in roster.items():
            path = inputs_dir / f"{sequence}.npz"
            with np.load(path, allow_pickle=False) as data:
                images, sensor, camera = data["rgb"], data["depth_uint16"], data["input_camera"]
            assert len(images) == len(sensor) == len(records)
            cached = defaultdict(list)
            for row, rgb, raw_sensor in zip(records, images, sensor, strict=True):
                depth = raw_sensor.astype(np.float32) / np.float32(5000)
                masks = reference_masks(depth, cfg)
                cases, estimated, focal_ratio = cases_for_frame(model, rgb, camera, frozen, exponent)
                for name in ("auto_raw", "given_raw", "focal_only_raw"):
                    cached[name].append(cases[name])
                cached["auto_intrinsics"].append(estimated)
                ident = {k: row[k] for k in ("sequence", "block", "slot", "frame", "skew_s")}
                for domain, mask in masks.items():
                    for method, prediction in cases.items():
                        scores.append(dict(**ident, domain=domain, method=method, **score(depth, prediction, mask, cfg)))
                camera_changes.append(mechanism(row, cases, masks["all"], focal_ratio, estimated, camera))
                if row["slot"] == 0 and row["block"] % cfg["focal_check_every_blocks"] == 0:
                    response.append(dict(**ident, **read_response(model, rgb, camera, masks["all"], cfg)))
            np.savez_compressed(folder / f"{sequence}-predictions.npz", **{key: np.stack(arrays) for key, arrays in cached.items()})
            print(f"Scored {sequence}: {len(records)} matched frames", flush=True)
        for name, table in (("per-frame", scores), ("focal-response", response), ("camera-change", camera_changes)):
            dev_core.csvout(folder / f"{name}.csv", table)
        comparison = summarize(scores, cfg)
        draw(folder / "tum-camera-transfer.png", comparison, response)
        responses = {sequence: {key: float(np.median([r[key] for r in response if r["sequence"] == sequence]))
                                for key in ("z_sensor_domain_median", "center_axial", "center_radius", "center_ray_z", "outer_radius", "outer_ray_z")}
                     for sequence in roster}
        dev_core.dump(folder / "result.json", dict(recordings=len(roster), frames=sum(len(v) for v in roster.values()),
                      model_commit=commit, device=torch.cuda.get_device_name(0), frozen_nyu_map_sha256=entry["sha256"],
                      frozen_nyu_focal_exponent=exponent, domains=comparison, focal_response_by_recording=responses,
                      focal_response_frames=len(response), score_units="Mean absrel and signed error are fractions. Paired changes are method minus control.",
                      scope="Evaluation on four sampled RGB-D recordings, with time-block bootstrap within each recording. "
                            "The bootstrap conditions on these recordings. No TUM depth labels used to adjust the correction or choose frames."))


if __name__ == "__main__":
    main()
