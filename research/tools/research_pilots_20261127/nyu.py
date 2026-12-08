"""Separate depth scale, camera input and local shape in paired NYUv2 development images."""
from pathlib import Path
import csv
import os
import re
import subprocess
import sys

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables

CHECKPOINT = ROOT / "sources/checkpoints/unidepth-v2-vits14"
REPOSITORY = ROOT / "sources/repositories/unidepth"
CAMERA = ROOT / "sources/web-evidence/2026-11-20-nyuv2-rgb-camera/camera_params.m"
MANIFEST = ROOT / "outputs/part2/manifests/part2a_development_full_001.json"
OUTPUTS = ("cached_raw", "strict_outer", "auto_K", "replay_estimated_K", "nominal_K", "focal_ratio")


def camera_matrix():
    contents = CAMERA.read_text(encoding="utf-8")
    values = {axis: float(re.search(rf"^{axis}_rgb\s*=\s*([.\deE+-]+)\s*;",
                                   contents, re.M)[1])
              for axis in ("fx", "fy", "cx", "cy")}
    return np.array([[values["fx"], 0, values["cx"]],
                     [0, values["fy"], values["cy"]], [0, 0, 1]], np.float32)


def inference(model, image, camera=None):
    import torch

    input_rgb = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    matrix = None if camera is None else torch.from_numpy(np.array(camera, dtype=np.float32))
    with torch.inference_mode():
        output = model.infer(input_rgb, camera=matrix)
        z = output["depth"][0, 0].float().cpu().numpy()
        k = output["intrinsics"][0].float().cpu().numpy()
    assert z.shape == (480, 640) and (z > 0).all() and np.isfinite(z).all()
    assert k.shape == (3, 3) and (k.diagonal() > 0).all() and np.isfinite(k).all()
    return z, k


def masks(gt, sensor, config):
    crop = np.zeros(gt.shape, bool)
    crop[CI] = True
    valid = crop & dev_core.valid_gt(gt)
    support = valid & dev_core.valid_gt(sensor)
    # Only compare adjacent pairs with reference on both sides.
    base = np.log(np.where(valid, gt, 1.0))
    horizontal = valid[:, 1:] & valid[:, :-1] & (abs(np.diff(base, axis=1)) >= config["boundary_log_jump"])
    vertical = valid[1:] & valid[:-1] & (abs(np.diff(base, axis=0)) >= config["boundary_log_jump"])
    depth_edge = np.zeros_like(valid)
    depth_edge[:, 1:] |= horizontal
    depth_edge[:, :-1] |= horizontal
    depth_edge[1:] |= vertical
    depth_edge[:-1] |= vertical
    diameter = 2 * config["boundary_radius_px"] + 1
    band = cv2.dilate(depth_edge.astype(np.uint8), np.ones((diameter, diameter), np.uint8)) > 0
    return {
        "all": valid, "sensor_supported": support, "filled_only": valid & ~support,
        "boundary": valid & band, "interior": valid & ~band,
        "near": valid & (gt < 2), "middle": valid & (gt >= 2) & (gt < 4),
        "far": valid & (gt >= 4),
    }


def regions(image_id, gt, sensor, named_masks, choices):
    rows = []
    total = int(named_masks["all"].sum())
    for method, z in choices.items():
        valid = named_masks["all"]
        z = np.clip(z, .001, 10)
        signed = (z - np.where(valid, gt, 1)) / np.where(valid, gt, 1)
        counts = {}
        for name, use in named_masks.items():
            if not use.any():
                continue
            supported = use & named_masks["sensor_supported"]
            contribution = float(np.sum(abs(signed[use]), dtype=np.float64) / total)
            counts[name] = contribution
            rows.append(dict(
                image_id=image_id, method=method, region=name, pixels=int(use.sum()),
                area_fraction=float(use.sum() / total),
                AbsRel=float(np.mean(abs(signed[use]), dtype=np.float64)),
                signed_relative=float(np.mean(signed[use], dtype=np.float64)),
                gt_m=float(np.median(gt[use])), predicted_m=float(np.median(z[use])),
                sensor_support=float(supported.sum() / use.sum()),
                sensor_m=float(np.median(sensor[supported])) if supported.any() else None,
                absrel_contribution=contribution,
            ))
        for split in (("boundary", "interior"), ("sensor_supported", "filled_only"), ("near", "middle", "far")):
            assert np.isclose(sum(counts.get(name, 0) for name in split), counts["all"], atol=1e-12)
    return rows


def opposing_patches(image_id, gt, sensor, z, named_masks, config):
    patches = []
    for y in range(57, 427, 32):
        for x in range(53, 569, 32):
            sl = np.s_[y:y + 32, x:x + 32]
            support = named_masks["sensor_supported"][sl]
            if support.mean() < .8:
                continue
            p, g, raw = z[sl][support], gt[sl][support], sensor[sl][support]
            p10, p50, p90 = np.percentile(p, (10, 50, 90))
            g10, g50, g90 = np.percentile(g, (10, 50, 90))
            raw50 = np.median(raw)
            if ((p90 - p10) / p50 > .12 or (g90 - g10) / g50 > .12
                    or abs(raw50 / g50 - 1) > .05):
                continue
            patches.append((float(p50), float(g50), x, y, float(p50 / g50 - 1)))
    tolerance = config["same_pred_log_bin_ratio"]
    cutoff = config["opposite_relative_error_threshold"]
    candidates = []
    for first in patches:
        if first[4] < cutoff:
            continue
        for second in patches:
            if second[4] > -cutoff or max(first[0], second[0]) / min(first[0], second[0]) > tolerance:
                continue
            candidates.append(dict(image_id=image_id, over_xy=list(first[2:4]), under_xy=list(second[2:4]),
                                   over_prediction_m=first[0], under_prediction_m=second[0],
                                   over_reference_m=first[1], under_reference_m=second[1],
                                   over_relative=first[4], under_relative=second[4],
                                   common_shape_candidate_count=len(patches)))
    return candidates


def diagnostic_plot(folder, image_rows, decomposition, scene, local):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.7), constrained_layout=True)
    all_rows = [r for r in image_rows if r["region"] == "all"]
    means = [np.mean([r["AbsRel"] for r in all_rows if r["method"] == method]) for method in OUTPUTS]
    names = ["Original\ncache", "Existing\ncorrection", "Automatic\nK", "Replay\nK", "Nominal\nRGB K", "Focal-ratio\nscaling"]
    axes[0, 0].bar(names, means, color=["#929697", "#20667c", "#929697", "#838e9c", "#238566", "#d28850"])
    axes[0, 0].set(title="Paired scene-average errors", ylabel="AbsRel")
    nominal_scales = [r["best_uniform_median_ratio"] for r in decomposition]
    ratios = [r["focal_ratio"] for r in decomposition]
    axes[0, 1].scatter(ratios, nominal_scales, color="#134d62")
    limits = [min(ratios + nominal_scales), max(ratios + nominal_scales)]
    axes[0, 1].plot(limits, limits, "--", color="#777")
    axes[0, 1].set(title="Actual camera intervention versus focal-ratio prediction",
                   xlabel="Nominal / estimated focal", ylabel="Median nominal-depth / automatic-depth")
    rgb, gt, maps, box = scene
    axes[1, 0].imshow(rgb)
    axes[1, 0].add_patch(plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                      linewidth=2, edgecolor="#ffb000", facecolor="none"))
    axes[1, 0].set_title("Opening ROI in NYUv2 development image 457")
    axes[1, 0].axis("off")
    x0, y0, x1, y1 = box
    y = (y0+y1)//2
    x = np.arange(45, 560)
    for name, values, color in (("filled reference", gt, "#303437"),
                                ("original", maps["cached_raw"], "#bd5b39"),
                                ("existing correction", maps["strict_outer"], "#20667c"),
                                ("nominal K", maps["nominal_K"], "#238566")):
        profile = np.median(values[y-1:y+2, x], axis=0)
        axes[1, 1].plot(x, profile, label=name, color=color, lw=1.5)
    axes[1, 1].axvspan(x0, x1, color="#ffb000", alpha=.18)
    axes[1, 1].set(title=f"Depth profile through the opening (y={y})", xlabel="Source x (px)", ylabel="Depth (m)")
    axes[1, 1].legend(fontsize=8)
    fig.savefig(folder / "metric-diagnosis.png", dpi=145)
    plt.close(fig)
    if local is not None:
        row, image, depth, reference = local
        fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.7), constrained_layout=True)
        mask = np.isfinite(reference) & (reference > 0)
        lo, hi = np.quantile(reference[mask], (.05, .95))
        for ax, label, values in zip(axes, ("RGB", "Existing corrected depth", "Filled reference"), (image, depth, reference), strict=True):
            if values.ndim == 3:
                ax.imshow(values)
            else:
                ax.imshow(values, cmap="magma_r", vmin=lo, vmax=hi)
            for key, color in (("over_xy", "#48d2ff"), ("under_xy", "#ffdf30")):
                x0, y0 = row[key]
                ax.add_patch(plt.Rectangle((x0, y0), 32, 32, linewidth=2, edgecolor=color, facecolor="none"))
            ax.set_title(label)
            ax.axis("off")
        fig.suptitle(f"NYUv2 development ID {row['image_id']}: similar prediction, opposite depth error")
        fig.savefig(folder / "opposite-depth-patches.png", dpi=155)
        plt.close(fig)


def main():
    from pilot_io import SPEC
    cfg = document(SPEC)["nyu"]
    ids, groups, folds, models, reference = cv_tables()
    selected = cfg["development_python_ids"]
    assert set(selected) <= set(ids) and len({groups[i] for i in selected}) == len(selected) == 20
    cache = {i: DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in selected}
    baseline_table = DEVELOPMENT / "per_image_metrics.csv"
    with baseline_table.open(encoding="utf-8-sig", newline="") as source_csv:
        baseline = {int(r["sample_id_python"]): float(r["AbsRel"]) for r in csv.DictReader(source_csv)}
    manifest = document(MANIFEST)
    paths = [DATA, CAMERA, MANIFEST, CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json",
             OLD_INPUTS, baseline_table, OLD / "calibration-risk-003/outer_models.json",
             OLD / "calibration-risk-003/risk_strict.csv", *cache.values()]
    source = REPOSITORY / "unidepth/models/unidepthv2/unidepthv2.py"
    with run("nyu", Path(__file__), paths, (source, Path(calibration.__file__))) as (folder, config):
        assert subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
                                       text=True).strip() == manifest["repository_commit"]
        assert dev_core.legacy.sha(CHECKPOINT / "model.safetensors") == manifest["checkpoint_sha256"]
        assert DATA.stat().st_size == manifest["dataset_bytes"]
        assert dev_core.legacy.sha(CAMERA) == document(CAMERA.with_name("source.json"))["member_sha256"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        nominal = camera_matrix()
        image_rows, decomposition, patches = [], [], []
        best, scene = None, None
        arrays = {}
        with h5py.File(DATA, "r") as handle:
            for image_id in selected:
                rgb = handle["images"][image_id].transpose(2, 1, 0)
                gt = handle["depths"][image_id].T
                sensor = handle["rawDepths"][image_id].T
                old = np.load(cache[image_id], allow_pickle=False)
                strict = calibration.apply(old, models[str(folds[image_id])]["risk_strict"], rgb)
                auto, estimated = inference(model, rgb)
                same_k, _ = inference(model, rgb, estimated)
                known, _ = inference(model, rgb, nominal)
                ratio = float(np.sqrt(np.prod(nominal.diagonal()[:2] / estimated.diagonal()[:2])))
                choices = dict(zip(OUTPUTS, (old, strict, auto, same_k, known, auto*ratio), strict=True))
                named_masks = masks(gt, sensor, config)
                valid = named_masks["all"]
                for label, (x0, y0, x1, y1) in config["boxes_xyxy"].get(str(image_id), {}).items():
                    box_mask = np.zeros(gt.shape, bool)
                    box_mask[y0:y1, x0:x1] = True
                    named_masks[label] = box_mask & valid
                records = regions(image_id, gt, sensor, named_masks, choices)
                image_rows.extend(records)
                original_absrel = next(r["AbsRel"] for r in records
                                       if r["region"] == "all" and r["method"] == "cached_raw")
                assert abs(original_absrel - baseline[image_id]) < 1e-6
                retained = next(r["AbsRel"] for r in records if r["region"] == "all" and r["method"] == "strict_outer")
                assert abs(retained - float(reference[image_id]["AbsRel"])) < 1e-6
                actual_ratio = known[valid] / auto[valid]
                uniform = float(np.median(actual_ratio))
                decomposition.append(dict(
                    image_id=image_id, scene=groups[image_id], fold=folds[image_id],
                    predicted_fx=float(estimated[0, 0]), predicted_fy=float(estimated[1, 1]),
                    focal_ratio=ratio, best_uniform_median_ratio=uniform,
                    nominal_nonuniform_median=float(np.median(abs(actual_ratio / uniform - 1))),
                    nominal_nonuniform_p90=float(np.quantile(abs(actual_ratio / uniform - 1), .90)),
                    replay_change_median=float(np.median(abs(same_k[valid] / auto[valid] - 1))),
                    replay_change_p90=float(np.quantile(abs(same_k[valid] / auto[valid] - 1), .90)),
                    auto_reproduction_median_m=float(np.median(abs(old[valid] - auto[valid]))),
                    auto_reproduction_max_m=float(np.max(abs(old[valid] - auto[valid]))),
                ))
                candidate = opposing_patches(image_id, gt, sensor, strict, named_masks, config)
                patches.extend(candidate)
                for row in candidate:
                    score = min(row["over_relative"], -row["under_relative"])
                    if best is None or score > best[0]["balanced_severity"]:
                        row["balanced_severity"] = score
                        best = (row, rgb.copy(), strict.copy(), gt.copy())
                if image_id == 457:
                    scene = (rgb.copy(), gt.copy(), choices, config["boxes_xyxy"]["457"]["opening"])
                arrays[f"{image_id}_auto_K"] = estimated
                arrays[f"{image_id}_auto"] = auto[CI]
                arrays[f"{image_id}_replay"] = same_k[CI]
                arrays[f"{image_id}_nominal"] = known[CI]
                print(f"nyu development {image_id:04d}, fold={folds[image_id]}", flush=True)
        assert scene is not None
        np.savez_compressed(folder / "camera_diagnostic_arrays.npz", **arrays)
        for label, rows in (("regions", image_rows), ("camera", decomposition), ("opposite-patches", patches)):
            dev_core.csvout(folder / f"{label}.csv", rows)
        diagnostic_plot(folder, image_rows, decomposition, scene, best)
        dev_core.dump(folder / "result.json", {
            "sample": selected, "image_weight": "one distinct development scene per image",
            "rgb_camera_nominal": nominal, "device": torch.cuda.get_device_name(0),
            "scope": "Diagnostic same 20 development images only. Nominal K and focal ratio use extra camera information.",
            "mean_AbsRel": {
                method: float(np.mean([row["AbsRel"] for row in image_rows
                                       if row["method"] == method and row["region"] == "all"]))
                for method in OUTPUTS
            },
            "camera_medians": {key: float(np.median([r[key] for r in decomposition]))
                               for key in decomposition[0] if key not in ("image_id", "scene", "fold")},
            "opposing_patch_pairs": len(patches),
            "opposing_patch_scenes": sorted({r["image_id"] for r in patches}),
            "illustration": None if best is None else best[0],
        })


if __name__ == "__main__":
    main()
