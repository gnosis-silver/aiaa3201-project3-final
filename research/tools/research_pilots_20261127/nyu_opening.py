"""Hold the camera and geometry fixed while changing appearance behind openings."""

from pathlib import Path
import os
import re
import subprocess
import sys

import cv2
import h5py
import numpy as np

from nyu import CAMERA, CHECKPOINT, MANIFEST, REPOSITORY, camera_matrix, inference
from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, array_digest, calibration, cv_tables


SPEC = Path(__file__).with_name("nyu_opening_spec.json")
REGIONS = ("opening", "near", "wall")
OPERATIONS = ("darker", "brighter", "less_detail", "more_detail")
LOCATIONS = ("opening", "wall")
CAMERAS = ("fixed", "auto")
LUMA = np.array([.299, .587, .114], dtype=np.float32)


def cut(box, inset=0):
    x0, y0, x1, y1 = box
    return np.s_[y0 + inset:y1 - inset, x0 + inset:x1 - inset]


def capture_time(handle, image_id, key):
    name = "".join(map(chr, handle[handle[key][0, image_id]][()].ravel()))
    return float(re.search(r"/[rd]-(\d+\.\d+)", name)[1])


def reference_valid(sensor, cfg):
    low, high = cfg["sensor_m"]
    return np.isfinite(sensor) & (sensor >= low) & (sensor < high)


def geometry_check(case, raw, filled, skew, cfg):
    roi = np.zeros_like(raw, dtype=bool)
    roi[CI] = True
    sensor = reference_valid(raw, cfg)
    inset = cfg["scored_patch_inset_px"]
    masks, rows = {}, []
    dimensions = set()
    for name in REGIONS:
        x0, y0, x1, y1 = case[name]
        dimensions.add((x1 - x0, y1 - y0))
        area = np.zeros_like(roi)
        area[cut(case[name], inset)] = True
        assert roi[cut(case[name])].all()
        mask = area & sensor
        masks[name] = mask
        p10, med, p90 = np.quantile(raw[mask], [.1, .5, .9])
        record = dict(region=name, area_px=int(area.sum()), measured_px=int(mask.sum()),
                      support=mask.sum() / area.sum(), depth_p10_m=p10, depth_m=med, depth_p90_m=p90,
                      relative_p90_p10=(p90 - p10) / med, rgb_depth_skew_ms=skew * 1000.,
                      filled_reference_m=np.median(filled[mask]),
                      median_absolute_fill_minus_sensor_m=np.median(abs(filled[mask] - raw[mask])))
        rows.append(record)
    assert len(dimensions) == 1 and skew <= cfg["max_sensor_skew_s"]
    opening, near, wall = rows
    assert opening["support"] >= cfg["minimum_far_support"] and opening["measured_px"] >= cfg["minimum_far_samples"], case
    assert opening["relative_p90_p10"] <= cfg["max_far_p90_p10_fraction"], opening
    for r in (near, wall):
        assert r["support"] >= cfg["minimum_wall_support"] and r["relative_p90_p10"] <= cfg["max_wall_p90_p10_fraction"], r
    assert opening["depth_m"] - near["depth_m"] >= cfg["minimum_far_gap_m"]
    assert opening["depth_m"] / near["depth_m"] >= cfg["minimum_far_near_ratio"]
    assert max(wall["depth_m"] / near["depth_m"], near["depth_m"] / wall["depth_m"]) <= cfg["max_wall_near_ratio"]
    outside = roi.copy()
    occupied = np.zeros_like(roi)
    margin = cfg["remote_margin_px"]
    for name in REGIONS:
        bounds = cut(case[name])
        assert not occupied[bounds].any(), case
        occupied[bounds] = True
        x0, y0, x1, y1 = case[name]
        outside[max(0, y0 - margin):y1 + margin, max(0, x0 - margin):x1 + margin] = False
    masks["remote"] = outside & sensor
    assert masks["remote"].sum() > 10000
    return masks, rows


def edge_weight(shape, feather):
    y, x = np.indices(shape)
    distance = np.minimum.reduce([x, y, shape[1] - x - 1, shape[0] - y - 1])
    fraction = np.minimum(distance / feather, 1.)
    return (.5 - .5 * np.cos(np.pi * fraction)).astype(np.float32)


def edit_patch(rgb, box, operation, cfg):
    bounds = cut(box)
    before = rgb[bounds].astype(np.float32)
    luma = before @ LUMA
    alpha = edge_weight(luma.shape, cfg["feather_px"])
    inset = cfg["scored_patch_inset_px"]
    core = np.s_[inset:-inset, inset:-inset]
    assert np.all(alpha[core] == 1.)
    blur_luma = cv2.GaussianBlur(luma, (0, 0), cfg["texture_sigma_px"])
    high_frequency = luma - blur_luma
    if operation in ("darker", "brighter"):
        sign = -1 if operation == "darker" else 1
        delta = sign * cfg["brightness_shift_srgb"]
    else:
        gain = 0. if operation == "less_detail" else cfg["texture_enhancement"]
        delta = (gain - 1.) * (high_frequency - high_frequency[core].mean())
    raw = before + (alpha * delta)[:, :, None]
    after = np.rint(np.clip(raw, 0, 255)).astype(np.uint8)
    result = rgb.copy()
    result[bounds] = after
    output_luma = after @ LUMA
    new_detail = output_luma - cv2.GaussianBlur(output_luma, (0, 0), cfg["texture_sigma_px"])
    info = dict(luma_before_core=luma[core].mean(), luma_after_core=output_luma[core].mean(),
                luma_change_core=(output_luma[core] - luma[core]).mean(),
                high_frequency_before=high_frequency[core].std(), high_frequency_after=new_detail[core].std(),
                clipped_core=((raw[core] < 0) | (raw[core] > 255)).any(axis=2).mean(),
                edited_rgb_pixels=np.any(after != before, axis=2).sum())
    return result, info


def scores(prediction, base, masks, sensor, identity):
    outputs = []
    for region, mask in masks.items():
        target = sensor[mask].astype(np.float64)
        old = base[mask].astype(np.float64)
        value = prediction[mask].astype(np.float64)
        residual = (value - target) / target
        outputs.append(dict(**identity, region=region, points=int(mask.sum()), reference_m=np.median(target),
                            estimate_m=np.median(value), signed_relative_mean=residual.mean(),
                            abs_relative_mean=np.abs(residual).mean(), signed_error_m=np.mean(value - target),
                            median_log_shift=np.median(np.log(value / old))))
    return outputs


def prior_case(handle, case, cfg):
    image_id = case["id"]
    raw, filling = (handle[key][image_id].T for key in ("rawDepths", "depths"))
    record = dict(**case)
    labels = [name for name in ("opening", "near_candidate") if name in case]
    for name in labels:
        a, b = raw[cut(case[name])], filling[cut(case[name])]
        good = reference_valid(a, cfg)
        record[f"{name}_audit"] = dict(pixels=a.size, direct=int(good.sum()), median_direct_m=np.median(a[good]),
                                       median_filled_m=np.median(b[np.isfinite(b) & (b > 0)]))
    return record


def main(specification=SPEC, stage="nyu-opening"):
    cfg = document(specification)[stage]
    ids, groups, folds, models, _ = cv_tables()
    selected = [case["id"] for case in cfg["cases"]]
    assert set([*selected, *(case["id"] for case in cfg["prior_examples"])]) <= set(ids)
    assert len({groups[i] for i in selected}) == len(selected)
    files = [DATA, MANIFEST, CAMERA, CAMERA.with_name("source.json"), OLD_INPUTS,
             CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json", OLD / "calibration-risk-003/outer_models.json"]
    cache = {i: DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in selected}
    sources = [REPOSITORY / "unidepth/models/unidepthv2/unidepthv2.py", Path(sys.modules["nyu"].__file__),
               Path(sys.modules["protocol"].__file__), Path(calibration.__file__)]
    with run(stage, Path(__file__), [*files, *cache.values()], sources, specification) as (folder, cfg):
        manifest = document(MANIFEST)
        hashes = document(folder / "run.json")["input_sha256"]

        def digest(path):
            return hashes[path.relative_to(ROOT).as_posix()]

        assert digest(CHECKPOINT / "model.safetensors") == manifest["checkpoint_sha256"]
        assert digest(CAMERA) == document(CAMERA.with_name("source.json"))["member_sha256"]
        assert DATA.stat().st_size == manifest["dataset_bytes"] and digest(DATA) == manifest["dataset_sha256"]
        git = ["git", "-C", str(REPOSITORY)]
        assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == manifest["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=all"], text=True).strip()
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        ray_capture = {}

        def inspect_rays(_, inputs, outputs):
            supplied = inputs[0].get("rays")
            if supplied is not None:
                rays = outputs["rays"]
                assert torch.equal(rays, supplied.flatten(2).transpose(1, 2))
                ray_capture["sha256"] = array_digest(rays.float().cpu().numpy())

        geometry, edit_rows, metrics, checks = [], [], [], []
        with model.pixel_decoder.register_forward_hook(inspect_rays), h5py.File(DATA, "r") as handle:
            for case in cfg["cases"]:
                i = case["id"]
                identity = dict(image_id=i, scene=groups[i], type=case["type"])
                rgb = handle["images"][i].transpose(2, 1, 0)
                raw, filled = (handle[k][i].T for k in ("rawDepths", "depths"))
                skew = abs(capture_time(handle, i, "rawRgbFilenames") - capture_time(handle, i, "rawDepthFilenames"))
                masks, support = geometry_check(case, raw, filled, skew, cfg)
                geometry.extend(dict(**identity, **row) for row in support)
                original, predicted_camera = inference(model, rgb)
                assert np.array_equal(original, np.load(cache[i], allow_pickle=False)), i
                fixed, fixed_K = inference(model, rgb, predicted_camera)
                fixed_rays = ray_capture["sha256"]
                calibrated = calibration.apply(original, models[str(folds[i])]["risk_strict"], rgb)
                known, known_K = inference(model, rgb, camera_matrix())
                variants = {"auto_original": original, "fixed_original": fixed, "calibrated_original": calibrated,
                            "nominal_original": known}
                params = {"auto_original_returned_K": predicted_camera, "fixed_original_returned_K": fixed_K,
                          "nominal_original_returned_K": known_K, "fixed_ray_sha256": np.asarray(fixed_rays)}
                for key, d in variants.items():
                    mode, label = key.split("_", 1)
                    metrics.extend(scores(d, d, masks, raw, dict(**identity, camera=mode, location="none", operation=label)))
                for loc in LOCATIONS:
                    for operation in OPERATIONS:
                        altered, info = edit_patch(rgb, case[loc], operation, cfg)
                        edit_rows.append(dict(**identity, location=loc, operation=operation,
                                              patch_sha256=array_digest(altered), **info))
                        for mode, matrix, base in (("fixed", predicted_camera, fixed), ("auto", None, original)):
                            z, k = inference(model, altered, matrix)
                            key = f"{mode}_{loc}_{operation}"
                            if mode == "fixed":
                                assert ray_capture["sha256"] == fixed_rays, key
                            variants[key], params[f"{key}_returned_K"] = z, k
                            metrics.extend(scores(z, base, masks, raw, dict(**identity, camera=mode, location=loc, operation=operation)))
                np.savez_compressed(folder / f"{i:04}.npz", **variants, **params)
                checks.append(dict(**identity, rgb_sha256=array_digest(rgb),
                                   auto_reproduces_cache=True, fixed_ray_sha256=fixed_rays,
                                   fixed_replay_max_abs_m=np.max(abs(fixed - original))))
                print(f"NYUv2 opening {i}: original reproduced, eight pairs of photo edits scored", flush=True)
            historic = [prior_case(handle, case, cfg) for case in cfg["prior_examples"]]
        for name, table in (("support", geometry), ("edits", edit_rows), ("regions", metrics), ("baseline-check", checks)):
            dev_core.csvout(folder / f"{name}.csv", table)
        dev_core.dump(folder / "result.json",
                      dict(scenes=len(selected), ids=selected, historic_reference=historic,
                           region_rows=len(metrics), edit_rows=len(edit_rows), gpu=torch.cuda.get_device_name(0),
                           repository_commit=manifest["repository_commit"], scope=cfg["scope"]))


if __name__ == "__main__":
    main()
