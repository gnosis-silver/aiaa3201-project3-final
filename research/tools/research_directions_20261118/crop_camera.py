"""Compare crop channels with explicit calibration and identical RGB cores."""

from __future__ import annotations

import sys
from time import perf_counter

import cv2
import numpy as np

from crop_experiment import edge_score, log_edges, scores
from nyu_experiments import panel
from protocol import ROOT, SEED, dev_core, document, event, mean_by
from stereo_experiment import DATASET, load_scene

PILOT = ("Teddy", "ArtL", "Adirondack", "Motorcycle", "Piano", "Pipes")
HOLDOUT = ("Jadeplant", "Playroom", "Playtable", "Recycle", "Shelves", "Vintage")
FACTORS = (.55, .75)


def load_predictor():
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / "sources/repositories/unidepth"))
    from unidepth.models import UniDepthV2
    from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

    torch.cuda.reset_peak_memory_stats()
    model = UniDepthV2.from_pretrained(str(ROOT / "sources/checkpoints/unidepth-v2-vits14")).cuda().eval()
    constraints = model.shape_constraints

    @torch.inference_mode()
    def infer(rgb, camera=None, resolution_level=None):
        k = None if camera is None else torch.tensor(camera, dtype=torch.float32)[None]
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        low, high = constraints["pixels_min"], constraints["pixels_max"]
        if resolution_level is None:
            if hasattr(model, "resolution_level"):
                del model.resolution_level
        else:
            model.resolution_level = resolution_level
            step = (high - low) / 10
            low, high = low + step * resolution_level, low + step * (resolution_level + 1)
        _, padded = get_paddings(rgb.shape[:2], constraints["ratio_bounds"])
        _, shape = get_resize_factor(padded, (low, high))
        torch.cuda.synchronize()
        start = perf_counter()
        output = model.infer(image, camera=k)
        depth = output["depth"].squeeze().cpu().numpy()
        rays_z = output["rays"][0, 2].cpu().numpy()
        intrinsics = output["intrinsics"][0].cpu().numpy()
        assert depth.shape == rgb.shape[:2] and np.isfinite(depth).all() and depth.min() > 0
        return depth, rays_z, intrinsics, (perf_counter() - start) * 1000, int(np.prod(shape))

    return infer


def crop_geometry(shape, factor, position):
    height, width = shape
    w, h = int(width * factor), int(height * factor)
    px, py = (.5, .5) if position == "center" else (.72, .23)
    return int((width - w) * px), int((height - h) * py), w, h


def adjusted_camera(camera, box, shape):
    x, y, w, h = box
    height, width = shape
    sx, sy = width / w, height / h
    # OpenCV's forward map between pixel centers includes the half-pixel shift.
    mapping = np.array([[sx, 0, sx * (.5 - x) - .5],
                        [0, sy, sy * (.5 - y) - .5], [0, 0, 1.]])
    corrected = mapping @ camera
    probe = np.array([[x, x + w - 1], [y, y + h - 1], [1., 1.]])
    assert np.allclose(np.linalg.solve(camera, probe), np.linalg.solve(corrected, mapping @ probe))
    return corrected


def true_depth(disparity, calib):
    finite = np.isfinite(disparity) & (disparity + calib["doffs"] > 0)
    result = np.full(disparity.shape, np.nan, dtype=np.float32)
    result[finite] = (calib["focal_px"] * calib["baseline"] / 1000.) / (disparity[finite] + calib["doffs"])
    return result


def factor_report(rows):
    return mean_by(rows, "variant", ["AbsRel", "abs_drift", "drift", "median_ratio", "log_shape_change", "edge_f1",
                                    "edge_f1_near_structure", "focal_ratio_to_calibrated", "infer_ms",
                                    "model_input_pixels", "total_inference_ms", "total_model_input_pixels"])


def equivalent_plane_depth(shape, camera):
    y, x = np.indices(shape, dtype=np.float64)
    xx = (x - camera[0, 2]) / camera[0, 0]
    yy = (y - camera[1, 2]) / camera[1, 1]
    return (2.6 / (1. + .23 * xx + .11 * yy)).astype(np.float32)


def scene_rows(infer, names, focus, output):
    rows = []
    for scene in names:
        rgb, _, _, _, _, disparity, calib = load_scene(scene)
        truth = true_depth(disparity, calib)
        camera = np.asarray(calib["cam0"], dtype=np.float64)
        height, width = truth.shape
        full_auto, full_ray, full_est_k, full_auto_time, full_pixels = infer(rgb)
        full_true, full_true_ray, _, full_true_time, _ = infer(rgb, camera)
        full_high = infer(rgb, resolution_level=9)
        known_plane = equivalent_plane_depth(truth.shape, camera)
        for factor in FACTORS:
            for location in ("center", "offset"):
                box = crop_geometry(truth.shape, factor, location)
                x, y, w, h = box
                region = np.s_[y:y+h, x:x+w]
                adjusted = adjusted_camera(camera, box, truth.shape)
                patch = cv2.resize(rgb[region], (width, height), interpolation=cv2.INTER_CUBIC)
                geometry_check = cv2.resize(equivalent_plane_depth(truth.shape, adjusted), (w, h))
                assert np.max(np.abs(geometry_check[2:-2, 2:-2] - known_plane[region][2:-2, 2:-2])) < 1e-4
                lower_res = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                same_view = cv2.resize(lower_res, (width, height), interpolation=cv2.INTER_CUBIC)
                resample_auto = infer(same_view)
                resample_true = infer(same_view, camera)
                auto, auto_ray, auto_k, ms_auto, crop_pixels = infer(patch)
                true, true_ray, true_k, ms_true, _ = infer(patch, adjusted)
                assert np.max(abs(true_ray - auto_ray)) > 1e-5

                def back(image):
                    return cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)

                relative_mask = np.zeros((h, w), dtype=bool)
                relative_mask[12:-12, 12:-12] = True
                abstain = ~np.isfinite(truth[region]) | (truth[region] <= MIN_VALID_Z)
                mask = relative_mask & ~abstain
                clean_truth = np.where(np.isfinite(truth[region]), truth[region],
                                       np.nanmedian(truth[region])).astype(np.float32)
                edges = cv2.dilate(log_edges(clean_truth).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
                structure = mask & edges
                base_auto = full_auto[region]
                base_true = full_true[region]
                inferred_auto = back(auto)
                inferred_true = back(true)
                anchor = relative_mask & ~log_edges(base_true)
                ratio = float(np.median(base_true[anchor] / inferred_true[anchor]))
                observed_auto = relative_mask & ~log_edges(base_auto)
                ratio_auto = float(np.median(base_auto[observed_auto] / inferred_auto[observed_auto]))
                # Use low-frequency depth from the full view, keeping crop-scale
                # detail where it differs from the full prediction.
                log_shift = np.log(inferred_auto) - np.log(base_auto)
                low_frequency = cv2.GaussianBlur(log_shift, (0, 0), 8., borderType=cv2.BORDER_REFLECT_101)
                locally_anchored = inferred_auto * np.exp(-low_frequency)
                # Same RGB and learned radius, but re-express it with calibrated rays.
                converted_radius = back(auto * true_ray / np.maximum(auto_ray, 1e-5))
                baseline_radius = (full_auto * full_true_ray / np.maximum(full_ray, 1e-5))[region]
                methods = {
                    "full_auto": (base_auto, base_auto, full_est_k, full_auto_time),
                    "full_calibrated": (base_true, base_true, camera, full_true_time),
                    "resampled_auto": (resample_auto[0][region], base_auto, resample_auto[2], resample_auto[3]),
                    "resampled_calibrated": (resample_true[0][region], base_true, camera, resample_true[3]),
                    "crop_auto": (inferred_auto, base_auto, auto_k, ms_auto),
                    "crop_calibrated": (inferred_true, base_true, adjusted, ms_true),
                    "crop_auto_anchored": (inferred_auto * ratio_auto, base_auto, auto_k, ms_auto),
                    "crop_spatially_anchored": (locally_anchored, base_auto, auto_k, ms_auto),
                    "crop_calibrated_anchored": (inferred_true * ratio, base_true, adjusted, ms_true),
                    "crop_ray_conversion_only": (converted_radius, baseline_radius, adjusted, ms_auto),
                    "full_high_resolution": (full_high[0][region], base_auto, full_high[2], full_high[3]),
                }
                # Compare the two crop states on the same metric geometry.
                # Edge scoring needs a full valid neighborhood because its derivatives
                # and match tolerance each reach outside the final scoring band.
                safe_for_edges = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                edge_neighborhood = structure & safe_for_edges
                for variant, (depth, baseline, returned_k, elapsed) in methods.items():
                    metrics = scores(depth, baseline, clean_truth, mask)
                    expected_k = adjusted if variant.startswith("crop") else camera
                    metrics["edge_f1"] = edge_score(depth, clean_truth, safe_for_edges)[0]
                    structure_f1 = edge_score(depth, clean_truth, edge_neighborhood)[0] if structure.sum() >= 200 else None
                    pixels = crop_pixels if variant.startswith("crop") else full_pixels
                    if variant == "full_high_resolution":
                        pixels = full_high[4]
                    total_ms, total_pixels = elapsed, pixels
                    if variant.endswith("_anchored"):
                        total_ms += full_true_time if variant == "crop_calibrated_anchored" else full_auto_time
                        total_pixels += full_pixels
                    rows.append(dict(scene=scene, factor=factor, location=location, variant=variant,
                                     infer_ms=elapsed, model_input_pixels=pixels, total_inference_ms=total_ms,
                                     total_model_input_pixels=total_pixels, k_fx=float(returned_k[0, 0]),
                                     focal_ratio_to_calibrated=returned_k[0, 0] / expected_k[0, 0],
                                     model_camera_head_fx_auto=auto_k[0, 0],
                                     model_camera_head_fx_calibrated=true_k[0, 0],
                                     edge_f1_near_structure=structure_f1,
                                     structure_pixels=int(structure.sum()), **metrics))
                if scene == focus and factor == .55 and location == "offset":
                    np.savez_compressed(output / "sample.npz", rgb=rgb[region], truth=truth[region], box=box,
                                        full_auto=base_auto, crop_auto=inferred_auto,
                                        crop_spatially_anchored=locally_anchored, full_high=full_high[0][region],
                                        full_calibrated=base_true, crop_calibrated=inferred_true,
                                        crop_calibrated_anchored=inferred_true * ratio)
                    differences = (inferred_auto - base_auto, inferred_true - base_true,
                                   inferred_true * ratio - base_true)
                    maximum = max(float(np.quantile(np.abs(differences[0]), .97)), .05)
                    pictures = [rgb[region]] + [cv2.applyColorMap(
                        np.uint8(127.5 * (1 + np.clip(d / maximum, -1, 1))), cv2.COLORMAP_TURBO)[:, :, ::-1]
                        for d in differences]
                    panel(output / "crop_example.png", pictures,
                          ["Shared RGB", "Crop with estimated K", "Crop with correct K", "Correct K + overlap scale"])
        event("crop_scene", scene=scene)
    return rows


MIN_VALID_Z = .05


def context_pair(case, set_name):
    """A fixed object and true depth with different layouts outside its window."""
    side = 384
    yy, xx = np.indices((side, side), dtype=np.float32)
    rng = np.random.default_rng(SEED + 19 * case + (0 if set_name == "pilot" else 771))
    camera = np.array([[350., 0, 191.5], [0, 350., 191.5], [0, 0, 1.]])
    offset = (-17, -1, 19, 9, -8, 13)[case % 6]
    x0, y0 = 110 + offset, 88
    x1, y1 = x0 + 162, 244
    region = np.s_[y0:y1, x0:x1]
    far = 6.3 + .25 * case
    horizon = 117 + 9 * (case % 4)
    air = (yy - horizon) / camera[1, 1]
    floor_z = np.clip(1.15 / np.maximum(air, .01), .8, far)
    palette = np.array([177, 158, 129]) + rng.integers(-12, 13, size=3)
    plaster = cv2.resize(rng.normal(0, 8, (24, 24)).astype(np.float32), (side, side))
    wall = np.minimum(1.120 - yy / side * .13, 1.12)[..., None] * palette + plaster[..., None]
    world_x = (xx - 191.5) / 350 * floor_z
    tile = ((np.floor(world_x * 4) + np.floor(floor_z * 3)) % 2)[..., None]
    ground = np.array([141, 115, 94]) + 29 * tile + plaster[..., None] * .5
    layout = np.where((floor_z < far)[..., None], ground, wall)
    matched = layout.copy()
    alternate_horizon = horizon + (-31 if case % 2 else 41)
    other_floor = np.clip(1.15 / np.maximum((yy - alternate_horizon) / 350, .01), .8, far)
    other_x = (xx - 191.5) / 350 * other_floor
    other_tile = ((np.floor(other_x * 4) + np.floor(other_floor * 3)) % 2)[..., None]
    matched[:] = np.where((other_floor < far)[..., None],
                          np.array([141, 115, 94]) + 29 * other_tile + plaster[..., None] * .5, wall)
    shuffled = layout.copy()
    for y in range(0, side, 48):
        shuffled[y:y+48] = np.roll(shuffled[y:y+48], int(rng.integers(8, side - 8)), axis=1)
    control = layout + (2.5 * np.sin(.12 * xx + .09 * yy))[..., None]
    target = wall.copy()
    body = (xx >= x0 + 33) & (xx < x1 - 35) & (yy >= 108) & (yy < 222)
    face = np.array([115, 155, 181]) + rng.integers(-16, 16, size=3)
    shade = 1.01 - .16 * (xx - x0) / (x1 - x0)
    target[body] = shade[body, None] * face + plaster[body, None] * .35
    # The target window, including its guard band, is copied verbatim.
    images = {}
    for name, frame in (("layout", layout), ("shifted_layout", matched),
                        ("shuffled_periphery", shuffled), ("color_control", control)):
        frame[region] = target[region]
        images[name] = np.uint8(np.clip(frame, 0, 255))
        assert np.array_equal(images[name][region], images["layout"][region])
    return images, camera, body, 2.55 + .19 * (case % 3)


def context_rows(infer, path, block):
    records = []
    for case in range(6):
        images, camera, area, distance = context_pair(case, block)
        base = {}
        for variant, rgb in images.items():
            mapped = []
            for mode, supplied in (("auto", None), ("calibrated", camera)):
                estimate, _, _, _, _ = infer(rgb, supplied)
                values = estimate[area]
                if variant == "layout":
                    base[mode] = values
                mapped.append(values)
                records.append(dict(case=case, context=variant, mode=mode,
                                    median_m=float(np.median(values)),
                                    abs_change_m=float(np.median(np.abs(values - base[mode]))),
                                    signed_change_m=float(np.median(values - base[mode])),
                                    AbsRel=float(np.mean(np.abs(values - distance)) / distance)))
        if case == 0:
            panel(path / "periphery_example.png", list(images.values()),
                  ["Room A", "Room B", "Rearranged periphery", "Color control"])
    return records


def run_camera(path, examples, block):
    infer = load_predictor()
    rgb, _, _, _, _, _, calib = load_scene(examples[0])
    camera = np.asarray(calib["cam0"])
    infer(rgb)
    infer(rgb, camera)
    infer(rgb, resolution_level=9)
    real = scene_rows(infer, examples, examples[0], path)
    context = context_rows(infer, path, block)
    dev_core.csvout(path / "per_comparison.csv", real)
    dev_core.csvout(path / "synthetic_context.csv", context)
    real_summary = factor_report(real)
    by_scene = {
        scene: factor_report([row for row in real if row["scene"] == scene])
        for scene in examples
    }
    context_summary = {
        source: mean_by([row for row in context if row["context"] == source], "mode",
                        ["abs_change_m", "signed_change_m", "AbsRel"])
        for source in {row["context"] for row in context}
    }
    return dict(scenes=list(examples), factors=list(FACTORS), real=real_summary, by_scene=by_scene,
                spatial_anchor_sigma_px=8.,
                synthetic_context=context_summary,
                scope="Fixed model with actual calibrated vs predicted ray inputs. Context perturbations preserve target RGB and K; synthetic context variation is an intervention, not a natural frequency.")


def evaluate(path, args):
    return run_camera(path, PILOT, "pilot")


def evaluate_holdout(path, args):
    pilot = document(args.camera_run / "result.json")
    assert not set(pilot["scenes"]) & set(HOLDOUT)
    return run_camera(path, HOLDOUT, "holdout")
