"""Replicate the fixed-footprint, click-depth card experiment on NYUv2."""
from __future__ import annotations

from collections import defaultdict
from time import perf_counter

import cv2
import h5py
import numpy as np

from crop_camera import load_predictor
from nyu_experiments import card_box, card_image, panel
from protocol import CI, DATA, OLD_INPUTS, ROOT, SEED, dev_core, document, event, fingerprints, mean_by, scene_sample
from thin_cards import card_sites, narrow_cross_section, thin_task, window

METHODS = ("full", "high_full", "crop", "crop_spatially_anchored")
ROI_Y = CI[0].start
ROI_X = CI[1].start
WEIGHTS = ROOT / "sources/checkpoints/unidepth-v2-vits14"


def read_scene(data, image_id):
    rgb = data["images"][image_id].transpose(2, 1, 0)
    filled = data["depths"][image_id].T
    raw = data["rawDepths"][image_id].T
    return rgb, filled, raw


def strict_masks(depth, box):
    height, width = depth.shape
    center = depth[height // 2, width // 2]
    valid = dev_core.legacy.valid_gt(depth)
    difference = .035 + .018 * center
    front = valid & (depth < center-difference)
    back = valid & (depth > center+difference)
    if not dev_core.legacy.valid_gt(center):
        front[:] = False
        back[:] = False
    narrow = narrow_cross_section(front, back) | narrow_cross_section(front.T, back.T).T
    return narrow, back


def reference_patches(filled, raw, box):
    x, y, width, height = box
    region = np.s_[y:y+height, x:x+width]
    return filled[region], raw[region]


def raw_support(filled, raw, box):
    fill_patch, raw_patch = reference_patches(filled, raw, box)
    narrow, back = strict_masks(fill_patch, box)
    raw_narrow, raw_back = strict_masks(raw_patch, box)
    return narrow & raw_narrow, back & raw_back


def select_sites(run):
    source = document(OLD_INPUTS)
    ids = sorted(map(int, source["development_ids"]))
    dev_core.legacy.assert_development(ids)
    assert len(ids) == 795 and len(set(ids)) == 795
    groups = {int(image_id): group for image_id, group in source["group_by_id"].items()}
    folds = {int(image_id): fold for image_id, fold in source["fold_by_id"].items()}
    chosen = scene_sample(ids, groups, folds, len(set(groups.values())))
    dev_core.legacy.assert_development(chosen)
    data_hashes = fingerprints([DATA, dev_core.legacy.SPLITS, OLD_INPUTS])
    assert data_hashes[DATA.relative_to(ROOT).as_posix()] == source["data_sha256"]
    assert data_hashes[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == source["split_sha256"]
    roster = {}
    with h5py.File(DATA, "r") as data:
        assert data["rawDepths"].shape == data["depths"].shape == (1449, 640, 480)
        for image_id in chosen:
            rgb, filled, raw = read_scene(data, image_id)
            picks, initial = card_sites(rgb[CI], filled[CI], dev_core.legacy.valid_gt(filled[CI]), narrow_only=True)
            points = []
            for x, y, count, _ in picks:
                x, y = x+ROI_X, y+ROI_Y
                box = card_box(x, y)
                raw_narrow, raw_back = raw_support(filled, raw, box)
                points.append(dict(x=x, y=y, selection_core_pixels=count,
                                   raw_supported_narrow_pixels=int(raw_narrow.sum()),
                                   raw_supported_background_pixels=int(raw_back.sum())))
            roster[image_id] = dict(scene=groups[image_id], fold=folds[image_id], rgb_geometry_candidates=initial,
                                    points=points)
    dev_core.dump(run / "frozen_clicks.json", dict(
        seed=SEED, data_sha256=data_hashes, selection="one seeded development image per existing scene group",
        reference_box=[CI[1].start, CI[0].start, CI[1].stop, CI[0].stop],
        strict_geometry="foreground spans at most 6 pixels with known farther background on both sides",
        raw_support="intersection of strict filled and projected raw masks, each relative to its own reference click",
        roster=roster))
    points = [p for item in roster.values() for p in item["points"]]
    return dict(development_images_screened=len(roster), selected_scenes=sum(bool(r["points"]) for r in roster.values()),
                cards=len(points), raw_supported_cards=sum(raw_eligible(p) for p in points),
                raw_supported_scenes=sum(any(raw_eligible(p) for p in r["points"]) for r in roster.values()),
                data_sha256=data_hashes)


def raw_eligible(point):
    return point["raw_supported_narrow_pixels"] >= 12 and point["raw_supported_background_pixels"] >= 12


def score_patch(pred, filled, narrow_raw, background_raw):
    height, width = filled.shape
    point = (width//2, height//2)
    x, y = point
    result = thin_task(pred, filled, dev_core.legacy.valid_gt(filled), point, (0, 0, width, height))
    result["click_depth_m"] = float(pred[y, x])
    result["reference_click_depth_m"] = float(filled[y, x])
    result["click_AbsRel"] = abs(float(pred[y, x]/filled[y, x])-1)
    result["narrow_balanced_loss"] = .5*(result["narrow_cross_section_miss"]+result["false_occlusion"])
    predicted_front = pred < pred[y, x]
    supported = narrow_raw.sum() >= 12 and background_raw.sum() >= 12
    result["raw_supported_narrow_miss"] = float(np.mean(~predicted_front[narrow_raw])) if supported else None
    result["raw_supported_false_occlusion"] = float(np.mean(predicted_front[background_raw])) if supported else None
    result["raw_supported_balanced_loss"] = (
        .5*(result["raw_supported_narrow_miss"]+result["raw_supported_false_occlusion"]) if supported else None
    )
    return result


def crop_prediction(infer, rgb, full, point):
    x, y, crop_width, crop_height = window(point, full.shape)
    crop = np.s_[y:y+crop_height, x:x+crop_width]
    height, width = full.shape
    start = perf_counter()
    enlarged = cv2.resize(rgb[crop], (width, height), interpolation=cv2.INTER_CUBIC)
    prepare_ms = 1000*(perf_counter()-start)
    estimate, _, _, infer_ms, pixels = infer(enlarged)
    start = perf_counter()
    local = cv2.resize(estimate, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)
    direct_ms = prepare_ms+infer_ms+1000*(perf_counter()-start)
    start = perf_counter()
    shift = np.log(local)-np.log(full[crop])
    smooth = cv2.GaussianBlur(shift, (0, 0), 8., borderType=cv2.BORDER_REFLECT_101)
    anchored = local*np.exp(-smooth)
    anchored_ms = direct_ms+1000*(perf_counter()-start)
    left, top, w, h = card_box(*point)
    assert x <= left and y <= top and left+w <= x+crop_width and top+h <= y+crop_height
    box = np.s_[top-y:top-y+h, left-x:left-x+w]
    return local[box], anchored[box], infer_ms, direct_ms, anchored_ms, pixels


METRICS = (
    "thin_miss", "narrow_cross_section_miss", "miss", "false_occlusion", "narrow_balanced_loss",
    "raw_supported_narrow_miss", "raw_supported_false_occlusion", "raw_supported_balanced_loss", "click_AbsRel",
    "cached_inference_ms", "uncached_inference_ms", "cached_processing_ms", "uncached_processing_ms",
    "cached_input_pixels", "uncached_input_pixels",
)


def paired_scene_summary(rows, metric):
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["scene"]].append(row)
    averages = [mean_by(scene, "method", [metric]) for scene in by_scene.values()]
    result = {}
    for method in ("crop", "crop_spatially_anchored"):
        deltas = np.asarray([scene[method][metric]-scene["high_full"][metric] for scene in averages
                             if scene[method][metric] is not None])
        if not len(deltas):
            result[method] = dict(scenes=0)
            continue
        rng = np.random.default_rng(SEED)
        resample = rng.choice(deltas, (4000, len(deltas)), replace=True).mean(axis=1)
        result[method] = dict(scenes=len(deltas), improved=int(np.count_nonzero(deltas < -1e-12)),
                              tied=int(np.count_nonzero(np.abs(deltas) <= 1e-12)),
                              worsened=int(np.count_nonzero(deltas > 1e-12)),
                              mean_delta=float(np.mean(deltas)),
                              bootstrap95=np.quantile(resample, [.025, .975]).tolist() if len(deltas) >= 5 else None)
    return result


def example_images(run, rgb, filled, point, predictions, masks, label):
    x, y = point
    box = card_box(x, y)
    view = np.s_[y-34:y+35, x-49:x+50]
    reference = rgb.copy()
    a, b, w, h = box
    region = np.s_[b:b+h, a:a+w]
    reference[region][masks] = (231, 45, 80)
    images = [rgb[view], reference[view], card_image(rgb, filled, point, 0.)[view]]
    for pred in predictions:
        output = filled.copy()
        output[region] = pred
        images.append(card_image(rgb, output, point, 0.)[view])
    enlarged = [cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) for img in images]
    panel(run / f"{label}.png", enlarged,
          ["RGB", "Raw-supported narrow", "Filled reference", "Full", "High-res full", "Crop", "Anchored crop"])


def evaluate(run, selection):
    import torch

    frozen_path = selection / "frozen_clicks.json"
    assert document(selection / "run.json")["status"] == "completed"
    frozen = document(frozen_path)
    roster = frozen["roster"]
    scored = [int(i) for i, row in roster.items() if row["points"]]
    dev_core.legacy.assert_development(scored)
    assert scored
    bindings = fingerprints([frozen_path, selection / "run.json", WEIGHTS / "config.json", WEIGHTS / "model.safetensors"])
    bindings.update(frozen["data_sha256"])
    dev_core.dump(run / "input_sha256.json", bindings)
    infer = load_predictor()
    result_rows = []
    (run / "patches").mkdir()
    with h5py.File(DATA, "r") as data:
        rgb, _, _ = read_scene(data, scored[0])
        sample = roster[str(scored[0])]["points"][0]
        for _ in range(5):
            full, *_ = infer(rgb)
            infer(rgb, resolution_level=9)
            crop_prediction(infer, rgb, full, (sample["x"], sample["y"]))
        for image_id in scored:
            rgb, filled, raw = read_scene(data, image_id)
            group = roster[str(image_id)]
            full, _, _, full_ms, full_pixels = infer(rgb)
            high, _, _, high_ms, high_pixels = infer(rgb, resolution_level=9)
            for index, place in enumerate(group["points"]):
                point = (place["x"], place["y"])
                box = card_box(*point)
                fill_patch, raw_patch = reference_patches(filled, raw, box)
                raw_narrow, raw_back = raw_support(filled, raw, box)
                direct, anchored, crop_ms, direct_ms, anchored_ms, crop_pixels = crop_prediction(infer, rgb, full, point)
                full_patch, high_patch = reference_patches(full, high, box)
                cohort = dict(id=image_id, scene=group["scene"], card=index, x=point[0], y=point[1],
                              raw_supported_narrow_pixels=int(raw_narrow.sum()),
                              raw_supported_background_pixels=int(raw_back.sum()))
                assert raw_eligible(cohort) == raw_eligible(place)
                timing = (
                    (0., full_ms, 0., full_ms, 0, full_pixels),
                    (high_ms, high_ms, high_ms, high_ms, high_pixels, high_pixels),
                    (crop_ms, crop_ms, direct_ms, direct_ms, crop_pixels, crop_pixels),
                    (crop_ms, crop_ms+full_ms, anchored_ms, anchored_ms+full_ms, crop_pixels, crop_pixels+full_pixels),
                )
                predictions = np.stack((full_patch, high_patch, direct, anchored))
                np.savez_compressed(run / "patches" / f"{image_id:04d}-{index}.npz", estimates=predictions,
                                    filled=fill_patch, raw=raw_patch)
                for name, pred, times in zip(METHODS, predictions, timing, strict=True):
                    cached, cold, total_cached, total_cold, pixels_cached, pixels_cold = times
                    result_rows.append(dict(**cohort, method=name, cached_inference_ms=cached,
                                            uncached_inference_ms=cold, cached_processing_ms=total_cached,
                                            uncached_processing_ms=total_cold, cached_input_pixels=pixels_cached,
                                            uncached_input_pixels=pixels_cold,
                                            **score_patch(pred, fill_patch, raw_narrow, raw_back)))
            if len(result_rows)//len(METHODS) % 25 < len(group["points"]):
                event("nyu_cards_scored", cards=len(result_rows)//len(METHODS), last_id=image_id)
        paired = defaultdict(dict)
        for row in result_rows:
            if row["method"] in ("high_full", "crop") and row["raw_supported_balanced_loss"] is not None:
                paired[row["id"], row["card"]][row["method"]] = row["raw_supported_balanced_loss"]
        if paired:
            delta = sorted(paired, key=lambda key: paired[key]["crop"]-paired[key]["high_full"])
            for (image_id, card), kind in zip((delta[0], delta[-1]), ("largest_gain", "largest_loss"), strict=True):
                rgb, filled, raw = read_scene(data, image_id)
                place = roster[str(image_id)]["points"][card]
                point = (place["x"], place["y"])
                raw_narrow, _ = raw_support(filled, raw, card_box(*point))
                label = f"{kind}_{image_id:04d}_{card}"
                with np.load(run / "patches" / f"{image_id:04d}-{card}.npz", allow_pickle=False) as file:
                    example_images(run, rgb, filled, point, file["estimates"], raw_narrow, label)
    dev_core.csvout(run / "per_card.csv", result_rows)
    groups = defaultdict(list)
    for row in result_rows:
        groups[row["scene"]].append(row)
    per_scene = [dict(scene=scene, method=method, **values) for scene, rows in groups.items()
                 for method, values in mean_by(rows, "method", METRICS).items()]
    dev_core.csvout(run / "per_scene.csv", per_scene)
    return dict(development_images_screened=len(roster), scenes=len(scored), cards=len(result_rows)//len(METHODS),
                raw_supported_cards=len(paired), data_sha256=bindings,
                by_card=mean_by(result_rows, "method", METRICS), by_scene=mean_by(per_scene, "method", METRICS),
                paired_scene={key: paired_scene_summary(result_rows, key)
                              for key in ("narrow_balanced_loss", "raw_supported_balanced_loss", "click_AbsRel")},
                hardware=dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, opencv=cv2.__version__),
                scope="Same 81x55 screen footprint and each method's own click depth. Timings include synced inference and "
                      "optional crop preparation and spatial anchoring; exclude disk, site selection, and rendering.")
