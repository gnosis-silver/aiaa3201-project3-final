"""Test crop refinement on thin foregrounds crossing a fixed pixel-size virtual card."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from crop_camera import load_predictor, true_depth
from nyu_experiments import card_box, card_image, panel
from protocol import dev_core, document, event, mean_by
from right_view import reference_scene
from stereo_experiment import CACHE, family


def card_sites(rgb, reference, visible, narrow_only=False, exclude=()):
    """Fix operations from input colors and reference geometry before inference."""
    height, width = reference.shape
    depth_limit = np.where(visible & np.isfinite(reference), reference, 0.)
    upper = cv2.dilate(depth_limit, np.ones((9, 9), np.uint8))
    contrast = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    photo_edge = cv2.dilate(cv2.Canny(contrast, 35, 90), np.ones((5, 5), np.uint8)) > 0
    near = (upper-depth_limit > .10) & visible & photo_edge & (depth_limit > 0)
    pool = np.flatnonzero(near)
    # Center points are fixed on a coarse grid. Select the strongest thin
    # foreground over a card with a distinctly farther click point.
    options = []
    for y in range(34, height-34, 9):
        for x in range(51, width-51, 10):
            if (x, y) in exclude or not visible[y, x]:
                continue
            left, top, w, h = card_box(x, y)
            area = np.s_[top:top+h, left:left+w]
            depth = reference[area]
            center = reference[y, x]
            difference = .035 + .018 * center
            known = visible[area] & (np.abs(depth-center) > difference)
            front = known & (depth < center)
            back = known & (depth > center)
            local = np.count_nonzero(near[area])
            if not 35 <= front.sum() <= 1450 or back.sum() < 400 or local < 25:
                continue
            if narrow_only:
                narrow = narrow_cross_section(front, back) | narrow_cross_section(front.T, back.T).T
                core = narrow[5:-5, 5:-5]
                count = int(core.sum())
                if count >= 12 and np.count_nonzero(narrow & near[area]) >= 8:
                    options.append((count, x, y, int(front.sum())))
                continue
            # A protrusion thin across at least one image direction has its
            # medial axis close to background; larger areas may coexist.
            outside = (~front) & visible[area] & (depth > center - difference)
            dist = distance_transform_edt(~outside)
            thin = front & (dist <= 3.) & near[area]
            if front.sum() < 60 or thin.sum() < 35:
                continue
            middle = np.s_[5:-5, 5:-5]
            count = int(thin[middle].sum())
            options.append((count, x, y, int(front.sum())))
    picked = []
    for count, x, y, total in sorted(options, reverse=True):
        if all(abs(x-a) > 72 or abs(y-b) > 49 for a, b, _, _ in picked):
            picked.append((x, y, count, total))
        if len(picked) == (3 if narrow_only else 4):
            break
    return picked, len(pool)


def window(point, shape):
    x, y = point
    h, w = shape
    cw, ch = int(w*.55), int(h*.55)
    x0 = int(np.clip(x-cw//2, 0, w-cw))
    y0 = int(np.clip(y-ch//2, 0, h-ch))
    return x0, y0, cw, ch


def narrow_cross_section(front, back):
    column = np.broadcast_to(np.arange(front.shape[1]), front.shape)
    last = np.maximum.accumulate(np.where(~front, column, -1), axis=1)
    following = np.minimum.accumulate(np.where(~front, column, front.shape[1])[:, ::-1], axis=1)[:, ::-1]
    lo = np.take_along_axis(back, np.maximum(last, 0), axis=1)
    hi = np.take_along_axis(back, np.minimum(following, front.shape[1]-1), axis=1)
    return front & (last >= 0) & (following < front.shape[1]) & lo & hi & ((following-last) <= 7)


def thin_task(est, gt, visible, point, box):
    x, y = point
    a, b, w, h = box
    area = np.s_[b:b+h, a:a+w]
    truth = gt[area]
    gap = .035 + .018 * gt[y, x]
    known = visible[area] & (np.abs(truth-gt[y, x]) > gap)
    front = known & (truth < gt[y, x])
    back = known & (truth > gt[y, x])
    nearby_background = visible[area] & (~front)
    thin = front & (distance_transform_edt(~nearby_background) <= 3.)
    narrow = narrow_cross_section(front, back) | narrow_cross_section(front.T, back.T).T
    predicted = est[area] < est[y, x]
    assert thin.any() and back.any()
    return dict(thin_pixels=int(thin.sum()), front_pixels=int(front.sum()), bg_pixels=int(back.sum()),
                narrow_cross_section_px=int(narrow.sum()),
                thin_miss=float((thin & ~predicted).sum()/thin.sum()),
                narrow_cross_section_miss=float((narrow & ~predicted).sum()/narrow.sum())
                if narrow.sum() >= 12 else None,
                miss=float((front & ~predicted).sum()/front.sum()),
                false_occlusion=float((back & predicted).sum()/back.sum()),
                balanced_loss=float(.5*((thin & ~predicted).sum()/thin.sum() + (back & predicted).sum()/back.sum())))


def run_cards(path, narrow_only, previous):
    frozen = {}
    for item in sorted(CACHE.glob("*.npz")):
        name = item.stem
        left, _, disparity, valid, shared, calib = reference_scene(name)
        gt = true_depth(disparity, calib)
        exclude = {(row["x"], row["y"]) for row in previous.get(name, {}).get("points", [])}
        sites, pool_size = card_sites(left, gt, shared, narrow_only, exclude)
        frozen[name] = dict(points=[dict(x=x, y=y, foreground_selection_px=n, front_px=q) for x,y,n,q in sites],
                            initial_rgb_geometry_candidates=pool_size)
    dev_core.dump(path / "frozen_clicks.json", frozen)

    infer = load_predictor()
    warming = reference_scene("Teddy")[0]
    infer(warming)
    infer(warming, resolution_level=9)
    scores = []
    displayed = set()
    for scene, case in frozen.items():
        if not case["points"]:
            continue
        rgb, _, disparity, valid, shared, calib = reference_scene(scene)
        g = true_depth(disparity, calib)
        height, width = g.shape
        full, _, _, full_ms, full_pixels = infer(rgb)
        high, _, _, high_ms, high_pixels = infer(rgb, resolution_level=9)
        for index, point in enumerate(case["points"]):
            x, y = point["x"], point["y"]
            x0, y0, cw, ch = window((x,y), g.shape)
            region = np.s_[y0:y0+ch, x0:x0+cw]
            crop_rgb = cv2.resize(rgb[region], (width, height), interpolation=cv2.INTER_CUBIC)
            pred, _, _, crop_ms, crop_pixels = infer(crop_rgb)
            crop = cv2.resize(pred, (cw,ch), interpolation=cv2.INTER_LINEAR)
            log_shift = np.log(crop) - np.log(full[region])
            low_freq = cv2.GaussianBlur(log_shift, (0,0), 8., borderType=cv2.BORDER_REFLECT_101)
            blend = full.copy()
            blend[region] = crop * np.exp(-low_freq)
            crop_image = full.copy()
            crop_image[region] = crop
            card = card_box(x,y)
            assert x0 <= card[0] and y0 <= card[1] and x0+cw >= card[0]+card[2] and y0+ch >= card[1]+card[3]
            alternatives = {
                "full": (full, 0., full_ms, 0, full_pixels),
                "high_full": (high, high_ms, high_ms, high_pixels, high_pixels),
                "crop": (crop_image, crop_ms, crop_ms, crop_pixels, crop_pixels),
                "crop_spatially_anchored": (blend, crop_ms, crop_ms+full_ms, crop_pixels, crop_pixels+full_pixels),
            }
            for name, (predict, cached, cold, px_cached, px_cold) in alternatives.items():
                result = thin_task(predict, g, shared, (x,y), card)
                scores.append(dict(scene=scene, family=family(scene), card=index, x=x, y=y, method=name,
                                   cached_inference_ms=cached, uncached_inference_ms=cold,
                                   cached_input_pixels=px_cached, uncached_input_pixels=px_cold,
                                   **result))
            if scene in ("Jadeplant", "Piano") and scene not in displayed:
                def close_up(image):
                    return image[y-35:y+36, x-51:x+52]
                rgb_views = [close_up(rgb)]
                for array in (g, full, high, blend):
                    rgb_views.append(close_up(card_image(rgb, array, (x,y), 0.)))
                panel(path/f"{scene}_thin_card.png", [cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                                                       for v in rgb_views],
                      ["RGB", "Reference", "Full", "High-resolution full", "Anchored crop"])
                displayed.add(scene)
        event("thin_card_scene", scene=scene, cards=len(case["points"]))
    dev_core.csvout(path/"per_card.csv", scores)
    columns = ["thin_miss", "narrow_cross_section_miss", "miss", "false_occlusion", "balanced_loss", "cached_inference_ms",
               "uncached_inference_ms", "cached_input_pixels", "uncached_input_pixels"]
    by_scene = [dict(scene=scene, family=family(scene), method=name, **{
        key: value for key,value in stats.items() if key != "observations"})
        for scene in sorted({row["scene"] for row in scores})
        for name, stats in mean_by([row for row in scores if row["scene"] == scene], "method", columns).items()]
    dev_core.csvout(path/"per_scene.csv", by_scene)
    return dict(
        cameras=len(frozen), scored_scenes=len({r["scene"] for r in scores}),
        selection="narrow_cross_sections_with_visible_background" if narrow_only else "foreground_rim",
        scene_families=len({r["family"] for r in scores}),
        cards=sum(len(item["points"]) for item in frozen.values()),
        cards_with_narrow_cross_sections=sum(r["narrow_cross_section_miss"] is not None
                                             for r in scores if r["method"] == "full"),
        results_by_card=mean_by(scores, "method", columns),
        results_by_scene=mean_by(by_scene, "method", columns),
        scenes_with_no_fixed_click=[scene for scene,item in frozen.items() if not item["points"]],
        scope="Candidate clicks frozen from RGB and known visible reference before scoring. Rendering uses each method's own click depth. The rim mask is near a visible farther surface. The strict sensitivity assay needs a foreground run at most six pixels wide and observed background on both sides, in a row or column; at least 12 such pixels. Times are warmed same-session synced inference, excluding disk and rendering.",
    )


def evaluate(path, args):
    return run_cards(path, False, {})


def evaluate_narrow(path, args):
    previous = document(path.parent / "crop-cards-002/frozen_clicks.json")
    return run_cards(path, True, previous)
