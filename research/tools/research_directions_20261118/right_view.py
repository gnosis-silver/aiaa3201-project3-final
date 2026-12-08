"""Test which right-view errors come from disparity and which from visibility."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

from crop_experiment import log_edges
from nyu_experiments import panel
from protocol import SEED, dev_core, event, mean_by
from stereo_experiment import CACHE, DATASET, load_scene

MARGIN = 4
DISCONTINUITY_PX = 2.5


def project_indices(disparity, valid, interpolate):
    height, width = disparity.shape
    y, x = np.indices((height, width))
    y, x = y[valid], x[valid]
    depth_order = disparity[valid]
    col = x - depth_order
    src = y * width + x
    if interpolate:
        lower = np.floor(col)
        weight = col - lower
        dst_x = np.concatenate([lower, lower + 1]).astype(np.int32)
        y, src, depth_order = np.tile(y, 2), np.tile(src, 2), np.tile(depth_order, 2)
        weight = np.r_[1 - weight, weight]
    else:
        dst_x = np.rint(col).astype(np.int32)
        weight = np.ones(len(col), np.float32)
    inside = (dst_x >= 0) & (dst_x < width) & (weight > 1e-5)
    return y[inside] * width + dst_x[inside], src[inside], depth_order[inside], weight[inside]


def render(rgb, disparity, valid, interpolate=True):
    """Splat the left image with a rectified disparity z-buffer."""
    h, w = disparity.shape
    dst, src, depth_order, weight = project_indices(disparity, valid, interpolate)
    z = np.full(h * w, -np.inf, dtype=np.float32)
    np.maximum.at(z, dst, depth_order)
    same_surface = depth_order >= z[dst] - .75
    dst, src, weight = dst[same_surface], src[same_surface], weight[same_surface]
    support = np.bincount(dst, weights=weight, minlength=h * w)
    pixels = rgb.reshape(-1, 3)[src]
    accumulation = np.stack([np.bincount(dst, weights=weight * pixels[:, j], minlength=h * w)
                             for j in range(3)], axis=1)
    composite = accumulation / np.maximum(support[:, None], 1e-9)
    return np.uint8(np.rint(composite)).reshape(h, w, 3), (support > 0).reshape(h, w)


def collision_pairs(disparity, valid):
    """Select the nearest and farthest reference contributors for each collision."""
    dst, src, d, _ = project_indices(disparity, valid, interpolate=False)
    order = np.lexsort((d, dst))
    dst, src, d = dst[order], src[order], d[order]
    first = np.r_[0, 1 + np.flatnonzero(dst[:-1] != dst[1:])]
    last = np.r_[first[1:] - 1, len(dst) - 1]
    use = d[last] - d[first] >= DISCONTINUITY_PX
    return src[last[use]], src[first[use]]


def sample_right(right, disparity, valid):
    y, x = np.indices(disparity.shape, dtype=np.float32)
    shifted = np.where(valid, x - disparity, -2).astype(np.float32)
    warped = cv2.remap(right, shifted, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return warped, (shifted >= 0) & (shifted <= disparity.shape[1] - 1)


def correspondence_error(left, right, disparity, score_mask):
    warped, in_frame = sample_right(right, disparity, score_mask)
    difference = np.abs(left.astype(np.float32) - warped).mean(axis=-1) / 255.
    common = score_mask & in_frame
    return dict(photo_MAE=float(difference[common].mean()) if common.any() else None,
                projected_in_frame_fraction=float(common.sum() / score_mask.sum()))


def synthetic_pair(index):
    height, width = 160, 288
    y, x = np.indices((height, width))
    background = 5 + index % 3
    layers = [
        (background, None), (22 + index % 2, (89, 143, 25, 135)),
        (16 + index % 3, (174, 195, 52, 149)),
    ]

    def frame(right):
        disparity = np.full((height, width), background, dtype=np.float32)
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        for d, bounds in layers:
            x_world = x + d if right else x
            phase = (x_world * (d + 1) + y * (index + 7) + 11 * index)
            values = np.stack([(57 + phase * 3 + 32 * d) % 201 + 20,
                               (92 + phase * 7 + 59 * d) % 190 + 32,
                               (33 + phase + 73 * d) % 225 + 12], axis=-1)
            if bounds is None:
                mask = np.ones(x.shape, dtype=bool)
            else:
                x0, x1, y0, y1 = bounds
                mask = (x_world >= x0) & (x_world < x1) & (y >= y0) & (y < y1)
            nearer = mask & (d >= disparity)
            disparity[nearer] = d
            rgb[nearer] = values[nearer]
        return rgb, disparity

    left, left_disp = frame(False)
    right, right_disp = frame(True)
    source_x = x + right_disp.astype(np.int32)
    in_left = source_x < width
    same_surface = left_disp[y, np.minimum(source_x, width - 1)] == right_disp
    in_right = (x - left_disp) >= 0
    dest_x = np.maximum(x - left_disp.astype(np.int32), 0)
    visible_left = in_right & (right_disp[y, dest_x] == left_disp)
    return left, right, left_disp, visible_left, in_left & same_surface, in_left & ~same_surface, ~in_left


def reference_controls(left, right, disparity, valid, score_mask, doffs):
    yy, xx = np.indices(valid.shape, dtype=np.float64)
    median = float(np.median(disparity[score_mask]))
    design = np.stack((np.ones(score_mask.sum()), xx[score_mask], yy[score_mask]), axis=1)
    coeff, *_ = np.linalg.lstsq(design, disparity[score_mask], rcond=None)
    plane = (coeff[0] + coeff[1] * xx + coeff[2] * yy).clip(-doffs + .01).astype(np.float32)
    controls = {"reference": disparity, "constant": np.full_like(disparity, median),
                "plane": plane, "no_shift": np.zeros_like(disparity)}
    common = score_mask.copy()
    for d in controls.values():
        sx = xx - d
        common &= (sx >= MARGIN) & (sx < disparity.shape[1] - MARGIN)
    assert common.sum() > .65 * score_mask.sum()
    rendered, reference_support = render(left, disparity, valid, interpolate=True)
    right_target, _, _, _ = project_indices(disparity, common, interpolate=False)
    reference_covered = np.zeros(valid.size, dtype=bool)
    reference_covered[right_target] = True
    reference_covered = reference_covered.reshape(valid.shape) & reference_support
    right_diff = np.abs(rendered[reference_covered].astype(np.float32) - right[reference_covered])
    _, nearest = render(left, disparity, valid, interpolate=False)
    offsets = cv2.erode(np.uint8(reference_support), np.ones((3, 3), np.uint8)) > 0
    return dict(scoring_pixels=int(common.sum()),
                common_region={key: correspondence_error(left, right, d, common) for key, d in controls.items()},
                right_reference_photo_MAE=float(right_diff.mean() / 255.),
                right_reference_scoring_pixels=int(reference_covered.sum()),
                right_coverage_nearest=float(nearest.mean()), right_coverage_splat=float(reference_support.mean()),
                interior_right_supported_fraction=float(offsets[MARGIN:-MARGIN, MARGIN:-MARGIN].mean()))


def reference_scene(scene):
    left, right, _, _, _, gt, calib = load_scene(scene)
    mask = cv2.imread(str(DATASET / "gt" / scene / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
    assert mask.shape == gt.shape
    valid = np.isfinite(gt) & (gt + calib["doffs"] > 0) & (mask > 0)
    # The file's 255 subset is used as a common-visibility proxy. 128 means a
    # labelled left sample outside that subset and is eligible for z-buffering.
    score_mask = valid & (mask == 255)
    width = gt.shape[1]
    score_mask &= (np.arange(width) - gt >= MARGIN) & (np.arange(width) - gt < width - MARGIN)
    return left, right, gt, valid, score_mask, calib


def right_photo_error(left, right, disparity, valid, fixed_mask):
    predicted, support = render(left, disparity, valid)
    difference = np.abs(predicted[fixed_mask].astype(np.float32) - right[fixed_mask]).mean(axis=-1) / 255.
    difference[~support[fixed_mask]] = 1.
    return float(difference.mean())


def stratified_locations(reference, valid, score_mask, rng):
    clean = np.where(valid, reference, np.inf)
    minimum = minimum_filter(clean, size=3)
    maximum = maximum_filter(np.where(valid, reference, -np.inf), size=3)
    jump = valid & ((maximum - minimum) >= DISCONTINUITY_PX)
    valid_difference = np.subtract(reference, minimum, where=valid, out=np.zeros_like(reference))
    front = valid_difference >= DISCONTINUITY_PX
    distance, closest = distance_transform_edt(~front, return_indices=True)
    near_level = reference[tuple(closest)]
    safe = score_mask & (cv2.erode(np.uint8(valid), np.ones((7, 7), np.uint8)) > 0)
    near = safe & (distance <= 2.5) & (reference >= near_level - 1.)
    flat = safe & (distance_transform_edt(~jump) >= 8) & ((maximum - minimum) <= .8)
    yy, xx = np.indices(reference.shape)
    numeric = np.where(valid, reference, 0)
    key = np.floor(numeric / 3).astype(np.int32) * 16 + (yy * 4 // reference.shape[0]) * 2 + (xx * 2 // reference.shape[1])
    source, control = [], []
    for label in np.intersect1d(key[near], key[flat]):
        first = np.flatnonzero(near & (key == label))
        second = np.flatnonzero(flat & (key == label))
        count = min(len(first), len(second))
        source.extend(rng.choice(first, size=count, replace=False).tolist())
        control.extend(rng.choice(second, size=count, replace=False).tolist())
    source, control = np.asarray(source, dtype=int), np.asarray(control, dtype=int)
    if len(source) < 150:
        raise ValueError(f"Insufficient matched boundary and flat samples ({len(source)})")
    assert not np.intersect1d(source, control).size
    assert np.array_equal(key.ravel()[source], key.ravel()[control])
    return source, control, near, flat


def task_effect(left, right, gt, valid, score_mask, disparity, reference_support, focus, collision):
    near, far = collision
    signed_order = disparity.ravel()[near] - disparity.ravel()[far]
    _, coverage = render(left, disparity, valid, interpolate=True)
    common = reference_support[MARGIN:-MARGIN, MARGIN:-MARGIN]
    drop = ~coverage[MARGIN:-MARGIN, MARGIN:-MARGIN] & common
    # Correspondence uses common left pixels. Coverage uses the actual output raster.
    x = np.arange(gt.shape[1], dtype=np.float32)
    in_frame = (x - disparity >= 0) & (x - disparity < gt.shape[1] - 1)
    measured = correspondence_error(left, right, disparity, score_mask & in_frame)
    predicted_photo = measured.pop("photo_MAE")
    measured["photo_MAE_in_frame_only"] = predicted_photo
    measured["photo_MAE"] = ((0. if predicted_photo is None else predicted_photo) * (score_mask & in_frame).sum()
                            + (score_mask & ~in_frame).sum()) / score_mask.sum()
    measured["projected_in_frame_fraction"] = float((score_mask & in_frame).sum() / score_mask.sum())
    relevant = np.isin(near, focus) | np.isin(far, focus)
    measured.update(
        dropout_from_reference_fraction=float(drop.sum() / common.sum()),
        collision_count=len(signed_order),
        collision_order_error=float(np.mean(signed_order <= 0)),
        affected_collisions=int(relevant.sum()),
        order_error_on_affected=float(np.mean(signed_order[relevant] <= 0)) if relevant.any() else None,
    )
    return measured


def perturb(left, right, gt, valid, score_mask, doffs, scene, rng, example=None):
    edge, flat, edge_mask, flat_mask = stratified_locations(gt, valid, score_mask, rng)
    reference_image, support = render(left, gt, valid)
    collision = collision_pairs(gt, valid)
    if not len(collision[0]):
        raise ValueError("Reference supplies no shared right-pixel collisions")
    assert (gt.ravel()[collision[0]] > gt.ravel()[collision[1]]).all()
    rows, evidence = [], {}
    for magnitude in (.12, .24):
        for repeat in range(3):
            signs = rng.choice([-1, 1], size=len(edge))
            for where, subset in (("foreground_boundary", edge), ("flat_interior", flat)):
                estimate = gt.copy()
                estimate.ravel()[subset] = (gt.ravel()[subset] + doffs) / (1 + magnitude * signs) - doffs
                # Both locations receive exactly the same signed relative metric-depth errors.
                error = np.abs((gt.ravel()[subset] + doffs) /
                               (estimate.ravel()[subset] + doffs) - 1.)
                assert np.max(np.abs(error - magnitude)) < 2e-6
                metrics = task_effect(left, right, gt, valid, score_mask, estimate, support, subset, collision)
                geometry_error = np.abs(estimate.ravel()[subset] - gt.ravel()[subset])
                rows.append(dict(scene=scene, variant=where, relative_depth_error=magnitude, repeat=repeat,
                                 injection_pixels=len(subset), common_pixels=int(score_mask.sum()),
                                 overall_injected_AbsRel=float(error.sum() / valid.sum()),
                                 mean_pixel_shift=float(geometry_error.mean()), **metrics))
                if example is not None and magnitude == .24 and repeat == 0:
                    rgb, seen = render(left, estimate, valid)
                    evidence[where] = dict(rgb=rgb, disparity=estimate, seen=seen)
    if example is not None:
        base = np.where(support[..., None], reference_image, np.array([22, 25, 31], np.uint8))
        panels = [left, right, base, evidence["foreground_boundary"]["rgb"],
                  evidence["flat_interior"]["rgb"]]
        panel(example / f"{scene}_right_view.png", panels,
              ["Left image", "Actual right", "Reference disparity", "Boundary errors", "Interior errors"])
        np.savez_compressed(example / f"{scene}_evidence.npz", reference=gt,
                            common=score_mask, valid=valid, reference_seen=support,
                            boundary_location=edge_mask, flat_location=flat_mask,
                            near_disparity=evidence["foreground_boundary"]["disparity"],
                            flat_disparity=evidence["flat_interior"]["disparity"])
    return rows


def evaluate(path, args):
    rng = np.random.default_rng(SEED + 21)
    synth = []
    for case in range(6):
        left, right, gt, score_mask, common, disoccluded, border = synthetic_pair(case)
        valid = np.ones_like(gt, dtype=bool)
        output, seen = render(left, gt, valid)
        assert np.array_equal(seen, common)
        assert np.array_equal(output[seen], right[seen])
        assert (seen | disoccluded | border).all()
        synth.append(dict(case=case, shared_px=int(seen.sum()), disoccluded_px=int(disoccluded.sum()),
                          outside_left_frame_px=int(border.sum()), pixels=seen.size))
        if case == 0:
            diagnostic = output.copy()
            diagnostic[disoccluded] = (255, 151, 45)
            diagnostic[border] = (81, 110, 142)
            panel(path / "synthetic_visibility.png", [left, right, diagnostic],
                  ["Left capture", "True right capture", "Orange: hidden in left; blue: outside frame"])

    calibrated, experiments = [], []
    scenes = sorted(p.stem for p in CACHE.glob("*.npz"))
    assert len(scenes) == 15
    for scene in scenes:
        left, right, gt, valid, common, calib = reference_scene(scene)
        controls = reference_controls(left, right, gt, valid, common, calib["doffs"])
        controls.update(scene=scene, valid_left=int(valid.sum()),
                        visible_left=int(common.sum()), rectification_max_px=calib.get("dymax"))
        calibrated.append(controls)
        illustration = path if scene in ("Teddy", "Pipes") else None
        experiments.extend(perturb(left, right, gt, valid, common, calib["doffs"], scene, rng, illustration))
        event("right_view_scene", scene=scene, visible=int(common.sum()))

    dev_core.csvout(path / "synthetic_visibility.csv", synth)
    dev_core.dump(path / "reference_per_scene.json", calibrated)
    dev_core.csvout(path / "paired_perturbations.csv", experiments)
    measures = ["dropout_from_reference_fraction", "collision_order_error", "affected_collisions",
                "order_error_on_affected", "photo_MAE", "overall_injected_AbsRel", "mean_pixel_shift"]
    projection_baselines = {
        key: float(np.mean([row["common_region"][key]["photo_MAE"] for row in calibrated]))
        for key in calibrated[0]["common_region"]
    }
    return dict(scenes=scenes, synthetic=synth, projection_rgb_MAE=projection_baselines,
                mean_right_raster_reference_photo_MAE=float(np.mean(
                    [r["right_reference_photo_MAE"] for r in calibrated])),
                reference_coverage_mean_splat=float(np.mean([r["right_coverage_splat"] for r in calibrated])),
                reference_coverage_mean_nearest=float(np.mean([r["right_coverage_nearest"] for r in calibrated])),
                variants=mean_by(experiments, "variant", measures),
                by_magnitude={str(size): mean_by([r for r in experiments if r["relative_depth_error"] == size],
                                                 "variant", measures) for size in (.12, .24)},
                scenes_reference_beats_plane=sum(row["common_region"]["reference"]["photo_MAE"] <
                                                 row["common_region"]["plane"]["photo_MAE"] for row in calibrated),
                scope="Synthetic right visibility is independently known. Real right coverage contains true disocclusions, out-of-frame areas, invalid reference and raster holes; coverage is not real disocclusion ground truth.")


def evaluate_monocular(path, args):
    """Check whether unperturbed monocular errors reach the sensitive regions."""
    from crop_camera import load_predictor

    infer = load_predictor()
    rng = np.random.default_rng(SEED + 45)
    rows = []
    for item in sorted(CACHE.glob("*.npz")):
        scene = item.stem
        left, right, reference, valid, shared, calib = reference_scene(scene)
        depth, _, _, _, _ = infer(left)
        disparity = (calib["focal_px"] * calib["baseline"] / 1000. / depth - calib["doffs"]).astype(np.float32)
        edge, flat, _, _ = stratified_locations(reference, valid, shared, rng)
        _, support = render(left, reference, valid)
        collisions = collision_pairs(reference, valid)
        estimate, seen = render(left, disparity, np.ones_like(valid))
        p = reference + calib["doffs"]
        rel = np.abs(p[valid] / (disparity[valid] + calib["doffs"]) - 1.)
        pair_set = np.r_[edge, flat]
        row = dict(scene=scene, AbsRel=float(rel.mean()))
        for label, subset in (("boundary", edge), ("interior", flat)):
            errors = p.ravel()[subset] / (disparity.ravel()[subset] + calib["doffs"]) - 1.
            row[f"{label}_AbsRel"] = float(np.mean(np.abs(errors)))
            row[f"{label}_underestimate_count"] = int((errors < -.20).sum())
            row[f"{label}_overestimate_count"] = int((errors > .20).sum())
        row.update(task_effect(left, right, reference, valid, shared, disparity, support, pair_set, collisions))
        row["match_pixels_per_zone"] = len(edge)
        rows.append(row)
        if scene in ("Teddy", "Motorcycle"):
            label_map = np.where(seen[..., None], estimate, np.array([22, 25, 31], np.uint8))
            ground_image, _ = render(left, reference, valid)
            panel(path / f"{scene}_monocular.png", [left, right, ground_image, label_map],
                  ["Left", "Actual right", "Reference disparity", "Raw monocular depth"])
        event("right_view_monocular", scene=scene)
    dev_core.csvout(path / "natural_monocular.csv", rows)
    return dict(scenes=len(rows), mean={name: float(np.mean([r[name] for r in rows]))
                                      for name in ("AbsRel", "boundary_AbsRel", "interior_AbsRel",
                                                   "collision_order_error", "photo_MAE",
                                                   "dropout_from_reference_fraction")},
                scenes_boundary_error_larger=sum(r["boundary_AbsRel"] > r["interior_AbsRel"] for r in rows),
                scope="The unmodified RGB-only UniDepth metric prediction is converted to disparity using stereo calibration after inference. Depth-label stratification is retrospective. Visibility is only independently known in the synthetic check.")


def pair_complete_selection(near, far, currently_wrong, budget, rng):
    """Retrospective repair of complete reference pairs within a fixed pixel budget."""
    chosen = np.zeros(int(max(near.max(), far.max())) + 1, dtype=bool)
    count = 0
    for index in rng.permutation(np.flatnonzero(currently_wrong)):
        a, b = near[index], far[index]
        extra = int(not chosen[a]) + int(not chosen[b])
        if count + extra > budget:
            continue
        chosen[a] = chosen[b] = True
        count += extra
        if count == budget:
            break
    return np.flatnonzero(chosen)


def evaluate_restoration(path, args):
    """Replay a fixed repair budget against actual monocular depth errors."""
    from crop_camera import load_predictor

    infer = load_predictor()
    rng = np.random.default_rng(SEED + 61)
    rows = []
    for item in sorted(CACHE.glob("*.npz")):
        scene = item.stem
        left, right, gt, valid, shared, calib = reference_scene(scene)
        depth, _, _, _, _ = infer(left)
        disparity = (calib["focal_px"] * calib["baseline"] / 1000. / depth - calib["doffs"]).astype(np.float32)
        reference_image, support = render(left, gt, valid)
        collision = collision_pairs(gt, valid)
        projected, _, _, _ = project_indices(gt, shared, interpolate=False)
        right_score_mask = np.zeros(valid.size, dtype=bool)
        right_score_mask[projected] = True
        right_score_mask = right_score_mask.reshape(valid.shape) & support
        edge, flat, _, _ = stratified_locations(gt, valid, shared, rng)
        budget = len(edge)
        reference_depth = (calib["focal_px"] * calib["baseline"] / 1000.) / (gt[valid] + calib["doffs"])
        relative = np.abs(depth[valid] / reference_depth - 1.)
        all_valid = np.flatnonzero(valid)
        selection = all_valid
        near, far = collision
        raw_wrong = disparity.ravel()[near] <= disparity.ravel()[far]
        completed_pairs = pair_complete_selection(near, far, raw_wrong, budget, rng)
        spare = selection[~np.isin(selection, completed_pairs)]
        fill = rng.choice(spare, size=budget - len(completed_pairs), replace=False)
        signal = cv2.dilate(np.uint8(log_edges(depth)), np.ones((7, 7), np.uint8)).astype(bool)
        predicted = selection[signal.ravel()[selection]]
        if len(predicted) < budget:
            remaining = selection[~signal.ravel()[selection]]
            predicted = np.r_[predicted, rng.choice(remaining, size=budget - len(predicted), replace=False)]
        patches = {
            "raw": np.empty(0, dtype=int),
            "random": rng.choice(selection, size=budget, replace=False),
            "predicted_boundary": rng.choice(predicted, size=budget, replace=False),
            "reference_boundary": edge,
            "reference_interior": flat,
            "reference_pairs_plus_random": np.r_[completed_pairs, fill],
            "largest_reference_error": all_valid[np.argpartition(relative, -budget)[-budget:]],
        }
        raw = task_effect(left, right, gt, valid, shared, disparity, support, np.empty(0, dtype=int), collision)
        for mode, places in patches.items():
            assert not len(places) or len(np.unique(places)) == budget
            estimate = disparity.copy()
            estimate.ravel()[places] = gt.ravel()[places]
            metrics = task_effect(left, right, gt, valid, shared, estimate, support, places, collision)
            dst = metrics["collision_order_error"]
            wrong = estimate.ravel()[near] <= estimate.ravel()[far]
            near_repaired, far_repaired = np.isin(near, places), np.isin(far, places)
            one_repaired = near_repaired ^ far_repaired
            both_repaired = near_repaired & far_repaired
            new_wrong, fixed = wrong & ~raw_wrong, ~wrong & raw_wrong
            assert np.all(one_repaired[new_wrong])
            assert not np.any(wrong[both_repaired])
            rows.append(dict(scene=scene, variant=mode, repair_pixels=len(places),
                             repair_fraction=len(places) / valid.sum(),
                             pair_policy_pixels=len(completed_pairs) if mode == "reference_pairs_plus_random" else None,
                             overall_AbsRel=float(np.mean(np.abs(
                                 ((gt[valid] + calib["doffs"]) / (estimate[valid] + calib["doffs"])) - 1.))),
                             collisions_one_repaired=int(one_repaired.sum()),
                             collisions_both_repaired=int(both_repaired.sum()),
                             orders_broken=int(new_wrong.sum()), orders_fixed=int(fixed.sum()),
                             right_raster_photo_MAE=right_photo_error(left, right, estimate, valid, right_score_mask),
                             collision_order_gain=raw["collision_order_error"] - dst,
                             reference_coverage_gain=raw["dropout_from_reference_fraction"] -
                             metrics["dropout_from_reference_fraction"], **metrics))
        if scene == "Teddy":
            original, _ = render(left, disparity, valid)
            corrected = disparity.copy()
            corrected.ravel()[edge] = gt.ravel()[edge]
            restored, _ = render(left, corrected, valid)
            panel(path / "Teddy_repair.png", [right, reference_image, original, restored],
                  ["Actual right", "Reference disparity", "Monocular", "Reference-boundary repair"])
        event("right_repair_scene", scene=scene, repair_pixels=budget)
    dev_core.csvout(path / "repair_budget.csv", rows)
    measures = ["overall_AbsRel", "repair_fraction", "collision_order_error", "collision_order_gain",
                "dropout_from_reference_fraction", "reference_coverage_gain", "photo_MAE", "right_raster_photo_MAE"]
    summary = mean_by(rows, "variant", measures)
    pivot = {(r["scene"], r["variant"]): r for r in rows}
    names = sorted({row["scene"] for row in rows})
    return dict(scenes=len(names), repairs=summary,
                scenes_reference_boundary_beats_interior=sum(
                    pivot[scene, "reference_boundary"]["collision_order_error"] <
                    pivot[scene, "reference_interior"]["collision_order_error"] for scene in names),
                scenes_predicted_boundary_beats_random=sum(
                    pivot[scene, "predicted_boundary"]["collision_order_error"] <
                    pivot[scene, "random"]["collision_order_error"] for scene in names),
                scenes_reference_boundary_worse_than_raw=sum(
                    pivot[scene, "reference_boundary"]["collision_order_error"] >
                    pivot[scene, "raw"]["collision_order_error"] for scene in names),
                collisions_under_reference_boundary_repairs={
                    key: sum(r[key] for r in rows if r["variant"] == "reference_boundary") for key in
                    ("collisions_one_repaired", "collisions_both_repaired", "orders_broken", "orders_fixed")
                },
                pair_policy_pooled_pixels=sum(r["pair_policy_pixels"] for r in rows
                                             if r["variant"] == "reference_pairs_plus_random"),
                scope="All repair conditions replace the same number of monocular pixels per scene with reference values. This measures the potential of a location policy under perfect repair. Predicted-boundary locations use predicted depth and the eligible reference-label mask.")
