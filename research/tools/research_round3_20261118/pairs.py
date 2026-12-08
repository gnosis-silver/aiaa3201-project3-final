"""Disentangle visibility order, disparity difference and absolute placement."""
from __future__ import annotations

import csv

import cv2
import numpy as np

from crop_camera import load_predictor
from nyu_experiments import panel
from protocol import OLD, ROOT, SEED, dev_core, document, event, mean_by
from right_view import collision_pairs, project_indices, reference_scene, render
from stereo_experiment import CACHE, family

SECOND = ROOT / "outputs/part3/directions-20261118"
PAIR_LIMIT = 1500
PAIR_OFFSETS = (3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)


def targets(left, gt, valid, shared):
    _, covered = render(left, gt, valid)
    target_id, _, _, _ = project_indices(gt, shared, interpolate=False)
    mask = np.zeros(gt.size, dtype=bool)
    mask[target_id] = True
    mask = mask.reshape(gt.shape) & covered
    return mask


def mask_near_targets(gt, near, selected, radius):
    y, x = np.divmod(near, gt.shape[1])
    x = np.rint(x - gt.ravel()[near]).astype(int)
    mask = np.zeros(gt.shape, dtype=np.uint8)
    mask[y[selected], x[selected]] = 1
    return cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0


def scores(left, right, valid, prediction, gt, near, far, region, focus):
    image, visible = render(left, prediction, valid)
    pixel = prediction.ravel()
    truth = gt.ravel()
    combined = np.abs(image.astype(np.float32) - right).mean(-1) / 255.
    result = {}
    for tag, mask in (("right_shared", region), ("near_pair_projection", focus & region)):
        overlap = visible & mask
        # Empty target pixels score separately; the mixed number preserves the old metric.
        result.update({tag + "_color": float(combined[overlap].mean()) if overlap.any() else None,
                       tag + "_holes": float((~visible & mask).sum() / mask.sum()),
                       tag + "_mixed": float((combined[overlap].sum() + (~visible & mask).sum()) / mask.sum())})
    predicted_near_x = (near % gt.shape[1]) - pixel[near]
    predicted_far_x = (far % gt.shape[1]) - pixel[far]
    result.update(global_wrong_order=float(np.mean(pixel[near] <= pixel[far])),
                  pair_mean_projection_error=float(np.mean(
                      np.abs((pixel[near] + pixel[far] - truth[near] - truth[far]) / 2))),
                  pair_both_within1=float(np.mean(
                      (np.abs(pixel[near]-truth[near]) <= 1) & (np.abs(pixel[far]-truth[far]) <= 1))),
                  pair_still_collide=float(np.mean(np.rint(predicted_near_x) == np.rint(predicted_far_x))))
    return result, image


def change_pairs(pred, gt, near, far, kind):
    flat = pred.ravel().copy()
    target = gt.ravel()
    mean = .5 * (flat[near] + flat[far])
    ideal_mean = .5 * (target[near] + target[far])
    delta = .5 * (flat[near] - flat[far])
    ideal_delta = .5 * (target[near] - target[far])
    if kind in ("center_only", "full_pair"):
        mean = ideal_mean
    if kind in ("gap_only", "full_pair"):
        delta = ideal_delta
    flat[near], flat[far] = mean + delta, mean - delta
    return flat.reshape(pred.shape)


def paired_scene(infer, scene):
    left, right, gt, valid, shared, c = reference_scene(scene)
    depth = infer(left)[0]
    f_times_b = c["focal_px"] * c["baseline"] / 1000.
    disparity = (f_times_b / depth - c["doffs"]).astype(np.float32)
    with np.load(CACHE / f"{scene}.npz", allow_pickle=False) as saved:
        da = saved["relative"]
    assert da.shape == disparity.shape
    return left, right, gt, valid, shared, c, depth, disparity, da


def evaluate_geometry(path, args):
    rng = np.random.default_rng(SEED + 300)
    infer = load_predictor()
    with (SECOND / "right-restoration-003/repair_budget.csv").open(newline="", encoding="utf-8") as stream:
        budgets = {r["scene"]: int(r["repair_pixels"]) for r in csv.DictReader(stream)
                   if r["variant"] == "reference_boundary"}
    records, per_pair = [], []
    for scene, budget in sorted(budgets.items()):
        left, right, gt, valid, shared, c, _, d, _ = paired_scene(infer, scene)
        near, far = collision_pairs(gt, valid)
        assert len(np.unique(np.r_[near, far])) == len(near)*2
        full_mask = targets(left, gt, valid, shared)
        wrong = np.flatnonzero(d.ravel()[near] <= d.ravel()[far])
        n = min(len(wrong), budget//2)
        selected = rng.choice(wrong, n, replace=False)
        a, b = near[selected], far[selected]
        focus = mask_near_targets(gt, near, selected, 3)
        eligible = np.flatnonzero(valid)
        random_pool = eligible[~np.isin(eligible, np.r_[a, b])]
        filler = rng.choice(random_pool, budget - 2*n, replace=False)
        one_side_extra = rng.choice(random_pool[~np.isin(random_pool, filler)], n, replace=False)
        random_control = rng.choice(eligible, budget, replace=False)
        gtflat = gt.ravel()
        display = {}
        variants = ("baseline", "filler_only", "random", "single_side", "gap_only", "center_only", "full_pair")
        for kind in variants:
            changed = d.copy()
            flat = changed.ravel()
            if kind == "random":
                flat[random_control] = gtflat[random_control]
            elif kind != "baseline":
                flat[filler] = gtflat[filler]
            if kind == "single_side":
                single = np.where(rng.random(n) > .5, a, b)
                flat[single] = gtflat[single]
                flat[one_side_extra] = gtflat[one_side_extra]
            if kind in ("gap_only", "center_only", "full_pair"):
                changed = change_pairs(changed, gt, a, b, kind)
            flat = changed.ravel()
            if kind in ("gap_only", "center_only"):
                factor = .5
                before, after = d.ravel(), flat
                original_kept = before[a] + before[b] if kind == "gap_only" else before[a] - before[b]
                new_kept = after[a] + after[b] if kind == "gap_only" else after[a] - after[b]
                assert np.max(abs(new_kept * factor - original_kept * factor)) < 4e-5
            # Orthogonal diagnostic edits occasionally imply nonpositive inverse depth.
            # Render as a disparity intervention and record those endpoints explicitly.
            impossible = int(np.count_nonzero((flat[np.r_[a, b]] + c["doffs"]) <= 0))
            summary, rendered = scores(left, right, valid, changed, gt, near, far, full_mask, focus)
            records.append(dict(scene=scene, family=family(scene), method=kind, budget=budget,
                                targeted_pairs=n, common_filler_pixels=len(filler), nonpositive_endpoints=impossible,
                                selected_wrong_order=float(np.mean(flat[a] <= flat[b])),
                                selected_mean_projection_error=float(np.mean(np.abs(
                                    (flat[a] + flat[b] - gtflat[a] - gtflat[b]) / 2))),
                                selected_both_within1=float(np.mean(
                                    (np.abs(flat[a]-gtflat[a]) <= 1) & (np.abs(flat[b]-gtflat[b]) <= 1))),
                                selected_same_rounded_projection=float(np.mean(
                                    np.rint(a % gt.shape[1]-flat[a]) == np.rint(b % gt.shape[1]-flat[b]))),
                                **summary))
            if kind in ("baseline", "gap_only", "center_only", "full_pair") and scene in ("Teddy", "Pipes"):
                display[kind] = rendered
        for ai, bi in zip(a, b, strict=True):
            per_pair.append(dict(scene=scene, near=int(ai), far=int(bi), gt_near=float(gtflat[ai]),
                                 gt_far=float(gtflat[bi]), estimated_near=float(d.ravel()[ai]),
                                 estimated_far=float(d.ravel()[bi])))
        np.savez_compressed(path / f"{scene}_input.npz", depth=(c["focal_px"]*c["baseline"]/1000.) /
                            (d + c["doffs"]), selected_near=a, selected_far=b)
        if display:
            panel(path / f"{scene}_pair_geometry.png", [right, *display.values()],
                  ["Actual right", "Raw", "Pair gap", "Pair center", "Both"])
        event("pair_geometry_scene", scene=scene, pairs=n, budget=budget)
    dev_core.csvout(path / "per_scene.csv", records)
    dev_core.csvout(path / "selected_pairs.csv", per_pair)
    fields = ["global_wrong_order", "selected_wrong_order", "selected_mean_projection_error",
              "selected_both_within1", "selected_same_rounded_projection", "right_shared_color",
              "right_shared_holes", "right_shared_mixed", "near_pair_projection_color",
              "near_pair_projection_holes", "near_pair_projection_mixed", "nonpositive_endpoints"]
    return dict(scenes=len(budgets), families=len({family(s) for s in budgets}), selected_pairs=len(per_pair),
                mean=mean_by(records, "method", fields),
                scope="Reference-selected wrong-order pairs; orthogonal disparity edits. The same filler is used in all pair edits. RGB error scored on a fixed reference-projected shared mask.")


def donor_disparity(disparity, relative, doffs):
    reference = disparity + doffs
    dl, dm, dh = np.quantile(reference, (.1, .5, .9))
    rl, rm, rh = np.quantile(relative, (.1, .5, .9))
    inverse = np.clip(dm + (relative-rm)*(dh-dl)/max(rh-rl, 1e-6), max(dl*.4, .01), dh*2.)
    coarse = (inverse-doffs).astype(np.float32)
    # Predicted low-gradient areas align the donor to the original metric estimate.
    yg, xg = np.gradient(reference)
    smooth = (np.hypot(yg, xg) <= np.quantile(np.hypot(yg, xg), .6)).astype(np.float32)
    influence = cv2.GaussianBlur(smooth, (0, 0), 18.)
    offset = cv2.GaussianBlur((disparity-coarse) * smooth, (0, 0), 18.)
    localized = coarse + offset / np.maximum(influence, .1)
    return coarse, localized


def rank_pairs(rgb, base, donor):
    """Build common candidate pairs on epipolar rows with base order reversed."""
    height, width = base.shape
    pixels = np.arange(base.size, dtype=np.int32).reshape(base.shape)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    photo = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.125))
    dep = np.abs(cv2.Sobel(base, cv2.CV_32F, 1, 0, scale=.125))
    dep /= max(float(np.quantile(dep, .95)), 1e-5)
    stacks = {name: [] for name in ("rgb", "depth_gradient", "donor", "combined")}
    for width_px in PAIR_OFFSETS:
        if width_px >= width:
            continue
        a = pixels[:, :-width_px]
        b = pixels[:, width_px:]
        reverse = base[:, :-width_px] - base[:, width_px:]
        active = (reverse >= 0) & (reverse <= 2 * width_px + 8)
        active[:4], active[-4:] = False, False
        proposed_gap = donor[:, width_px:] - donor[:, :-width_px]
        direction = np.maximum(proposed_gap, 0.)
        overlap = np.maximum(0., 1. - np.abs(direction-width_px) / max(4., .75*width_px))
        # Native RGB and depth-gradient scores are computed on the same pool.
        center = width_px//2
        edge = photo[:, center:center+a.shape[1]]
        rgb_difference = np.abs(gray[:, width_px:] - gray[:, :-width_px])
        rgb_strength = 3.*edge + rgb_difference
        original_strength = dep[:, center:center+a.shape[1]] + reverse / width_px
        donor_strength = overlap * np.minimum(direction/max(width_px, 1), 2.)
        values = {
            "rgb": rgb_strength,
            "depth_gradient": original_strength,
            "donor": donor_strength,
            "combined": donor_strength * (.15 + np.minimum(rgb_strength, 1.)) *
                        np.exp(-np.maximum(reverse, 0.) / max(width_px, 3)),
        }
        for name, metric in values.items():
            candidate = np.flatnonzero(active & (metric > 1e-7))
            top = PAIR_LIMIT * 7
            if len(candidate) > top:
                ranked = metric.ravel()[candidate]
                candidate = candidate[np.argpartition(ranked, -top)[-top:]]
            stacks[name].append((a.ravel()[candidate], b.ravel()[candidate], metric.ravel()[candidate]))
    return stacks


def disjoint_candidates(chunks, pixels):
    a, b, value = [np.concatenate(items) for items in zip(*chunks, strict=True)]
    used = np.zeros(pixels, dtype=bool)
    low, high = [], []
    for index in np.argsort(-value, kind="stable"):
        i, j = a[index], b[index]
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            low.append(i)
            high.append(j)
            if len(low) == PAIR_LIMIT:
                break
    return np.asarray(low, np.int32), np.asarray(high, np.int32)


def seed_metrics(a, b, gt, reference_valid):
    g = gt.ravel()
    use = reference_valid.ravel()[a] & reference_valid.ravel()[b]
    a, b = a[use], b[use]
    difference = g[b] - g[a]
    reversed_order = difference >= 2.5
    true_pos = (np.abs((b-a) - difference) <= 1.5) & reversed_order
    left_out = a % gt.shape[1] - g[a]
    true_pos &= (left_out >= 0) & (left_out < gt.shape[1]-1)
    return dict(scored_pairs=len(a), wrong_pairs_found=int(reversed_order.sum()), collision_pairs_found=int(true_pos.sum()),
                order_precision=float(reversed_order.mean()) if len(a) else None,
                collision_precision=float(true_pos.mean()) if len(a) else None)


def proposals(d, donor, local, a, b, doffs):
    p, q = d.ravel()[a], d.ravel()[b]
    max_a, max_b = .15*(p+doffs), .15*(q+doffs)
    donor_gap = np.minimum(donor.ravel()[b] - donor.ravel()[a], b-a+1.)
    mean = .5*(p+q)
    d_mean = .5 * (local.ravel()[a] + local.ravel()[b])
    half = .5 * np.maximum(donor_gap, .1)
    values = {
        "bounded_gap": (mean-half, mean+half),
        "bounded_gap_and_center": (d_mean-half, d_mean+half),
        "same_pairs_single": (p, mean+half),
    }
    out = {}
    for name, (left_val, right_val) in values.items():
        estimate = d.copy()
        dest = estimate.ravel()
        dest[a] = p + np.clip(left_val-p, -max_a, max_a)
        dest[b] = q + np.clip(right_val-q, -max_b, max_b)
        assert np.all(dest[np.r_[a, b]]+doffs > 0)
        out[name] = estimate
    return out


def summarize_families(rows, method, fields):
    items = [r for r in rows if r["method"] == method]
    return {name: {key: float(np.mean([r[key] for r in items if r["family"] == name]))
                   for key in fields}
            for name in sorted({r["family"] for r in items})}


def evaluate_selection(path, args):
    from structure_refine import inference as structure

    geometry = path.parent / args.geometry_run
    assert document(geometry / "run.json")["status"] == "completed"
    config = document(OLD / "models/structure_recommended.json")["config"]
    rows, detected = [], []
    for item in sorted(CACHE.glob("*.npz")):
        name = item.stem
        left, right, gt, valid, shared, c = reference_scene(name)
        with np.load(geometry / f"{name}_input.npz", allow_pickle=False) as data:
            depth = data["depth"]
            focus_a = data["selected_near"]
        with np.load(item, allow_pickle=False) as cached:
            da = cached["relative"]
        disparity_per_meter = c["focal_px"]*c["baseline"]/1000.
        d = (disparity_per_meter/depth - c["doffs"]).astype(np.float32)
        coarse, local = donor_disparity(d, da, c["doffs"])
        candidates = {method: disjoint_candidates(chunks, d.size)
                      for method, chunks in rank_pairs(left, d, coarse).items()}
        common_count = min(len(a) for a, _ in candidates.values())
        assert common_count > 0
        candidates = {method: (a[:common_count], b[:common_count]) for method, (a, b) in candidates.items()}
        for method, (a, b) in candidates.items():
            detected.append(dict(scene=name, family=family(name), method=method, proposed_pairs=common_count,
                                 **seed_metrics(a, b, gt, valid)))
        # Keep the same core pair set for the gap, placement and single-side comparisons.
        a, b = candidates["combined"]
        methods = {"raw": d, **proposals(d, coarse, local, a, b, c["doffs"])}
        single = methods["same_pairs_single"]-d
        side_count = np.count_nonzero(np.abs(single) > 1e-5)
        assert side_count == common_count
        # Same changed-pixel count against the single-side control, in addition
        # to the all-pair versions where the set of proposed points is fixed.
        if side_count % 2:
            cut = common_count//2
            p, q = proposals(d, coarse, local, a[:cut], b[:cut], c["doffs"])["bounded_gap_and_center"], d.copy()
            q.ravel()[b[:side_count-1]] = methods["same_pairs_single"].ravel()[b[:side_count-1]]
            methods.update(pixel_matched_pair=p, pixel_matched_single=q)
        else:
            methods["pixel_matched_pair"] = proposals(
                d, coarse, local, a[:side_count//2], b[:side_count//2], c["doffs"])["bounded_gap_and_center"]
            methods["pixel_matched_single"] = methods["same_pairs_single"]
        base_magnitude = methods["bounded_gap_and_center"] - d
        photo = structure(left, depth, da, config)
        base = (disparity_per_meter/photo - c["doffs"]).astype(np.float32)
        delta = base-d
        active = np.flatnonzero(abs(delta.ravel()) > 1e-5)
        match_budget = min(np.count_nonzero(abs(base_magnitude) > 1e-5), len(active))
        ordering = active[np.argsort(-abs(delta.ravel()[active]), kind="stable")[:match_budget]]
        controlled = d.copy()
        controlled.ravel()[ordering] = base.ravel()[ordering]
        methods.update(existing_structure=base, structure_budget_capped=controlled)
        # Sparse decisions use only model support. Replace the merged donor's
        # global scale with separate nearby same-side metric estimates.
        height, width = d.shape
        yc, xa = np.divmod(a, width)
        _, xb = np.divmod(b, width)
        step = np.arange(2, 6)[None, :]
        across = np.stack((np.maximum(xa[:, None]-step, 0), np.minimum(xb[:, None]+step, width-1)))
        support = d[yc[None, :, None], across]
        side = np.median(support, axis=2)
        span = side[1]-side[0]
        local_agreement = np.abs(span-(xb-xa)) <= np.maximum(3., (xb-xa)*.35)
        stable = np.max(np.ptp(support, axis=2), axis=0) <= np.maximum(2.5, (xb-xa)*.22)
        keep = (span > 1.) & local_agreement & stable
        trusted = d.copy()
        for which, indices in enumerate((a, b)):
            original = d.ravel()[indices[keep]]
            bound = .15*(original+c["doffs"])
            trusted.ravel()[indices[keep]] = original+np.clip(side[which, keep]-original, -bound, bound)
        methods["local_surface_abstention"] = trusted
        near, far = collision_pairs(gt, valid)
        full = targets(left, gt, valid, shared)
        is_selected = np.isin(near, focus_a)
        focus = mask_near_targets(gt, near, is_selected, 3)
        for method, estimate in methods.items():
            delta = np.abs(estimate-d)
            statistics, _ = scores(left, right, valid, estimate, gt, near, far, full, focus)
            t = gt[valid]+c["doffs"]
            depth_loss = float(np.mean(abs(t/(estimate[valid]+c["doffs"])-1)))
            rows.append(dict(scene=name, family=family(name), method=method, AbsRel=depth_loss,
                             changed_pixels=int((delta > 1e-5).sum()),
                             mean_edit_px=float(delta[delta>1e-5].mean()) if (delta>1e-5).any() else 0.,
                             **statistics))
        event("pair_selection_scene", scene=name, candidates=common_count)

    dev_core.csvout(path / "candidate_precision.csv", detected)
    dev_core.csvout(path / "method_comparison.csv", rows)
    quality = ["AbsRel", "changed_pixels", "global_wrong_order", "right_shared_color", "right_shared_holes",
               "right_shared_mixed", "near_pair_projection_mixed"]
    selection_metrics = ["order_precision", "collision_precision", "wrong_pairs_found", "collision_pairs_found"]
    variants = sorted({r["method"] for r in rows})
    return dict(
        scenes=len({r["scene"] for r in rows}), geometry_input=args.geometry_run,
        ranking=mean_by(detected, "method", selection_metrics),
        ranking_by_family={m: summarize_families(detected, m, selection_metrics)
                           for m in sorted({r["method"] for r in detected})},
        repairs=mean_by(rows, "method", quality),
        repairs_by_family={m: summarize_families(rows, m, quality) for m in variants},
        inference_inputs="Left RGB + base metric depth + relative DAv2 from same left view. Rectification and metric conversion use calibration. No reference involved in ranking or repair.",
        scope="The fixed ranking and bounded proposals are exploratory. The local-surface alternative and equal-pixel control were added after the first result. The structure control is also capped to the number changed by the two-sided gap-and-placement prototype when enough pixels are eligible.",
    )
