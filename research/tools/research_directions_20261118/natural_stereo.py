"""Look for unmodified stereo failures around actual holes."""

from __future__ import annotations

import csv

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.stats import spearmanr

from nyu_experiments import panel
from protocol import OUTPUT as FIRST_ROUND, dev_core, document, event
from stereo_experiment import CACHE, configs, load_scene
from stereo_runtime import add_refined_gates, apply_prepared, prepare

NEIGHBORHOOD = 24
PROBE_AMPLITUDE = 2.3


def labels_for_rings(disparity, reference, valid, anchors):
    truth = np.isfinite(reference) & (reference > 0)
    components, total = label(~valid, structure=np.ones((3, 3), dtype=bool))
    distance, closest = distance_transform_edt(valid, return_indices=True)
    nearest = components[tuple(closest)]
    known = anchors & truth & (distance <= NEIGHBORHOOD)
    residual = np.subtract(disparity, reference, where=truth, out=np.zeros_like(disparity))
    signed_wrong = []
    for sign in (-1, 1):
        clusters, count = label(known & (sign * residual >= 2), structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(clusters.ravel(), minlength=count + 1)
        signed_wrong.append(known & (clusters > 0) & (sizes[clusters] >= 12))
    return components, total, nearest, known, signed_wrong[0] | signed_wrong[1], residual


def hole_rows(scene, d, gt, prep, estimate, simple):
    truth = np.isfinite(gt) & (gt > 0)
    valid, anchors = prep["valid"], prep["anchors"]
    components, total, nearest, known, clusters, errors = labels_for_rings(d, gt, valid, anchors)
    result = []
    for region in range(1, total + 1):
        target = (components == region) & truth
        if target.sum() < 128:
            continue
        ring = known & (nearest == region)
        if ring.sum() < 32:
            continue
        residual = errors[ring]
        base_error = np.abs(simple[target] - gt[target])
        full_error = np.abs(estimate[target] - gt[target])
        x = np.flatnonzero(target)
        result.append(dict(scene=scene, component=region, target_pixels=len(x), ring_pixels=int(ring.sum()),
                           ring_AbsErr_px=float(np.mean(np.abs(residual))),
                           ring_signed_bias_px=float(np.mean(residual)),
                           ring_fraction_bad=float(np.mean(np.abs(residual) >= 2)),
                           ring_fraction_coherent=float(clusters[ring].mean()),
                           base_hole_MAE=float(base_error.mean()), hole_MAE=float(full_error.mean()),
                           gain=float((base_error - full_error).mean()),
                           x=float((x % gt.shape[1]).mean()), y=float((x // gt.shape[1]).mean())))
    return result, clusters


def association(rows, first, second):
    a, b = zip(*((r[first], r[second]) for r in rows))
    return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None


def evidence_image(path, scene, rgb, valid, gt, estimate, clusters):
    valid_reference = np.isfinite(gt) & (gt > 0)
    holes = ~valid & valid_reference
    errors = np.subtract(estimate, gt, out=np.zeros_like(gt), where=valid_reference)
    heat = cv2.applyColorMap(np.uint8(np.minimum(np.abs(errors) / 8, 1.) * 255), cv2.COLORMAP_TURBO)[:, :, ::-1]
    annotated = rgb.copy()
    annotated[holes] = (rgb[holes] * .5 + np.array([135, 105, 37]) * .5).astype(np.uint8)
    annotated[clusters] = (230, 39, 100)
    local_error = np.where(holes[..., None], heat, rgb // 4)
    panel(path / f"{scene}_natural.png", [rgb, annotated, local_error],
          ["Left RGB", "Pink: wrong anchor clusters; ochre: holes", "Hole error, 0-8 px"])


def evaluate(path, args):
    previous = document(FIRST_ROUND / "stereo-expand-001/result.json")
    prior_summaries = {row["scene"]: row for row in previous["evidence"]}
    prior_metrics = {}
    with (FIRST_ROUND / "stereo-expand-001/per_scene.csv").open(encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            prior_metrics.setdefault(record["scene"], {})[record["method"]] = float(record["hole_mae_px"])

    scenes, components = [], []
    for item in sorted(CACHE.glob("*.npz")):
        scene = item.stem
        left, _, d, relative, trusted, gt, calib = load_scene(scene)
        config, residual = configs(scene)
        names = sorted({config["field"], residual["field"]})
        prep = prepare(left, d, relative, trusted, calib, with_surrogate=True, names=names)
        add_refined_gates(prep)
        chosen = prep["signals"][config["field"]]
        mixing = config.get("self_mix", 0)
        amplitude = (1 - mixing) * config["amplitude"] + mixing * chosen.get("self_amplitude", 0)
        estimate = apply_prepared(prep, d, calib, config["field"], config["gate"], amplitude)
        raw = apply_prepared(prep, d, calib, residual["field"], "none", 0)
        matched = apply_prepared(prep, d, calib, residual["field"], "none", PROBE_AMPLITUDE)
        raw_curve = prep["signals"][residual["field"]]["loss_curve"]
        grid = np.linspace(0, 4, len(raw_curve))
        self_gain_px = raw_curve[0] - float(np.interp(PROBE_AMPLITUDE, grid, raw_curve))
        valid = prep["valid"]
        use = (~valid) & np.isfinite(gt) & (gt > 0)
        reference_simple_mae = prior_metrics[scene]["simple"]
        score = float(np.mean(abs(estimate[use] - gt[use])))
        assert abs(score - prior_metrics[scene]["existing_continuous"]) < 1e-5
        assert abs(float(np.mean(abs(raw[use] - gt[use]))) - reference_simple_mae) < 1e-5
        regions, masks = hole_rows(scene, d, gt, prep, estimate, raw)
        components.extend(regions)
        summary = prior_summaries[scene]
        scenes.append(dict(scene=scene, family=summary["family"], hole_pixels=int(use.sum()),
                           anchor_pixels=int(prep["anchors"].sum()), coherent_wrong_anchors=int(masks.sum()),
                           retained_components=len(regions), retained_pixels=sum(r["target_pixels"] for r in regions),
                           self_fit_px=summary["surrogate_best_MAE"], self_gain=summary["surrogate_gain"],
                           actual_hole_MAE=score, actual_gain_from_simple=reference_simple_mae-score,
                           matched_self_gain_px=self_gain_px,
                           matched_hole_gain_px=reference_simple_mae-float(np.mean(abs(matched[use]-gt[use])))))
        if scene in ("Jadeplant", "Pipes", "Teddy"):
            evidence_image(path, scene, left, valid, gt, estimate, masks)
        event("natural_stereo_scene", scene=scene, components=len(regions))

    dev_core.csvout(path / "per_scene.csv", scenes)
    dev_core.csvout(path / "peri_hole_anchors.csv", components)
    signed_misled = [r["scene"] for r in scenes if r["self_gain"] > 0 and r["actual_gain_from_simple"] < 0]
    family_rows = []
    for family in sorted({r["family"] for r in scenes}):
        block = [r for r in scenes if r["family"] == family]
        family_rows.append(dict(family=family, **{
            key: float(np.mean([r[key] for r in block])) for key in
            ("self_fit_px", "actual_hole_MAE", "matched_self_gain_px", "matched_hole_gain_px")
        }))
    within = []
    for scene in sorted({r["scene"] for r in components}):
        regions = [r for r in components if r["scene"] == scene]
        within.append(dict(scene=scene, components=len(regions),
                           error_association=association(regions, "ring_fraction_coherent", "hole_MAE"),
                           gain_association=association(regions, "ring_fraction_coherent", "gain")))
    return dict(
        scenes=len(scenes),
        scene_families=len(family_rows),
        fixed_residual_probe_amplitude=PROBE_AMPLITUDE,
        qualifying_components=len(components),
        scenes_with_clusters=sum(r["coherent_wrong_anchors"] > 0 for r in scenes),
        scenes_with_high_cluster_fraction=sorted({r["scene"] for r in components if r["ring_fraction_coherent"] >= .10}),
        association_self_fit_actual=association(family_rows, "self_fit_px", "actual_hole_MAE"),
        association_ring_cluster_hole=association(components, "ring_fraction_coherent", "hole_MAE"),
        association_ring_cluster_gain=association(components, "ring_fraction_coherent", "gain"),
        within_scene_associations=within,
        surrogate_improves_continuous_worsens=signed_misled,
        same_candidate_gain_association=association(family_rows, "matched_self_gain_px", "matched_hole_gain_px"),
        same_candidate_gain_disagreement=[r["scene"] for r in scenes
                                          if r["matched_self_gain_px"] > 0 and r["matched_hole_gain_px"] < 0],
        natural_worst=sorted(scenes, key=lambda item: item["actual_hole_MAE"], reverse=True)[:3],
        definitions=dict(
            cluster="At least 12 adjacent true-labelled trusted anchors of the same error sign with absolute error at least 2 px, within 24 px of a hole",
            component="At least 128 scored hole pixels and 32 true-labelled anchors within 24 px assigned to the nearest hole",
            association="Exploratory only: complex scene differences and irregular coverage remain",
            self_score="Compare prior aggregate self-fit to the current continuous controller; also compare exactly the same raw and fixed-amplitude residual candidates on both masks.",
        ),
    )
