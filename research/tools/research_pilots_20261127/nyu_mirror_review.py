"""Recount the scores, vary mirror position, and test a wall-parallel card."""

from collections import defaultdict
from pathlib import Path
import json
import sys

import cv2
import h5py
import numpy as np

from nyu import CAMERA, camera_matrix
from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables


SPEC = Path(__file__).with_name("nyu_mirror_review_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"


def masks(semantic, geometry, cfg):
    eligible = np.zeros(semantic.shape, np.uint8)
    eligible[CI] = semantic[CI] == cfg["mirror_label"]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(eligible, connectivity=4)
    assert count > 1
    smooth = (labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return {radius: cv2.erode(smooth, cross, iterations=radius, borderType=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(bool) & geometry for radius in cfg["erode_px"]}


def fit_3d(samples, cfg):
    points = np.concatenate(samples)
    base_weights = np.concatenate([np.full(len(group), 1. / len(group)) for group in samples])
    weights = base_weights
    for _ in range(cfg["robust_iterations"]):
        center = np.average(points, axis=0, weights=weights)
        centered = points - center
        _, vectors = np.linalg.eigh(centered.T @ (centered * weights[:, None]))
        normal = vectors[:, 0]
        distance = center @ normal
        if distance < 0:
            normal, distance = -normal, -distance
        normal_error = np.abs(points @ normal - distance)
        cutoff = cfg["robust_relative_cutoff"] * points[:, 2]
        weights = base_weights / np.maximum(1., normal_error / cutoff)
    return normal, distance


def relative_error(pred, truth):
    return np.mean(np.abs(pred / truth - 1.))


def aggregate_calibration(ledger, options):
    groups = defaultdict(list)
    for row in ledger:
        groups[row["plane_shift_m"], row["region"], row["support"], row["reference"]].append(row)
    result = []
    for key, group in groups.items():
        before = np.array([row["original_absrel"] for row in group])
        after = np.array([row["corrected_absrel"] for row in group])
        delta = after - before
        rng = np.random.default_rng(options["bootstrap_seed"])
        picks = rng.integers(len(group), size=(options["bootstrap_repetitions"], len(group)))
        shift, region, support, reference = key
        result.append(dict(plane_shift_m=shift, region=region, support=support, reference=reference,
                           scenes=len(group), points=sum(r["points"] for r in group),
                           original_absrel=before.mean(), corrected_absrel=after.mean(),
                           change_interval=np.quantile(delta[picks].mean(axis=1), [.025, .975]),
                           scenes_improved=int((delta < 0).sum()), scenes_worsened=int((delta > 0).sum())))
    return result


def check_scene(data, case, cfg, options, K, plane_record, wall_records, depth_records, score_records, mapping):
    image_id = case["id"]
    raw, filled, semantic = (data[k][image_id].T for k in ("rawDepths", "depths", "labels"))
    rgb = data["images"][image_id].transpose(2, 1, 0)
    orig = np.load(DEVELOPMENT / "raw_predictions" / f"{image_id:04}.npy", allow_pickle=False)
    corrected = calibration.apply(orig, mapping, rgb)
    y, x = np.indices(raw.shape)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    rays = pixels @ np.linalg.inv(K.astype(np.float64)).T
    camera_crop = np.zeros(raw.shape, dtype=bool)
    camera_crop[CI] = True
    core_by_size = masks(semantic, camera_crop, cfg)
    raw_ok = (raw >= cfg["raw_min_m"]) & (raw < cfg["raw_upper_exclusive_m"])
    filled_ok = dev_core.valid_gt(filled)
    coeff = np.array(json.loads(plane_record["plane_inverse_coefficients"]))
    plane_inv = rays @ coeff
    distance = 1 / np.linalg.norm(coeff)
    region = core_by_size[cfg["erode_px"][0]]
    assert region.sum() == int(plane_record["core_pixels"])
    assert (region & raw_ok).sum() == int(plane_record["core_measured"])
    assert (region & ~raw_ok & filled_ok).sum() == int(plane_record["paired_missing_filled"])
    anchors = []
    exclude = np.zeros_like(camera_crop)
    is_wall = (semantic == cfg["wall_label"]) & raw_ok & camera_crop
    for k, (x0, y0, x1, y1) in enumerate(case["wall_patches"]):
        use = is_wall & (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & ~exclude
        exclude |= use
        row = wall_records[k]
        assert int(row["measured_wall"]) == use.sum()
        if row["admitted"] == "True":
            step = cfg["patch_stride"]
            anchors.append((rays[use] * raw[use, None])[::step])
    normal, perpendicular = fit_3d(anchors, cfg)
    incidence = np.sum(rays * normal, axis=-1)
    assert (incidence[region] > 0).all() and (plane_inv[region] > 0).all()
    reconstruction = np.quantile(np.abs(perpendicular / incidence[region] - 1. / plane_inv[region]), .9)
    assert reconstruction <= .04
    sensitivity, render, example = [], [], None
    for radius, core in core_by_size.items():
        reference_support = {"all": core & filled_ok, "direct": core & filled_ok & raw_ok,
                             "without_raw": core & filled_ok & ~raw_ok}
        by_source = {
            "course_filled": (filled, reference_support["all"]),
            "projected_raw": (raw, core & raw_ok),
            "filled_with_raw": (filled, reference_support["direct"]),
            "filled_without_raw": (filled, reference_support["without_raw"]),
            "model": (orig, reference_support["all"]),
            "correction": (corrected, reference_support["all"]),
        }
        region_label = f"mirror_{radius}px"
        for name, (depth, use) in by_source.items():
            if not use.any():
                continue
            row = depth_records[region_label, name]
            assert int(row["pixels"]) == use.sum()
            z = depth[use].astype(np.float64)
            displacement = (z * plane_inv[use] - 1.) * distance
            np.testing.assert_allclose(np.median(displacement), float(row["median_normal_offset_m"]), atol=1e-11)
            for margin in cfg["normal_margins_m"]:
                cm = round(margin * 100.)
                assert int(row[f"behind_{cm}cm"]) == np.count_nonzero(displacement > margin)
                assert int(row[f"in_front_{cm}cm"]) == np.count_nonzero(displacement < -margin)
                assert int(row[f"near_{cm}cm"]) == np.count_nonzero(abs(displacement) <= margin)
        for support, use in reference_support.items():
            if not use.any():
                continue
            estimates = [np.clip(q[use], .001, 10.).astype(np.float64) for q in (orig, corrected)]
            references = {"course_filled": filled[use], "adjacent_wall_plane": 1. / plane_inv[use]}
            if support == "direct":
                references["projected_raw"] = raw[use]
            for name, target in references.items():
                saved = score_records[region_label, support, name]
                assert int(saved["points"]) == use.sum()
                np.testing.assert_allclose([relative_error(v, target) for v in estimates],
                                           [float(saved[k]) for k in ("original_absrel", "corrected_absrel")], atol=3e-11)
            for shift in options["wall_normal_shifts_m"]:
                z = (perpendicular + shift) / incidence[use]
                sensitivity.append(dict(image_id=image_id, plane_shift_m=shift, region=region_label, support=support,
                                        reference="wall_plane_3d", points=use.sum(), original_absrel=relative_error(estimates[0], z),
                                        corrected_absrel=relative_error(estimates[1], z)))
            sensitivity.append(dict(image_id=image_id, plane_shift_m=None, region=region_label, support=support,
                                    reference="course_filled", points=use.sum(), original_absrel=relative_error(estimates[0], filled[use]),
                                    corrected_absrel=relative_error(estimates[1], filled[use])))
        if radius == cfg["erode_px"][0]:
            use = reference_support["all"]
            card_z = (perpendicular + options["card_behind_wall_m"]) / incidence[use]
            assert np.all(card_z > (perpendicular + max(options["wall_normal_shifts_m"])) / incidence[use])
            if image_id == options["example_id"]:
                positions = np.argwhere(use)
                (y0, x0), (y1, x1) = positions.min(axis=0), positions.max(axis=0) + 1
                example = (rgb, use, (y0, y1, x0, x1))
            for name in ("course_filled", "model", "correction"):
                depth, _ = by_source[name]
                clear = depth[use] > card_z
                row = dict(image_id=image_id, reference=name, mirror_pixels=use.sum(), visible_card_pixels=int(clear.sum()))
                if example is not None:
                    visible = np.zeros_like(use)
                    visible[use] = clear
                    row["mask_crop"] = visible[y0:y1, x0:x1]
                render.append(row)
    return reconstruction, sensitivity, render, example


def draw_card(filename, example, rows_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb, mask, (y0, y1, x0, x1) = example
    margin = 38
    box = np.s_[max(0, y0-margin):y1+margin, max(0, x0-margin):x1+margin]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.1), layout="constrained")
    axes[0].imshow(rgb[box])
    axes[0].contour(mask[box], levels=[.5], colors=["#ffcb35"], linewidths=1)
    axes[0].set_title("Mirror area\nBehind-wall card fully blocked", fontsize=9)
    names = {"course_filled": "Course depth", "model": "UniDepthV2", "correction": "With depth correction"}
    for ax, r in zip(axes[1:], rows_, strict=True):
        blend = rgb.astype(np.float32).copy()
        shown = r.pop("mask_crop")
        view = blend[y0:y1, x0:x1]
        view[shown] = .25 * view[shown] + .75 * np.array([89, 215, 224])
        ax.imshow(np.uint8(blend[box]))
        ratio = r["visible_card_pixels"] / r["mirror_pixels"]
        ax.set_title(f"{names[r['reference']]}\n{ratio:.0%} of card shown", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.savefig(filename, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    cfg = document(SPEC)["nyu-mirror-review"]
    parent = OUT / f"nyu-mirror-depth-{cfg['source_attempt']:03d}"
    source = check_receipt(parent)
    frozen_spec = parent / "source_snapshot/nyu_mirror_spec.json"
    geometry = document(frozen_spec)["nyu-mirror-depth"]
    _, _, folds, models, _ = cv_tables()
    plane = {int(r["image_id"]): r for r in rows(parent / "planes.csv")}
    tables = []
    for file, key_fields in (("wall-patches", ("patch",)), ("depth-sources", ("region", "source")),
                             ("calibration", ("region", "support", "reference"))):
        table = defaultdict(dict)
        for r in rows(parent / f"{file}.csv"):
            key = int(r["patch"]) if file == "wall-patches" else tuple(r[k] for k in key_fields)
            current = table[int(r["image_id"])]
            assert key not in current
            current[key] = r
        tables.append(table)
    files = [DATA, CAMERA, OLD_INPUTS, OLD / "calibration-risk-003/outer_models.json", frozen_spec, parent / "run.json",
             *(ROOT / p for p in source["output_sha256"]),
             *(DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in plane)]
    sources = [Path(sys.modules[name].__file__) for name in ("nyu", "nyu_residual_verify", "protocol", "calibration_models")]
    with run("nyu-mirror-review", Path(__file__), files, sources, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[k] == v for k, v in source["input_sha256"].items() if k in bound)
        estimates, cards, differences = [], [], []
        with h5py.File(DATA, "r") as data:
            for case in geometry["cases"]:
                i = case["id"]
                wall, details, comparison = (table[i] for table in tables)
                diff, values, card, example = check_scene(data, case, geometry, cfg, camera_matrix(), plane[i], wall,
                                                          details, comparison, models[str(folds[i])]["risk_strict"])
                differences.append(dict(image_id=i, wall_fit_difference_p90_m=diff))
                estimates.extend(values)
                cards.extend(card)
                if example is not None:
                    draw_card(folder / "mirror-occlusion.png", example, card)
        dev_core.csvout(folder / "wall-fit-check.csv", differences)
        dev_core.csvout(folder / "calibration-sensitivity.csv", estimates)
        dev_core.csvout(folder / "mirror-occlusion.csv", cards)
        metrics = aggregate_calibration(estimates, cfg)
        decision = {}
        for method in ("course_filled", "model", "correction"):
            uses = [r for r in cards if r["reference"] == method]
            visible = sum(r["visible_card_pixels"] for r in uses)
            total = sum(r["mirror_pixels"] for r in uses)
            decision[method] = dict(visible=int(visible), pixels=int(total), fraction=visible / total,
                                    scene_mean=np.mean([r["visible_card_pixels"] / r["mirror_pixels"] for r in uses]))
        dev_core.dump(folder / "result.json", dict(physical_and_course_metrics=metrics, card=decision,
                      repeated_source_rows=sum(sum(k[0] != "heldout_wall" for k in rows_) for rows_ in tables[1].values()),
                      repeated_calibration_rows=sum(map(len, tables[2].values())),
                      maximum_normal_fit_difference_p90_m=max(r["wall_fit_difference_p90_m"] for r in differences),
                      scope="Independent 3-D plane fit, identical scoring pixels, and a simulated wall-parallel card. "
                            "Card visibility is counted only where it projects on the interior of the semantic mirror mask."))


if __name__ == "__main__":
    main()
