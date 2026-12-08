"""Compare NYUv2 mirror depths with a plane fitted to opaque wall patches."""

from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.ndimage import binary_erosion, label

from nyu import CAMERA, MANIFEST, camera_matrix
from nyu_opening import capture_time
from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables


SPEC = Path(__file__).with_name("nyu_mirror_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
OPENINGS = OUT / "nyu-opening-hard-screen-001.json"


def valid_raw(z, cfg):
    return np.isfinite(z) & (z >= cfg["raw_min_m"]) & (z < cfg["raw_upper_exclusive_m"])


def mirror_component(semantic, cfg):
    region = np.zeros(semantic.shape, bool)
    region[CI] = semantic[CI] == cfg["mirror_label"]
    slots, clusters = label(region)
    if clusters == 0:
        return region
    counts = np.bincount(slots.ravel())[1:]
    return slots == (np.argmax(counts) + 1)


def screen(data, ids, groups, cfg):
    entries = []
    for image_id in ids:
        semantic = data["labels"][image_id].T
        if np.count_nonzero(semantic[CI] == cfg["mirror_label"]) < cfg["screen_min_area"]:
            continue
        component = mirror_component(semantic, cfg)
        if component.sum() < cfg["screen_min_area"]:
            continue
        yy, xx = np.nonzero(component)
        if min(np.ptp(xx) + 1, np.ptp(yy) + 1) < cfg["screen_min_dimension"]:
            continue
        first_radius = cfg["erode_px"][0]
        core = binary_erosion(component, iterations=first_radius)
        if not core.any():
            continue
        values = data["rawDepths"][image_id].T[core]
        entries.append(dict(image_id=image_id, scene=groups[image_id],
                            mirror_box_xyxy=[xx.min(), yy.min(), xx.max() + 1, yy.max() + 1],
                            label_pixels=int(component.sum()), interior_pixels=len(values),
                            usable_raw=int(valid_raw(values, cfg).sum()), zero_raw=int((values == 0).sum())))
    return entries


def design_matrix(shape, K):
    y, x = np.indices(shape, dtype=np.float64)
    return np.stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(shape)), axis=-1)


def box_mask(box, shape):
    x0, y0, x1, y1 = box
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def fit_inverse_plane(patches, cfg):
    # A pinhole camera maps a 3-D plane to an affine function of inverse axial depth.
    rays = np.concatenate([rays for rays, _ in patches])
    depths = np.concatenate([depths for _, depths in patches])
    initial = np.concatenate([np.full(len(depths), 1 / len(depths)) for _, depths in patches])
    weights = initial
    for _ in range(cfg["robust_iterations"]):
        root = np.sqrt(weights)
        coefficients, _, rank, _ = np.linalg.lstsq(rays * root[:, None], root / depths, rcond=None)
        assert rank == 3
        relative = (rays @ coefficients) * depths - 1.
        weights = initial / np.maximum(1., np.abs(relative) / cfg["robust_relative_cutoff"])
    return coefficients


def fit_wall(case, raw, semantic, design, core, cfg):
    selected, ledger = [], []
    used = np.zeros(raw.shape, bool)
    crop = np.zeros(raw.shape, bool)
    crop[CI] = True
    valid = valid_raw(raw, cfg) & crop & (semantic == cfg["wall_label"])
    for k, rect in enumerate(case["wall_patches"]):
        area = box_mask(rect, raw.shape)
        support = valid & area & ~used
        used |= support
        available = support.sum() >= cfg["minimum_wall_points"] and support.sum() / area.sum() >= cfg["minimum_wall_fraction"]
        row = dict(image_id=case["id"], patch=k, box_xyxy=rect, measured_wall=int(support.sum()),
                   patch_pixels=int(area.sum()), admitted=bool(available))
        ledger.append(row)
        if available:
            step = cfg["patch_stride"]
            selected.append((row, support, design[support][::step], raw[support][::step]))
    if len(selected) < cfg["minimum_wall_patches"]:
        raise ValueError(f"Only {len(selected)} usable wall patches")
    points = [(rays, depth) for _, _, rays, depth in selected]
    coeff = fit_inverse_plane(points, cfg)
    plane_inverse = design @ coeff
    if (plane_inverse[core] <= 0).any():
        raise ValueError("Nonpositive wall-plane intersection in mirror center")
    plane = np.divide(1., plane_inverse, out=np.full(raw.shape, np.nan), where=plane_inverse > 0)
    held_fit = np.full(raw.shape, np.nan)
    max_p90, max_relative, max_spread = [], [], []
    for k, (row, support, _, _) in enumerate(selected):
        coeff_without = fit_inverse_plane(points[:k] + points[k + 1:], cfg)
        inverse_local = design[support] @ coeff_without
        inverse_core = design[core] @ coeff_without
        if (inverse_core <= 0).any() or (inverse_local <= 0).any():
            raise ValueError("Nonpositive intersection for a leave-one-patch-out fit")
        predicted = 1. / inverse_local
        held_fit[support] = predicted
        absolute = np.abs(predicted - raw[support])
        p90 = np.quantile(absolute, .9)
        relative = np.quantile(absolute / raw[support], .9)
        spread = np.quantile(np.abs(1. / inverse_core - plane[core]), .9)
        row.update(heldout_axial_error_p90_m=p90, heldout_relative_error_p90=relative, core_fit_change_p90_m=spread)
        max_p90.append(p90)
        max_relative.append(relative)
        max_spread.append(spread)
    checks = dict(patches=len(selected), maximum_patch_p90_m=max(max_p90), maximum_patch_relative_p90=max(max_relative),
                  maximum_core_fit_change_p90_m=max(max_spread))
    if (checks["maximum_patch_p90_m"] > cfg["maximum_wall_p90_m"]
            or checks["maximum_patch_relative_p90"] > cfg["maximum_wall_p90_relative"]
            or checks["maximum_core_fit_change_p90_m"] > cfg["maximum_core_fit_spread_p90_m"]):
        raise ValueError(f"Wall extrapolation checks failed: {checks}")
    return plane, held_fit, coeff, checks, ledger


def summarize_depth(values, plane, use, distance, identity, cfg):
    depth = values[use].astype(np.float64)
    ref = plane[use]
    normal = distance * (depth / ref - 1.)
    result = dict(**identity, pixels=len(depth), median_depth_m=np.median(depth),
                  median_plane_z_m=np.median(ref), median_normal_offset_m=np.median(normal),
                  median_absolute_axial_offset_m=np.median(np.abs(depth - ref)))
    for margin in cfg["normal_margins_m"]:
        cm = round(margin * 100)
        result[f"near_{cm}cm"] = int((np.abs(normal) <= margin).sum())
        result[f"behind_{cm}cm"] = int((normal > margin).sum())
        result[f"in_front_{cm}cm"] = int((normal < -margin).sum())
    return result


def score_model(raw, corrected, filled, physical, raw_reference, use, identity):
    arrays = {"model": raw, "correction": corrected}
    checks = {"course_filled": filled, "adjacent_wall_plane": physical}
    if identity["support"] == "direct":
        checks["projected_raw"] = raw_reference
    output = []
    for ref_name, values in checks.items():
        ref = values[use].astype(np.float64)
        err = [np.abs(np.clip(z[use], .001, 10.).astype(np.float64) - ref) for z in arrays.values()]
        output.append(dict(**identity, reference=ref_name, points=int(use.sum()),
                           original_absrel=np.mean(err[0] / ref), corrected_absrel=np.mean(err[1] / ref),
                           original_mae_m=err[0].mean(), corrected_mae_m=err[1].mean()))
    return output


def opening_recheck(prior, mirror, raw, shape, cfg):
    selected = box_mask(prior["opening"], shape)
    use = valid_raw(raw, cfg) & selected
    return dict(patch_pixels=int(selected.sum()), mirror_pixels=int((selected & mirror).sum()),
                raw_usable_pixels=int(use.sum()), raw_usable_inside_mirror=int((use & mirror).sum()))


def draw_examples(path, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    fig, axes = plt.subplots(len(cases), 5, figsize=(12, 2.05 * len(cases)), layout="constrained")
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#282b31")
    scale = TwoSlopeNorm(vmin=-.6, vcenter=0., vmax=1.5)
    for row, item in zip(axes, cases, strict=True):
        mid, image, core, wall, raw_gap, fill_gap, pred_gap, adjusted_gap, plane_z = item
        yy, xx = np.nonzero(core | wall)
        x0, x1 = max(0, xx.min() - 26), min(image.shape[1], xx.max() + 27)
        y0, y1 = max(0, yy.min() - 24), min(image.shape[0], yy.max() + 25)
        box = np.s_[y0:y1, x0:x1]
        row[0].imshow(image[box])
        row[0].contour(core[box], levels=[.5], colors=["#ffcf37"], linewidths=.8)
        row[0].contour(wall[box], levels=[.5], colors=["#50f7d6"], linewidths=.7)
        row[0].set_ylabel(f"ID {mid}\nWall {np.median(plane_z[core]):.2f} m", fontsize=9)
        for ax, values in zip(row[1:], (raw_gap, fill_gap, pred_gap, adjusted_gap), strict=True):
            handle = ax.imshow(np.where(core, values, np.nan)[box], cmap=cmap, norm=scale)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_visible(False)
    for ax, title in zip(axes[0], ("RGB & fit support", "Projected raw", "Course depth", "UniDepthV2", "With depth correction"), strict=True):
        ax.set_title(title, fontsize=10)
    fig.colorbar(handle, ax=axes[:, 1:], location="bottom", fraction=.028, pad=.023, extend="both",
                 label="Signed offset from wall plane (m)")
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def main():
    cfg = document(SPEC)["nyu-mirror-depth"]
    ids, groups, folds, models, _ = cv_tables()
    roster = [case["id"] for case in cfg["cases"]]
    assert set(roster) <= set(ids) and len(set(groups[i] for i in roster)) == len(roster)
    caches = {i: DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in roster}
    files = [DATA, MANIFEST, CAMERA, CAMERA.with_name("source.json"), OLD_INPUTS,
             OLD / "calibration-risk-003/outer_models.json", OPENINGS, *caches.values()]
    sources = [Path(sys.modules[k].__file__) for k in ("nyu", "nyu_opening", "protocol", "calibration_models")]
    with run("nyu-mirror-depth", Path(__file__), files, sources, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")

        def digest(path):
            return receipt["input_sha256"][path.relative_to(ROOT).as_posix()]

        assert digest(DATA) == document(MANIFEST)["dataset_sha256"]
        assert digest(CAMERA) == document(CAMERA.with_name("source.json"))["member_sha256"]
        prior = {r["id"]: r for r in document(OPENINGS)["candidates"]}
        patches, surfaces, matches, scores, fitted, examples = [], [], [], [], [], []
        with h5py.File(DATA, "r") as data:
            label_ref = data["names"][0, cfg["mirror_label"] - 1]
            assert "".join(map(chr, data[label_ref][()].ravel())) == "mirror"
            screening = screen(data, ids, groups, cfg)
            assert set(roster) <= {r["image_id"] for r in screening}
            for case in cfg["cases"]:
                i = case["id"]
                rgb = data["images"][i].transpose(2, 1, 0)
                semantic, raw, filled = (data[k][i].T for k in ("labels", "rawDepths", "depths"))
                skew = abs(capture_time(data, i, "rawRgbFilenames") - capture_time(data, i, "rawDepthFilenames")) * 1000
                assert skew <= cfg["maximum_rgb_depth_skew_ms"]
                component = mirror_component(semantic, cfg)
                eroded = {r: binary_erosion(component, iterations=r) for r in cfg["erode_px"]}
                design = design_matrix(raw.shape, camera_matrix())
                primary = eroded[cfg["erode_px"][0]]
                assert primary.any()
                plane, held, coeff, checks, ledger = fit_wall(case, raw, semantic, design, primary, cfg)
                wall_distance = 1. / np.linalg.norm(coeff)
                z = np.load(caches[i], allow_pickle=False)
                fixed = calibration.apply(z, models[str(folds[i])]["risk_strict"], rgb)
                identity = dict(image_id=i, scene=groups[i])
                fitted.append(dict(**identity, **checks, skew_ms=skew, plane_inverse_coefficients=coeff,
                                   plane_distance_from_camera_m=wall_distance))
                patches.extend(ledger)
                raw_valid = valid_raw(raw, cfg)
                filled_valid = dev_core.valid_gt(filled)
                has_wall = np.isfinite(held)
                surfaces.append(summarize_depth(raw, held, has_wall, wall_distance, dict(**identity, region="heldout_wall", source="projected_raw"), cfg))
                surfaces.append(summarize_depth(filled, held, has_wall & filled_valid, wall_distance, dict(**identity, region="heldout_wall", source="course_filled"), cfg))
                for radius, core in eroded.items():
                    measured = core & raw_valid
                    missing = core & ~raw_valid
                    filled_mask = core & filled_valid
                    region = f"mirror_{radius}px"
                    variants = [("projected_raw", raw, measured), ("course_filled", filled, filled_mask),
                                ("filled_with_raw", filled, measured & filled_valid), ("filled_without_raw", filled, missing & filled_valid),
                                ("model", z, filled_mask), ("correction", fixed, filled_mask)]
                    for name, values, use in variants:
                        if use.any():
                            surfaces.append(summarize_depth(values, plane, use, wall_distance, dict(**identity, region=region, source=name), cfg))
                    for support, mask in (("all", filled_mask), ("direct", measured & filled_valid), ("without_raw", missing & filled_valid)):
                        if mask.any():
                            scores.extend(score_model(z, fixed, filled, plane, raw, mask, dict(**identity, region=region, support=support)))
                    if radius == cfg["erode_px"][0]:
                        fitted[-1].update(core_pixels=int(core.sum()), core_measured=int(measured.sum()),
                                          core_zero=int((core & (raw == 0)).sum()), core_valid_filled=int(filled_mask.sum()),
                                          paired_missing_filled=int((missing & filled_valid).sum()))
                        if measured.any():
                            common = measured & filled_valid
                            fitted[-1]["raw_filled_median_absolute_difference_m"] = np.median(abs(raw[common] - filled[common])) if common.any() else None
                if i in prior:
                    matches.append(dict(**identity, **opening_recheck(prior[i], primary, raw, raw.shape, cfg)))
                if i in cfg["example_ids"]:
                    raw_normal = np.where(raw_valid, wall_distance * (raw / plane - 1), np.nan)
                    examples.append((i, rgb, primary, has_wall, raw_normal, wall_distance * (filled / plane - 1),
                                     wall_distance * (z / plane - 1), wall_distance * (fixed / plane - 1), plane))
        for name, table in (("screening", screening), ("wall-patches", patches), ("planes", fitted),
                            ("depth-sources", surfaces), ("calibration", scores), ("old-candidates", matches)):
            dev_core.csvout(folder / f"{name}.csv", table)
        draw_examples(folder / "mirror-depth-comparison.png", examples)
        dev_core.dump(folder / "result.json", dict(screened_images=len(screening), screened_scenes=len({r["scene"] for r in screening}),
                      analyzed_scenes=len(fitted), scene_ids=roster, wall_patches=sum(row["patches"] for row in fitted),
                      ids_revisited_from_openings=[r["image_id"] for r in matches], scope=cfg["geometry_choices"]))


if __name__ == "__main__":
    main()
