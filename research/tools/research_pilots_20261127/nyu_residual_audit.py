"""Measure locally incompatible depth errors using independently supported NYUv2 patches."""

from collections import defaultdict
from pathlib import Path
import sys
import warnings

import h5py
import numpy as np

from pilot_io import ROOT, SPEC, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables, scene_sample
from camera_overlap import METRICS, verify_existing


LOCAL_SPEC = Path(__file__).with_name("nyu_residual_spec.json")
FOCAL_SPEC = Path(__file__).with_name("focal_spec.json")
OUTPUT = ROOT / "outputs/part3/research-pilots-20261127"
CAMERA_ROSTER = OUTPUT / "camera-overlap-001/roster.json"
OLD_FOLD = OLD / "calibration-risk-003"
DOMAINS = ("raw_confirmed", "filled_at_raw", "raw_without_consensus", "filled_all", "filled_only")


def selected_scenes(cfg):
    eligible, groups, folds, models, saved = cv_tables()
    first = document(SPEC)["nyu"]["development_python_ids"]
    second = document(FOCAL_SPEC)["camera"]["development_python_ids"]
    prior = [r["image_id"] for r in document(CAMERA_ROSTER)["members"]]
    excludes = first + second + prior
    score = scene_sample(eligible, groups, folds, cfg["evaluation_scenes"], excluded=excludes)
    assert len({groups[i] for i in excludes}) == 164
    assert len({groups[i] for i in excludes + score}) == len(set(groups.values())) == 249
    return score, prior, groups, folds, models, saved


def grid(xy, n):
    x0, y0 = xy
    x, y = np.meshgrid(np.arange(x0, CI[1].stop - n + 1, n), np.arange(y0, CI[0].stop - n + 1, n))
    return np.column_stack((x.ravel(), y.ravel())), x.shape


def blocks(image, xy, n):
    return image[xy[:, 1, None, None] + np.arange(n)[None, :, None],
                 xy[:, 0, None, None] + np.arange(n)[None, None, :]]


def quantiles(array, mask):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        q = np.nanquantile(np.where(mask, array, np.nan).reshape(len(array), -1), [.1, .5, .9], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[1], (q[2] - q[0]) / q[1]


def read_image(file, idx):
    rgb = file["images"][idx].transpose(2, 1, 0)
    filled, sensor = [file[name][idx].T.astype(np.float32, copy=False) for name in ("depths", "rawDepths")]
    depth = dev_core.legacy.pred(idx)
    assert depth.shape == filled.shape == sensor.shape == (480, 640) and np.all(depth > 0)
    return rgb, depth, filled, sensor


def patch_tables(rgb_depths, filled, sensor, xy, cfg):
    n = cfg["patch_size"]
    gt, direct, *depths = [blocks(a, xy, n) for a in (filled, sensor, *rgb_depths)]
    valid = dev_core.valid_gt(gt)
    raw_valid = dev_core.valid_gt(direct)
    paired = valid & raw_valid
    unsupported = valid & ~raw_valid
    common_count = paired.mean(axis=(1, 2))
    raw_m, raw_span = quantiles(direct, paired)
    fill_m, fill_span = quantiles(gt, paired)
    with np.errstate(invalid="ignore", divide="ignore"):
        consensus = abs(raw_m / fill_m - 1) <= cfg["raw_filled_relative_tolerance"]
    raw_ok = raw_span <= cfg["flat_quantile_span"]
    both_flat = raw_ok & (fill_span <= cfg["flat_quantile_span"])
    enough = common_count >= cfg["support_fraction"]
    direct_selection = enough & both_flat & consensus
    fill_all, fill_all_span = quantiles(gt, valid)
    fill_only, fill_only_span = quantiles(gt, unsupported)
    tables = {
        "raw_confirmed": (paired, raw_m, direct_selection),
        "filled_at_raw": (paired, fill_m, direct_selection),
        "raw_without_consensus": (paired, raw_m, enough & raw_ok),
        "filled_all": (valid, fill_all, (valid.mean(axis=(1, 2)) >= cfg["support_fraction"]) & (fill_all_span <= cfg["flat_quantile_span"])),
        "filled_only": (unsupported, fill_only, (unsupported.mean(axis=(1, 2)) >= cfg["support_fraction"]) & (fill_only_span <= cfg["flat_quantile_span"])),
    }
    results = {}
    for name, (mask, ref, valid_patch) in tables.items():
        for method, depth in zip(("raw", "strict"), depths, strict=True):
            est, est_span = quantiles(depth, mask)
            use = valid_patch & (est_span <= cfg["flat_quantile_span"])
            results[method, name] = (est, ref, use)
    return results, raw_m, fill_m, common_count


def conflicts(estimate, reference, eligible, cfg, threshold):
    with np.errstate(invalid="ignore", divide="ignore"):
        error = estimate / reference - 1
    near = np.flatnonzero(eligible & (error >= threshold))
    far = np.flatnonzero(eligible & (error <= -threshold))
    p, q = np.meshgrid(near, far, indexing="ij")
    close = np.maximum(estimate[p], estimate[q]) <= cfg["predicted_ratio_max"] * np.minimum(estimate[p], estimate[q])
    near, far = p[close], q[close]
    assert (reference[near] < reference[far]).all()
    inverted = estimate[near] >= estimate[far]
    gap = reference[far] / reference[near]
    floor = .5 * (1 - 1 / gap)
    impossible_band = reference[near] * (1 + threshold) < reference[far] * (1 - threshold)
    return near, far, inverted, floor, impossible_band


def sample_interval(sample, indices):
    return dict(mean=float(np.mean(sample)), CI95=np.quantile(np.mean(sample[indices], axis=1), [.025, .975]))


def aggregate(rows, cfg):
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in ("phase", "method", "domain", "threshold"))].append(r)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, cfg["evaluation_scenes"], size=(cfg["bootstrap_repetitions"], cfg["evaluation_scenes"]))
    out = []
    for key, values in buckets.items():
        assert len(values) == indices.shape[1]
        hit = np.array([row["pairs"] > 0 for row in values])
        inverted = np.array([row["inverted_pairs"] > 0 for row in values])
        impossible = np.array([row["inverted_disjoint_bands"] > 0 for row in values])
        out.append(dict(zip(("phase", "method", "domain", "threshold"), key, strict=True),
                        scenes=len(values), eligible_scenes=sum(row["eligible_patches"] >= 2 for row in values),
                        eligible_patches=sum(row["eligible_patches"] for row in values), scenes_with_pairs=int(hit.sum()),
                        pairs=sum(row["pairs"] for row in values), unique_implicated_patches=sum(row["implicated_patches"] for row in values),
                        inverted_pairs=sum(row["inverted_pairs"] for row in values), scenes_with_inversion=int(inverted.sum()),
                        scenes_with_disjoint_bands=int(impossible.sum()), rate=sample_interval(hit, indices),
                        inversion_rate=sample_interval(inverted, indices)))
    return out


def paper_example(folder, examples, file):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(1, len(examples), figsize=(5.0 * len(examples), 4.6), constrained_layout=True, squeeze=False)
    for axis, row in zip(ax[0], examples, strict=True):
        im = file["images"][row["id"]].transpose(2, 1, 0)
        axis.imshow(im)
        for role, color in (("near", "#ed914e"), ("far", "#4ed0d1")):
            left, top = row[f"{role}_xy"]
            axis.add_patch(Rectangle((left, top), 32, 32, fill=False, lw=2.8, ec=color))
        axis.set_title(f"NYUv2 {row['id']} | predicted {row['near_q']:.2f} and {row['far_q']:.2f} m", fontsize=10)
        axis.set_xlabel(f"Direct medians {row['near_gt']:.2f} and {row['far_gt']:.2f} m")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.savefig(folder / "opposing-patches.png", dpi=150)
    plt.close(fig)


def main():
    cfg = document(LOCAL_SPEC)["nyu-residual-audit"]
    score, prior, groups, folds, models, saved = selected_scenes(cfg)
    cache = [DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in score]
    files = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, OLD_FOLD / "outer_models.json", OLD_FOLD / "risk_strict.csv",
             SPEC, FOCAL_SPEC, CAMERA_ROSTER, *cache]
    sources = [Path(sys.modules[name].__file__) for name in ("protocol", "calibration_models", "camera_overlap", "evaluate_nyu")]
    with run("nyu-residual-audit", Path(__file__), files, sources, LOCAL_SPEC) as (folder, cfg):
        roster = [dict(id=i, scene=groups[i], fold=folds[i], role=role) for role, ids in
                  (("audit-and-score", score), ("prior-fit-pool", prior)) for i in ids]
        dev_core.dump(folder / "roster.json", roster)
        progress, patch_rows, pairs, examples, full_scores = [], [], [], [], []
        largest_gap = 0.
        primary_views = [grid(start, cfg["patch_size"])[0] for start in cfg["origins_xy"]]
        with h5py.File(DATA, "r") as data:
            for idx in score:
                rgb, raw, filled, sensor = read_image(data, idx)
                strict = calibration.apply(raw, models[str(folds[idx])]["risk_strict"], rgb)
                measured = dict(image_id=idx, **dev_core.metrics(strict, filled))
                largest_gap = max(largest_gap, verify_existing(measured, saved[idx]))
                full_scores.append(measured)
                for phase, xy in enumerate(primary_views):
                    tables, raw_ref, fill_ref, coverage = patch_tables((raw, strict), filled, sensor, xy, cfg)
                    for method_domain, (estimate, ref, active) in tables.items():
                        method, domain = method_domain
                        ident = dict(id=idx, scene=groups[idx], fold=folds[idx], phase=phase, method=method, domain=domain)
                        for threshold in cfg["error_thresholds"]:
                            near, far, inverse, bound, disjoint = conflicts(estimate, ref, active, cfg, threshold)
                            progress.append(dict(**ident, threshold=threshold, eligible_patches=int(active.sum()), pairs=len(near),
                                                 implicated_patches=len(np.unique(np.r_[near, far])), inverted_pairs=int(inverse.sum()),
                                                 inverted_disjoint_bands=int((inverse & disjoint).sum())))
                            if threshold != cfg["error_thresholds"][0]:
                                continue
                            for n, f, inv, floor, impossible in zip(near, far, inverse, bound, disjoint, strict=True):
                                item = dict(**ident, near_patch=n, far_patch=f, near_xy=xy[n].tolist(), far_xy=xy[f].tolist(),
                                            near_q=estimate[n], far_q=estimate[f], near_gt=ref[n], far_gt=ref[f],
                                            inversion=inv, disjoint_tolerance_bands=impossible, pair_absrel_floor=floor if inv else None)
                                pairs.append(item)
                                if phase == 0 and method == "strict" and domain == "raw_confirmed" and inv:
                                    examples.append(item)
                    for k, (x, y) in enumerate(xy):
                        reference = tables["strict", "raw_confirmed"]
                        patch_rows.append(dict(id=idx, phase=phase, patch=k, x=x, y=y, direct_fraction=coverage[k],
                                               raw_reference=raw_ref[k], filled_same_pixels=fill_ref[k],
                                               strict_same_pixels=reference[0][k], direct_primary_eligible=reference[2][k]))
                if len(full_scores) % 10 == 0:
                    print(f"Scored {len(full_scores)} of {len(score)} scene groups", flush=True)
            displayed = []
            for item in sorted(examples, key=lambda r: r["pair_absrel_floor"], reverse=True):
                if item["id"] not in {x["id"] for x in displayed}:
                    displayed.append(item)
                if len(displayed) == 3:
                    break
            if displayed:
                paper_example(folder, displayed, data)
        for name, rows in (("scene-counts", progress), ("opposing-pairs", pairs), ("patches", patch_rows), ("existing-check", full_scores)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        dev_core.dump(folder / "result.json", dict(scenes=len(score), excluded_camera_scene_groups=164,
                      summary=aggregate(progress, cfg), visual_examples=displayed,
                      largest_saved_score_difference=largest_gap,
                      pair_absrel_floor="If monotone predictions reverse the ordering, the minimum equal-patch AbsRel is half the relative difference of the true depths measured at the far one.",
                      scope="NYUv2 development, new scenes for these diagnostics. Frequency intervals resample scene groups. Raw depth is after registration but before inpainting."))


if __name__ == "__main__":
    main()
