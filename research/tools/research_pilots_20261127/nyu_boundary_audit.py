"""Partition NYUv2 development error and compare signed depth-edge detection."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

from pilot_io import ROOT, dev_core, document, run
from protocol import DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables

import cv2
import h5py
import numpy as np


BOUNDARY_SPEC = Path(__file__).with_name("nyu_boundary_spec.json")
BOUNDARY_OUT = ROOT / "outputs/part3/research-pilots-20261127"
FROZEN_CV = OLD / "calibration-risk-003"
REGIONS = ("sensor_confirmed_band", "other_filled_band", "rgb_edge_on_flat_depth", "remaining_interior")
DEPTH_METHODS = ("raw", "strict")


def load_maps(file, idx, model):
    rgb = file["images"][idx].transpose(2, 1, 0)
    raw = dev_core.legacy.pred(idx)
    strict = calibration.apply(raw, model, rgb)
    filled, sensor = (file[name][idx].T for name in ("depths", "rawDepths"))
    return rgb, raw, strict, filled, sensor


def adjacent(image):
    return ((image[:, :-1], image[:, 1:]), (image[:-1, :], image[1:, :]))


def log_depth(depth, valid):
    return np.log(np.where(valid, depth, 1.).astype(np.float64))


def field(depth, valid):
    return tuple(np.where(a & b, high - low, 0.)
                 for (low, high), (a, b) in zip(adjacent(log_depth(depth, valid)), adjacent(valid), strict=True))


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)).astype(bool)


def pixels(links, shape):
    horizontal, vertical = links
    support = np.zeros(shape, dtype=bool)
    support[:, :-1] |= horizontal
    support[:, 1:] |= horizontal
    support[:-1, :] |= vertical
    support[1:, :] |= vertical
    return support


def color_gradient(image):
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    horizontal, vertical = (np.abs(b - a) for a, b in adjacent(gray))
    peak = np.zeros_like(gray)
    np.maximum(peak[:, :-1], horizontal, out=peak[:, :-1])
    np.maximum(peak[:, 1:], horizontal, out=peak[:, 1:])
    np.maximum(peak[:-1, :], vertical, out=peak[:-1, :])
    np.maximum(peak[1:, :], vertical, out=peak[1:, :])
    return peak


def flat_rgb_pixels(rgb, direct, common, cfg):
    radius = cfg["flat_radius_px"]
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    raw_log = log_depth(direct, common).astype(np.float32)
    measured_everywhere = cv2.erode(common.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    span = cv2.dilate(raw_log, kernel) - cv2.erode(raw_log, kernel)
    flat = measured_everywhere & (span <= np.log(cfg["flat_max_depth_ratio"]))
    contrast = color_gradient(rgb) >= cfg["rgb_jump"]
    return flat & dilate(contrast, cfg["main_radius_px"])


def confirmed_links(filled_field, sensor_field, jump, tolerance):
    return tuple(((a >= jump) & dilate(b >= jump, tolerance)) | ((a <= -jump) & dilate(b <= -jump, tolerance))
                 for a, b in zip(filled_field, sensor_field, strict=True))


def reference_maps(filled, direct, rgb, cfg):
    valid = dev_core.valid_gt(filled)
    common = valid & dev_core.valid_gt(direct)
    filled_field, sensor_field = field(filled, valid), field(direct, common)
    flat_rgb = flat_rgb_pixels(rgb, direct, common, cfg)
    return valid, common, filled_field, sensor_field, flat_rgb


def region_map(filled_band, sensor_band, flat_rgb):
    return np.select((sensor_band, filled_band, flat_rgb), (0, 1, 2), default=3).astype(np.uint8)


def edge_counts(filled, confirmed, methods, flat_rgb, jump, tolerance):
    base = dict(reference=0, confirmed_reference=0)
    raw = dict(predicted=0, predicted_matched=0, reference_matched=0, confirmed_matched=0, flat_rgb_predicted=0)
    scores = {"raw": raw, "strict": dict.fromkeys(raw, 0)}
    changes = dict(confirmed_only_raw=0, confirmed_only_strict=0, confirmed_both=0, confirmed_neither=0,
                   filled_only_raw=0, filled_only_strict=0, filled_both=0, filled_neither=0,
                   jump_crossings_raw_only=0, jump_crossings_strict_only=0)
    for axis, (reference, support, (flat_a, flat_b)) in enumerate(zip(filled, confirmed, adjacent(flat_rgb), strict=True)):
        for sign in (-1., 1.):
            truth = reference * sign >= jump
            backed = truth & support
            truth_nearby = dilate(truth, tolerance)
            base["reference"] += int(truth.sum())
            base["confirmed_reference"] += int(backed.sum())
            detected, close = {}, {}
            for method, out in scores.items():
                predicted = methods[method][axis] * sign >= jump
                within = dilate(predicted, tolerance)
                out["predicted"] += int(predicted.sum())
                out["predicted_matched"] += int((predicted & truth_nearby).sum())
                out["reference_matched"] += int((truth & within).sum())
                out["confirmed_matched"] += int((backed & within).sum())
                out["flat_rgb_predicted"] += int((predicted & flat_a & flat_b & ~truth_nearby).sum())
                detected[method], close[method] = predicted, within
            a, b = close["raw"], close["strict"]
            for name, mask in (("confirmed", backed), ("filled", truth)):
                for label, where in (("only_raw", a & ~b), ("only_strict", b & ~a), ("both", a & b), ("neither", ~a & ~b)):
                    changes[f"{name}_{label}"] += int((mask & where).sum())
            for name, other in (("raw", "strict"), ("strict", "raw")):
                changes[f"jump_crossings_{name}_only"] += int((detected[name] & ~detected[other]).sum())
    return base, scores, changes


def region_rows(info, mask, labels, errors, reference_name, jump_level, radius):
    regions = labels[mask]
    counts = np.bincount(regions, minlength=len(REGIONS))
    denominator = len(regions)
    for method, error in errors.items():
        valid_error = error[mask]
        error_sums = np.bincount(regions, weights=valid_error, minlength=len(REGIONS))
        assert abs(error_sums.sum() - valid_error.sum()) < 1e-7
        for region, count, total in zip(REGIONS, counts, error_sums, strict=True):
            yield dict(**info, threshold=jump_level, radius=radius, domain=reference_name, method=method, region=region,
                       pixels=int(count), valid=denominator, absrel_sum=float(total))


def mean_by_scene(values, scenes):
    groups = defaultdict(list)
    for scene, value in zip(scenes, values, strict=True):
        groups[scene].append(value)
    return np.array([np.mean(group, axis=0) for _, group in sorted(groups.items())])


def interval(values, cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    index = rng.integers(0, len(values), (cfg["bootstrap_repetitions"], len(values)))
    return dict(mean=float(np.mean(values)), CI95=np.quantile(np.mean(values[index], axis=1), [.025, .975]))


def aggregate_regions(rows, cfg):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in ("threshold", "radius", "domain", "method", "region"))
        groups[key].append(row)
    out, effects = {}, {}
    for (threshold, radius, domain, method, region), items in groups.items():
        bucket = out.setdefault(f"{threshold:g}/{radius}/{domain}", {}).setdefault(method, {})
        scenes = [r["scene"] for r in items]
        assert all(r["valid"] and r["region"] == region for r in items)
        values = np.asarray([(r["pixels"] / r["valid"], r["absrel_sum"] / r["valid"]) for r in items])
        area_by_scene, loss_by_scene = mean_by_scene(values, scenes).T
        bucket[region] = dict(area=float(np.mean(area_by_scene)), contribution=float(np.mean(loss_by_scene)),
                              nonempty_images=sum(r["pixels"] > 0 for r in items), pixels=sum(r["pixels"] for r in items))
        effects[threshold, radius, domain, method, region] = loss_by_scene
    for key, methods in out.items():
        threshold, radius, domain = key.split("/", 2)
        for _, regions in methods.items():
            total = sum(v["contribution"] for v in regions.values())
            assert abs(sum(v["area"] for v in regions.values()) - 1) < 1e-12
            for item in regions.values():
                item.update(share_of_total_error=item["contribution"] / total,
                            region_absrel=item["contribution"] / item["area"] if item["area"] else None)
        methods["strict_minus_raw"] = {}
        for region in (*REGIONS, "boundary", "whole_crop"):
            which = REGIONS[:2] if region == "boundary" else REGIONS if region == "whole_crop" else (region,)
            delta = sum(effects[float(threshold), int(radius), domain, "strict", r]
                        - effects[float(threshold), int(radius), domain, "raw", r] for r in which)
            methods["strict_minus_raw"][region] = interval(delta, cfg)
    return out


def aggregate_edges(rows, shift_rows, cfg):
    output = {}
    for threshold in cfg["relative_edge_thresholds"]:
        out = output[f"{threshold:g}"] = {}
        for method in DEPTH_METHODS:
            items = [r for r in rows if r["threshold"] == threshold and r["method"] == method]
            values = [r for r in shift_rows if r["threshold"] == threshold]
            fields = ("predicted", "predicted_matched", "reference", "reference_matched", "confirmed_reference", "confirmed_matched",
                      "flat_rgb_predicted")
            counts = {name: sum(r[name] for r in items) for name in fields}
            by_scene = {}
            for name, top, bottom in (("precision", "predicted_matched", "predicted"),
                                      ("recall", "reference_matched", "reference"),
                                      ("confirmed_recall", "confirmed_matched", "confirmed_reference")):
                present = [r for r in items if r[bottom] > 0]
                rate = mean_by_scene([r[top] / r[bottom] for r in present], [r["scene"] for r in present])
                by_scene[name] = dict(mean=float(rate.mean()), scenes=len(rate), pooled=counts[top] / counts[bottom])
            out[method] = dict(counts=counts, rates=by_scene)
        out["changes"] = {k: sum(r[k] for r in values) for k in values[0] if k not in {"id", "scene", "threshold"}}
    return output


def figure(path, region_summary, cfg):
    import matplotlib.pyplot as plt

    colors = ("#1d6880", "#4696a6", "#d49349", "#8a9499")
    labels = ("Near sensor-backed step", "Other filled-depth step", "RGB contrast on flat depth", "Other interior")
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
    for axis, domain in zip(ax, ("filled", "sensor"), strict=True):
        stats = region_summary[f"0.1/{cfg['main_radius_px']}/{domain}"]
        bottom = np.zeros(3)
        for region, color, label in zip(REGIONS, colors, labels, strict=True):
            sizes = 100 * np.array([stats["raw"][region]["area"], stats["raw"][region]["share_of_total_error"],
                                    stats["strict"][region]["share_of_total_error"]])
            axis.bar(np.arange(3), sizes, bottom=bottom, width=.58, color=color, label=label)
            for x, (offset, size) in enumerate(zip(bottom, sizes, strict=True)):
                if size >= 4:
                    axis.text(x, offset + size / 2, f"{size:.1f}%", ha="center", va="center", fontsize=9, color="white")
            bottom += sizes
        axis.set(title="Course reference" if domain == "filled" else "Direct-depth common pixels", ylim=(0, 100), ylabel="Share (%)",
                 xticks=np.arange(3), xticklabels=("Area", "Raw error", "Calibrated error"))
    ax[1].legend(loc="lower left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=8)
    fig.savefig(path, dpi=156)
    plt.close(fig)


def main():
    ids, groups, folds, models, saved_strict = cv_tables()
    assert len(ids) == 795 and len(set(groups.values())) == 249
    baseline_path = DEVELOPMENT / "per_image_metrics.csv"
    with baseline_path.open(encoding="utf-8-sig", newline="") as file:
        saved_raw = {int(row["sample_id_python"]): row for row in csv.DictReader(file)}
    assert set(saved_raw) == set(ids)
    paths = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, baseline_path, FROZEN_CV / "outer_models.json", FROZEN_CV / "risk_strict.csv"]
    paths.extend(DEVELOPMENT / "raw_predictions" / f"{idx:04}.npy" for idx in ids)
    sources = [Path(sys.modules[name].__file__) for name in ("protocol", "calibration_models", "dev_core", "evaluate_nyu")]
    sources.append(Path(dev_core.legacy.__file__))
    with run("nyu-boundary-audit", Path(__file__), paths, sources, BOUNDARY_SPEC) as (folder, cfg):
        regions, edges, changes, reconstruction = [], [], [], []
        with h5py.File(DATA, "r") as file:
            for count, idx in enumerate(ids, start=1):
                rgb, raw_full, strict_full, filled_full, direct_full = load_maps(file, idx, models[str(folds[idx])]["risk_strict"])
                rgb, raw, strict, filled, direct = (dev_core.crop(value) for value in (rgb, raw_full, strict_full, filled_full, direct_full))
                filled, direct = filled.astype(np.float32), direct.astype(np.float32)
                valid, common, reference, measured, flat_rgb = reference_maps(filled, direct, rgb, cfg)
                depths = {method: np.clip(z, .001, 10).astype(np.float64) for method, z in zip(DEPTH_METHODS, (raw, strict), strict=True)}
                error = {name: {k: np.abs(p - g) / g for k, p in depths.items()}
                         for name, g in (("filled", np.where(valid, filled, 1.).astype(np.float64)),
                                         ("sensor", np.where(common, direct, 1.).astype(np.float64)))}
                info = dict(id=idx, scene=groups[idx])
                row = dict(**info, valid=int(valid.sum()), common=int(common.sum()))
                for method, saved in (("raw", saved_raw), ("strict", saved_strict)):
                    difference = float(np.mean(error["filled"][method][valid])) - float(saved[idx]["AbsRel"])
                    assert abs(difference) < 1e-8 and row["valid"] == int(saved[idx]["valid_pixels"]), (method, idx, difference)
                    row[f"{method}_saved_absrel_difference"] = difference
                ordered_raw, ordered_strict = field(raw, valid), field(strict, valid)
                reversal = [((a * b) < 0) for a, b in zip(ordered_raw, ordered_strict, strict=True)]
                ties = sum(int(((a != 0) & (b == 0)).sum()) for a, b in zip(ordered_raw, ordered_strict, strict=True))
                reversal_max = [max(float(np.max(np.abs(signal[mask]), initial=0)) for signal, mask in zip(signals, reversal, strict=True))
                                for signals in (ordered_raw, ordered_strict)]
                reconstruction.append(dict(**row, order_reversals=sum(int(v.sum()) for v in reversal),
                                           largest_raw_reversed_log_jump=reversal_max[0], largest_strict_reversed_log_jump=reversal_max[1],
                                           new_tied_links=ties))
                predicted = {k: field(v, valid) for k, v in depths.items()}
                for level in cfg["relative_edge_thresholds"]:
                    jump = np.log1p(level)
                    backed = confirmed_links(reference, measured, jump, cfg["edge_match_px"])
                    truth_px = pixels(tuple(np.abs(x) >= jump for x in reference), valid.shape)
                    backed_px = pixels(backed, valid.shape)
                    base, by_method, shift = edge_counts(reference, backed, predicted, flat_rgb, jump, cfg["edge_match_px"])
                    edges.extend(dict(**info, threshold=level, method=method, **base, **metrics) for method, metrics in by_method.items())
                    changes.append(dict(**info, threshold=level, **shift))
                    for radius in cfg["band_radii_px"]:
                        labels = region_map(dilate(truth_px, radius), dilate(backed_px, radius), flat_rgb)
                        for domain, mask, ref in (("filled", valid, "filled"), ("filled_common", common, "filled"), ("sensor", common, "sensor")):
                            regions.extend(region_rows(info, mask, labels, error[ref], domain, level, radius))
                if count % 100 == 0:
                    print(f"Scored {count}/{len(ids)} NYUv2 development images", flush=True)
        for name, rows in (("region-ledger", regions), ("edge-ledger", edges), ("threshold-changes", changes), ("evaluation-check", reconstruction)):
            dev_core.csvout(folder / f"{name}.csv", rows)
        stats = aggregate_regions(regions, cfg)
        figure(folder / "area-error-shares.png", stats, cfg)
        dev_core.dump(folder / "result.json", dict(images=len(ids), scenes=len(set(groups.values())),
                      largest_saved_absrel_difference=max(abs(r[f"{m}_saved_absrel_difference"]) for r in reconstruction for m in DEPTH_METHODS),
                      fraction_valid_with_direct_support=float(mean_by_scene([r["common"] / r["valid"] for r in reconstruction],
                                                                           [r["scene"] for r in reconstruction]).mean()),
                      edge_detection=aggregate_edges(edges, changes, cfg), area_error=stats,
                      order_reversals=sum(r["order_reversals"] for r in reconstruction),
                      largest_raw_reversed_log_jump=max(r["largest_raw_reversed_log_jump"] for r in reconstruction),
                      largest_strict_reversed_log_jump=max(r["largest_strict_reversed_log_jump"] for r in reconstruction),
                      new_tied_links=sum(r["new_tied_links"] for r in reconstruction),
                      scope="795 development images, grouped by scene. Oriented adjacent-pair edge events and image-space bands. "
                            "A filled step can have a nearby same-orientation and same-sign direct step. Pair matching is many-to-many. "
                            "On the common pixels, filled-depth and measured-depth errors use identical labels and denominators."))


if __name__ == "__main__":
    main()
