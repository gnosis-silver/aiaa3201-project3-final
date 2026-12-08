"""Measure which missing left-border correspondences can be recovered from real image support."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import subprocess
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import CACHE, DATASET, TEAM, consistency, family, load_scene, match, usable, view_support
from stereo_experiment import parse_middlebury_calibration, read_pfm
from stereo_real_cost import hypotheses, verify_geometry


BORDER_SPEC = Path(__file__).with_name("stereo_border_spec.json")
PRIOR = ROOT / "outputs/part3/research-pilots-20261127/stereo-001/result.json"
MOBILE = ROOT / "sources/datasets/middlebury-mobile-2021"
MOBILE_RECEIPT = ROOT / "outputs/part3/round7-20261119/assets-001/result.json"
RIGHT_RECEIPT = ROOT / "outputs/part3/round11-20261119/assets-001/result.json"
PARTIAL = ("local_real", "paths_full", "paths_partial")
METHODS = ("original", "reflect", "reflect_full", *PARTIAL)
BANDS = ("outside", "inside_unconfirmed", "visible", "visible_gt_partial", "visible_gt_full")


def mobile_scene(scene, cfg):
    path = MOBILE / scene
    rgb = [cv2.cvtColor(cv2.imread(str(path / f"im{i}.png")), cv2.COLOR_BGR2RGB) for i in (0, 1)]
    h, w = rgb[0].shape[:2]
    scale = cfg["mobile_scale"]
    assert rgb[0].shape == rgb[1].shape and scale == 4 and h % scale == w % scale == 0
    calibration = parse_middlebury_calibration(path / "calib.txt")
    agrees = (h, w) == (calibration["height"], calibration["width"])
    assert agrees or (scene == "ladder1" and (w, h) == (calibration["height"], calibration["width"]))
    dims = w // scale, h // scale
    small = [cv2.resize(im, dims, interpolation=cv2.INTER_AREA) for im in rgb]
    calib = dict(calibration, width=dims[0], height=dims[1], ndisp=int(np.ceil(calibration["ndisp"] / scale)),
                 doffs=calibration["doffs"] / scale, focal_px=calibration["focal_px"] / scale)
    left, right = [read_pfm(path / f"disp{i}.pfm").squeeze() for i in (0, 1)]
    assert left.shape == right.shape == (h, w)
    core = np.stack([left[y::scale, x::scale] for y in (1, 2) for x in (1, 2)])
    positive = np.isfinite(core) & (core > 0)
    real = np.where(positive, core, 0)
    include = positive.all(axis=0) & (np.ptp(real, axis=0) <= cfg["mobile_core_span_native_px"])
    center = np.where(include, core[0], 0)
    gt = np.where(include, center / scale, np.nan).astype(np.float32)
    native_x = 1 + np.arange(dims[0]) * scale
    target = native_x - center
    inside_native = (target >= 0) & (target <= w - 1)
    other = right[1::scale, :][np.arange(dims[1])[:, None], np.rint(target).clip(0, w - 1).astype(int)]
    matches = np.isfinite(other) & (other > 0) & (abs(other - center) <= cfg["mobile_right_tolerance_native_px"])
    supports = np.where(include & inside_native & matches, 255, 128).astype(np.uint8)
    return *small, gt, supports, calib, agrees


def legacy(left, right, calib, treatment, threshold, radius):
    forward, settings = match(left, right, calib, treatment)
    reverse, _ = match(right[:, ::-1].copy(), left[:, ::-1].copy(), calib, treatment)
    lr, _, allowed = consistency(forward, reverse[:, ::-1].copy(), left, right, calib)
    good = allowed & (lr <= threshold)
    tested = np.where(good, forward, -1)
    x = np.arange(left.shape[1])
    y = np.arange(left.shape[0])[:, None]
    right_x = x - forward
    full = usable(forward, calib) & (x >= radius) & (x <= left.shape[1] - 1 - radius)
    full &= (right_x >= radius) & (right_x <= right.shape[1] - 1 - radius)
    full &= (y >= radius) & (y <= left.shape[0] - 1 - radius)
    return forward, tested, (np.where(full, forward, -1), np.where(full & good, forward, -1)), settings


def paired_candidates(left, right, calib, disparities, cfg):
    a, b = [np.float32(img) / np.float32(255) for img in (left, right)]
    forward = hypotheses(a, b, disparities, cfg)
    reverse = hypotheses(a, b, disparities, cfg, reverse=True)
    result = {}
    for method in PARTIAL:
        f, strength = forward[method]
        r, other = reverse[method]
        width = f.shape[1]
        lr, _, allowed = consistency(f, r, left[:, :width], right[:, :width], calib)
        y, x = np.indices(f.shape, dtype=np.float32)
        back_confidence = cv2.remap(other, x - f, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        checked = np.where(allowed & (lr <= cfg["left_right_threshold_px"]), f, -1)
        result[method] = (f, checked, np.minimum(strength, back_confidence))
    return result


def tally(usable_pixels, gt, correct, mask):
    predicted = usable_pixels & mask
    error = abs(gt[predicted] - correct["estimate"][predicted])
    return dict(reference=int(mask.sum()), predicted=int(predicted.sum()),
                correct=int((predicted & correct["within_tolerance"]).sum()),
                error_sum=float(error.sum(dtype=np.float64)))


def score(gt, cohorts, estimates, thresholds, calib, cfg, meta):
    rows, sweeps = [], []
    for method, (before, checked, margin) in estimates.items():
        for filtered, d in (("forward", before), ("lr", checked)):
            valid = usable(d, calib)
            with np.errstate(invalid="ignore"):
                right_x = np.arange(d.shape[1]) - d
                correct = dict(estimate=d, within_tolerance=abs(d - gt) <= cfg["correctness_threshold_px"])
            physical = valid & (right_x >= 0) & (right_x <= calib["width"] - 1)
            if filtered == "lr" or method in PARTIAL:
                assert np.array_equal(valid, physical), (method, filtered, meta)
            for band, mask in cohorts.items():
                rows.append(dict(**meta, method=method, filter=filtered, band=band,
                                 predicted_in_frame=int((physical & mask).sum()), **tally(valid, gt, correct, mask)))
            if filtered == "lr" and margin is not None:
                for threshold in thresholds:
                    selected = valid & (margin >= threshold)
                    for band in ("outside", "visible"):
                        sweeps.append(dict(**meta, method=method, threshold=threshold, band=band,
                                           **tally(selected, gt, correct, cohorts[band])))
    return rows, sweeps


def collapse(records, keys):
    parts = defaultdict(list)
    for row in records:
        parts[tuple(row[key] for key in keys)].append(row)
    grouped = []
    for index, rows in parts.items():
        total = {key: sum(r[key] for r in rows) for key in ("reference", "predicted", "correct", "error_sum")}
        n, found, correct, loss = total.values()
        known = [r for r in rows if r["reference"]]
        grouped.append(dict(zip(keys, index, strict=True), **total, scenes_with_reference=len(known),
                            coverage=found / n if n else None, recall=correct / n if n else None,
                            macro_recall=float(np.mean([r["correct"] / r["reference"] for r in known])) if known else None,
                            precision=correct / found if found else None, MAE=loss / found if found else None))
    return grouped


def paired_scores(buffer, groups, cfg, meta):
    reference = buffer["reference"]
    visible = groups["visible"]
    baseline = buffer["reflect_lr"]
    tol = cfg["correctness_threshold_px"]
    known = visible & (baseline > 0) & (abs(baseline - reference) <= tol)
    rows = []
    for method in ("reflect_full", *PARTIAL):
        now = buffer[f"{method}_lr"]
        good = visible & (now > 0) & (abs(now - reference) <= tol)
        rows.append(dict(**meta, method=method, reflect_correct=int(known.sum()), retained=int((known & good).sum()),
                         lost=int((known & ~good).sum()), gained=int((good & ~known).sum()), current_correct=int(good.sum())))
    return rows


def visualize(folder, summary, sweeps, examples):
    fig, axes = plt.subplots(1, 2, figsize=(12.9, 5.3), constrained_layout=True)
    colors = {"original": "#777f83", "reflect": "#b45b3d", "reflect_full": "#775c88",
              "local_real": "#a4853f", "paths_full": "#4c7b9c", "paths_partial": "#207766"}
    labels = {"original": "Original SGBM", "reflect": "Reflect SGBM", "reflect_full": "Reflect + full-window check",
              "local_real": "Local real pixels", "paths_full": "Paths, full real windows", "paths_partial": "Paths, partial real windows"}
    main = {(r["cohort"], r["method"], r["band"]): r for r in summary if r["filter"] == "lr"}
    for cohort, ax in zip(("trainQ", "mobile"), axes, strict=True):
        for method in METHODS:
            mark = main[cohort, method, "outside"]; success = main[cohort, method, "visible"]
            ax.scatter(100 * mark["coverage"], 100 * success["recall"], color=colors[method], label=labels[method], zorder=5)
            sweep = defaultdict(dict)
            for r in sweeps:
                if r["cohort"] == cohort and r["method"] == method:
                    sweep[r["threshold"]][r["band"]] = r
            if sweep:
                ordered = [sweep[x] for x in sorted(sweep)]
                ax.plot([100 * r["outside"]["coverage"] for r in ordered], [100 * r["visible"]["recall"] for r in ordered],
                        color=colors[method], alpha=.72)
        ax.set(xlabel="Output at ground-truth out-of-view points (%)", ylabel="Shared points recovered within 1 px (%)",
               title="Middlebury trainQ" if cohort == "trainQ" else "Middlebury 2021, quarter scale")
        ax.grid(alpha=.2)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig(folder / "border-recovery.png", dpi=145)
    plt.close(fig)

    fig, panels = plt.subplots(len(examples), 4, figsize=(12.2, 8.5), constrained_layout=True, squeeze=False)
    cmap = ListedColormap(["#242a2d", "#d2d8db", "#5aab95", "#ce703b", "#9067a3"])
    for row, (name, (rgb, arrays)) in enumerate(examples.items()):
        visible, outside = arrays["visible"], arrays["outside"]
        panels[row, 0].imshow(rgb[:, :visible.shape[1]])
        for col, method in enumerate(("reflect", "paths_full", "paths_partial"), 1):
            d = arrays[f"{method}_lr"]
            selected = (d > 0) & visible
            image = np.zeros(d.shape, np.uint8)
            image[visible] = 1
            image[selected & (abs(d - arrays["reference"]) <= 1)] = 2
            image[selected & (abs(d - arrays["reference"]) > 1)] = 3
            image[(d > 0) & outside] = 4
            panels[row, col].imshow(image, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        for ax, heading in zip(panels[row], ["Left RGB strip", "Reflect SGBM", "Full real window", "Partial real window"], strict=True):
            ax.set_anchor("C")
            ax.set_title(f"{name}  |  {heading}", fontsize=9)
            ax.axis("off")
    key = [Patch(color=cmap.colors[i], label=name) for i, name in enumerate(
        ("Other", "Shared, missing", "Shared, error ≤ 1 px", "Shared, error > 1 px", "Output at truly out-of-view point"))]
    fig.legend(handles=key, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.savefig(folder / "border-cases.png", dpi=145)
    plt.close(fig)


def main():
    train = sorted(p.stem for p in CACHE.glob("*.npz"))
    assets = document(MOBILE_RECEIPT)
    mobile = assets["scenes"]
    paths = [PRIOR, MOBILE_RECEIPT, RIGHT_RECEIPT]
    for scene in train:
        paths += [DATASET / "data" / scene / name for name in ("im0.png", "im1.png", "calib.txt")]
        paths += [DATASET / "gt" / scene / name for name in ("disp0GT.pfm", "mask0nocc.png")]
        paths.append(CACHE / f"{scene}.npz")
    expected = dict(assets["assets_sha256"])
    for scene, digest in document(RIGHT_RECEIPT)["right_pfm_sha256"].items():
        expected[(MOBILE / scene / "disp1.pfm").relative_to(ROOT).as_posix()] = digest
    paths.extend(ROOT / name for name in expected)
    sources = [Path(sys.modules[name].__file__) for name in ("stereo", "stereo_real_cost", "stereo_experiment", "stereo_pilots")]
    team_sources = [Path(sys.modules[name].__file__) for name in ("aiaa3201_depth.part1_stereo", "aiaa3201_depth.common")]
    with run("stereo-border", Path(__file__), paths, sources, BORDER_SPEC) as (folder, cfg):
        previous = document(PRIOR)
        team_hashes = {p.name: dev_core.legacy.sha(p) for p in team_sources}
        assert team_hashes == previous["team_matcher_source_sha256"]
        commit = subprocess.check_output(["git", "-C", str(TEAM), "rev-parse", "HEAD"], text=True).strip()
        assert previous["team_matcher_commit"] == commit and previous["scenes"] == train and len(train) == 15
        input_hashes = document(folder / "run.json")["input_sha256"]
        assert all(input_hashes[name] == digest for name, digest in expected.items())
        test = verify_geometry(cfg)
        radius = cfg["window"] // 2
        rows, sweeps, paired, ledger = [], [], [], []
        examples = {}
        for cohort, names in (("trainQ", train), ("mobile", mobile)):
            for name in names:
                before = perf_counter()
                if cohort == "trainQ":
                    left, right, cached, _, sides, gt, calib = load_scene(name)
                    mask = cv2.imread(str(DATASET / "gt" / name / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
                    agrees = True
                else:
                    left, right, gt, mask, calib, agrees = mobile_scene(name, cfg)
                a, b = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right)]
                truth, support = view_support(gt, mask)
                threshold = cfg["left_right_threshold_px"]
                initial, checked, _, settings = legacy(a, b, calib, "none", threshold, radius)
                n = settings["numDisparities"]
                assert n < a.shape[1] and gt.shape == a.shape == b.shape
                if cohort == "trainQ":
                    assert np.array_equal(initial, cached) and np.array_equal(usable(checked, calib), sides)
                reflect, reflect_lr, (reflect_full, reflect_full_lr), _ = legacy(a, b, calib, "reflect101", threshold, radius)
                t = np.s_[:, :n]
                assert not usable(initial[t], calib).any()
                methods = {"original": (initial[t], checked[t], None),
                           "reflect": (reflect[t], reflect_lr[t], None),
                           "reflect_full": (reflect_full[t], reflect_full_lr[t], None)}
                methods.update({key: (raw[t], verified[t], margin[t]) for key, (raw, verified, margin) in
                                paired_candidates(a, b, calib, n, cfg).items()})
                y = np.arange(a.shape[0])[:, None]
                x = np.arange(n)
                right_gt_x = x - gt[t]
                v = support["inside_nonoccluded"][t]
                full_gt = (right_gt_x >= radius) & (right_gt_x <= a.shape[1] - 1 - radius)
                full_gt &= (x >= radius) & (x <= a.shape[1] - 1 - radius)
                full_gt &= (y >= radius) & (y <= a.shape[0] - 1 - radius)
                groups = {"outside": support["outside_right"][t],
                          "inside_unconfirmed": support["inside_mask128"][t] | support["inside_mask0"][t],
                          "visible": v, "visible_gt_partial": v & ~full_gt, "visible_gt_full": v & full_gt}
                assert np.array_equal(groups["outside"] | groups["inside_unconfirmed"] | v, truth[t])
                scene_meta = dict(cohort=cohort, scene=name, family=family(name) if cohort == "trainQ" else name)
                per_scene, curves = score(gt[t], groups, methods, cfg["margin_thresholds"], calib, cfg, scene_meta)
                rows.extend(per_scene)
                sweeps.extend(curves)
                bundle = dict(reference=gt[t], **groups)
                for method, (raw, lr, margin) in methods.items():
                    bundle[f"{method}_forward"], bundle[f"{method}_lr"] = raw, lr
                    if margin is not None:
                        bundle[f"{method}_margin"] = margin
                paired.extend(paired_scores(bundle, groups, cfg, scene_meta))
                file = f"{cohort}-{name}.npz"
                np.savez_compressed(folder / file, **bundle)
                ledger.append(dict(**scene_meta, image_hw=list(a.shape), calibration_dimensions_match=agrees, left_width=n,
                                   output=file, visible_unsupported_range=int((v & ((gt[t] >= n) | (gt[t] < 1))).sum()),
                                   seconds=perf_counter() - before))
                if name in cfg["examples"]:
                    examples[name] = (left, bundle)
                print(f"{cohort} {name}: {n} columns, {int(v.sum()):,} reference-shared pixels", flush=True)

        summary = collapse(rows, ("cohort", "method", "filter", "band"))
        margins = collapse(sweeps, ("cohort", "method", "threshold", "band"))
        for band, previous_region in (("outside", "strip_outside_right"), ("visible", "strip_inside_nonoccluded"),
                                      ("inside_unconfirmed", "strip_inside_mask128")):
            previous_row = next(r for r in previous["summary"] if r["padding"] == "reflect101" and r["filter"] == "lr"
                                and r["region"] == previous_region)
            now = next(r for r in summary if r["cohort"] == "trainQ" and r["method"] == "reflect" and r["filter"] == "lr" and r["band"] == band)
            assert all(now[key] == previous_row[key] for key in ("reference", "predicted", "correct")), (now, previous_row)
        assert team_hashes == {p.name: dev_core.legacy.sha(p) for p in team_sources}
        for label, data in (("per-scene", rows), ("confidence-sweep", margins), ("correct-overlap", paired)):
            dev_core.csvout(folder / f"{label}.csv", data)
        visualize(folder, summary, margins, examples)
        dev_core.dump(folder / "result.json", dict(scenes=ledger, summary=summary, margin_sweep=margins,
                      synthetic_check=test, team_commit=commit, team_source_sha256=team_hashes,
                      train_reflect_matches_previous_counts=True, protected_scope="Left strip equals the original fixed search width.",
                      scope="Same reference denominator for every matcher in each cohort. All output at truly out-of-view points is counted even when its wrong correspondence lies inside the image."))


if __name__ == "__main__":
    main()
