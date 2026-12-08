"""Verify thin-strip scores and show where the recovered center loses its edges."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from stereo_thin_structure import (
    METHODS, ROOT, SECTION_FOOT, calibration, decode_pfm, dev_core, document, read_rgb, scene_files,
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def visible_at(right, y, x, d):
    if not np.isfinite(d) or d <= 0:
        return "invalid_left"
    projected = x - d
    if not 0 <= projected < right.shape[1] - 1:
        return "outside"
    first = int(np.floor(projected))
    a, b = map(float, right[y, first:first + 2])
    if not np.isfinite([a, b]).all() or min(a, b) <= 0:
        return "unknown_right"
    if abs(a - b) > 1.5:
        return "right_edge"
    difference = a + (projected - first) * (b - a) - d
    epsilon = min(1.5, .015 * d)
    return "covisible" if abs(difference) <= epsilon else ("nearer_right" if difference > epsilon else "inconsistent")


def section_flags(p, width, minimum):
    foot = SECTION_FOOT
    middle = foot + (width - 1) * .5
    segment = [v for j, v in enumerate(p) if abs(j - middle) <= max(.5, (width - 1) * .24) and np.isfinite(v)]
    sides = ([v for v in p[1:6] if np.isfinite(v)], [v for v in p[foot + width + 2:foot + width + 7] if np.isfinite(v)])
    floor = np.log(1.01)
    leading = any(p[j + 1] - p[j] >= floor for j in range(foot - 3, foot + 2))
    trailing = any(p[j] - p[j + 1] >= floor for j in range(foot + width - 3, foot + width + 2))
    elevation = np.median(segment) - max(map(np.median, sides)) if len(segment) and min(map(len, sides)) >= minimum else -np.inf
    return leading, trailing, leading and trailing and elevation >= np.log(1.03)


def consecutive(flags):
    needed = (7 * len(flags) + 9) // 10
    return any(all(flags[i:i + needed]) for i in range(len(flags) - needed + 1))


def apparent_width(profile, width, limit):
    active = np.isfinite(profile) & (profile >= limit)
    center = SECTION_FOOT + (width - 1) // 2
    if not active[center]:
        return 0
    a, b = center, center + 1
    while a > 0 and active[a - 1]:
        a -= 1
    while b < len(active) and active[b]:
        b += 1
    return b - a


def plot(path, example, scene, named, archive):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = scene_files(scene)
    images = [read_rgb(files[f"im{i}.png"]) for i in (0, 1)]
    x_left = [r["left_x_native"] for r in example]
    x_right = [r["right_x_ref_native"] for r in example]
    ys = [r["y_native"] for r in example]
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 6.0), layout="constrained")
    for ax, im, xs, label in zip(axes[0], images, (x_left, x_right), ("Left RGB", "Right RGB"), strict=True):
        x0, y0 = round(np.median(xs)), round(np.median(ys))
        ax.imshow(im[y0 - 37:y0 + 38, x0 - 58:x0 + 59])
        supported = np.array([r["reference_visibility"] == "covisible" for r in example])
        ax.scatter(np.asarray(xs)[supported] - x0 + 58, np.asarray(ys)[supported] - y0 + 37,
                   s=16, facecolors="none", edgecolors="#63e2d8", linewidths=1.)
        ax.set_title(label + " · verified center points")
        ax.set_axis_off()
    i = len(example) // 2
    lo = named["lo"][i]
    width = named["hi"][i] - lo + 1
    arms = ("ref", "direct_high", "stereo_work", "stereo_high", "stereo_native")
    names = ("Reference", "Mono, direct", "Stereo, working", "Stereo, matched size", "Stereo, native")
    colors = ("#252525", "#a53f66", "#bc6529", "#157a78", "#49569b")
    for arm, name, color in zip(arms, names, colors, strict=True):
        trace = archive[f"{example[0]['site']}/{arm}"][i]
        x = np.arange(len(trace)) - SECTION_FOOT
        axes[1, 0].plot(x, np.exp(-trace), "o-", label=name, color=color, markersize=3)
        side_depth = np.nanmedian(np.r_[trace[:4], trace[-4:]])
        axes[1, 1].plot(x, 100 * (trace - side_depth), "o-", label=name, color=color, markersize=3)
    for ax in axes[1]:
        ax.axvspan(-.5, width - .5, color="#68b3a4", alpha=.16)
        ax.set_xlabel("Across the strip (working px)")
        ax.grid(alpha=.2)
    axes[1, 0].set_ylabel("Axial depth (m)")
    axes[1, 1].set_ylabel("Log inverse depth relative to flanks × 100")
    axes[1, 0].legend(fontsize=8, frameon=False, loc="center left")
    fig.suptitle(f"{scene} · stereo recovers the center, edges remain wide or incomplete")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    arg = parser.parse_args()
    base = ROOT / "outputs/part3/research-pilots-20261127"
    source = base / f"stereo-thin-structure-{arg.attempt:03d}"
    dest = base / f"stereo-thin-structure-review-{arg.attempt:03d}"
    assert not dest.exists()
    run = document(source / "run.json")
    assert run["status"] == "completed"
    for name in ("input_sha256", "source_sha256", "output_sha256"):
        assert all(sha(ROOT / k) == v for k, v in run[name].items())
    cfg = document(source / "source_snapshot/stereo_thin_structure_spec.json")["stereo-thin-structure"]
    rosters = document(source / "sites.json")
    result = document(source / "result.json")
    sections = defaultdict(list)
    for row in load_rows(source / "sections.csv"):
        sections[row["site"], row["method"]].append(row)
    scores = {(x["site"], x["method"]): x for x in load_rows(source / "site-scores.csv")}
    assert len(scores) == len(sections) == result["site_rows"]
    audit_sites = []
    evaluated_sections = 0
    checked_references = 0
    with np.load(source / "profiles.npz", allow_pickle=False) as archive:
        for scene, batches in rosters.items():
            if not any(batches.values()):
                continue
            files = scene_files(scene)
            left, right = (decode_pfm(files[f"disp{i}.pfm"].read_bytes())[0] for i in (0, 1))
            camera = calibration(files["calib.txt"])
            fb = camera["left"].fx * camera["baseline_m"]
            dh, dw = (315, 560) if left.shape[1] > left.shape[0] else (560, 315)
            h, w = left.shape
            for roster, sites in batches.items():
                for j, site in enumerate(sites):
                    name = f"{scene}-{roster}-{j:02d}"
                    ref = archive[f"{name}/ref"]
                    full_reference, visible_reference = [], []
                    edge_support = [Counter(), Counter()]
                    widths = defaultdict(list)
                    axial_errors = defaultdict(list)
                    for i, (line, lo, hi) in enumerate(zip(site["line"], site["lo"], site["hi"], strict=True)):
                        span = lo - SECTION_FOOT + np.arange(ref.shape[-1])
                        x, y = (span, np.full_like(span, line)) if site["axis"] == "x" else (np.full_like(span, line), span)
                        x = np.floor((x + .5) * w / dw).astype(int)
                        y = np.floor((y + .5) * h / dh).astype(int)
                        gt = left[y, x].astype(float)
                        labels = [visible_at(right, yy, xx, d) for xx, yy, d in zip(x, y, gt, strict=True)]
                        width = hi - lo + 1
                        center = SECTION_FOOT + (width - 1) // 2
                        agree = labels[center] == "covisible"
                        edge_support[0][labels[SECTION_FOOT - 1]] += 1
                        edge_support[1][labels[SECTION_FOOT + width]] += 1
                        valid = np.isfinite(gt) & (gt > 0)
                        np.testing.assert_allclose(fb * np.exp(ref[i, valid]), gt[valid], atol=1e-10, rtol=0.)
                        checked_references += len(gt)
                        minimum = cfg["minimum_flank_samples"]
                        full_reference.append(section_flags(ref[i], width, minimum)[2])
                        masked = np.where(np.array(labels) == "covisible", ref[i], np.nan)
                        visible_reference.append(section_flags(masked, width, minimum)[2])
                        depth_threshold = .5 * (ref[i, center] + max(np.nanmedian(ref[i, :5]), np.nanmedian(ref[i, -5:])))
                        for method in METHODS:
                            row = sections[name, method][i]
                            assert int(row["index"]) == i
                            assert (int(row["left_x_native"]), int(row["y_native"])) == (x[center], y[center])
                            assert row["reference_visibility"] == labels[center]
                            assert float(row["reference_disparity_native"]) == gt[center]
                            assert abs(float(row["right_x_ref_native"]) - (x[center] - gt[center])) < 1e-12
                            trace = archive[f"{name}/{method}"][i]
                            a, b, c = section_flags(trace, width, minimum)
                            reported = tuple(row[k] == "True" for k in ("leading_edge", "trailing_edge", "both_edges_and_contrast"))
                            assert (a, b, c) == reported, (name, method, i)
                            if method.startswith("stereo_") and row["kept_disparity_native"]:
                                found = float(row["kept_disparity_native"])
                                assert abs(fb * np.exp(trace[center]) - found) <= 1e-10
                                assert (row["center_correct"] == "True") == (agree and abs(found - gt[center]) <= cfg["native_center_error_px"])
                            if agree and np.isfinite(trace[center]):
                                axial_errors[method].append(abs(np.exp(-trace[center]) - fb / gt[center]))
                            widths[method].append(apparent_width(trace, width, depth_threshold))
                            evaluated_sections += 1
                    for method in METHODS:
                        rows = sections[name, method]
                        kept = [r["center_correct"] == "True" for r in rows]
                        flags = [r["both_edges_and_contrast"] == "True" for r in rows]
                        visible = [r["reference_visibility"] == "covisible" for r in rows]
                        score = scores[name, method]
                        assert consecutive(flags) == (score["detected"] == "True")
                        assert consecutive(kept) == (score["correct_continuous"] == "True")
                        assert consecutive(visible) == (score["covisible_continuous"] == "True")
                        assert consecutive([a and b for a, b in zip(kept, flags, strict=True)]) == (score["certified"] == "True")
                    audit_sites.append(dict(scene=scene, roster=roster, site=name, kind=site["kind"],
                                            reference_edge_sections=sum(full_reference),
                                            reference_edge_sections_if_covisible_only=sum(visible_reference),
                                            before_edge_reference=edge_support[0], after_edge_reference=edge_support[1],
                                            apparent_width_median={m: float(np.median(v)) for m, v in widths.items()},
                                            median_center_error_m={m: float(np.median(v)) for m, v in axial_errors.items()}))
        assert evaluated_sections == result["section_rows"]
        dest.mkdir()
        misses = [r for r in audit_sites if r["kind"] == "rod" and scores[r["site"], "direct_high"]["detected"] == "False"]
        if misses:
            focus = misses[0]
            key = focus["site"]
            index = int(key.rsplit("-", 1)[-1])
            rows = sections[key, "stereo_high"]
            values = [dict(row, left_x_native=int(row["left_x_native"]), y_native=int(row["y_native"]),
                           right_x_ref_native=float(row["right_x_ref_native"])) for row in rows]
            plot(dest / "center-and-edges.png", values, focus["scene"], rosters[focus["scene"]][focus["roster"]][index], archive)
        dev_core.dump(dest / "result.json", dict(status="verified", main_receipt_sha256=sha(source / "run.json"),
                      review_source_sha256=sha(Path(__file__)), sections_recomputed=evaluated_sections,
                      reference_samples_recomputed=checked_references, real_sites=len(audit_sites), missed_sites=misses,
                      audit_sites=audit_sites, figures={p.name: sha(p) for p in dest.glob("*.png")}))
        print(f"Checked {evaluated_sections} method sections and {checked_references} reference samples.")


if __name__ == "__main__":
    main()
