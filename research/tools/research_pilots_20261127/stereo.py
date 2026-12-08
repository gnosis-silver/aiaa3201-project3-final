"""Audit real-view support and correct versus incorrect stereo coverage."""
from pathlib import Path
import subprocess
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, run
from stereo_experiment import CACHE, DATASET, family, load_scene

import os
TEAM = Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4]))
sys.path[:0] = [str(TEAM / "src"), str(TOOLS / "part3")]
from aiaa3201_depth.part1_stereo import build_matcher
from stereo_pilots import consistency, usable

PADDING = {"none": None, "constant_zero": cv2.BORDER_CONSTANT, "reflect101": cv2.BORDER_REFLECT_101}
GROUPS = ("outside_right", "inside_mask0", "inside_mask128", "inside_nonoccluded")


def match(left, right, calib, treatment):
    matcher, parameters = build_matcher("sgbm", calib)
    border = PADDING[treatment]
    pad = 0 if border is None else parameters["numDisparities"] + parameters["blockSize"] // 2
    if pad:
        left, right = [cv2.copyMakeBorder(image, 0, 0, pad, 0, border, value=0)
                       for image in (left, right)]
    disparity = matcher.compute(left, right)[:, pad:].astype(np.float32) / 16
    return disparity, parameters


def view_support(gt, mask):
    assert gt.shape == mask.shape and set(np.unique(mask)) <= {0, 128, 255}
    truth = np.isfinite(gt) & (gt > 0)
    x = np.arange(gt.shape[1]) - gt
    in_bounds = (x >= 0) & (x <= gt.shape[1] - 1)
    groups = {
        "outside_right": truth & ~in_bounds,
        "inside_mask0": truth & in_bounds & (mask == 0),
        "inside_mask128": truth & in_bounds & (mask == 128),
        "inside_nonoccluded": truth & in_bounds & (mask == 255),
    }
    assert np.array_equal(sum(groups.values()), truth)
    return truth, groups


def compare(scene, label, mode, pred, base, gt, regions, truth, calib, threshold):
    valid = truth & usable(pred, calib)
    original = truth & usable(base, calib)
    error = abs(pred - gt)
    original_error = abs(base - gt)
    rows = []
    for region, mask in regions.items():
        if not mask.any():
            continue
        n = int(mask.sum())
        kept, base_kept = valid & mask, original & mask
        both = kept & base_kept
        added, removed = kept & ~base_kept, base_kept & ~kept
        assert np.array_equal(both | added, kept) and np.array_equal(both | removed, base_kept)
        good = kept & (error <= threshold)
        base_good = base_kept & (original_error <= threshold)
        rows.append(dict(
            scene=scene, family=family(scene), padding=label, filter=mode, region=region,
            reference=n, predicted=int(kept.sum()), baseline_predicted=int(base_kept.sum()),
            coverage=float(kept.sum() / n), valid_mae=float(error[kept].mean()) if kept.any() else None,
            correct=int(good.sum()), baseline_correct=int(base_good.sum()),
            good_added_on_new_support=int((good & added).sum()),
            gained_good=int((good & ~base_good).sum()), lost_good=int((base_good & ~good).sum()),
            both=int(both.sum()), added=int(added.sum()), lost=int(removed.sum()),
            added_mae=float(error[added].mean()) if added.any() else None,
            common_mae=float(error[both].mean()) if both.any() else None,
            old_common_mae=float(original_error[both].mean()) if both.any() else None,
        ))
    return rows


def plot(folder, examples, strip_rows):
    palette = ["#252a2f", "#d5783f", "#875caa", "#6886b4", "#56aa8e"]
    categories = ("Available / no GT", "Outside right view", "Inside, mask 0", "Inside, mask 128",
                  "Inside, non-occluded")
    fig, axes = plt.subplots(len(examples), 3, figsize=(12.8, 7.4), constrained_layout=True)
    for row, (scene, (rgb, gt, groups, outputs, calib, width)) in enumerate(examples.items()):
        base, padded = outputs["none"]["matcher"], outputs["reflect101"]["matcher"]
        status = np.zeros(gt.shape, np.uint8)
        absent = ~usable(base, calib)
        for index, group in enumerate(groups.values(), 1):
            status[group & absent] = index
        new = usable(padded, calib) & np.isfinite(gt) & (gt > 0) & absent
        relief = np.zeros(gt.shape, np.uint8)
        relief[new & (abs(padded - gt) > 1)] = 1
        relief[new & (abs(padded - gt) <= 1)] = 2
        axes[row, 0].imshow(rgb)
        axes[row, 1].imshow(status, cmap=ListedColormap(palette), vmin=0, vmax=4, interpolation="nearest")
        axes[row, 2].imshow(relief, cmap=ListedColormap(["#252a2f", "#df784b", "#69c1a5"]), vmin=0, vmax=2,
                            interpolation="nearest")
        for ax in axes[row]:
            ax.axvline(width - .5, color="white", lw=.9, ls="--")
            ax.axis("off")
        for ax, label in zip(axes[row], ("RGB", "Missing baseline predictions", "Reflect padding, newly valid"), strict=True):
            ax.set_title(f"{scene} · {label}", fontsize=10)
    axes[-1, 1].legend(handles=[Patch(color=c, label=n) for c, n in zip(palette[1:], categories[1:], strict=True)],
                       bbox_to_anchor=(.5, -.01), loc="upper center", fontsize=8, ncol=2, frameon=False)
    axes[-1, 2].legend(handles=[Patch(color="#df784b", label="Disparity error > 1 px"),
                               Patch(color="#69c1a5", label="Disparity error ≤ 1 px")],
                       bbox_to_anchor=(.5, -.01), loc="upper center", fontsize=8, frameon=False)
    fig.savefig(folder / "stereo-coverage.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    labels = [r["scene"] for r in strip_rows]
    x = np.arange(len(labels))
    ax.bar(x, [r["added"] for r in strip_rows], color="#9ca8ab", label="Newly valid, any error")
    ax.bar(x, [r["good_added_on_new_support"] for r in strip_rows], color="#238568", label="Newly valid, within 1 px")
    ax.set(xticks=x, xticklabels=labels, ylabel="GT-valid pixels", title="What reflect padding adds in the left search strip")
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(frameon=False)
    fig.savefig(folder / "stereo-left-strip.png", dpi=140)
    plt.close(fig)


def main():
    scenes = sorted(p.stem for p in CACHE.glob("*.npz"))
    inputs = []
    for scene in scenes:
        inputs.extend(DATASET / "data" / scene / name for name in ("im0.png", "im1.png", "calib.txt"))
        inputs.extend(DATASET / "gt" / scene / name for name in ("disp0GT.pfm", "mask0nocc.png"))
        inputs.append(CACHE / f"{scene}.npz")
    sources = (Path(sys.modules["aiaa3201_depth.part1_stereo"].__file__),
               Path(sys.modules["aiaa3201_depth.common"].__file__))
    # The teammate checkout lives outside this project. Its exact files are hashed
    # separately in the result, and no files in the checkout are written.
    with run("stereo", Path(__file__), inputs, (TOOLS / "part3/stereo_pilots.py",)) as (folder, spec):
        assert len(scenes) == 15
        source_before = {path.name: dev_core.legacy.sha(path) for path in sources}
        commit = subprocess.check_output(["git", "-C", str(TEAM), "rev-parse", "HEAD"], text=True).strip()
        rows, missing, examples, repeats = [], [], {}, []
        for scene in scenes:
            left, right, cached, _, cached_trusted, gt, calib = load_scene(scene)
            mask = cv2.imread(str(DATASET / "gt" / scene / "mask0nocc.png"), cv2.IMREAD_GRAYSCALE)
            truth, groups = view_support(gt, mask)
            gray = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (left, right)]
            outputs = {}
            for padding in spec["padding"]:
                forward, params = match(*gray, calib, padding)
                reverse, _ = match(gray[1][:, ::-1].copy(), gray[0][:, ::-1].copy(), calib, padding)
                lr, _, right_ok = consistency(forward, reverse[:, ::-1].copy(), *gray, calib)
                passes = usable(forward, calib) & right_ok & (lr <= spec["explicit_lr_threshold_px"])
                outputs[padding] = {"matcher": forward, "lr": np.where(passes, forward, -1)}
                if padding == "none":
                    repeats.append(dict(scene=scene, raw_exact=bool(np.array_equal(forward, cached)),
                                        lr_mask_exact=bool(np.array_equal(passes, cached_trusted))))
            width = params["numDisparities"]
            left_strip = np.broadcast_to(np.arange(gt.shape[1]) < width, gt.shape)
            regions = {"all": truth, "left_strip": truth & left_strip,
                       **{f"strip_{name}": values & left_strip for name, values in groups.items()}}
            base = outputs["none"]["matcher"]
            holes = truth & left_strip & ~usable(base, calib)
            records = {name: int((mask_value & holes).sum()) for name, mask_value in groups.items()}
            assert sum(records.values()) == holes.sum()
            missing.append(dict(scene=scene, strip_width=width, valid_gt=int(regions["left_strip"].sum()),
                                missing=int(holes.sum()), **records))
            for padding, predictions in outputs.items():
                for mode, estimate in predictions.items():
                    rows.extend(compare(scene, padding, mode, estimate, base, gt, regions, truth, calib,
                                        spec["correctness_threshold_px"]))
            if scene in spec["illustrations"]:
                examples[scene] = (left, gt, groups, outputs, calib, width)
            print(f"stereo {scene}: left width {width}, missing {int(holes.sum())}", flush=True)
        assert source_before == {path.name: dev_core.legacy.sha(path) for path in sources}
        assert all(row["raw_exact"] and row["lr_mask_exact"] for row in repeats), repeats
        dev_core.csvout(folder / "per-scene.csv", rows)
        dev_core.csvout(folder / "left-missing.csv", missing)
        strip = [r for r in rows if r["region"] == "left_strip" and r["padding"] == "reflect101" and r["filter"] == "matcher"]
        plot(folder, examples, strip)
        summaries = []
        for padding in spec["padding"]:
            for mode in ("matcher", "lr"):
                for region in ("all", "left_strip", *[f"strip_{name}" for name in GROUPS]):
                    selection = [row for row in rows if row["padding"] == padding
                                 and row["filter"] == mode and row["region"] == region]
                    if not selection:
                        continue
                    result = {key: sum(r[key] for r in selection) for key in (
                        "reference", "predicted", "correct", "both", "added", "lost",
                        "gained_good", "lost_good", "good_added_on_new_support",
                    )}
                    result["coverage_scene_mean"] = float(np.mean([r["coverage"] for r in selection]))
                    values = [r["valid_mae"] for r in selection if r["valid_mae"] is not None]
                    result["mae_scene_mean"] = float(np.mean(values)) if values else None
                    summaries.append(dict(padding=padding, filter=mode, region=region, **result))
        dev_core.dump(folder / "result.json", {
            "scenes": scenes, "team_matcher_commit": commit, "team_matcher_source_sha256": source_before,
            "reproduced_project_cache": repeats, "GT_mask_codes": [0, 128, 255],
            "left_strip_missing": {key: sum(r[key] for r in missing) for key in ("missing", *GROUPS)},
            "summary": summaries,
            "scope": "Independent reproduction of the project cache, not a claim about the exact run submitted by the teammate.",
        })


if __name__ == "__main__":
    main()
