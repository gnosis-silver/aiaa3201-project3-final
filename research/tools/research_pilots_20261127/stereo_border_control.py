"""Isolate the fixed disparity-width constraint using the original SGBM matcher."""

from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import build_matcher, consistency, match, usable
from stereo_border_support import (BANDS, BORDER_SPEC, DATASET, MOBILE, TEAM, collapse, parse_middlebury_calibration,
                                   score)
import matplotlib.pyplot as plt


SPEC = Path(__file__).with_name("stereo_border_control_spec.json")
BASE = ROOT / "outputs/part3/research-pilots-20261127"


def variable_range(left, right, calib, width, step):
    matcher, settings = build_matcher("sgbm", calib)
    assert width == settings["numDisparities"] and width % step == 0
    found = np.full((left.shape[0], width), -1, np.float32)
    for d in range(step, width, step):
        matcher.setNumDisparities(d)
        values = np.float32(matcher.compute(left, right)[:, d:d + step]) / 16
        found[:, d:d + step] = values
    return found


def inputs_for(scene):
    name = scene["scene"]
    if scene["cohort"] == "trainQ":
        path = DATASET / "data" / name
    else:
        path = MOBILE / name
    return [path / name for name in ("im0.png", "im1.png", "calib.txt")]


def image_pair(scene, cfg):
    left, right, camera = inputs_for(scene)
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in (left, right)]
    calib = parse_middlebury_calibration(camera)
    h, w = scene["image_hw"]
    if scene["cohort"] == "mobile":
        images = [cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) for image in images]
        scale = cfg["mobile_scale"]
        calib = dict(calib, width=w, height=h, ndisp=int(np.ceil(calib["ndisp"] / scale)), doffs=calib["doffs"] / scale)
    a, b = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    assert a.shape == b.shape == (h, w)
    return a, b, calib


def compare_plot(folder, before, control):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
    options = [("reflect", "Reflect SGBM", "#b96345"), ("reflect_full", "Reflect + full footprint", "#726186"),
               ("variable_sgbm", "Column-dependent SGBM", "#218173"), ("paths_partial", "Partial real windows", "#386c95")]
    rows = {(r["cohort"], r["method"], r["band"]): r for r in [*before, *control] if r["filter"] == "lr"}
    for ax, q, ttl in zip(axes, ("trainQ", "mobile"), ("Middlebury trainQ", "Middlebury 2021"), strict=True):
        for key, lab, color in options:
            outside, visible = [rows[q, key, b] for b in ("outside", "visible")]
            ax.scatter(100 * outside["coverage"], 100 * visible["recall"], s=56, color=color, label=lab)
        ax.set(title=ttl, xlabel="Estimated at true out-of-view points (%)", ylabel="Shared points recovered within 1 px (%)")
        ax.grid(alpha=.23)
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.savefig(folder / "same-matcher.png", dpi=146)
    plt.close(fig)


def main():
    options = document(SPEC)["stereo-border-control"]
    previous = BASE / f"stereo-border-{options['comparison_attempt']:03d}"
    source = document(previous / "result.json")
    prior_run = previous / "run.json"
    inputs = [BORDER_SPEC, prior_run, previous / "result.json"]
    for r in source["scenes"]:
        inputs.extend([previous / r["output"], *inputs_for(r)])
    helpers = [Path(sys.modules[name].__file__) for name in ("stereo_border_support", "stereo", "stereo_pilots")]
    with run("stereo-border-control", Path(__file__), inputs, helpers, SPEC) as (folder, control):
        cfg = document(BORDER_SPEC)["stereo-border"]
        recorded = document(prior_run)
        each = document(folder / "run.json")["input_sha256"]
        assert recorded["status"] == "completed"
        for mapping in (recorded["input_sha256"], recorded["output_sha256"]):
            assert all(value == each[name] for name, value in mapping.items() if name in each)
        team_files = [Path(sys.modules[n].__file__) for n in ("aiaa3201_depth.part1_stereo", "aiaa3201_depth.common")]
        assert source["team_source_sha256"] == {path.name: dev_core.legacy.sha(path) for path in team_files}
        rows, eligibility = [], []
        for scene in source["scenes"]:
            a, b, calib = image_pair(scene, cfg)
            width = scene["left_width"]
            assert a.shape[1] >= 2 * width
            forward = variable_range(a, b, calib, width, control["range_step"])
            reversed_depth, _ = match(b[:, ::-1].copy(), a[:, ::-1].copy(), calib, "none")
            reverse = reversed_depth[:, ::-1].copy()
            # The reverse check on this strip always samples x' <= x < width.
            lr, _, good = consistency(forward, reverse[:, :width].copy(), a[:, :width], b[:, :width], calib)
            active = good & (lr <= cfg["left_right_threshold_px"])
            checked = np.where(active, forward, -1)
            with np.load(previous / scene["output"], allow_pickle=False) as past:
                gt = past["reference"]
                bands = {band: past[band] for band in BANDS}
                reflect = past["reflect_lr"]
            x = np.arange(width)
            upper = control["range_step"] * (x // control["range_step"]) - 1
            predicted = usable(forward, calib)
            assert ((forward >= 0) & (forward <= upper))[predicted].all()
            limit = bands["visible"] & (gt <= upper)
            full = active & (x - forward >= cfg["window"] // 2)
            y = np.arange(a.shape[0])[:, None]
            full &= (y >= cfg["window"] // 2) & (y < a.shape[0] - cfg["window"] // 2)
            tol = cfg["correctness_threshold_px"]
            correct = bands["visible"] & usable(checked, calib) & (abs(checked - gt) <= tol)
            base_correct = bands["visible"] & usable(reflect, calib) & (abs(reflect - gt) <= tol)
            comparable = {key: scene[key] for key in ("cohort", "scene", "family")}
            eligibility.append(dict(**comparable, visible=int(bands["visible"].sum()),
                                    exact_range=int(limit.sum()), recovered=int(correct.sum()),
                                    recovered_eligible=int((correct & limit).sum()),
                                    reflect_correct_eligible=int((base_correct & limit).sum()),
                                    reflect_retained=int((base_correct & correct).sum()),
                                    new_correct=int((correct & ~base_correct).sum())))
            full_forward = (x - forward >= cfg["window"] // 2) & predicted
            full_forward &= (y >= cfg["window"] // 2) & (y < a.shape[0] - cfg["window"] // 2)
            methods = {"variable_sgbm": (forward, checked, None),
                       "variable_full": (np.where(full_forward, forward, -1), np.where(full, forward, -1), None)}
            new, _ = score(gt, bands, methods, (), calib, cfg, comparable)
            rows.extend(new)
            np.savez_compressed(folder / scene["output"], raw=forward, lr=checked, full=np.where(full, forward, -1))
            print(f"{scene['cohort']} {scene['scene']}: shorter range recovered {int(correct.sum()):,}", flush=True)
        summary = collapse(rows, ("cohort", "method", "filter", "band"))
        compare_plot(folder, source["summary"], summary)
        dev_core.csvout(folder / "per-scene.csv", rows)
        dev_core.csvout(folder / "range-eligibility.csv", eligibility)
        groups = {key: {col: sum(r[col] for r in eligibility if r["cohort"] == key)
                        for col in ("visible", "exact_range", "recovered", "recovered_eligible",
                                    "reflect_correct_eligible", "reflect_retained", "new_correct")}
                  for key in ("trainQ", "mobile")}
        dev_core.dump(folder / "result.json", dict(summary=summary, eligibility=groups, added_after_initial_comparison=True,
                      original_images=True, geometry_scope="Disparities 0 to d-1 in each 16-column band, with the standard 3-way SGBM and no external padding."))


if __name__ == "__main__":
    main()
