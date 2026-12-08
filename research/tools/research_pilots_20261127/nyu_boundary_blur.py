"""Hold RGB, focus and changed depth area fixed while testing four boundary failures."""

from pathlib import Path
import sys

from nyu_boundary_audit import BOUNDARY_SPEC, interval
from pilot_io import TOOLS, dev_core, document, run
from protocol import OLD

import cv2
import numpy as np

from application_render import render


MODEL = OLD / "models/application_continued_002.json"
VARIANTS = ("edge_eroded", "thin_foreground_missing", "edge_expanded", "false_foreground_on_print")
LABELS = ("Edge shifted inward", "Thin object missing", "Edge shifted outward", "Print mistaken for foreground")


def make_scene(index, cfg, rng):
    height, width = cfg["image_height"], cfg["image_width"]
    near, far = cfg["near_m"], cfg["far_m"]
    band_width = cfg["widths_px"][index % len(cfg["widths_px"])]
    period = width // 4
    y, x = np.indices((height, width))
    foreground, background = rng.uniform(.18, .81, (2, 3)).astype(np.float32)
    phase = rng.uniform(-np.pi, np.pi, 3)
    wave = np.sin(2 * np.pi * x / (period / 3) + phase[0])
    rib = np.sin(2 * np.pi * (x / (period / 12) + y / 19) + phase[1])
    stripe = np.cos(2 * np.pi * y / rng.choice((9, 14, 21)) + phase[2])
    back_texture = rng.uniform(.055, .19) * (.58 * wave + .42 * rib)
    front_texture = rng.uniform(.02, .095) * (.7 * stripe + .3 * wave)
    front = np.clip(foreground + front_texture[..., None], 0, 1).astype(np.float32)
    back = np.clip(background + back_texture[..., None], 0, 1).astype(np.float32)
    broad = x < period
    rod = (x >= 2 * period - band_width) & (x < 2 * period)
    printed = (x >= 3 * period) & (x < 3 * period + band_width)
    inside = (x >= period - band_width) & broad
    outside = (x >= period) & (x < period + band_width)
    back[printed] = front[printed]
    foreground_mask = broad | rod
    point = (period // 2, height // 2)
    masks = dict(zip(VARIANTS, (inside, rod, outside, printed), strict=True))
    if index % 2:
        point = (width - 1 - point[0], point[1])
        foreground_mask, front, back = (np.ascontiguousarray(value[:, ::-1]) for value in (foreground_mask, front, back))
        masks = {key: np.ascontiguousarray(value[:, ::-1]) for key, value in masks.items()}
    depth = np.where(foreground_mask, near, far).astype(np.float32)
    rgb = np.where(foreground_mask[..., None], front, back)
    assert depth[point[1], point[0]] == near
    return band_width, rgb, front, back, foreground_mask, depth, masks, point


def evaluate_scene(index, case, cfg, app):
    band_width, rgb, front, back, foreground, depth, masks, point = case
    focus_m = cfg["near_m"]
    border = 3 * max(cfg["blur_sigma_px"])
    crop = np.zeros_like(depth, dtype=bool)
    crop[border:-border, border:-border] = True
    rows, samples = [], {}
    for sigma in cfg["blur_sigma_px"]:
        optical = np.where(foreground[..., None], front, cv2.GaussianBlur(back, (0, 0), sigma))
        correct = render(rgb, depth, focus_m, sigma, app, point)
        correct_error = np.abs(correct - optical).mean(axis=2)
        for method, mask in masks.items():
            altered = np.where(mask, np.where(depth == focus_m, cfg["far_m"], focus_m), depth).astype(np.float32)
            result = render(rgb, altered, focus_m, sigma, app, point)
            change = np.abs(result - correct).mean(axis=2)
            rgb_error = np.abs(result - optical).mean(axis=2)
            local = crop & cv2.dilate(mask.astype(np.uint8), np.ones((1, 2 * border + 1), np.uint8)).astype(bool)
            same_card = (altered < cfg["card_m"]) != (depth < cfg["card_m"])
            assert np.array_equal(same_card, mask)
            assert int((mask & crop).sum()) == band_width * (depth.shape[0] - 2 * border)
            base = float(correct_error[local].mean(dtype=np.float64))
            modified = float(rgb_error[local].mean(dtype=np.float64))
            rows.append(dict(layout=index, sigma=sigma, width=band_width, case=method, pixels=int(crop.sum()),
                             changed_pixels=int((mask & crop).sum()), local_pixels=int(local.sum()),
                             depth_absrel=float((np.abs(altered[crop] - depth[crop]) / depth[crop]).mean(dtype=np.float64)),
                             card_wrong=int((same_card & crop).sum()),
                             correct_depth_optical_mae=base, modified_depth_optical_mae=modified,
                             optical_mae_change_local=modified - base,
                             optical_mae_change_full=float((rgb_error[crop] - correct_error[crop]).mean(dtype=np.float64)),
                             renderer_change_local=float(change[local].mean(dtype=np.float64)),
                             renderer_change_outside_depth_edit=float(change[crop & ~mask].sum(dtype=np.float64) / max(change[crop].sum(dtype=np.float64), 1e-10))))
            if index == 13 and sigma == max(cfg["blur_sigma_px"]):
                samples.update({f"rgb_{method}": result, f"mask_{method}": mask, f"change_{method}": change, f"local_{method}": local})
        if samples and sigma == max(cfg["blur_sigma_px"]):
            samples |= dict(rgb=rgb, correct=correct, optical=optical, crop=crop, depth=depth)
    return rows, samples


def aggregate(ledger, cfg):
    output = {}
    fields = ("depth_absrel", "correct_depth_optical_mae", "modified_depth_optical_mae", "optical_mae_change_local",
              "optical_mae_change_full", "renderer_change_local", "renderer_change_outside_depth_edit")
    for sigma in cfg["blur_sigma_px"]:
        groups = {method: [row for row in ledger if row["sigma"] == sigma and row["case"] == method] for method in VARIANTS}
        items = {name: {key: np.array([r[key] for r in group]) for key in fields} for name, group in groups.items()}
        assert all([r["layout"] for r in group] == list(range(cfg["layout_count"])) for group in groups.values())
        for primary, control in ((VARIANTS[1], VARIANTS[0]), (VARIANTS[3], VARIANTS[2])):
            assert np.array_equal(items[primary]["depth_absrel"], items[control]["depth_absrel"])
            assert all(p["changed_pixels"] == c["changed_pixels"] and p["card_wrong"] == c["card_wrong"] for p, c in
                       zip(groups[primary], groups[control], strict=True))
        stats = {m: {key: interval(values, cfg) for key, values in item.items()} for m, item in items.items()}
        paired = {}
        for label, pre, control in (("thin_minus_inward", VARIANTS[1], VARIANTS[0]), ("print_minus_outward", VARIANTS[3], VARIANTS[2])):
            paired[label] = {key: interval(items[pre][key] - items[control][key], cfg) for key in
                             ("optical_mae_change_local", "optical_mae_change_full", "renderer_change_local")}
        output[f"{sigma:g}"] = dict(methods=stats, paired=paired)
    return output


def figure(path, data, stats, cfg):
    import matplotlib.pyplot as plt

    sigma = max(cfg["blur_sigma_px"])
    fig = plt.figure(figsize=(12, 7.6), layout="constrained")
    grid = fig.add_gridspec(3, 4, height_ratios=(1.2, 1.15, 1.1))
    for i, (key, title) in enumerate((("rgb", "Same RGB input"), ("optical", "Gaussian-aperture reference"), ("correct", "Existing blur with correct depth"))):
        axis = fig.add_subplot(grid[0, i])
        axis.imshow(data[key]); axis.axis("off"); axis.set_title(title, fontsize=9)
    axis = fig.add_subplot(grid[0, 3]); axis.axis("off")
    axis.text(.04, .72, "Thin foreground and printed stripe\nuse similar central-view colors.\n\nThe edit pairs have identical\npixel counts and AbsRel.", fontsize=10, va="center")
    for i, (method, label) in enumerate(zip(VARIANTS, LABELS, strict=True)):
        axis = fig.add_subplot(grid[1, i])
        axis.imshow(data[f"rgb_{method}"])
        x = np.flatnonzero(data[f"mask_{method}"].any(axis=0))
        axis.axvline(x[0] - .5, color="#f5a740", lw=.7, alpha=.85)
        axis.axvline(x[-1] + .5, color="#f5a740", lw=.7, alpha=.85)
        axis.axis("off"); axis.set_title(label, fontsize=9)
    axis = fig.add_subplot(grid[2, :])
    effects = [stats[f"{sigma:g}"]["methods"][name]["optical_mae_change_local"] for name in VARIANTS]
    means = np.asarray([item["mean"] for item in effects]); bounds = np.asarray([item["CI95"] for item in effects]).T
    axis.set(xlabel="Added local color MAE against optical reference (percentage points of RGB range)",
             yticks=range(len(VARIANTS)), yticklabels=LABELS)
    axis.axvline(0, lw=.8, color="#777"); axis.grid(axis="x", alpha=.2); axis.invert_yaxis()
    axis.errorbar(100 * means, range(len(means)), xerr=100 * np.abs(bounds - means), fmt="o", color="#1e7785", capsize=3)
    fig.savefig(path, dpi=156)
    plt.close(fig)


def main():
    with run("nyu-boundary-blur", Path(__file__), [MODEL], [Path(sys.modules[name].__file__) for name in
             ("application_render", "protocol", "nyu_boundary_audit")], BOUNDARY_SPEC) as (folder, cfg):
        assert cfg["near_m"] < cfg["card_m"] < cfg["far_m"]
        app = document(MODEL)["config"]
        rng = np.random.default_rng(cfg["scene_seed"])
        ledger, selected = [], {}
        for index in range(cfg["layout_count"]):
            rows, examples = evaluate_scene(index, make_scene(index, cfg, rng), cfg, app)
            ledger.extend(rows)
            selected.update(examples)
        scores = aggregate(ledger, cfg)
        dev_core.csvout(folder / "blur-ledger.csv", ledger)
        np.savez_compressed(folder / "blur-example.npz", **selected)
        figure(folder / "blur-boundary-impact.png", selected, scores, cfg)
        dev_core.dump(folder / "result.json", dict(layouts=cfg["layout_count"], effects=scores, example_layout=13,
                      scope="Procedural opaque layers, Gaussian pupil at the foreground focus. The reference has the true far texture "
                            "behind the foreground. The same observed RGB, focus, and renderer are used across depth perturbations. "
                            "Each within-pair depth edit has the same cardinality and AbsRel. Synthetic sensitivity evidence."))


if __name__ == "__main__":
    main()
