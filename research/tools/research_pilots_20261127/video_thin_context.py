"""Check whether the rendered rod and paint can be separated by RGB motion."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "research_round18_20261120"))
from video_thin_scene import render


SEARCH_RADIUS = 48
MIN_RELATIVE_SHIFT = 3
WALL_BOX = (130, 18, 214, 38)


def match_shift(target, neighbor, box):
    x0, y0, x1, y1 = box
    assert x0 >= SEARCH_RADIUS and x1 + SEARCH_RADIUS <= target.shape[1]
    template = target[y0:y1, x0:x1]
    search = neighbor[y0:y1, x0 - SEARCH_RADIUS:x1 + SEARCH_RADIUS]
    score = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)[0]
    return int(np.argmax(score)) - SEARCH_RADIUS


def motion_probe(layouts, cfg):
    rows = []
    example = None
    anchor = cfg["anchor_slot"]
    for case, evidence in layouts:
        rod, paint = render(case, cfg)
        for rgb, key in ((rod, "rgb_sha256"), (paint, "matched_rgb_sha256")):
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            assert digest == evidence[key], (case["layout"], key)
        np.testing.assert_array_equal(rod[anchor], paint[anchor])
        strip = case["switch"]
        half_width = int(np.ceil(case["strip_width_px"][strip] / 2 + 4))
        center = int(round(case["centers_px"][strip]))
        box = (center - half_width, 92, center + half_width + 1, 132)
        for kind, frames, depth in (("rod", rod, case["near_m"]), ("paint", paint, case["wall_m"])):
            for slot in (0, cfg["frames"] - 1):
                target, neighbor = frames[anchor], frames[slot]
                wall_shift = match_shift(target, neighbor, WALL_BOX)
                strip_shift = match_shift(target, neighbor, box)
                measured = strip_shift - wall_shift
                travel_px_m = cfg["focal_px"] * (case["travel_m"][slot] - case["travel_m"][anchor])
                reference = -travel_px_m * (1 / depth - 1 / case["wall_m"])
                rows.append(dict(layout=case["layout"], kind=kind, target=anchor, neighbor=slot,
                                 width_px=case["strip_width_px"][strip], wall_dx=wall_shift, strip_dx=strip_shift,
                                 relative_dx=measured, reference_relative_dx=reference,
                                 detected_foreground=int(abs(measured) >= MIN_RELATIVE_SHIFT)))
        if example is None:
            example = ((rod[anchor], rod[-1], paint[-1]), box, (0, rows[-3]["strip_dx"], rows[-1]["strip_dx"]))
    return rows, example


def depth_contrasts(run):
    """Compare both normalized scores and the same numerator using one span."""
    with (run / "matched-context.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(r["layout"], int(r["size"]), r["kind"]): r for r in csv.DictReader(stream)}
    contrasts = []
    with np.load(run / "profiles.npz", allow_pickle=False) as pack:
        for (layout, size, label), rod in rows.items():
            if label != "rod":
                continue
            paint = rows[layout, size, "paint"]
            prefix = f"{layout}__{size}__"
            slots = pack[prefix + "slots"].tolist()
            span = pack[prefix + "scales"][0, slots.index(int(rod["frame"]))]
            paint_span = pack[prefix + "matched_scale"].item()
            rod_lift = float(rod["median_center_pct"])
            paint_lift = float(paint["median_center_pct"])
            contrasts.append(dict(layout=layout, size=size, rod_lift_pct=rod_lift, paint_lift_pct=paint_lift,
                                  each_span_difference_pct=rod_lift - paint_lift,
                                  common_span_difference_pct=rod_lift - paint_lift * paint_span / span))
    return contrasts


def draw(path, example, motion, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(12.2, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.1, 1))
    frames, (x0, y0, x1, y1), shifts = example
    labels = ("Identical target · frame 15", "Rod sequence · frame 31", "Paint sequence · frame 31")
    for i, (im, label, shift) in enumerate(zip(frames, labels, shifts, strict=True)):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(im)
        ax.add_patch(Rectangle((x0 + shift, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffe382", lw=1.8))
        ax.set_title(label)
        ax.axis("off")
    depth_ax = fig.add_subplot(grid[1, :2])
    depth_ax.axhline(0, color="#8c949c", linewidth=.8)
    for size, color in ((280, "#597692"), (518, "#0f8a77")):
        subset = [row for row in contrasts if row["size"] == size]
        depth_ax.plot([r["layout"][-2:] for r in subset], [r["each_span_difference_pct"] for r in subset],
                      color=color, marker="o", label=f"{size} px input")
    depth_ax.set(title="VDA depth lift when the stripe is a rod versus paint", xlabel="Rendered layout",
                 ylabel="Difference (% of inverse-depth span)")
    depth_ax.legend(frameon=False, loc="lower right")
    motion_ax = fig.add_subplot(grid[1, 2])
    max_shift = max(abs(r["reference_relative_dx"]) for r in motion) + 1
    motion_ax.plot([0, max_shift], [0, max_shift], lw=.8, color="#8c949c")
    for kind, color, marker in (("rod", "#0f8a77", "o"), ("paint", "#bd7746", "x")):
        subset = [r for r in motion if r["kind"] == kind]
        motion_ax.scatter([abs(r["reference_relative_dx"]) for r in subset],
                          [abs(r["relative_dx"]) for r in subset], color=color, marker=marker, label=kind)
    motion_ax.axhline(MIN_RELATIVE_SHIFT, ls=":", color="#8c949c", lw=1)
    motion_ax.set(title="Relative motion in RGB", xlabel="Reference gap (px)", ylabel="Measured gap (px)",
                  xlim=(-1, max_shift), ylim=(-1, max_shift))
    motion_ax.legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("video_thin_spec.json"))
    args = parser.parse_args()
    cfg = json.loads(args.spec.read_text(encoding="utf-8"))["video-thin"]
    meta = json.loads((args.run / "inputs.json").read_text(encoding="utf-8"))
    rows, example = motion_probe(zip(meta["layouts"], meta["evidence"], strict=True), cfg)
    contrasts = depth_contrasts(args.run)
    inputs = (args.spec, Path(__file__), args.run / "run.json", args.run / "inputs.json",
              args.run / "matched-context.csv", args.run / "profiles.npz")
    result = dict(input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  search_radius_px=SEARCH_RADIUS, wall_box_xyxy=WALL_BOX, detect_at_relative_shift_px=MIN_RELATIVE_SHIFT,
                  endpoint_scores=len(rows), depth_contrasts=contrasts)
    for kind in ("rod", "paint"):
        subset = [r for r in rows if r["kind"] == kind]
        gaps = [abs(r["relative_dx"]) for r in subset]
        errors = [abs(r["relative_dx"] - r["reference_relative_dx"]) for r in subset]
        result[kind] = dict(count=len(subset), detected=sum(r["detected_foreground"] for r in subset),
                            relative_gap_px=[min(gaps), max(gaps)], median_error_px=float(np.median(errors)),
                            maximum_error_px=max(errors))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "motion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(args.output / "matched-target-motion.png", example, rows, contrasts)
    print(json.dumps({k: result[k] for k in ("rod", "paint")}, indent=2))


if __name__ == "__main__":
    main()
