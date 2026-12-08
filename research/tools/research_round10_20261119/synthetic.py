"""Render paired first-surface observations and check continuous box overlap."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"research_20261118"))
from protocol import array_digest, dev_core
from geometry import Box, Camera, evidence, footprint, overlap_volume

CAMERA = Camera(265., 265., 159.5, 119.5, 320, 240)
QUERY = Box((-.32, -.23, 2.), (.32, .23, 2.50))
CENTRAL = Box((-.07, -.08, 2.17), (.07, .10, 2.35))
CORNER = Box((.26, -.225, 2.18), (.35, -.145, 2.38))
PARTIAL = Box((-.47, -.34, 1.34), (-.075, .30, 1.40))
FRONT = Box((-.36, -.28, 1.24), (.36, .28, 1.30))
HIDDEN = Box((-.15, -.14, 2.10), (.15, .14, 2.35))
SUBPIXEL = Box.centered(CAMERA.at_depth(175.5, 115.5, 2.225), (.002, .002, .0004))
SCENES = {
    "visible_clear": (),
    "center_collision": (("occupancy", CENTRAL),),
    "corner_collision": (("occupancy", CORNER),),
    "partial_occlusion": (("occluder", PARTIAL),),
    "occluded_corner_collision": (("occluder", PARTIAL), ("occupancy", CORNER)),
    "hidden_clear": (("occluder", FRONT),),
    "hidden_collision": (("occluder", FRONT), ("occupancy", HIDDEN)),
    "subpixel_collision": (("occupancy", SUBPIXEL),),
}
EXPECTED = {
    "visible_clear": (False, "clear", "clear"),
    "center_collision": (True, "hit", "hit"),
    "corner_collision": (True, "clear", "hit"),
    "partial_occlusion": (False, "clear", "unknown"),
    "occluded_corner_collision": (True, "clear", "hit"),
    "hidden_clear": (False, "unknown", "unknown"),
    "hidden_collision": (True, "unknown", "unknown"),
    "subpixel_collision": (True, "clear", "clear"),
}
COLORS = {"occupancy": (194, 73, 43), "occluder": (51, 72, 87)}


def first_face(box, directions):
    """Intersect the six finite faces for rendering, independent of the slab routine."""
    best = np.full(directions.shape[:2], np.inf)
    for axis in range(3):
        for wall in (box.low[axis], box.high[axis]):
            direction = directions[..., axis]
            t = np.divide(wall, direction, out=np.zeros_like(direction), where=direction != 0.)
            ok = t > 0.
            for other in set(range(3)) - {axis}:
                coordinate = t*directions[..., other]
                ok &= (coordinate >= box.low[other]) & (coordinate <= box.high[other])
            best = np.minimum(best, np.where(ok, t, np.inf))
    return best


def render(obstacles):
    y, x = np.indices((CAMERA.height, CAMERA.width))
    direction = np.stack(((x-CAMERA.cx)/CAMERA.fx, (y-CAMERA.cy)/CAMERA.fy, np.ones_like(x)), axis=-1)
    depth = np.full(x.shape, 3.6)
    pattern = ((x//20+y//20) % 2)*9
    rgb = np.stack((239-pattern, 242-pattern, 240-pattern), axis=-1).astype(np.uint8)
    for name, solid in obstacles:
        face = first_face(solid, direction)
        visible = face < depth
        rgb[visible] = np.asarray(COLORS[name], dtype=np.uint8) + (pattern[visible, None]//2).astype(np.uint8)
        depth[visible] = face[visible]
    return rgb, depth


def illustration(path, results):
    examples = ("corner_collision", "hidden_clear", "hidden_collision")
    titles = ("Corner collision", "Occluded / empty", "Occluded / occupied")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), layout="constrained", height_ratios=(1.2, 1.))
    for col, (name, title) in enumerate(zip(examples, titles, strict=True)):
        rgb, _, _, obstacles, _ = results[name]
        image = axes[0,col]
        image.imshow(rgb)
        projected = cv2.convexHull(CAMERA.project(QUERY.corners).astype(np.float32)).reshape(-1,2)
        projected = np.vstack([projected, projected[0]])
        image.plot(*projected.T, color="#058172", linewidth=1.9)
        image.scatter(*CAMERA.project(QUERY.center), color="#fff7ce", edgecolor="#222222", s=26, zorder=4)
        image.set_title(title, color="#172e39", loc="left", fontsize=12, fontweight="bold")
        image.set_axis_off()

        plan = axes[1,col]
        for kind, solid in (("query", QUERY), *obstacles):
            x, _, z = solid.low
            w, _, d = np.subtract(solid.high, solid.low)
            color = "#058172" if kind == "query" else np.array(COLORS[kind])/255.
            patch = Rectangle((x, z), w, d, facecolor="none" if kind == "query" else color,
                              edgecolor=color, linewidth=1.6, linestyle="--" if kind == "query" else "-")
            plan.add_patch(patch)
        for sign in (-1., 1.):
            plan.plot([0., sign*.37], [0., 2.31], color="#9aabae", linestyle=":", linewidth=.85, zorder=0)
        plan.scatter(0., 0., color="#24373f", marker="^", s=23)
        plan.set(xlim=(-.54,.54), ylim=(2.65,-.12), xlabel="Horizontal position (m)", xticks=[-.5,0,.5], yticks=[0,1,2])
        if col == 0:
            plan.set_ylabel("Depth from camera (m)")
        for side in ("top", "right"):
            plan.spines[side].set_visible(False)
        plan.grid(axis="y", alpha=.22)
    legend = [Line2D([0],[0], color="#058172", linestyle="--", label="Requested box"),
              Line2D([0],[0], color=np.array(COLORS["occupancy"])/255., lw=5, label="Obstacle"),
              Line2D([0],[0], color=np.array(COLORS["occluder"])/255., lw=5, label="Front occluder")]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def evaluate(out):
    results, table = {}, []
    rays = footprint(CAMERA, QUERY)
    for label, solids in SCENES.items():
        rgb, depth = render(solids)
        volume = sum(overlap_volume(QUERY, box) for _, box in solids)
        stats, _, _ = evidence(depth, rays)
        assert (volume > 0., stats["center"], stats["state"]) == EXPECTED[label], (label, volume, stats)
        table.append(dict(case=label, exact_collision=volume > 0., overlap_m3=volume,
                          rgb_sha256=array_digest(rgb), depth_sha256=array_digest(depth), **stats))
        results[label] = (rgb, depth, stats, solids, volume)
    for first, second in (("hidden_clear", "hidden_collision"), ("visible_clear", "subpixel_collision")):
        assert all(np.array_equal(a, b) for a,b in zip(results[first][:2], results[second][:2], strict=True))
        assert results[first][4] == 0. < results[second][4]
    dev_core.csvout(out/"cases.csv", table)
    dev_core.dump(out/"scene_geometry.json", dict(camera=asdict(CAMERA), query=asdict(QUERY),
                  scenes={name: [dict(kind=kind, **asdict(box)) for kind,box in solids] for name,solids in SCENES.items()}))
    np.savez_compressed(out/"observations.npz", **{f"{scene}_{name}": values[k] for scene, values in results.items()
                        for k,name in enumerate(("rgb", "depth"))})
    illustration(out/"controlled_cases.png", results)
    return dict(cases=len(table), camera=asdict(CAMERA), identical_occluded_observations=True,
                identical_subpixel_observations=True, geometry_checked=True)
