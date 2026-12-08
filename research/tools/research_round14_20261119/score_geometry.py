"""Second-view scores for clearance and collision evidence."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import cv2
import numpy as np


base_path = Path(__file__).resolve().parents[1] / "research_round12_20261119/geometry.py"
base_spec = spec_from_file_location("round14_base_geometry", base_path)
base_geometry = module_from_spec(base_spec)
sys.modules[base_spec.name] = base_geometry
base_spec.loader.exec_module(base_geometry)
footprint = base_geometry.footprint


def measured_points(view, depth):
    """Back-project valid first returns once per source observation."""
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    camera_points = np.column_stack(((u-view.cx)*z/view.fx, (v-view.cy)*z/view.fy, z))
    return view.center + camera_points @ view.rotation


def reprojected_depth(points, view):
    """Nearest projected first return per destination pixel, leaving holes empty."""
    with np.errstate(divide="ignore", invalid="ignore"):
        uv, z = view.project(points)
    valid = ((z > 0) & (uv[:, 0] >= -.5) & (uv[:, 0] < view.width-.5) &
             (uv[:, 1] >= -.5) & (uv[:, 1] < view.height-.5))
    u, v = np.floor(uv[valid]+.5).astype(np.intp).T
    depth = np.full((view.height, view.width), np.inf)
    np.minimum.at(depth, (v, u), z[valid])
    return depth


def prediction_scores(source_view, depth, query, candidate, projected_depth,
                      margin=0.02, splat_radius=3):
    source = footprint(source_view, query)
    local = np.asarray(depth[source.region], dtype=np.float64)
    blockers = source.inside & np.isfinite(local) & (local > 0) & (local < source.enter - margin)
    target = footprint(candidate, query)
    if not source.fully_visible or not target.fully_visible or not target.inside.any():
        raise ValueError("Both views must cover the full query box")
    mask = np.zeros(target.inside.shape, dtype=np.uint8)
    released_mask = np.zeros(target.inside.shape, dtype=np.uint8)
    source_occluded_rays = int(blockers.sum())
    if blockers.any():
        yy, xx = np.nonzero(blockers)
        x0, y0 = source.region[1].start, source.region[0].start
        u, v, z = xx + x0, yy + y0, local[blockers]
        ray = np.stack(((u-source_view.cx)/source_view.fx,
                        (v-source_view.cy)/source_view.fy,
                        np.ones_like(z)), axis=1)
        points = source_view.center + ray @ source_view.rotation * z[:, None]
        uv, candidate_z = candidate.project(points)
        x1, y1 = target.region[1].start, target.region[0].start
        cx = np.rint(uv[:, 0]).astype(np.int64) - x1
        cy = np.rint(uv[:, 1]).astype(np.int64) - y1
        valid = ((cx >= 0) & (cy >= 0) & (cx < target.inside.shape[1]) &
                 (cy < target.inside.shape[0]) & (candidate_z > 0))
        clipped_x = np.clip(cx, 0, target.inside.shape[1]-1)
        clipped_y = np.clip(cy, 0, target.inside.shape[0]-1)
        valid &= target.inside[clipped_y, clipped_x]
        valid &= candidate_z < target.enter[clipped_y, clipped_x] - margin
        mask[cy[valid], cx[valid]] = 1
        same_view = (np.array_equal(source_view.center, candidate.center) and
                     np.array_equal(source_view.rotation, candidate.rotation) and
                     (source_view.fx, source_view.fy, source_view.cx, source_view.cy) ==
                     (candidate.fx, candidate.fy, candidate.cx, candidate.cy))
        if not same_view:
            query_front = source_view.center + ray @ source_view.rotation * source.enter[blockers][:, None]
            front_uv, front_z = candidate.project(query_front)
            front_cx = np.rint(front_uv[:, 0]).astype(np.int64) - x1
            front_cy = np.rint(front_uv[:, 1]).astype(np.int64) - y1
            front_valid = ((front_cx >= 0) & (front_cy >= 0) &
                           (front_cx < target.inside.shape[1]) & (front_cy < target.inside.shape[0]) &
                           (front_z > 0))
            front_clipped_x = np.clip(front_cx, 0, target.inside.shape[1]-1)
            front_clipped_y = np.clip(front_cy, 0, target.inside.shape[0]-1)
            front_valid &= target.inside[front_clipped_y, front_clipped_x]
            released_mask[front_cy[front_valid], front_cx[front_valid]] = 1
    if splat_radius:
        kernel_size = 2*splat_radius + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.dilate(mask, kernel)
        released_mask = cv2.dilate(released_mask, kernel)
    blocked = (mask > 0) & target.inside
    open_rays = target.inside & ~blocked
    released_rays = (released_mask > 0) & open_rays
    target_rays = int(target.inside.sum())
    edge_neighborhood = cv2.dilate(mask, np.ones((2*splat_radius+1, 2*splat_radius+1), dtype=np.uint8)) > 0
    edge_open = open_rays & edge_neighborhood
    projected = projected_depth[target.region]
    through_support = open_rays & np.isfinite(projected) & (projected > target.leave+margin)
    return dict(
        open_fraction=float(open_rays.sum()/target_rays),
        through_support_fraction=float(through_support.sum()/target_rays),
        released_fraction=float(released_rays.sum()/target_rays),
        released_edge_fraction=float(edge_open.sum()/target_rays),
        target_rays=target_rays,
        projected_through_rays=int(through_support.sum()),
        predicted_blocked=int(blocked.sum()),
        source_occluded_rays=source_occluded_rays,
        released_query_rays=int(released_rays.sum()),
        boundary_adjacent_open=int(edge_open.sum()),
    )


def source_valid_fraction(depth, source_view, query):
    area = footprint(source_view, query)
    local = np.asarray(depth[area.region], dtype=np.float64)
    valid = area.inside & np.isfinite(local) & (local > 0)
    rays = int(area.inside.sum())
    return float(valid.sum()/rays) if rays else 0.0


def supported_evidence(depth, view, query, tolerance=0.02):
    area = footprint(view, query)
    local = np.asarray(depth[area.region], dtype=np.float64)
    valid = area.inside & np.isfinite(local) & (local > 0)
    hit = valid & (local > area.enter+tolerance) & (local < area.leave-tolerance)
    clear = valid & (local > area.leave+tolerance)
    hit_block = (hit[:-1, :-1] & hit[1:, :-1] & hit[:-1, 1:] & hit[1:, 1:]).any()
    if hit_block:
        state = "hit"
    elif area.fully_visible and area.inside.any() and int(clear.sum()) == int(area.inside.sum()):
        state = "clear"
    else:
        state = "unknown"
    return dict(
        state=state,
        rays=int(area.inside.sum()),
        valid_rays=int(valid.sum()),
        hit_pixels=int(hit.sum()),
        clear_pixels=int(clear.sum()),
        hit_block_2x2=bool(hit_block),
    )
