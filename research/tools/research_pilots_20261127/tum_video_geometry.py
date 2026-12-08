"""Track locally supported TUM pixels through the calibrated RGB camera poses."""

import sys

from pilot_io import TOOLS

import cv2
import numpy as np

sys.path.append(str(TOOLS / "research_round28_20261120"))
from camera_math import backproject, bilinear, in_camera, in_reference, inside, project


def continuous(depth, cfg):
    lo, hi = cfg["sensor_range_m"]
    valid = (lo <= depth) & (depth <= hi)
    width = cfg["support_window_px"]
    kernel = np.ones((width, width), dtype=np.uint8)
    local = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    span = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
    return local & (span <= np.maximum(cfg["support_absolute_span_m"], cfg["support_relative_span"] * depth))


def screen_projection(points, k, width, height, margin):
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > .05)
    coords = np.full((len(points), 2), np.nan)
    coords[valid] = project(points[valid], k)
    valid &= inside(coords, width, height, margin)
    return coords, valid


def grid_points(support, stride):
    start = stride // 2
    y, x = np.nonzero(support[start::stride, start::stride])
    return np.column_stack((start + x * stride, start + y * stride))


def world_points(frame, coords, depth, k, cameras, positions):
    z = depth[frame][coords[:, 1], coords[:, 0]].astype(np.float64)
    return z, in_reference(backproject(coords, z, k), cameras[frame], positions[frame])


def partition_at_first(points, k, cameras, positions, shape, cfg):
    cell, margin = cfg["checker_cell_px"], cfg["checker_margin_px"]
    uv, present = screen_projection(in_camera(points, cameras[0], positions[0]), k, shape[1], shape[0], margin)
    ids = np.flatnonzero(present)
    coords = uv[ids]
    intra = np.mod(coords, cell)
    interior = ((intra >= margin) & (intra < cell - margin)).all(axis=1)
    tag = np.full(len(uv), -1, dtype=np.int8)
    tag[ids[interior]] = np.floor(coords[interior] / cell).sum(axis=1).astype(np.int64) % 2
    return tag


def prepare_points(depth, support, k, rotation, positions, cfg):
    anchors, candidates = [], {}
    prefix = cfg["prefix_frames"]
    for frame in range(len(depth)):
        fitting = frame < prefix
        stride = cfg["fit_stride"] if fitting else cfg["track_stride"]
        uv = grid_points(support[frame], stride)
        z, world = world_points(frame, uv, depth, k, rotation, positions)
        partition = partition_at_first(world, k, rotation, positions, depth.shape[1:], cfg)
        choice = partition == (0 if fitting else 1)
        if fitting:
            anchor = np.column_stack((np.full(int(choice.sum()), frame, dtype=int), uv[choice], z[choice]))
            anchors.append(anchor)
        else:
            candidates[frame] = (uv[choice], z[choice], world[choice])
    return np.concatenate(anchors), candidates


def geometry_match(points, first, last, sensor, support, k, cameras, centers, cfg):
    first_uv, first_z, world = points
    h, w = sensor.shape[1:]
    there = in_camera(world, cameras[last], centers[last])
    uv, eligible = screen_projection(there, k, w, h, 2.)
    mapped = np.flatnonzero(eligible)
    floor = np.floor(uv[mapped]).astype(np.int64)
    x, y = floor.T
    ok = support[last]
    supported = ok[y, x] & ok[y, x + 1] & ok[y + 1, x] & ok[y + 1, x + 1]
    candidates = mapped[supported]
    observed_z = bilinear(sensor[last], uv[candidates])
    pose_z = there[candidates, 2]

    observed_xyz = backproject(uv[candidates], observed_z, k)
    seen_world = in_reference(observed_xyz, cameras[last], centers[last])
    back = in_camera(seen_world, cameras[first], centers[first])
    back_uv, geo_valid = screen_projection(back, k, w, h, 1.)
    pixel_distance = np.linalg.norm(back_uv - first_uv[candidates], axis=1)
    depth_tol = cfg["pair_depth_absolute_tolerance_m"]
    relative = cfg["pair_depth_relative_tolerance"]
    use = (geo_valid & (pixel_distance <= cfg["backprojection_tolerance_px"])
           & (np.abs(observed_z - pose_z) <= np.maximum(depth_tol, relative * pose_z))
           & (np.abs(back[:, 2] - first_z[candidates]) <= np.maximum(depth_tol, relative * first_z[candidates])))
    joint = candidates[use]
    data = dict(first_uv=first_uv[joint].astype(np.int16), last_uv=uv[joint], first_z=first_z[joint], pose_z=pose_z[use],
                sensor_z=observed_z[use], back_error=pixel_distance[use])
    return data, dict(seed_points=len(first_z), projected_inside=len(mapped), target_continuous=len(candidates), checked_points=len(joint))
