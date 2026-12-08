"""Project TUM depth onto the native target grid without reading target depth."""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_round28_20261120"))
from camera_math import bilinear, in_camera, in_reference, project


def depth_m(sensor):
    return sensor.astype(np.float64) / 5000.


def valid(values, limits):
    return np.isfinite(values) & (values >= limits[0]) & (values <= limits[1])


def sample_grid(cfg):
    top, bottom, left, right = cfg["crop_yx"]
    stride = cfg["lattice_step"]
    xs, ys = np.meshgrid(np.arange(left + stride // 2, right, stride), np.arange(top + stride // 2, bottom, stride))
    return np.column_stack((xs.ravel(), ys.ravel())).astype(np.int16)


def native_rays(shape, camera, distortion):
    y, x = np.indices(shape, dtype=np.float64)
    pixels = np.column_stack((x.ravel(), y.ravel())).reshape(-1, 1, 2)
    stop = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
    xy = cv2.undistortPointsIter(pixels, camera, distortion, None, None, stop).reshape(*shape, 2)
    return np.concatenate((xy, np.ones((*shape, 1))), axis=-1)


def native_uv(points, camera, distortion):
    if not np.any(distortion):
        return project(points, camera)
    x, y = (points[:, :2] / points[:, 2, None]).T
    k1, k2, t1, t2, k3 = distortion
    radius = x * x + y * y
    radial = 1 + radius * (k1 + radius * (k2 + radius * k3))
    xd = x * radial + 2 * t1 * x * y + t2 * (radius + 2 * x * x)
    yd = y * radial + t1 * (radius + 2 * y * y) + 2 * t2 * x * y
    return np.column_stack((camera[0, 0] * xd + camera[0, 2], camera[1, 1] * yd + camera[1, 2]))


def frontmost(source, rays, rotation, position, target_rotation, target_position, camera, distortion, cfg):
    raw = depth_m(source)
    use = valid(raw, cfg["zbuffer_sensor_range_m"])
    world = in_reference(rays[use] * raw[use, None], rotation, position)
    there = in_camera(world, target_rotation, target_position)
    there = there[there[:, 2] > 0.05]
    uv = native_uv(there, camera, distortion)
    h, w = source.shape
    inside = (uv[:, 0] >= -.5) & (uv[:, 0] < w - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < h - .5)
    x, y = np.floor(uv[inside] + .5).astype(np.intp).T
    buffer = np.full(h * w, np.inf)
    np.minimum.at(buffer, y * w + x, there[inside, 2])
    return np.where(valid(buffer, cfg["sensor_range_m"]), buffer, 0).reshape(source.shape)


def agreement(a, b, cfg):
    threshold = np.maximum(cfg["agreement_m"], cfg["agreement_relative"] * np.minimum(a, b))
    return (a > 0) & (b > 0) & (abs(a - b) <= threshold)


def source_support(world, reading, rotation, position, camera, distortion, cfg):
    local = in_camera(world, rotation, position)
    mask = np.zeros(len(world), dtype=bool)
    index = np.flatnonzero(local[:, 2] > .05)
    uv = native_uv(local[index], camera, distortion)
    h, w = reading.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    uv, index = uv[inside], index[inside]
    x, y = np.floor(uv).astype(np.intp).T
    raw = depth_m(reading)
    corners = raw[y[:, None] + (0, 0, 1, 1), x[:, None] + (0, 1, 0, 1)]
    minimum = corners.min(axis=1)
    span = corners.max(axis=1) - minimum
    consistent = valid(corners, cfg["sensor_range_m"]).all(axis=1)
    consistent &= span <= np.maximum(cfg["source_patch_span_m"], cfg["source_patch_span_relative"] * minimum)
    mask[index] = consistent & agreement(local[index, 2], bilinear(raw, uv), cfg)
    return mask


def candidates(sources, positions, rotations, camera, distortion, rays, uv, cfg):
    """Four source depths, target pose first, and the two pair-visibility flags."""
    x, y = uv.T
    maps = [frontmost(sensor, rays, rotation, pos, rotations[0], positions[0], camera, distortion, cfg)[y, x]
            for sensor, rotation, pos in zip(sources, rotations[1:], positions[1:], strict=True)]
    # Work from the same stored float32 depths used by the scoring replay.
    projected = np.stack(maps, axis=1).astype(np.float32)
    visibility = np.zeros((len(uv), 2), dtype=bool)
    for pair in range(2):
        left, right = (p.astype(float) for p in projected[:, 2 * pair:2 * pair + 2].T)
        consistent = agreement(left, right, cfg)
        z = (left[consistent] + right[consistent]) / 2
        world = in_reference(rays[y[consistent], x[consistent]] * z[:, None], rotations[0], positions[0])
        ok = np.ones(len(world), dtype=bool)
        for k in (2 * pair, 2 * pair + 1):
            ok &= source_support(world, sources[k], rotations[k + 1], positions[k + 1], camera, distortion, cfg)
        visibility[consistent, pair] = ok
    raw_copy = depth_m(sources[0][y, x])
    return projected, visibility, np.where(valid(raw_copy, cfg["sensor_range_m"]), raw_copy, 0).astype(np.float32)


def regions(target, uv, cfg):
    """Target-only masks for scoring groups. No reconstruction uses these."""
    depth = depth_m(target)
    present = valid(depth, cfg["sensor_range_m"])
    edge = np.zeros(target.shape, dtype=bool)
    for a, b, a_ok, b_ok, first, next_ in (
        (depth[:, :-1], depth[:, 1:], present[:, :-1], present[:, 1:], edge[:, :-1], edge[:, 1:]),
        (depth[:-1, :], depth[1:, :], present[:-1, :], present[1:, :], edge[:-1, :], edge[1:, :]),
    ):
        lower = np.minimum(a, b)
        found = a_ok & b_ok & (abs(a - b) >= np.maximum(cfg["depth_edge_step_m"], cfg["depth_edge_step_relative"] * lower))
        first |= found
        next_ |= found
    radius = cfg["hole_rim_radius_px"]
    patch = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    edge_radius = cfg["depth_edge_radius_px"]
    edge_patch = np.ones((2 * edge_radius + 1, 2 * edge_radius + 1), np.uint8)
    x, y = uv.T
    return np.stack((cv2.dilate(edge.astype(np.uint8), edge_patch)[y, x],
                     cv2.dilate((target == 0).astype(np.uint8), patch)[y, x],
                     cv2.dilate(present.astype(np.uint8), patch)[y, x]), axis=1).astype(bool)
