"""Pixel-center evidence for a camera-aligned box at a given final pose."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

HIT = "hit"
CLEAR = "clear"
UNKNOWN = "unknown"
STATES = (HIT, CLEAR, UNKNOWN)


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, points):
        points = np.asarray(points, dtype=float)
        return points[..., :2] / points[..., 2:] * (self.fx, self.fy) + (self.cx, self.cy)

    def at_depth(self, u, v, z):
        return (u-self.cx)*z/self.fx, (v-self.cy)*z/self.fy, z


@dataclass(frozen=True)
class Box:
    low: tuple[float, float, float]
    high: tuple[float, float, float]

    def __post_init__(self):
        if self.low[2] <= 0 or any(a >= b for a,b in zip(self.low, self.high, strict=True)):
            raise ValueError("box must have positive extent in front of the camera")

    @classmethod
    def centered(cls, center, size):
        center = np.asarray(center, dtype=float)
        half = 0.5*np.asarray(size, dtype=float)
        return cls(tuple(center-half), tuple(center+half))

    @property
    def center(self):
        return (np.asarray(self.low)+self.high)/2.

    @property
    def corners(self):
        return list(product(*zip(self.low, self.high, strict=True)))


@dataclass(frozen=True)
class Footprint:
    region: tuple[slice, slice]
    enter: np.ndarray
    leave: np.ndarray
    inside: np.ndarray
    fully_visible: bool
    center: tuple[int, int]


def slab(direction, low, high):
    parallel = direction == 0.
    safe = np.where(parallel, 1., direction)
    first, last = low/safe, high/safe
    through = low <= 0 <= high
    return (np.where(parallel, -np.inf if through else np.inf, np.minimum(first, last)),
            np.where(parallel, np.inf if through else -np.inf, np.maximum(first, last)))


def footprint(camera, box, crop=None):
    bounds = camera.project(box.corners)
    u0, v0 = bounds.min(axis=0)
    u1, v1 = bounds.max(axis=0)
    ymin, ymax, xmin, xmax = crop or (0, camera.height, 0, camera.width)
    fully_visible = xmin-.5 <= u0 <= u1 <= xmax-.5 and ymin-.5 <= v0 <= v1 <= ymax-.5
    x0, x1 = max(xmin, int(np.ceil(u0))), min(xmax, int(np.floor(u1))+1)
    y0, y1 = max(ymin, int(np.ceil(v0))), min(ymax, int(np.floor(v1))+1)
    region = slice(y0, max(y0, y1)), slice(x0, max(x0, x1))
    v, u = np.ogrid[region]
    x_in, x_out = slab((u-camera.cx)/camera.fx, box.low[0], box.high[0])
    y_in, y_out = slab((v-camera.cy)/camera.fy, box.low[1], box.high[1])
    enter = np.maximum(np.maximum(x_in, y_in), box.low[2])
    leave = np.minimum(np.minimum(x_out, y_out), box.high[2])
    u_c, v_c = np.floor(camera.project(box.center)+0.5).astype(int)
    return Footprint(region, enter, leave, enter <= leave, bool(fully_visible), (v_c-y0, u_c-x0))


def evidence(depth, area, tolerance=0.0, sensor_support=False):
    values = depth[area.region]
    valid = area.inside & np.isfinite(values) & (values >= .001) & (values <= 10.)
    inside = valid & (values > area.enter + tolerance) & (values < area.leave - tolerance)
    through = valid & (values > area.leave + tolerance)
    screened = valid & (values < area.enter - tolerance)
    near_boundary = valid & ~(inside | through | screened)
    n = int(np.count_nonzero(area.inside))
    hits, clear = int(np.count_nonzero(inside)), int(np.count_nonzero(through))
    block = bool(np.any(inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]))
    has_hit = block if sensor_support else hits > 0
    if has_hit:
        state = HIT
    elif n > 0 and area.fully_visible and clear == n:
        state = CLEAR
    else:
        state = UNKNOWN
    cy, cx = area.center
    center = UNKNOWN
    if 0 <= cy < inside.shape[0] and 0 <= cx < inside.shape[1]:
        if inside[cy,cx]:
            center = HIT
        elif through[cy,cx]:
            center = CLEAR
    stats = dict(state=state, center=center, rays=n, hit_pixels=hits, clear_pixels=clear,
                 blocked_pixels=int(np.count_nonzero(screened)), boundary_pixels=int(np.count_nonzero(near_boundary)),
                 invalid_pixels=int(np.count_nonzero(area.inside & ~valid)), hit_block_2x2=block)
    return stats, inside, through


def overlap_volume(a, b):
    lengths = np.minimum(a.high, b.high)-np.maximum(a.low, b.low)
    return float(np.maximum(lengths, 0.).prod())
