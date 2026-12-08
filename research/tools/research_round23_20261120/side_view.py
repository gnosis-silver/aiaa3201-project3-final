"""Observe a rectified side camera and reproject its far-layer colors."""
from dataclasses import dataclass

import cv2
import numpy as np

from research_round22_20261120.estimate import inverse_depth_fraction
from research_round22_20261120.scenes import noisy_depth, optics


@dataclass(frozen=True)
class SideGeometry:
    scene: object
    near_shift: float

    @property
    def grid(self):
        return self.scene.grid

    def occupancy(self, dx, dy):
        return self.scene.occupancy(dx + self.near_shift, dy)


@dataclass(frozen=True)
class Fusion:
    back: np.ndarray
    weight: np.ndarray


def sensor(scene, disparity, hidden):
    """The same side sensor records either the near layer or the far layer per subpixel."""
    near = scene.occupancy(2 * disparity, 0.)
    back = scene.background(disparity, 0., hidden)
    front = scene.foreground(2 * disparity, 0.)
    color = np.where(near[..., None], front, back)
    newly_visible = ~near & scene.occupancy(disparity, 0.)
    return color, newly_visible, scene.grid.average(near) == 0


def side_observation(scene, sensor_rgb, newly_visible, background, disparity):
    """Construct the two same-information controls before sensor averaging."""
    grid = scene.grid
    retained = background[grid.index(disparity, 0.)]
    inputs = {
        'side': sensor_rgb,
        'withheld': np.where(newly_visible[..., None], retained, sensor_rgb),
        'resample_same': retained,
    }
    return {key: grid.average(image).astype(np.float32) for key, image in inputs.items()}


def read_depth(scene, disparity, condition, seed, central_depth):
    return (noisy_depth(SideGeometry(scene, 2 * disparity), condition, seed)
            if disparity else central_depth)


def far_confidence(depth):
    ratio = inverse_depth_fraction(depth, optics.NEAR, optics.FAR)
    return np.clip((.25 - ratio) / .20, 0., 1.)


def stencil(width, disparity):
    x = np.arange(width, dtype=np.float64) - disparity
    floor = np.floor(x).astype(int)
    return (floor.clip(0, width - 1), (floor + 1).clip(0, width - 1),
            (x - floor).astype(np.float32), (x >= 0) & (x <= width - 1))


def warp(image, confidence, disparity):
    left, right, fraction, inside = stencil(image.shape[1], disparity)
    w_left = (1. - fraction) * confidence[:, left]
    w_right = fraction * confidence[:, right]
    mass = w_left + w_right
    color = w_left[..., None] * image[:, left] + w_right[..., None] * image[:, right]
    return color / np.maximum(mass[..., None], 1.e-8), mass * inside


def fuse(side, confidence, layers, disparity):
    color, support = warp(side, confidence, disparity)
    gate = np.clip((layers.coverage - .12) / (.50 - .12), 0., 1.)
    weight = support * gate
    return Fusion(layers.back + weight[..., None] * (color - layers.back), weight)


def mono_confidence(coverage, disparity):
    left, right, fraction, inside = stencil(coverage.shape[1], -2 * disparity)
    shifted = (1. - fraction) * coverage[:, left] + fraction * coverage[:, right]
    return np.clip((.25 - shifted) / .20, 0., 1.) * inside


def register(center_rgb, center_alpha, side_rgb, confidence, nominal):
    """Fit one horizontal translation using a fixed, mutually visible support."""
    shifts = nominal + np.linspace(-1.5, 1.5, 61)
    h, w = center_alpha.shape
    eligible = np.zeros_like(center_alpha, dtype=bool)
    eligible[4:h-4, 7:w-7] = True
    eligible &= (center_alpha < .08) & (cv2.dilate(center_alpha, np.ones((3, 3), np.uint8)) < .28)
    for shift in shifts:
        j0, j1, t, inside = stencil(w, shift)
        # Use only source samples with high depth confidence at every candidate shift.
        support = confidence[:, j0] * (1. - t) + confidence[:, j1] * t
        eligible &= (support >= .75) & inside
    y, x = np.nonzero(eligible)
    if len(y) < 40:
        return nominal, int(len(y)), False
    rgb = center_rgb[y, x]
    cost = []
    for shift in shifts:
        left, right, frac, _ = stencil(w, shift)
        u = frac[x, None]
        predicted = side_rgb[y, left[x]] * (1. - u) + side_rgb[y, right[x]] * u
        residual = np.abs(rgb - predicted)
        cost.append(float(np.mean(np.where(residual < .025, .5 * residual**2, .025 * (residual - .0125)))))
    index = int(np.argmin(cost))
    return float(shifts[index]), int(len(y)), True
