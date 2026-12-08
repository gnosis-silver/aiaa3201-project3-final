"""Estimate depths from metric poses and corresponding image points."""
from dataclasses import dataclass

import numpy as np

from camera_math import in_camera, project, rays

GATES = (2., 4., 8., 16.)
MAIN_GATE = 4.
REPROJECTION_LIMIT = 1.5
MINIMUM = 8


@dataclass(frozen=True)
class Triangulation:
    first_z: np.ndarray
    second_z: np.ndarray
    parallax: np.ndarray
    reprojection: np.ndarray

    def accepted(self, threshold):
        return (self.parallax >= threshold) & (self.reprojection <= REPROJECTION_LIMIT)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def triangulate(uv0, uv1, k, rotation, center):
    count = len(uv0)
    missing = np.full(count, np.nan)
    residual = np.full(count, np.inf)
    if np.linalg.norm(center) < 1.e-9:
        return Triangulation(missing, missing.copy(), np.zeros(count), residual)
    first = unit(rays(uv0, k))
    second = unit(rays(uv1, k)) @ rotation.T
    cosine = np.sum(first * second, axis=1)
    length0 = first @ center
    length1 = second @ center
    cross = 1. - cosine * cosine
    denominator = np.maximum(cross, 1.e-12)
    along0 = (length0 - cosine * length1) / denominator
    along1 = (cosine * length0 - length1) / denominator
    epipolar_tangent = first * length0[:, None] - center
    tangent_norm = np.linalg.norm(epipolar_tangent, axis=1)
    sine = np.sum(epipolar_tangent * second, axis=1) / np.maximum(tangent_norm, 1.e-12)
    parallax = np.sqrt(k[0, 0] * k[1, 1]) * np.arctan2(sine, cosine)
    parallax[tangent_norm < 1.e-9] = 0.
    midpoint = .5 * (first * along0[:, None] + center + second * along1[:, None])
    in_second = in_camera(midpoint, rotation, center)
    valid = ((cross > 1.e-12) & (along0 > 0.) & (along1 > 0.) &
             (midpoint[:, 2] > 0.) & (in_second[:, 2] > 0.))
    if valid.any():
        first_residual = np.linalg.norm(project(midpoint[valid], k) - uv0[valid], axis=1)
        second_residual = np.linalg.norm(project(in_second[valid], k) - uv1[valid], axis=1)
        residual[valid] = np.maximum(first_residual, second_residual)
    return Triangulation(np.where(valid, midpoint[:, 2], np.nan),
                         np.where(valid, in_second[:, 2], np.nan), parallax, residual)
