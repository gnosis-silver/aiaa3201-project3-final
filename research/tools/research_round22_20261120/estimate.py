"""Locally estimate coverage and two layer colors from RGB-D and optional clicks."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class Layers:
    coverage: np.ndarray
    front: np.ndarray
    back: np.ndarray


def inverse_depth_fraction(depth, near, far):
    return (1. / depth - 1. / far) / (1. / near - 1. / far)


def smooth_color(rgb, weight, sigma, fallback):
    num = cv2.GaussianBlur(rgb * weight[..., None], (0, 0), sigma)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma)
    return np.where((mass > .0001)[..., None], num / np.maximum(mass[..., None], .0001), fallback)


def estimate(rgb, depth, labels, near, far, use_color=True):
    prior = np.clip(inverse_depth_fraction(depth, near, far), 0., 1.)
    # Single near-depth spikes with no strong adjacent support usually belong to the far layer.
    sides = np.float32([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    votes = cv2.filter2D(np.float32(prior > .32), -1, sides, borderType=cv2.BORDER_REFLECT)
    bad_spike = (prior > .72) & (votes == 0)
    prior[bad_spike] = cv2.medianBlur(prior, 3)[bad_spike]
    prior[labels == 1] = 1.
    prior[labels == -1] = 0.

    back_weight = np.clip((.21 - prior) / .18, 0., 1.) ** 3
    back_weight[labels == -1] = 1.
    back_weight[labels == 1] = 0.
    trustworthy = back_weight >= .30
    fallback = rgb
    if trustworthy.any():
        nearest = distance_transform_edt(~trustworthy, return_distances=False, return_indices=True)
        fallback = rgb[tuple(nearest)]
    background = smooth_color(rgb, back_weight, 1.20, fallback)

    neighbors = cv2.dilate(prior, np.ones((3, 3), np.uint8))
    front_rgb = np.clip(background + (rgb - background) / np.maximum(prior[..., None], .32), 0., 1.)
    front_weight = np.clip((prior - .30) / .52, 0., 1.) ** 2
    front_weight[labels == 1] = 4.
    front_weight[labels == -1] = 0.
    front = smooth_color(front_rgb, front_weight, 3.8, background)
    front[labels == 1] = rgb[labels == 1]

    coverage = prior.copy()
    if use_color:
        direction = front - background
        contrast2 = np.sum(direction * direction, axis=-1)
        offset = rgb - background
        projection = np.sum(offset * direction, axis=-1) / np.maximum(contrast2, 1.e-6)
        projection = np.clip(projection, 0., 1.)
        residual2 = np.sum((offset - projection[..., None] * direction) ** 2, axis=-1)
        reliable = contrast2 / (contrast2 + .11 ** 2) / (1. + residual2 / .075 ** 2)
        depth_support = np.clip((neighbors - .115) / .30, 0., 1.)
        coverage += (.75 * reliable * depth_support) * (projection - prior)
    coverage[coverage < .04] = 0.
    coverage[labels == 1] = 1.
    coverage[labels == -1] = 0.

    # Preserve observed texture when the far layer is well supported. The contribution
    # of the local fill increases as the foreground covers more of the pixel.
    visible = 1. - coverage
    unmixed = np.clip((rgb - coverage[..., None] * front) / np.maximum(visible[..., None], .10), 0., 1.)
    blend = np.clip((visible - .14) / .56, 0., 1.)[..., None]
    back = blend * unmixed + (1. - blend) * background
    return Layers(coverage, front, back)
