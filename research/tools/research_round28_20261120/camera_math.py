"""Pinhole geometry using row vectors and camera-to-reference rotations."""
import numpy as np


def pixels(width, height):
    y, x = np.indices((height, width), dtype=np.float64)
    return np.stack((x, y), axis=-1)


def rays(uv, intrinsic):
    homogeneous = np.concatenate((uv, np.ones((*uv.shape[:-1], 1))), axis=-1)
    return homogeneous @ np.linalg.inv(intrinsic).T


def project(points, intrinsic):
    image = points @ intrinsic.T
    return image[..., :2] / image[..., 2:]


def backproject(uv, depth, intrinsic):
    return rays(uv, intrinsic) * depth[..., None]


def in_camera(points, rotation, center):
    return (points - center) @ rotation


def in_reference(points, rotation, center):
    return points @ rotation.T + center


def bilinear(image, uv):
    x, y = uv.T
    ix, iy = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    assert np.all((ix >= 0) & (ix + 1 < image.shape[1]) & (iy >= 0) & (iy + 1 < image.shape[0]))
    fx, fy = x - ix, y - iy
    top = (1. - fx) * image[iy, ix] + fx * image[iy, ix + 1]
    bottom = (1. - fx) * image[iy + 1, ix] + fx * image[iy + 1, ix + 1]
    return (1. - fy) * top + fy * bottom


def inside(uv, width, height, margin):
    x, y = uv.T
    return (x >= margin) & (y >= margin) & (x < width - margin) & (y < height - margin)
