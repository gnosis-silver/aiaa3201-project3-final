"""The frozen pupil renderer with a linear transport for edits to the far layer."""
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.sparse import csr_matrix

from .side_view import stencil


def offset_pairs(pupil, scales, subsample):
    samples = (np.arange(subsample, dtype=np.float64) + .5) / subsample - .5
    local = np.asarray(list(product(samples, repeat=2)))
    near = np.floor(local + pupil[:, None, :] * scales[0] + .5).astype(int)
    far = np.floor(local + pupil[:, None, :] * scales[1] + .5).astype(int)
    combined = np.concatenate((near, far), axis=2).reshape(-1, 4)
    keys, count = np.unique(combined, axis=0, return_counts=True)
    return zip(keys, count / len(combined))


def transport(layers, pupil, scales, subsample):
    """Map far RGB pixels to output pixels with exactly the frozen pupil weights."""
    height, width = layers.coverage.shape
    yy, xx = np.indices((height, width))
    near_rgb = np.zeros((*yy.shape, 3), dtype=np.float64)
    near_alpha = np.zeros(yy.shape, dtype=np.float64)
    back_weights = defaultdict(lambda: np.zeros_like(yy, dtype=np.float64))
    for (nf_x, nf_y, bf_x, bf_y), weight in offset_pairs(pupil, scales, subsample):
        near_index = ((yy + nf_y).clip(0, height - 1), (xx + nf_x).clip(0, width - 1))
        a = layers.coverage[near_index] * weight
        near_rgb += a[..., None] * layers.front[near_index]
        near_alpha += a
        back_weights[(bf_x, bf_y)] += weight - a
    destinations = np.arange(height * width, dtype=np.int32)
    sources, weights = [], []
    for (bx, by), weight in back_weights.items():
        sources.append(((yy + by).clip(0, height - 1) * width + (xx + bx).clip(0, width - 1)).ravel())
        weights.append(weight.ravel())
    n = height * width
    matrix = csr_matrix((np.concatenate(weights), (np.tile(destinations, len(sources)), np.concatenate(sources))),
                        shape=(n, n))
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1. - near_alpha.ravel(), atol=1.e-12, rtol=0.)
    return near_rgb, matrix


def render_backgrounds(layers, backgrounds, pupil, scales, subsample):
    near, matrix = transport(layers, pupil, scales, subsample)
    back = np.concatenate([rgb.reshape(-1, 3) for rgb in backgrounds.values()], axis=1)
    images = (matrix @ back).reshape(*near.shape[:2], len(backgrounds), 3) + near[:, :, None, :]
    return {key: images[:, :, k].astype(np.float32) for k, key in enumerate(backgrounds)}


def reference_and_visibility(scene, pupil, scales, pure_source, hidden='actual'):
    """Score the actual center-hidden pupil rays against each physical side view."""
    grid = scene.grid
    sf, sb = scales
    exposure = np.zeros(grid.high_shape, dtype=np.uint16)
    seen = {d: np.zeros(grid.high_shape, dtype=np.uint16) for d in pure_source}
    usable = {d: np.zeros(grid.high_shape, dtype=np.uint16) for d in pure_source}
    rgb = np.zeros((*grid.high_shape, 3), dtype=np.float64)
    pure = {}
    for d, source in pure_source.items():
        l, r, fraction, interior = stencil(grid.width, d)
        pure[d] = ((source[:, l] & (fraction < 1)) | (source[:, r] & (fraction > 0))) & interior
    a0 = scene.occupancy(0., 0.)
    f0 = scene.foreground(0., 0.) if not sf else None
    b0 = scene.background(0., 0., hidden) if not sb else None
    i0 = grid.index(0., 0.)
    for u, v in pupil:
        xf, yf, xb, yb = sf*u, sf*v, sb*u, sb*v
        near = scene.occupancy(xf, yf) if sf else a0
        front = scene.foreground(xf, yf) if sf else f0
        back = scene.background(xb, yb, hidden) if sb else b0
        rgb += np.where(near[..., None], front, back)
        needed = ~near & (scene.occupancy(xb, yb) if sb else a0)
        exposure += needed
        if needed.any():
            coords = grid.x + xb
            source_index = grid.index(xb, yb) if sb else i0
            for d in pure:
                if d == 0.:
                    continue
                in_frame = (coords - d >= -.5) & (coords - d < grid.width - .5)
                in_frame = in_frame[None, :] & (grid.y[:, None] + yb >= -.5) & (grid.y[:, None] + yb < grid.height - .5)
                new = needed & ~scene.occupancy(xb + d, yb) & in_frame
                seen[d] += new
                usable[d] += new & pure[d][source_index]
    divisor = len(pupil)
    return ((grid.average(rgb) / divisor).astype(np.float32), grid.average(exposure) / divisor,
            {d: (grid.average(seen[d]) / divisor, grid.average(usable[d]) / divisor) for d in pure})
