"""Shared pupil integration for estimated layers and controlled replacements."""
from itertools import product

import numpy as np

from .estimate import inverse_depth_fraction

GEOMETRIES = ('estimate', 'coverage', 'contour')
REPLACEMENTS = tuple(f'{g}_v{v}_h{h}' for g, v, h in product(GEOMETRIES, (0, 1), (0, 1)))
ESTIMATORS = ('depth_only', 'rgbd_unmarked', 'rgbd_marked')


def pupil_renders(scene, rgb, alpha, hard_depth, estimates, pupil, scales, hidden='actual'):
    """Integrate the same rays, adding independent visible and hidden radiance deltas."""
    grid = scene.grid
    s_f, s_b = scales
    shape = grid.high_shape
    configs = tuple(estimates)
    layers = [estimates[key] for key in configs]
    marked = [i for i, key in enumerate(configs) if key[1] == 'rgbd_marked']
    opacity = np.stack([layer.coverage for layer in layers])
    front = np.stack([layer.front for layer in layers])
    back = np.stack([layer.back for layer in layers])
    estimated = np.zeros((len(layers), *shape, 3), np.float32)
    geometry_base = np.zeros((len(marked), 2, *shape, 3), np.float32)
    visible_delta = np.zeros((len(marked), 3, *shape, 3), np.float32)
    hidden_delta = np.zeros_like(visible_delta)
    predicted_exposure = np.zeros((len(marked), *shape), np.float32)
    exact_exposure = np.zeros(shape, np.float32)
    reference = np.zeros((*shape, 3), np.float32)
    reference_opacity = np.zeros(shape, np.float32)
    blurred_front = np.zeros_like(reference)
    blurred_back = np.zeros_like(reference)
    center_occupancy = scene.occupancy(0., 0.)
    center_foreground = scene.foreground(0., 0.) if s_f == 0. else None
    center_background = scene.background(0., 0., hidden) if s_b == 0. else None
    center_index = grid.index(0., 0.)

    for u, v in pupil:
        i_f = grid.index(s_f * u, s_f * v) if s_f else center_index
        i_b = grid.index(s_b * u, s_b * v) if s_b else center_index
        exact_a = scene.occupancy(s_f * u, s_f * v) if s_f else center_occupancy
        hidden_b = scene.occupancy(s_b * u, s_b * v) if s_b else center_occupancy
        true_f = scene.foreground(s_f * u, s_f * v) if s_f else center_foreground
        true_b = scene.background(s_b * u, s_b * v, hidden) if s_b else center_background
        reference += np.where(exact_a[..., None], true_f, true_b)
        reference_opacity += exact_a
        exact_exposure += ~exact_a & hidden_b
        blurred_front += rgb[i_f]
        blurred_back += rgb[i_b]

        a = opacity[:, *i_f]
        f = front[:, *i_f]
        b = back[:, *i_b]
        estimated += b + a[..., None] * (f - b)
        marked_a, marked_f, marked_b = a[marked], f[marked], b[marked]
        predicted_exposure += (1. - marked_a) * opacity[marked][:, *i_b]

        replacement_a = np.stack((alpha[i_f], exact_a), dtype=np.float32)
        geometry_base += marked_b[:, None] + replacement_a[None, ..., None] * (marked_f - marked_b)[:, None]
        a_all = np.concatenate((marked_a[:, None], np.broadcast_to(replacement_a, (len(marked), *replacement_a.shape))), axis=1)
        fg_delta = true_f - marked_f
        bg_delta = true_b - marked_b
        back_delta = (1. - a_all[..., None]) * bg_delta[:, None]
        visible_delta += a_all[..., None] * fg_delta[:, None] + np.where(hidden_b[..., None], 0., back_delta)
        hidden_delta += np.where(hidden_b[..., None], back_delta, 0.)

    def finish(buf):
        return (grid.average(buf) / len(pupil)).astype(np.float32)

    rgb_near, rgb_far = finish(blurred_front), finish(blurred_back)
    outputs = {key: finish(estimated[i]) for i, key in enumerate(configs)}
    for noise, masks in hard_depth.items():
        outputs[noise, 'hard_single'] = np.where(masks[..., None], rgb_near, rgb_far)
    for j, i in enumerate(marked):
        noise = configs[i][0]
        for g, name in enumerate(GEOMETRIES):
            base = estimated[i] if g == 0 else geometry_base[j, g-1]
            for v, h in product((0, 1), repeat=2):
                image = base.copy()
                if v:
                    image += visible_delta[j, g]
                if h:
                    image += hidden_delta[j, g]
                outputs[noise, f'{name}_v{v}_h{h}'] = finish(image)
    return (finish(reference), finish(reference_opacity), outputs, finish(exact_exposure),
            {configs[i][0]: finish(value) for i, value in zip(marked, predicted_exposure)})


def traced_reference(scene, pupil, scales, hidden='actual'):
    """Reference-only integration for the sampling-density check."""
    s_f, s_b = scales
    color = np.zeros((*scene.grid.high_shape, 3), np.float64)
    a0 = scene.occupancy(0., 0.)
    front0 = scene.foreground(0., 0.) if s_f == 0. else None
    back0 = scene.background(0., 0., hidden) if s_b == 0. else None
    for u, v in pupil:
        a = scene.occupancy(s_f*u, s_f*v) if s_f else a0
        f = scene.foreground(s_f*u, s_f*v) if s_f else front0
        b = scene.background(s_b*u, s_b*v, hidden) if s_b else back0
        color += np.where(a[..., None], f, b)
    return scene.grid.average(color) / len(pupil)


def hard_map(depth, near, far):
    return inverse_depth_fraction(depth, near, far) >= .5
