"""Apply the same simulated range precision to each measurement policy."""

import numpy as np

from paths32 import PRIOR_TOOLS
from camera_math import rays


METHODS = ('one', 'repeat', 'repeat_flat', 'two_scale', 'opposite', 'two_endpoints')
SCENARIOS = (('exact', 0., 0.), ('sigma05', .005, 0.), ('sigma2', .02, 0.), ('sigma5', .05, 0.),
             ('sigma2_bias2', .02, .02))
N_DRAWS = 64


def length(ray_a, ray_b, depth_a, depth_b):
    return np.linalg.norm(depth_a[..., None] * ray_a - depth_b[..., None] * ray_b, axis=-1)


def noise(scene_id, count):
    return np.random.default_rng(32013200 + scene_id).normal(size=(2, N_DRAWS, count))


def geometry(case):
    far = case['far']
    i = np.arange(len(far))
    z = case['endpoint_prediction']
    directions = rays(case['ends'], case['intrinsic'])
    actual = case['range_ends']
    far_depth = actual[i, far]
    near_depth = actual[i, 1-far]
    near_predict, far_predict = z[i, 1-far], z[i, far]
    near_ray, far_ray = directions[i, 1-far], directions[i, far]
    return near_ray, far_ray, near_predict, far_predict, near_depth, far_depth


def measurements(case, noise_first, noise_second, common_bias=0.):
    near_ray, far_ray, p_near, p_far, z_near, z_far = geometry(case)
    z_first = case['range_first']
    p_first = case['anchor_prediction']
    fit_first = z_first + noise_first + common_bias
    fit_repeat = z_first + noise_second + common_bias
    fit_far = z_far + noise_second + common_bias
    fit_near = z_near + noise_first + common_bias
    assert np.all(fit_first[np.isfinite(fit_first)] > 0.) and np.all(fit_far[np.isfinite(fit_far)] > 0.)
    one_scale = fit_first / p_first
    repeat_reading = .5 * (fit_first + fit_repeat)
    single_length = length(near_ray, far_ray, p_near, p_far)
    angular_length = np.linalg.norm(near_ray-far_ray, axis=-1)
    results = [one_scale*single_length, (repeat_reading/p_first)*single_length, repeat_reading*angular_length,
               np.sqrt(one_scale * fit_far/p_far)*single_length,
               length(near_ray, far_ray, p_near*one_scale, fit_far),
               length(near_ray, far_ray, fit_near, fit_far)]
    risk = np.abs(p_near-p_far)*one_scale/.05 + case['color']/12.
    return np.stack(results), risk


def displaced(case, noise_first, noise_second):
    near_ray, far_ray, p_near, _, _, _ = geometry(case)
    z_near = (case['range_first'] + noise_first) * (p_near / case['anchor_prediction'])
    return length(near_ray[None, ...], far_ray[None, ...], z_near[None, ...],
                  case['displaced_ranges'].T[:, None, :] + noise_second[None, ...])
