"""Sample paired surfaces and score their discontinuity at an RGB edge."""
import math

import numpy as np

PRIMARY_RING = (4., 7., 10., 13.)
SHIFTED_RING = (5., 8., 11., 14.)
TANGENT_OFFSETS = (-6., -4., -2., 0., 2., 4., 6.)


def samples(query, radii, tangent_offsets=TANGENT_OFFSETS):
    center = np.array([float(query['x']), float(query['y'])])
    tangent = np.array([float(query['tx']), float(query['ty'])])
    normal = np.array([float(query['nx']), float(query['ny'])])
    signs = np.array([-1., 1.])  # bar side, stem side
    offsets = (signs[:, None, None, None] * np.asarray(radii)[None, :, None, None] * normal +
               np.asarray(tangent_offsets)[None, None, :, None] * tangent)
    native = np.rint((center + offsets + .5) * 2. - .5).astype(np.intp)
    actual_offsets = (native + .5) / 2. - .5 - center
    axes = np.stack((np.ones(native.shape[:-1]), actual_offsets @ tangent, actual_offsets @ normal), axis=-1)
    return native, axes


def consistent_right(d_left, d_right, xy):
    x, y = np.moveaxis(xy, -1, 0)
    valid = np.isfinite(d_left) & (d_left > 0.)
    target = x - np.where(valid, d_left, 0.)
    low = np.floor(target).astype(np.intp)
    part = target - low
    in_frame = (low >= 0) & (low < d_right.shape[1] - 1)
    low = low.clip(0, d_right.shape[1] - 2)
    right_a, right_b = d_right[y, low], d_right[y, low + 1]
    finite = np.isfinite(right_a) & np.isfinite(right_b)
    with np.errstate(invalid='ignore'):
        value = (1. - part) * right_a + part * right_b
        smooth = np.abs(right_a - right_b) <= 1.5
        agrees = np.abs(value - d_left) <= 1.
    keep = valid & in_frame & finite & (right_a > 0.) & (right_b > 0.) & smooth & agrees
    return np.where(keep, d_left, np.nan)


def fit(values, axes, noise_floor, relative_noise):
    present = np.isfinite(values)
    count = int(present.sum())
    per_ring = present.sum(axis=1)
    if count < 16 or (per_ring >= 3).sum() < 3 or max(per_ring[:2]) < 3:
        return None, count, None, 'insufficient_samples'
    design = axes[present]
    observations = values[present].astype(np.float64)
    tolerance = max(noise_floor, relative_noise * abs(np.median(observations)))
    estimate = np.linalg.lstsq(design, observations, rcond=None)[0]
    for _ in range(4):
        residual = np.abs(observations - design @ estimate)
        weight = np.sqrt(tolerance / np.maximum(tolerance, residual))
        estimate = np.linalg.lstsq(design * weight[:, None], observations * weight, rcond=None)[0]
    residual = float(np.percentile(np.abs(observations - design @ estimate), 80))
    return estimate, count, residual, 'ok' if residual <= tolerance else 'nonplanar_support'


def reference_at(values, axes):
    fitted = [fit(side, geometry, 1.1, .015) for side, geometry in zip(values, axes, strict=True)]
    planes, counts, residuals, status = zip(*fitted, strict=True)
    reason = next((item for item in status if item != 'ok'), 'ok')
    record = dict(order=None, reason=reason, bar_valid=counts[0], stem_valid=counts[1],
                  bar_intercept=None, stem_intercept=None, gap=None, bar_residual=residuals[0],
                  stem_residual=residuals[1])
    if reason != 'ok':
        return record
    bar, stem = (float(plane[0]) for plane in planes)
    gap = bar - stem
    scale = (bar + stem) / 2.
    record.update(bar_intercept=bar, stem_intercept=stem, gap=gap)
    if min(bar, stem) <= 0.:
        record['reason'] = 'nonpositive_intercept'
    elif abs(gap) <= max(1.5, .02 * scale):
        record.update(order=0)
    elif abs(gap) >= max(2., .05 * scale):
        record.update(order=int(np.sign(gap)))
    else:
        record['reason'] = 'uncertain_gap'
    return record


def combine(primary, shifted):
    if primary['order'] is None:
        return None, primary['reason']
    if shifted['order'] is None:
        return None, 'shifted_' + shifted['reason']
    if primary['order'] != shifted['order']:
        return None, 'sampling_disagreement'
    return primary['order'], 'ok'


def probe(query, disp_left, disp_right, depth):
    reference = {}
    predicted = {}
    for name, radii in (('primary', PRIMARY_RING), ('shifted', SHIFTED_RING)):
        coords, axes = samples(query, radii)
        x, y = np.moveaxis(coords, -1, 0)
        values = disp_left[y, x].copy()
        values[~np.isfinite(values) | (values <= 0.)] = np.nan
        bilateral = consistent_right(values, disp_right, coords)
        reference[name, 'left'] = reference_at(values, axes)
        reference[name, 'both'] = reference_at(bilateral, axes)

        inverse_log = -np.log(depth[y, x].astype(np.float64))
        medians = np.median(inverse_log, axis=(1, 2))
        planes = [fit(side, geometry, .012, 0.)[0] for side, geometry in zip(inverse_log, axes, strict=True)]
        predicted[name] = (float(medians[0] - medians[1]), float(planes[0][0] - planes[1][0]))

    left, left_reason = combine(reference['primary', 'left'], reference['shifted', 'left'])
    both, both_reason = combine(reference['primary', 'both'], reference['shifted', 'both'])
    return reference, dict(truth=left, truth_reason=left_reason, both_truth=both, both_reason=both_reason,
                           pred_gap=predicted['primary'][0], pred_plane_gap=predicted['primary'][1],
                           pred_shifted_gap=predicted['shifted'][0], pred_shifted_plane_gap=predicted['shifted'][1])


def policy(row, weakness=.03):
    delta = float(row['pred_gap'])
    threshold = math.log1p(weakness)
    weight = min(1., float(row['score']) / 64.)
    use_t = row['kind'] == 'tee' and abs(delta) <= threshold
    base = int(np.sign(delta))
    fitted = float(row['pred_plane_gap'])
    return dict(base=base, plane=int(np.sign(fitted)), t=1, fused=1 if use_t else base,
                base_score=abs(delta), plane_score=abs(fitted),
                fused_score=threshold * (1. + weight) if use_t else abs(delta), weak=use_t)
