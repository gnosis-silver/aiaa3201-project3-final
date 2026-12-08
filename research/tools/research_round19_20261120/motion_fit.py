"""Mask-free magnification fitting and the known-layer reference fit."""
import cv2
import numpy as np

from fixtures import CENTER, FRAMES

CHECKPOINTS = (0, 16, FRAMES - 1)
METHODS = ('global', 'known_layers', 'automatic')
MIN_MOTION = 1.025
MIN_GROUP = 8


def endpoint_tracks(rgb):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
    start = cv2.goodFeaturesToTrack(gray[0], maxCorners=240, qualityLevel=.012, minDistance=6, blockSize=5)
    if start is None:
        return np.empty((0, len(CHECKPOINTS), 2)), 0
    initial = len(start)
    ids = np.arange(initial)
    samples = np.empty((initial, len(CHECKPOINTS), 2), dtype=float)
    samples[:, 0] = start[:, 0]
    current = start
    h, w = gray[0].shape
    options = dict(winSize=(19, 19), maxLevel=2, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    for i, (previous, following) in enumerate(zip(gray[:-1], gray[1:], strict=True), start=1):
        if not len(ids):
            break
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, following, current, None, **options)
        u, v = moved[:, 0].T
        valid = (status[:, 0] == 1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        before, after, ids = current[valid], moved[valid], ids[valid]
        if not len(ids):
            break
        back, status, _ = cv2.calcOpticalFlowPyrLK(following, previous, after, None, **options)
        keep = (status[:, 0] == 1) & (np.linalg.norm((back - before)[:, 0], axis=1) <= .65)
        current, ids = after[keep], ids[keep]
        if i in CHECKPOINTS:
            samples[ids, CHECKPOINTS.index(i)] = current[:, 0]
    return samples[ids], initial


def radial_components(xy):
    r = xy - CENTER
    energy = np.sum(r[:, 0] ** 2, axis=1)
    usable = energy >= 28. ** 2
    scale = np.full((len(xy), 2), np.nan)
    perpendicular = np.full_like(scale, np.nan)
    scale[usable] = np.einsum('nkd,nd->nk', r[usable, 1:], r[usable, 0]) / energy[usable, None]
    perpendicular[usable] = np.linalg.norm(r[usable, 1:] - scale[usable, :, None] * r[usable, None, 0], axis=2)
    radial = usable & (perpendicular[:, 0] <= 1.25) & (perpendicular[:, 1] <= 1.50)
    return energy, scale, perpendicular, usable, radial


def wide_enough(points):
    span = np.ptp(points, axis=0)
    rms = np.sqrt(np.mean(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))
    return min(span) >= 16 and rms >= 15


def fit_group(xy, energy, candidates):
    scales = np.average(candidates, axis=0, weights=energy)
    residuals = np.linalg.norm(xy[:, 2] - (CENTER + scales[1] * (xy[:, 0] - CENTER)), axis=1)
    support = float(np.mean(residuals <= 1.50))
    return scales, support, float(np.median(residuals)), float(np.sum(residuals ** 2))


def empty_fit(n):
    return dict(score=None, slow=None, fast=None, slow_middle=None, fast_middle=None, slow_points=0, fast_points=0,
                slow_support=None, fast_support=None, slow_residual_px=None, fast_residual_px=None, end_sse=None,
                membership=np.zeros(n, dtype=np.uint8))


def two_groups(xy, energy, candidates, slow, fast, *, require_order):
    a, b = [fit_group(xy[ids], energy[ids], candidates[ids]) for ids in (slow, fast)]
    if min(a[0][1], b[0][1]) <= 0:
        return None
    gap_middle, gap_end = b[0] - a[0]
    if require_order and (gap_end < 0 or gap_middle < -.003 or gap_middle > gap_end + .003):
        return None
    membership = np.zeros(len(xy), dtype=np.uint8)
    membership[slow], membership[fast] = 1, 2
    return dict(score=float(np.log(b[0][1] / a[0][1])), slow=float(a[0][1]), fast=float(b[0][1]),
                slow_middle=float(a[0][0]), fast_middle=float(b[0][0]), slow_points=len(slow), fast_points=len(fast),
                slow_support=a[1], fast_support=b[1], slow_residual_px=a[2], fast_residual_px=b[2], end_sse=a[3] + b[3],
                membership=membership)


def split_automatically(xy, energy, scales, radial):
    indices = np.flatnonzero(radial)
    order = indices[np.argsort(scales[indices, 1], kind='stable')]
    group_min = max(MIN_GROUP, int(np.ceil(.07 * len(order))))
    best = None
    for split in range(group_min, len(order) - group_min + 1):
        a, b = order[:split], order[split:]
        if scales[a[-1], 1] >= scales[b[0], 1]:
            continue
        if not wide_enough(xy[a, 0]) or not wide_enough(xy[b, 0]):
            continue
        fit = two_groups(xy, energy, scales, a, b, require_order=True)
        if fit is None or min(fit['slow_support'], fit['fast_support']) < .80:
            continue
        if best is None or fit['end_sse'] < best['end_sse']:
            best = fit
    return best if best is not None else empty_fit(len(xy))


def known_membership(xy, first_mask):
    mask = first_mask.astype(np.uint8)
    near = cv2.erode(mask, np.ones((13, 13), dtype=np.uint8))
    far = 1 - cv2.dilate(mask, np.ones((13, 13), dtype=np.uint8))
    start = np.rint(xy[:, 0]).astype(int)
    u, v = start.T
    return 2 * near[v, u] + far[v, u]


def blind_scores(xy):
    energy, scales, perpendicular, usable, radial = radial_components(xy)
    global_fit = empty_fit(len(xy))
    if usable.sum() >= MIN_GROUP:
        global_scale = float(np.average(scales[usable, 1], weights=energy[usable]))
        if global_scale > 0:
            global_fit.update(score=float(np.log(global_scale)), slow=global_scale, slow_points=int(usable.sum()))
    enough = bool(radial.sum() >= 20 and radial.sum() >= .70 * usable.sum())
    automatic = split_automatically(xy, energy, scales, radial) if enough else empty_fit(len(xy))
    data = dict(energy=energy, scales=scales, perpendicular=perpendicular, usable=usable, radial=radial, enough=enough)
    return {'global': global_fit, 'automatic': automatic}, data


def score_tracks(xy, first_mask):
    fits, data = blind_scores(xy)
    known = known_membership(xy, first_mask)
    far, near = (np.flatnonzero(data['radial'] & (known == i)) for i in (1, 2))
    reference_fit = None
    if data['enough'] and min(len(far), len(near)) >= MIN_GROUP:
        reference_fit = two_groups(xy, data['energy'], data['scales'], far, near, require_order=False)
    fits['known_layers'] = reference_fit or empty_fit(len(xy))
    data['reference_group'] = known
    return fits, data


def decision(score, slow, method, threshold, focal_ratio):
    above = score is not None and score > threshold
    if score is None:
        return dict(triggered=False, state='insufficient_tracks', external_focal_trigger=False)
    if not above:
        return dict(triggered=False, state='weak_evidence', external_focal_trigger=False)
    if method != 'global' and slow < MIN_MOTION:
        return dict(triggered=True, state='local_expansion', external_focal_trigger=False)
    return dict(triggered=True, state='push_compatible',
                external_focal_trigger=bool(method != 'global' and slow / focal_ratio >= MIN_MOTION))
