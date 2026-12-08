"""Estimate differential magnification with simulated and RGB-tracked points."""
from itertools import product
import math

import cv2
import numpy as np
from scipy.stats import rankdata

from scene import CENTER, FAR, FINAL_PUSH, GAPS, MODES, array_hash, layout, render

TRAVELS = (.30, .60, .90)
NOISE = (0., .5, 1., 2.)
HIDDEN = (0., .5, .8)
REPEATS = 400
TRACK_RESIDUAL = 1.25


def similarity_scale(first, last):
    """Isotropic scale and free translation, with rotation fixed to zero."""
    a = first - np.mean(first, axis=-2, keepdims=True)
    b = last - np.mean(last, axis=-2, keepdims=True)
    return np.sum(a * b, axis=(-2, -1)) / np.sum(a * a, axis=(-2, -1))


def area_points():
    return np.array([(x, y) for x in np.linspace(-30, 30, 5) for y in np.linspace(-36, 36, 4)])


def experiment_grid():
    rng = np.random.default_rng(32012018)
    rows = []
    for gap, travel, noise, hidden in product(GAPS, TRAVELS, NOISE, HIDDEN):
        far_scale = FAR / (FAR - travel)
        near_scale = (FAR - gap) / (FAR - gap - travel)
        points = area_points()
        kept = len(points) - round(len(points) * hidden)
        near_points = points[:kept]

        def measured(group, scale):
            jitter = rng.normal(0., noise, (2, REPEATS, *group.shape))
            return similarity_scale(group + jitter[0], scale * group + jitter[1])

        calibration = np.log(measured(near_points, far_scale) / measured(points, far_scale))
        far_zoom = measured(points, far_scale)
        far_push = measured(points, far_scale)
        zoom = np.log(measured(near_points, far_scale) / far_zoom)
        push = np.log(measured(near_points, near_scale) / far_push)
        threshold = float(np.quantile(calibration, .95))

        def auc(a, b):
            ranks = rankdata(np.concatenate([a, b]))
            return float((ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))

        rows.append(dict(
            gap_m=gap, travel_m=travel, noise_px=noise, hidden_fraction=hidden, near_points=kept,
            far_points=len(points), calibration_zoom=REPEATS, evaluated_per_motion=REPEATS,
            true_far_growth_pct=100 * (far_scale - 1), true_near_growth_pct=100 * (near_scale - 1),
            true_difference_log=float(math.log(near_scale / far_scale)), threshold_log=threshold,
            differential_auc=auc(zoom, push), far_only_auc=auc(np.log(far_zoom), np.log(far_push)),
            zoom_false_positive=float(np.mean(zoom > threshold)), push_detected=float(np.mean(push > threshold)),
        ))
    return rows


def lk_endpoint_tracks(rgb, region):
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb]
    starts = cv2.goodFeaturesToTrack(gray[0], maxCorners=40, qualityLevel=.035, minDistance=7,
                                    mask=region.astype(np.uint8), blockSize=5)
    if starts is None:
        return np.empty((0, 2)), np.empty((0, 2)), 0
    current = starts.copy()
    ids = np.arange(len(starts))
    lk = dict(winSize=(19, 19), maxLevel=2, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    for previous, following in zip(gray[:-1], gray[1:], strict=True):
        if not len(ids):
            break
        moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, following, current, None, **lk)
        returned, backward, _ = cv2.calcOpticalFlowPyrLK(following, previous, moved, None, **lk)
        valid = ((forward[:, 0] == 1) & (backward[:, 0] == 1)
                 & (np.linalg.norm((returned - current)[:, 0], axis=1) <= .6))
        current, ids = moved[valid], ids[valid]
    return starts[ids, 0].astype(float), current[:, 0].astype(float), len(starts)


def tracked_scale(rgb, region, key):
    first, last, initial = lk_endpoint_tracks(rgb, region)
    record = dict(**key, initial_corners=initial, surviving=len(first), inliers=0, scale=None, median_residual_px=None)
    inlier = np.zeros(len(first), dtype=bool)
    if len(first) >= 8:
        scale = similarity_scale(first, last)
        translation = np.median(last - scale * first, axis=0)
        residual = np.linalg.norm(last - (scale * first + translation), axis=1)
        inlier = residual <= TRACK_RESIDUAL
        record['inliers'] = int(inlier.sum())
        if inlier.sum() >= 8:
            a, b = first[inlier], last[inlier]
            scale = float(similarity_scale(a, b))
            translation = np.mean(b - scale * a, axis=0)
            record['scale'] = scale if scale > 0 else None
            record['median_residual_px'] = float(np.median(np.linalg.norm(b - (scale * a + translation), axis=1)))
    audit = [dict(**key, point_id=i, u0=p0[0], v0=p0[1], u1=p1[0], v1=p1[1], inlier=bool(keep))
             for i, (p0, p1, keep) in enumerate(zip(first, last, inlier, strict=True))]
    return record, audit


def analyse_rgb(spec, sequences):
    gap = spec['gap_m']
    estimates, tracks = [], []
    first = sequences['zoom']['regions'][0]
    assert np.array_equal(first, sequences['push']['regions'][0])
    for mode in MODES:
        seq = sequences[mode]
        row = dict(case=spec['case'], appearance=spec['appearance'], gap_m=gap, mode=mode)
        for name, layer in (('far', 1), ('near', 2)):
            result, points = tracked_scale(seq['rgb'], first == layer, dict(case=spec['case'], mode=mode, layer=name))
            tracks.extend(points)
            for key in ('initial_corners', 'surviving', 'inliers', 'scale', 'median_residual_px'):
                row[f'{name}_{key}'] = result[key]
        row['differential_log'] = (math.log(row['near_scale'] / row['far_scale'])
                                   if row['near_scale'] is not None and row['far_scale'] is not None else None)
        estimates.append(row)
    return estimates, tracks


def freeze_scene(output, spec):
    z, p = [render(spec['appearance'], spec['gap_m'], mode) for mode in MODES]
    assert np.array_equal(z['rgb'][:6], p['rgb'][:6])
    equal = np.all(z['rgb'] == p['rgb'], axis=(1, 2, 3))
    if spec['gap_m'] is None:
        assert np.all(equal)
    else:
        assert not equal[-1] and np.array_equal(z['rgb'][-1][z['regions'][-1] == 1], p['rgb'][-1][p['regions'][-1] == 1])
    files = {}
    for mode, sequence in zip(MODES, (z, p), strict=True):
        target = output / f"{spec['case']}-{mode}.npz"
        np.savez_compressed(target, **sequence)
        files[mode] = dict(path=target.name, rgb_sha256=array_hash(sequence['rgb']),
                           per_frame_sha256=[array_hash(frame) for frame in sequence['rgb']])
    return dict(**spec, equal_rgb_frames=np.flatnonzero(equal), files=files), dict(zoom=z, push=p)
