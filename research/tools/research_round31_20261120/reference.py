"""Classify held-out line segments and validate each simulated range reading."""

from dataclasses import dataclass

import numpy as np

from paths31 import FROZEN, calibration, csv_rows, decode_pfm, scene_files
from camera_math import backproject, rays
from research_round28_20261120.synthetic import surfaces, trace


UNKNOWN, PLANAR, CROSS = range(3)
UNRESOLVED, SAME, OTHER, PARALLEL = range(4)
TILT_COS = np.cos(np.deg2rad(15.))
ALONG = np.linspace(0., 1., 21)
ACROSS = np.array([-.07, 0., .07])
A, B = np.meshgrid(ALONG, ACROSS)
COORDINATES = np.column_stack((np.ones(A.size), A.ravel(), B.ravel()))
PLANE_FIT = np.linalg.pinv(COORDINATES).T
PROBE = np.array([(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)])


@dataclass
class Reference:
    intrinsic: np.ndarray
    length: np.ndarray
    axial_fraction: np.ndarray
    eligible: np.ndarray
    geometry: np.ndarray
    anchor_z: np.ndarray
    anchor_kind: np.ndarray
    global_z: np.ndarray


def length(ends, depth, intrinsic):
    points = backproject(ends, depth, intrinsic)
    return np.linalg.norm(points[:, 1] - points[:, 0], axis=1)


def directions(ends):
    along = ends[:, 1] - ends[:, 0]
    cross = np.stack((-along[:, 1], along[:, 0]), axis=1)
    return along, cross


def corridor(ends):
    along, across = directions(ends)
    return ends[:, :1] + A.ravel()[None, :, None] * along[:, None] + B.ravel()[None, :, None] * across[:, None]


def relative_gap(z):
    return np.abs(z[:, 1] - z[:, 0]) / np.maximum(z[:, 0], z[:, 1])


def synthetic_reference(scene, data, intrinsic):
    layout = surfaces(int(scene.split('-')[-1]) - 1)
    end_z, label = trace(rays(data['ends'], intrinsic), layout)
    direction = corridor(data['ends'])
    _, band = trace(rays(direction, intrinsic), layout)
    same = np.all(band == label[:, :1], axis=1)
    cross = (label[:, 0] != label[:, 1]) & (relative_gap(end_z) > .06)
    geometry = np.select((same, cross), (PLANAR, CROSS), default=UNKNOWN)
    anchor_z, anchor_label = trace(rays(data['menu'][..., None, :] + PROBE, intrinsic), layout)
    available = data['valid'] & np.all(anchor_label == anchor_label[..., :1], axis=-1)
    center_z, center_labels = trace(rays(data['global_anchor'][:, None, :] + PROBE, intrinsic), layout)
    stable_center = np.all(center_labels == center_labels[:, :1], axis=1)
    normals = np.stack([cell[1] / np.linalg.norm(cell[1]) for cell in layout])
    alignment = np.abs(np.sum(normals[label[:, 0, None]] * normals[anchor_label[..., 0]], axis=2))
    on_plane = label[:, 0, None] == anchor_label[..., 0]
    kind = np.select((on_plane, alignment >= TILT_COS), (SAME, PARALLEL), default=OTHER)
    kind[~available | ~same[:, None]] = UNRESOLVED
    ref = length(data['ends'], end_z, intrinsic)
    return Reference(intrinsic, ref, np.abs(end_z[:, 1] - end_z[:, 0])/ref, (ref >= .08) & (ref <= 2.),
                     geometry, np.where(available, anchor_z[..., 0], np.nan), kind,
                     np.where(stable_center, center_z[:, 0], np.nan))


def native_sample(view, xy):
    h, w = view.shape
    x, y = np.moveaxis(xy, -1, 0)
    valid = (x >= 0.) & (x < w-1) & (y >= 0.) & (y < h-1)
    u = np.clip(np.floor(x), 0, w-2).astype(np.intp)
    v = np.clip(np.floor(y), 0, h-2).astype(np.intp)
    x, y = x-u, y-v
    samples = np.stack((view[v, u], view[v, u+1], view[v+1, u], view[v+1, u+1]), axis=-1)
    ok = valid & (np.isfinite(samples) & (samples > 0.)).all(axis=-1)
    fractions = np.stack(((1.-x)*(1.-y), x*(1.-y), (1.-x)*y, x*y), axis=-1)
    return np.where(ok, (np.where(np.isfinite(samples), samples, 0.) * fractions).sum(axis=-1), np.nan)


def real_readings(left, right, coordinates):
    x, y = np.moveaxis(coordinates, -1, 0)
    xx = x[..., None] + PROBE[:, 0]
    yy = y[..., None] + PROBE[:, 1]
    samples = left[yy, xx].astype(float)
    valid = (np.isfinite(samples) & (samples > 0.)).all(axis=-1)
    samples[~valid] = 0.
    center = samples[..., 0]
    slope_x = (samples[..., 2] - samples[..., 1])/8.
    slope_y = (samples[..., 4] - samples[..., 3])/8.
    expected = center[..., None] + slope_x[..., None]*PROBE[:, 0] + slope_y[..., None]*PROBE[:, 1]
    local_error = np.max(np.abs(samples - expected), axis=-1)
    valid &= local_error <= np.maximum(1., .007 * center)
    valid &= np.max(np.abs(samples - center[..., None]), axis=-1) <= np.maximum(2., .035*center)
    far_x = x - center
    lo = np.clip(np.floor(far_x), 0, right.shape[1]-2).astype(int)
    low, high = right[y, lo], right[y, lo+1]
    plane_ok = np.isfinite(low) & np.isfinite(high) & (low > 0.) & (high > 0.)
    low, high = np.where(plane_ok, low, 0.), np.where(plane_ok, high, 0.)
    reprojected = low + (far_x - lo) * (high - low)
    valid &= ((far_x >= 2.) & (far_x < right.shape[1]-3) & plane_ok & (np.abs(high-low) <= 1.) &
              (np.abs(reprojected-center) <= 1.) & (np.abs(reprojected-center) <= .01 * reprojected))
    return center, valid, slope_x, slope_y, samples


def real_roster():
    groups = {}
    for row in csv_rows(FROZEN / 'pairs.csv'):
        if row['role'] == 'evaluation':
            groups.setdefault(row['scene'], []).append(row)
    return groups


def camera_normal(k, x, y, d, dx, dy):
    normals = np.stack((k[0, 0]*dx, k[1, 1]*dy, d - (x-k[0, 2])*dx - (y-k[1, 2])*dy), axis=-1)
    return normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1.e-12)


def real_reference(scene, data, rows):
    files = scene_files(scene)
    camera = calibration(files['calib.txt'])
    c = camera['left']
    k = np.array([[c.fx, 0., c.cx], [0., c.fy, c.cy], [0., 0., 1.]])
    assert camera['doffs_px'] == 0 and camera['left'] == camera['right']
    factor = float(c.fx * camera['baseline_m'])
    left, right = [decode_pfm(files[f'disp{i}.pfm'].read_bytes())[0] for i in (0, 1)]
    ends = data['ends']
    assert np.array_equal(data['ids'], [int(row['pair_id']) for row in rows])
    d = left[ends[..., 1], ends[..., 0]]
    depth = factor / d
    ref = np.array([float(row['reference_m']) for row in rows])
    left_length = np.array([float(row['reference_left_m']) for row in rows])
    right_length = np.array([float(row['reference_right_m']) for row in rows])
    np.testing.assert_allclose(length(ends, depth, k), left_length, atol=8.e-6, rtol=0.)
    eligible = np.abs(left_length-right_length) <= .01
    on_band = native_sample(left, corridor(ends))
    finite = np.isfinite(on_band)
    plane = np.nan_to_num(on_band) @ PLANE_FIT
    tolerance = np.maximum(1., .006 * plane[:, 0])
    residual = np.abs(on_band - plane @ COORDINATES.T)
    same = (finite.all(axis=1) & ((residual <= tolerance[:, None]).mean(axis=1) >= .95) &
            (residual.max(axis=1) <= 2.*tolerance))
    along = on_band[:, len(ALONG):2*len(ALONG)]
    gaps = np.abs(np.diff(along, axis=1))
    typical_gap = np.median(np.nan_to_num(gaps), axis=1)
    local_scale = np.maximum(along[:, 1:], along[:, :-1])
    cross = (((gaps >= .07*local_scale) & (gaps > 4.) & (gaps >= 4.*typical_gap[:, None])).any(axis=1) &
             (relative_gap(depth) > .06))
    geometry = np.select((same, cross), (PLANAR, CROSS), default=UNKNOWN)

    endpoints = ends[:, 0]
    direct, side = directions(ends)
    norm2 = np.square(direct).sum(axis=1)
    gx = (direct[:, 0]*plane[:, 1] + side[:, 0]*plane[:, 2])/norm2
    gy = (direct[:, 1]*plane[:, 1] + side[:, 1]*plane[:, 2])/norm2
    normal = camera_normal(k, *endpoints.T, plane[:, 0], gx, gy)
    x, y = np.moveaxis(data['menu'], -1, 0)
    da, available, px, py, samples = real_readings(left, right, data['menu'])
    available &= data['valid']
    projected = plane[:, 0, None] + gx[:, None]*(x-endpoints[:, 0, None]) + gy[:, None]*(y-endpoints[:, 1, None])
    extrapolated = projected[..., None] + gx[:, None, None]*PROBE[:, 0] + gy[:, None, None]*PROBE[:, 1]
    on_plane = np.max(np.abs(extrapolated - samples), axis=-1) <= 2.*tolerance[:, None]
    off_plane = (np.abs(projected-da) > np.maximum(2.*tolerance[:, None], .05*projected)) & (projected > 0.)
    other_normal = camera_normal(k, x, y, da, px, py)
    aligned = np.abs(np.sum(normal[:, None, :]*other_normal, axis=-1)) >= TILT_COS
    known = same[:, None] & available
    kind = np.select((known & on_plane, known & off_plane & aligned, known & off_plane), (SAME, PARALLEL, OTHER),
                     default=UNRESOLVED)
    center, center_ok, *_ = real_readings(left, right, data['global_anchor'])
    anchor_z = np.full(da.shape, np.nan)
    global_z = np.full(center.shape, np.nan)
    np.divide(factor, da, out=anchor_z, where=available)
    np.divide(factor, center, out=global_z, where=center_ok)
    axial = np.abs(depth[:, 1]-depth[:, 0]) / left_length
    return Reference(k, ref, axial, eligible, geometry, anchor_z, kind, global_z)
