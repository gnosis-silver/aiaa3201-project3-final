"""Freeze two-view endpoints using the registered structure-light references."""
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(TOOLS / 'research_round11_20261119')]
from stereo import ASSETS, SCENES, calibration, decode_pfm
from protocol import ROOT, dev_core, document, fingerprints

STEP = 64
OFFSETS = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (-1, 1))
ASSET_NAMES = ('im0.png', 'im1.png', 'calib.txt', 'disp0.pfm', 'disp1.pfm')
ROUND11 = ROOT / 'outputs/part3/round11-20261119/score-006/result.json'


def scene_files(scene):
    return {name: ASSETS / scene / name for name in ASSET_NAMES}


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def geometry_inputs():
    expected = document(ROUND11)['input_sha256']
    actual = fingerprints(path for scene in SCENES for path in scene_files(scene).values())
    assert all(expected[path] == digest for path, digest in actual.items())
    return {**actual, **fingerprints([ROUND11])}


def interpolate_x(raster, u, v):
    """Interpolate on one rectified epipolar row, in native pixel centers."""
    low = np.floor(u).astype(np.intp)
    fraction = u - low
    return (1 - fraction) * raster[v, low] + fraction * raster[v, low + 1]


def patch_metrics(left, right, v, u_left, u_right):
    delta_y, delta_x = np.ogrid[-2:3, -2:3]
    y = v + delta_y
    columns = u_right + delta_x
    floor = np.floor(columns).astype(int)
    fraction = (columns - floor)[..., None]
    lrgb = left[y, u_left + delta_x].astype(float)
    rrgb = (1 - fraction) * right[y, floor] + fraction * right[y, floor + 1]
    mae = float(np.mean(np.abs(lrgb - rrgb)))
    weights = np.array([.299, .587, .114])
    left_gray = lrgb @ weights
    right_gray = rrgb @ weights
    std_left, std_right = left_gray.std(), right_gray.std()
    zncc = None
    if min(std_left, std_right) >= 4:
        left_centered = left_gray - left_gray.mean()
        right_centered = right_gray - right_gray.mean()
        zncc = float(np.mean(left_centered * right_centered) / (std_left * std_right))
    return dict(rgb_mae=mae, gray_std_left=float(std_left), gray_std_right=float(std_right), zncc=zncc)


def point(u, v, disp_left, disp_right, left, right, focal_baseline):
    row = dict(u_left=u, v=v)
    disparity = float(disp_left[v, u])
    if not np.isfinite(disparity) or disparity <= 0:
        return dict(row, status='left_disparity_invalid')
    u_right = u - disparity
    left_z = focal_baseline / disparity
    row.update(disparity_left_px=disparity, u_right=u_right, left_ref_z_m=left_z)
    # The right RGB patch needs a further neighbor even for integer projection.
    if not 2 <= u_right < left.shape[1] - 3:
        return dict(row, status='right_patch_out_of_frame')
    low = int(np.floor(u_right))
    ds = disp_right[v, low:low + 2]
    if not np.all(np.isfinite(ds) & (ds > 0)):
        return dict(row, status='right_disparity_invalid')
    row.update(disparity_right0_px=float(ds[0]), disparity_right1_px=float(ds[1]))
    if abs(float(ds[1]) - float(ds[0])) > 1:
        return dict(row, status='right_disparity_jump')
    right_d = float(interpolate_x(disp_right, u_right, v))
    right_z = focal_baseline / right_d
    cycle = abs(u_right + right_d - u)
    mismatch = abs(right_z - left_z) / left_z
    row.update(disparity_right_px=right_d, right_ref_z_m=right_z, cycle_px=cycle, ref_z_relative_gap=mismatch)
    if cycle > 1 or mismatch > .01:
        return dict(row, status='reference_cycle_or_depth_gap')
    row.update(patch_metrics(left, right, v, u, u_right))
    if row['rgb_mae'] > 30:
        return dict(row, status='rgb_patch_difference')
    if row['zncc'] is not None and row['zncc'] < .60:
        return dict(row, status='rgb_patch_correlation')
    return dict(row, status='accepted')


def length(camera, u, v, z):
    u, v, z = [np.asarray(values, dtype=float) for values in (u, v, z)]
    xyz = np.stack(camera.at_depth(u, v, z), axis=-1)
    return np.linalg.norm(xyz[..., 1, :] - xyz[..., 0, :], axis=-1)


def segments(rows, left, right, width, height):
    by_xy = {(r['u_left'], r['v']): r for r in rows if r['status'] == 'accepted'}
    pairs = []
    for (u, v), first in by_xy.items():
        for dx, dy in OFFSETS:
            second = by_xy.get((u + STEP * dx, v + STEP * dy))
            if second is None:
                continue
            endpoints = (first, second)
            vs = [r['v'] for r in endpoints]
            left_z = [r['left_ref_z_m'] for r in endpoints]
            left_ref = float(length(left, [r['u_left'] for r in endpoints], vs, left_z))
            right_ref = float(length(right, [r['u_right'] for r in endpoints], vs,
                                     [r['right_ref_z_m'] for r in endpoints]))
            ref = (left_ref + right_ref) / 2
            if not .08 <= ref <= 2:
                continue
            axial = abs(left_z[1] - left_z[0]) / left_ref
            group = 'nearly_equal_depth' if axial <= .25 else 'axial' if axial >= .75 else 'intermediate'
            pairs.append(dict(scene=first['scene'], pair_id=len(pairs), a=first['point_id'], b=second['point_id'],
                              dx=dx, dy=dy, reference_left_m=left_ref, reference_right_m=right_ref,
                              reference_m=ref, axial_fraction=axial, group=group, role='evaluation'))
    by_id = {r['point_id']: r for r in rows}
    center = np.array([(width - 1) / 2, (height - 1) / 2])

    def center_distance(pair):
        pts = [by_id[pair[key]] for key in ('a', 'b')]
        middle = np.mean([(pt['u_left'], pt['v']) for pt in pts], axis=0)
        return float(np.sum((middle - center) ** 2)), pair['pair_id']

    anchor = min((r for r in pairs if (r['dx'], r['dy']) in {(2, 0), (0, 2)}), key=center_distance)
    anchor_endpoints = {anchor['a'], anchor['b']}
    for pair in pairs:
        if {pair['a'], pair['b']} & anchor_endpoints:
            pair['role'] = 'anchor_overlap'
    anchor['role'] = 'anchor'
    assert any(r['role'] == 'evaluation' for r in pairs)
    return pairs


def freeze(folder):
    points, pairs, scenes = [], [], []
    for scene in SCENES:
        files = scene_files(scene)
        calib = calibration(files['calib.txt'])
        left_camera, right_camera = calib['left'], calib['right']
        assert left_camera == right_camera and calib['doffs_px'] == 0 and calib['baseline_m'] > 0
        left, right = [read_rgb(files[f'im{i}.png']) for i in (0, 1)]
        (disp_left, _), (disp_right, _) = [decode_pfm(files[f'disp{i}.pfm'].read_bytes()) for i in (0, 1)]
        height, width = left.shape[:2]
        assert disp_left.shape == disp_right.shape == right.shape[:2] == (height, width)
        assert sorted((left_camera.height, left_camera.width)) == sorted((height, width))
        focal_baseline = left_camera.fx * calib['baseline_m']
        roster = [(u, v) for v in range(STEP // 2, height - 2, STEP)
                  for u in range(STEP // 2, width - 2, STEP)]
        scene_points = [dict(scene=scene, point_id=i, **point(u, v, disp_left, disp_right, left, right, focal_baseline))
                        for i, (u, v) in enumerate(roster)]
        scene_pairs = segments(scene_points, left_camera, right_camera, width, height)
        scenes.append(dict(scene=scene, height=height, width=width, baseline_m=calib['baseline_m'],
                           swapped_calib_dimensions=(height, width) != (left_camera.height, left_camera.width),
                           points=dict(Counter(r['status'] for r in scene_points)),
                           pairs=dict(Counter(r['role'] for r in scene_pairs))))
        points.extend(scene_points)
        pairs.extend(scene_pairs)
        print(scene, scenes[-1]['points'], scenes[-1]['pairs'], flush=True)
    dev_core.csvout(folder / 'points.csv', points)
    dev_core.csvout(folder / 'pairs.csv', pairs)
    return dict(scenes=scenes, point_count=len(points), pair_count=len(pairs),
                evaluation_pairs=sum(r['role'] == 'evaluation' for r in pairs))
