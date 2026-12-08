"""Calibrated synthetic camera and independently moving board sequences."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROUND18 = Path(__file__).resolve().parent.parent / 'research_round18_20261120'
sys.path.append(str(ROUND18))
from scene import CENTER, FOCAL, FRAMES, GRID_X, GRID_Y, HEIGHT, WIDTH, array_hash, displacement, inside, texture

CONDITIONS = ('zoom', 'push', 'weak_gap', 'weak_texture', 'object_static_camera', 'zoom_object', 'zoom_object_lateral')
LAYOUTS_PER_SPLIT = 24


def layouts(split):
    if split not in ('calibration', 'holdout'):
        raise ValueError(split)
    seed = 32011900 if split == 'calibration' else 32012900
    for i in range(LAYOUTS_PER_SPLIT):
        rng = np.random.default_rng(seed + i)
        angle = 2 * np.pi * (i % 8 + (.12 if split == 'calibration' else .56)) / 8
        offset = [rng.uniform(45, 64) * np.cos(angle), rng.uniform(22, 31) * np.sin(angle)]
        yield dict(layout=f'{split}-{i:02}', split=split, seed=seed + i,
                   board_center=(CENTER + offset).tolist(), half_width=int(rng.integers(34, 47)),
                   half_height=int(rng.integers(34, 48)), far_m=float(rng.uniform(3.70, 4.30)),
                   gap_m=float(rng.uniform(.70, 1.60)), weak_gap_m=float(rng.uniform(.03, .12)),
                   push_m=float(rng.uniform(.38, .68)), lateral_m=float(rng.uniform(.13, .24)) * (-1) ** i,
                   bg_color=(np.array([151, 158, 155]) + rng.integers(-19, 20, 3)).tolist(),
                   board_color=(np.array([[174, 125, 97], [98, 157, 169], [169, 133, 162]][i % 3])
                                + rng.integers(-18, 19, 3)).tolist())


def textures(layout):
    return (texture(layout['seed'], layout['bg_color']), texture(layout['seed'] + 50_000, layout['board_color']))


def motion(layout, condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    far = layout['far_m']
    near = far - layout['weak_gap_m' if condition == 'weak_gap' else 'gap_m']
    d = displacement(layout['push_m'])
    progress = d / layout['push_m']
    camera = np.zeros(FRAMES)
    f = np.full(FRAMES, FOCAL)
    board = np.zeros(FRAMES)
    side = np.zeros(FRAMES)
    if condition in ('push', 'weak_gap', 'weak_texture'):
        camera = d
    if condition in ('zoom', 'zoom_object', 'zoom_object_lateral'):
        f = FOCAL * far / (far - d)
    if condition == 'object_static_camera':
        board = d
    if condition in ('zoom_object', 'zoom_object_lateral'):
        board = near - (near - d) * (f / FOCAL)
    if condition == 'zoom_object_lateral':
        side = layout['lateral_m'] * progress
    return dict(focal_px=f, camera_z_m=camera, board_z_m=board, board_x_m=side,
                near_m=near - camera - board, far_m=far - camera)


def source_uv(focal, current_z, initial_z, lateral=0.):
    # Use the same numerical precision for projections with algebraically equal magnification.
    scale_inverse = round((FOCAL / initial_z) * current_z / focal, 13)
    u = CENTER[0] + (GRID_X - CENTER[0] - focal * lateral / current_z) * scale_inverse
    v = CENTER[1] + (GRID_Y - CENTER[1]) * scale_inverse
    return u.astype(np.float32), v.astype(np.float32)


def render(layout, condition, bg, fg):
    poses = motion(layout, condition)
    if condition == 'weak_texture':
        fg = np.empty_like(fg)
        fg[...] = layout['board_color']
    frames, masks = [], []
    near, far = poses['near_m'][0], poses['far_m'][0]
    for f, zn, zf, dx in zip(*(poses[key] for key in ('focal_px', 'near_m', 'far_m', 'board_x_m')), strict=True):
        uf, vf = source_uv(f, zf, far)
        un, vn = source_uv(f, zn, near, dx)
        image = cv2.remap(bg, uf, vf, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        board = inside(un, vn, layout['board_center'], layout['half_width'], layout['half_height'])
        surface = cv2.remap(fg, un, vn, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        image[board] = surface[board]
        frames.append(image)
        masks.append(board)
    return np.stack(frames), np.stack(masks), poses


def describe(rgb, masks, poses):
    zn, zf, f = [poses[key] for key in ('near_m', 'far_m', 'focal_px')]
    return dict(rgb_sha256=array_hash(rgb), masks_sha256=array_hash(masks), focal_ratio=float(f[-1] / f[0]),
                camera_delta_m=float(poses['camera_z_m'][-1]), board_delta_m=float(poses['board_z_m'][-1]),
                board_sideways_m=float(poses['board_x_m'][-1]), start_near_m=float(zn[0]), end_near_m=float(zn[-1]),
                start_far_m=float(zf[0]), end_far_m=float(zf[-1]), near_scale=float((f[-1] / f[0]) * (zn[0] / zn[-1])),
                far_scale=float((f[-1] / f[0]) * (zf[0] / zf[-1])))
