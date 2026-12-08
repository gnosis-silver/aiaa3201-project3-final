"""Freeze endpoint menus and RGB choices before loading range references."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from paths31 import FROZEN, GEOMETRY, HERE, SCENES, TOOLS, csv_rows, dump, experiment, load, parent_inputs
from paths31 import read_rgb, scene_files, stage, stereo_inputs


OFFSETS = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (-1, 1))
SHELLS = [(t, h) for radius in (.24, .48, .72) for h in (-radius, radius) for t in (-.52, -.26, 0., .26, .52)]
PATH_STEPS = np.linspace(0., 1., 25, dtype=np.float32)
GATE = 12.
BORDER = 5


def synthetic_segments(width, height):
    step = 40
    grid = [(x, y) for y in range(36, height-28, step) for x in range(36, width-28, step)]
    known = set(grid)
    return np.asarray([(first, (x + dx*step, y + dy*step)) for first in grid for x, y in [first]
                       for dx, dy in OFFSETS if (x + dx*step, y + dy*step) in known], dtype=np.int32)


def sample_paths(lab, a, b):
    shape = a.shape[:-1]
    points = a[..., None, :] + PATH_STEPS[:, None] * (b - a)[..., None, :]
    x, y = [p.reshape(-1, len(PATH_STEPS)).astype(np.float32) for p in (points[..., 0], points[..., 1])]
    color = cv2.remap(lab, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = np.linalg.norm(np.diff(color, axis=1), axis=2)
    return np.partition(diff, -3, axis=1)[:, -3:].mean(axis=1).reshape(shape)


def global_anchors(ends, width, height):
    center = np.array([(width-1.)/2., (height-1.)/2.])
    steps = np.array([(0, 0), (0, -16), (-16, 0), (16, 0), (0, 16), (-16, -16), (16, 16)])
    choices = np.rint(center + steps).astype(np.int32)
    separation = np.linalg.norm(ends[:, :, None, :] - choices, axis=-1).min(axis=1)
    assert ((separation >= 8.).any(axis=1)).all()
    return choices[np.argmax(separation >= 8., axis=1)]


def select(rgb, ends):
    height, width = rgb.shape[:2]
    mid = ends.mean(axis=1)
    along = ends[:, 1] - ends[:, 0]
    tangent = along[:, None, :]
    normal = np.stack((-along[:, 1], along[:, 0]), axis=1)[:, None, :]
    t, h = np.array(SHELLS).T
    corners = np.rint(mid[:, None, :] + t[:, None]*tangent + h[:, None]*normal).astype(np.int32)
    limits = np.array([width-BORDER-1, height-BORDER-1])
    valid = ((corners >= BORDER) & (corners <= limits)).all(axis=2)
    menu = np.clip(corners, BORDER, limits)
    distance = np.linalg.norm(menu-mid[:, None, :], axis=2) / np.linalg.norm(along, axis=1)[:, None]
    assert valid.any(axis=1).all()
    lab = cv2.cvtColor(rgb.astype(np.float32)/255., cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 0), 1.5)
    barrier = np.empty(distance.shape, dtype=np.float32)
    central = np.empty(len(ends), dtype=np.float32)
    for start in range(0, len(ends), 192):
        take = slice(start, start + 192)
        path_a, path_b = (np.broadcast_to(ends[take, i, None], menu[take].shape) for i in (0, 1))
        barrier[take] = np.maximum(sample_paths(lab, path_a, menu[take]), sample_paths(lab, path_b, menu[take]))
        central[take] = sample_paths(lab, ends[take, 0], ends[take, 1])
    nearest = np.argmin(np.where(valid, distance, np.inf), axis=1)
    ranking = np.where(valid, barrier + 4.*distance, np.inf)
    rgb_pick = np.argmin(ranking, axis=1)
    trust = np.maximum(central, barrier[np.arange(len(ends)), rgb_pick])
    return dict(ends=ends, menu=menu, valid=valid, distance=distance, barrier=barrier, central=central,
                nearest=nearest, rgb_pick=rgb_pick, trust=trust, global_anchor=global_anchors(ends, width, height))


def real_segments():
    index = {(p['scene'], p['point_id']): (int(p['u_left']), int(p['v'])) for p in csv_rows(FROZEN / 'points.csv')}
    lists = {scene: [] for scene in SCENES}
    for row in csv_rows(FROZEN / 'pairs.csv'):
        if row['role'] == 'evaluation':
            scene = row['scene']
            lists[scene].append((int(row['pair_id']), [index[scene, row[end]] for end in ('a', 'b')]))
    assert sum(map(len, lists.values())) == 15347
    return lists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    inputs = [*parent_inputs([(GEOMETRY, ('roster.json', '*.npz'))]), *stereo_inputs()]
    prefix = TOOLS / 'research_round17_20261119'
    sources = [HERE / 'paths31.py', prefix / 'correspondences.py']
    folder = stage('selection', args.attempt)
    with experiment(folder, sources, inputs, dict(shells=SHELLS, evidence_gate=GATE, path_samples=len(PATH_STEPS))):
        roster = []
        for row in load(GEOMETRY / 'roster.json'):
            scene = row['case']
            with np.load(GEOMETRY / f'{scene}.npz', allow_pickle=False) as data:
                rgb = data['rgb'][0]
            ends = synthetic_segments(rgb.shape[1], rgb.shape[0])
            np.savez_compressed(folder / f'{scene}.npz', ids=np.arange(len(ends)), **select(rgb, ends))
            roster.append(dict(domain='synthetic', scene=scene, offered=len(ends)))
        for scene, rows in real_segments().items():
            ids, pixels = zip(*rows, strict=True)
            rgb = read_rgb(scene_files(scene)['im0.png'])
            np.savez_compressed(folder / f'{scene}.npz', ids=ids, **select(rgb, np.asarray(pixels, dtype=np.int32)))
            roster.append(dict(domain='stereo', scene=scene, offered=len(ids)))
            print(scene, len(ids), 'frozen endpoint menus', flush=True)
        dump(folder / 'roster.json', roster)


if __name__ == '__main__':
    main()
