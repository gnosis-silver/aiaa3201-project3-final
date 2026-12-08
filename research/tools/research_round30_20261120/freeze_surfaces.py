"""Freeze RGB-D evaluation planes and corresponding anchor exclusion masks."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from workspace import CAMERA, CAPTURE, REFERENCE, dump, experiment, load, parent_inputs, stage_folder
from camera_math import backproject, in_camera, in_reference, inside, pixels, project
from research_round28_20261120.capture import texture_support


GRID_STEP = 4
MIN_REGION = 280
MIN_VISIBLE = 24
MAX_PLANES = 5
RANSAC_TRIALS = 384
GUARD_RADIUS = 4
OPEN = np.ones((3, 3), np.uint8)
GUARD = np.ones((2 * GUARD_RADIUS + 1, 2 * GUARD_RADIUS + 1), np.uint8)


def cloud(depth, k):
    height, width = depth.shape
    uv = pixels(width, height)
    continuous, _ = texture_support(depth, uv.reshape(-1, 2))
    valid = (depth >= .45) & (depth <= 6.)
    return backproject(uv, depth, k), valid, continuous.reshape(depth.shape)


def coplanar(xyz, normal, offset):
    threshold = np.maximum(.012, .008 * xyz[..., 2])
    return np.abs(xyz @ normal - offset) <= threshold


def fit_plane(points, rng):
    triples = points[rng.integers(len(points), size=(RANSAC_TRIALS, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    sizes = np.linalg.norm(normals, axis=1)
    usable = sizes > .006
    if not usable.any():
        return None
    normals = normals[usable] / sizes[usable, None]
    offsets = (normals * triples[usable, 0]).sum(axis=1)
    distance = np.abs(points @ normals.T - offsets)
    radius = np.maximum(.012, .008 * points[:, 2])
    count = (distance <= radius[:, None]).sum(axis=0)
    top = np.argmax(count)
    normal, offset = normals[top], offsets[top]
    for _ in range(2):
        fit = points[coplanar(points, normal, offset)]
        if len(fit) < MIN_VISIBLE:
            return None
        center = fit.mean(axis=0)
        difference = fit - center
        _, vectors = np.linalg.eigh(difference.T @ difference)
        normal = vectors[:, 0]
        offset = float(center @ normal)
    return normal, offset


def prominent_planes(xyz, continuous, seed):
    rng = np.random.default_rng(seed)
    available = continuous.copy()
    planes = []
    for _ in range(MAX_PLANES + 4):
        sample = xyz[::GRID_STEP, ::GRID_STEP][available[::GRID_STEP, ::GRID_STEP]]
        if len(sample) < 2 * MIN_VISIBLE:
            break
        plane = fit_plane(sample, rng)
        if plane is None:
            break
        normal, offset = plane
        support = available & coplanar(xyz, normal, offset)
        available &= ~support
        opened = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_OPEN, OPEN)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if count == 1:
            continue
        index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        if stats[index, cv2.CC_STAT_AREA] >= MIN_REGION:
            planes.append((normal, offset, labels == index))
        if len(planes) == MAX_PLANES:
            break
    return planes


def buffered(mask):
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, OPEN)
    return cv2.dilate(closed, GUARD).astype(bool)


def visible(depth, coords):
    return inside(coords, depth.shape[1], depth.shape[0], 3.)


def hits(mask, uv):
    height, width = mask.shape
    x, y = np.rint(uv).astype(np.intp).T
    available = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    result = np.zeros(len(x), dtype=bool)
    result[available] = mask[y[available], x[available]]
    return result


def shared_surface(depth1, uv0, z0, xyz0, k, rotation, center):
    xyz1 = in_camera(xyz0, rotation, center)
    correct = xyz1[:, 2] > .25
    xyz1, uv0, z0 = xyz1[correct], uv0[correct], z0[correct]
    uv1 = project(xyz1, k)
    can_sample, z1 = texture_support(depth1, uv1)
    keep = can_sample & (np.abs(z1 - xyz1[:, 2]) <= np.maximum(.04, .025 * z1))
    backward = in_reference(backproject(uv1[keep], z1[keep], k), rotation, center)
    valid = ((backward[:, 2] > .25) &
             (np.abs(backward[:, 2] - z0[keep]) <= np.maximum(.04, .025 * z0[keep])))
    keep[np.flatnonzero(keep)] = valid
    return np.stack((uv0[keep], uv1[keep])), np.stack((z0[keep], z1[keep]))


def freeze_clip(data, pairs, seed):
    depth = data['registered_depth'].astype(np.float64)
    xy, k = data['xy'], data['intrinsics'][0]
    rotations, centers = data['rotations'], data['centers']
    xyz, valid, continuous = (np.stack(part) for part in zip(*(cloud(frame, k) for frame in depth), strict=True))
    plans = prominent_planes(xyz[0], continuous[0], seed)
    height, width = depth.shape[1:]
    grid = pixels(width, height)
    sample = np.zeros((height, width), dtype=bool)
    sample[::GRID_STEP, ::GRID_STEP] = True
    arrays, rows = {}, []
    for plane_id, (normal, offset, area) in enumerate(plans):
        plane = f'p{plane_id}'
        arrays[f'{plane}_coefficients'] = np.r_[normal, offset]
        arrays[f'{plane}_region'] = area
        first_guard = buffered(valid[0] & coplanar(xyz[0], normal, offset))
        arrays[f'{plane}_guard0'] = first_guard
        sample_mask = cv2.erode(area.astype(np.uint8), OPEN).astype(bool) & sample
        uv0, z0, xyz0 = grid[sample_mask], depth[0][sample_mask], xyz[0][sample_mask]
        for pair in pairs:
            view = pair['view']
            tag = f'{plane}_v{view}'
            rotation, center = rotations[view], centers[view]
            world = in_reference(xyz[view], rotation, center)
            second_guard = buffered(valid[view] & coplanar(world, normal, offset))
            fit = (visible(depth[0], xy[0]) & visible(depth[view], xy[view]) &
                   ~hits(first_guard, xy[0]) & ~hits(second_guard, xy[view]))
            uv, z = shared_surface(depth[view], uv0, z0, xyz0, k, rotation, center)
            arrays.update({f'{tag}_guard1': second_guard, f'{tag}_fit': fit, f'{tag}_uv': uv, f'{tag}_z': z})
            rows.append(dict(clip=pair['clip'], sequence=pair['sequence'], endpoint=pair['endpoint'],
                             view=view, kind=pair['kind'], surface=plane, region_px=int(area.sum()),
                             fit_candidates=int(fit.sum()), test_points=z.shape[1],
                             eligible=z.shape[1] >= MIN_VISIBLE,
                             reference_m=float(np.median(z[0])) if z.shape[1] else None))
    return arrays, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    target = stage_folder('split', args.attempt)
    inputs = parent_inputs([(CAPTURE, ('roster.json', '*.npz'))])
    roster = load(CAPTURE / 'roster.json')
    clips = sorted({pair['clip'] for pair in roster})
    assert len(clips) == 21 and len(roster) == 42
    cv2.setNumThreads(1)
    config = dict(step=GRID_STEP, min_region_px=MIN_REGION, min_shared=MIN_VISIBLE, max_planes=MAX_PLANES,
                  ransac_trials=RANSAC_TRIALS, guard_radius=GUARD_RADIUS)
    with experiment(target, [Path(__file__), CAMERA, REFERENCE], inputs, config):
        table = []
        for index, clip in enumerate(clips):
            pairs = [row for row in roster if row['clip'] == clip]
            with np.load(CAPTURE / f'{clip}.npz', allow_pickle=False) as data:
                arrays, rows = freeze_clip(data, pairs, seed=320130 + index)
            table.extend(rows)
            np.savez_compressed(target / f'{clip}.npz', **arrays)
            print(clip, len(rows), 'surface-pair candidates', sum(row['eligible'] for row in rows),
                  'with reference', flush=True)
        dump(target / 'roster.json', table)


if __name__ == '__main__':
    main()
