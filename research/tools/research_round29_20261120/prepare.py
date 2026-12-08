"""Freeze camera motions, exact common points, and photographed tracks."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from records import CAMERA_MATH, HERE, PROJECT, R20, R28, TOOLS, bound, checked, csv_rows, dump, load
from records import running, stage_folder, verify_hashes
from camera_math import in_camera, inside, pixels, project, rays
from research_round28_20261120.capture import freeze_clip
from research_round28_20261120.synthetic import H, K, W, surfaces, trace

BASELINES = (.025, .05, .10, .20, .40)
MOTIONS = ('lateral', 'forward')
YAW = 8


def shift_layout(layout, center):
    shifted = []
    for label, normal, offset, extent, tile in layout:
        if extent is not None:
            x, y, half_w, half_h = extent
            extent = (x - center[0], y - center[1], half_w, half_h)
        shifted.append((label, normal, offset - np.dot(normal, center), extent, tile))
    return shifted


def render(grid_rays, layout, rotation, center):
    relative = shift_layout(layout, center)
    pictures = []
    for dirs in grid_rays:
        directions = dirs @ rotation.T
        depths, labels = trace(directions, relative)
        world = directions * depths[..., None] + center
        rgb = np.zeros((*labels.shape, 3), np.uint8)
        for label, _, _, _, tile in layout:
            u = world[..., 0]
            v = world[..., 2] if label == 3 else world[..., 1]
            color = cv2.remap(tile, (u * 83 + 110).astype(np.float32), (v * 83 + 85).astype(np.float32),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            if label == 3:
                parity = (np.floor(u / .45) + np.floor(v / .45)) % 2.
                color = np.uint8(color * (1. - .16 * parity[..., None]))
            rgb[labels == label] = color[labels == label]
        pictures.append(rgb)
    return np.rint(np.mean(pictures, axis=0)).astype(np.uint8)


def clean_visibility(xyz, labels, primary_rays, rotation, center, layout):
    camera = in_camera(xyz, rotation, center)
    uv = project(camera, K)
    ok = inside(uv, W, H, 6.) & (camera[:, 2] > 0.)
    hit, label = trace(rays(uv[ok], K) @ rotation.T, shift_layout(layout, center))
    agree = (np.abs(hit - camera[ok, 2]) < 1.e-8) & (label == labels[ok])
    _, grid_label = trace(primary_rays @ rotation.T, shift_layout(layout, center))
    x, y = np.floor(uv[ok]).astype(int).T
    for dx, dy in ((-2, -2), (3, -2), (-2, 3), (3, 3), (0, 0)):
        agree &= grid_label[y + dy, x + dx] == labels[ok]
    ok[np.flatnonzero(ok)] = agree
    return uv, camera[:, 2], ok


def synthetic_scene(frozen, layout, old_rotation):
    grid = pixels(W, H)
    directions = rays(grid, K)
    samples = [rays(grid + (dx, dy), K) for dx, dy in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25))]
    xyz, groups = frozen['xyz'], frozen['labels']
    frames = [frozen['rgb'][0], frozen['rgb'][old_rotation]]
    # Source textures stay in world coordinates even when the ray origins move.
    rotations = [np.eye(3), frozen['rotations'][old_rotation]]
    zero = np.zeros(3)
    assert np.array_equal(render(samples, layout, rotations[1], zero), frames[1])
    centers = [zero, zero]
    table = [dict(view=1, motion='rotation', baseline_m=0.)]
    for motion in MOTIONS:
        for meters in BASELINES:
            center = np.array([meters, 0., 0.] if motion == 'lateral' else [0., 0., meters])
            frames.append(render(samples, layout, rotations[1], center))
            centers.append(center)
            rotations.append(rotations[1])
            table.append(dict(view=len(frames)-1, motion=motion, baseline_m=meters))
    visibility = [clean_visibility(xyz, groups, directions, rot, center, layout)
                  for rot, center in zip(rotations, centers, strict=True)]
    uv, depth, keep = (np.stack(items) for items in zip(*visibility, strict=True))
    common = keep.all(axis=0)
    calibration = frozen['calibration'][common]
    assert int(common.sum()) >= 3000 and calibration.sum() >= 500
    data = dict(rgb=np.stack(frames), k=K, rotation=np.stack(rotations), center=np.stack(centers),
                uv=uv[:, common], z=depth[:, common], xyz=xyz[common], labels=groups[common],
                anchor=calibration, ids=np.flatnonzero(common), round28_views=np.array([0, old_rotation]))
    np.testing.assert_allclose(xyz[common, 2], depth[0, common], atol=1.e-12)
    return table, data


def synthetic_phase(target):
    geom, pred = R28/'render-001', R28/'render-depth-001'
    parents = [*bound(geom), *bound(pred)]
    sources = [Path(__file__), CAMERA_MATH, TOOLS/'research_round28_20261120/synthetic.py',
               TOOLS/'research_round18_20261120/scene.py']
    cases = load(geom/'scenes.json')
    with running(target, sources, parents, dict(motion=MOTIONS, baselines=BASELINES, fixed_yaw=YAW)):
        table = []
        for index, case in enumerate(cases):
            selected = next(row['view'] for row in case['views']
                            if (row['axis'], row['deg'], row['variant']) == ('yaw', YAW, 'direct'))
            name = case['case']
            with np.load(geom/f'{name}.npz', allow_pickle=False) as frozen:
                views, data = synthetic_scene(frozen, surfaces(index), selected)
            np.savez_compressed(target/f'{name}.npz', **data)
            table.append(dict(case=name, family=case['family'], views=views,
                              samples=len(data['ids']), anchors=int(data['anchor'].sum())))
            print(name, len(data['ids']), flush=True)
        dump(target/'roster.json', table)


def real_phase(target):
    frozen, measured = R20/'freeze-001', R20/'score-001'
    roster, tracks = frozen/'pose_roster.json', measured/'tracks.csv'
    original = [load(folder/'run.json') for folder in (frozen, measured)]
    assert all(parent['status'] == 'completed' for parent in original)
    prior = {name: sha for parent in original for name, sha in parent['output_sha256'].items()}
    rows = csv_rows(tracks)
    clips = load(roster)
    files = [roster, tracks]
    counts = {name: sum(clip['kind'] == name for clip in clips) for name in ('push', 'rotation')}
    assert counts == {'push': 11, 'rotation': 10}
    for clip in clips:
        native = frozen/'native_inputs'/clip['sequence']
        files.extend(native/depth['file'] for depth in clip['depths'])
        files.extend(native/clip['frames'][depth['index']]['rgb_file'] for depth in clip['depths'])
    verify_hashes({file.relative_to(PROJECT).as_posix(): prior[file.relative_to(PROJECT).as_posix()] for file in files})
    r28 = R28/'capture-001'
    frozen_round28 = checked(r28)
    sources = [Path(__file__), CAMERA_MATH, TOOLS/'research_round28_20261120/capture.py',
               TOOLS/'research_round20_20261120/measure.py', TOOLS/'research_round19_20261120/motion_fit.py']
    files.extend((frozen/'run.json', measured/'run.json', r28/'run.json',
                  *(PROJECT/name for name in frozen_round28['output_sha256'])))
    with running(target, sources, files, dict(counts=counts, assignment_square_px=24)):
        table = []
        for clip in clips:
            name = clip['clip']
            subset = [row for row in rows if row['clip'] == name
                      and row['variant'] == ('real_push' if clip['kind'] == 'push' else 'real_rotation')]
            data, pairs, _ = freeze_clip(clip, frozen, subset)
            if clip['kind'] == 'rotation':
                with np.load(r28/f'{name}.npz', allow_pickle=False) as previous:
                    for key in ('rgb', 'intrinsics', 'xy', 'rotations', 'centers'):
                        np.testing.assert_array_equal(data[key], previous[key])
            for pair in pairs:
                pair['kind'] = clip['kind']
                relative = data['centers'][pair['view']]
                pair['lateral_m'] = float(np.linalg.norm(relative[:2]))
                pair['forward_m'] = float(relative[2])
            data['anchor'] = (np.floor(data['xy'][0]/24.).astype(int).sum(axis=1) % 2) == 0
            table.extend(pairs)
            np.savez_compressed(target/f'{name}.npz', **data)
            print(name, [(p['endpoint'], p['tracks']) for p in pairs], flush=True)
        assert len(table) == 42
        dump(target/'roster.json', table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('geometry', 'capture'))
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (synthetic_phase if args.stage == 'geometry' else real_phase)(stage_folder(args.stage, args.attempt))


if __name__ == '__main__':
    main()
