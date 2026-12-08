"""Render pure rotations from textured planes and freeze common physical rays."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera_math import in_camera, inside, pixels, project, rays
from records import HERE, TOOLS, dump, running, stage_folder
from research_round18_20261120.scene import texture

W, H = 448, 320
K = np.array([[388., 0., (W - 1) / 2.], [0., 388., (H - 1) / 2.], [0., 0., 1.]])
EYE = np.eye(3)
POSES = (('yaw', -16), ('yaw', -8), ('yaw', 8), ('yaw', 16), ('roll', 16))
PALETTE = ((153, 165, 161), (176, 115, 91), (83, 134, 158), (172, 155, 124))


def surfaces(index):
    rng = np.random.default_rng(320128 + index)
    floor = index >= 6
    slope = float(rng.uniform(-.32, .32))
    alternate = 1 if index % 2 else -1
    params = [
        (0, (-slope, rng.uniform(-.14, .14), 1.), 4.8 + .25 * (index % 4), None),
        (1, (-.16 * alternate, 0., 1.), 2.65 + .18 * (index % 3),
         (-.43 * alternate, -.28, .46, .50)),
        (2, (.23 * alternate, .09, 1.), 3.55 + .17 * (index % 4),
         (.68 * alternate, .09, .48, .66)),
    ]
    if floor:
        params.append((3, (0., 1., 0.), .96 + .13 * (index % 3), None))
    return [(idx, np.asarray(norm), float(signed), extent, texture(32028000 + 9 * index + idx, PALETTE[idx]))
            for idx, norm, signed, extent in params]


def trace(directions, layout):
    depth = np.full(directions.shape[:-1], np.inf)
    labels = np.full(depth.shape, 255, np.uint8)
    for label, normal, offset, extent, _ in layout:
        cosine = directions @ normal
        hit = offset / np.where(cosine > 1.e-10, cosine, 1.)
        accept = (cosine > 1.e-10) & (hit < depth)
        if extent is not None:
            x, y, half_w, half_h = extent
            accept &= np.abs(directions[..., 0] * hit - x) < half_w
            accept &= np.abs(directions[..., 1] * hit - y) < half_h
        depth[accept] = hit[accept]
        labels[accept] = label
    assert np.isfinite(depth).all()
    return depth, labels


def raster(grid, intrinsic, rotation, layout, aa):
    colors = []
    offsets = ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)) if aa else ((0., 0.),)
    for offset in offsets:
        world_dirs = rays(grid + offset, intrinsic) @ rotation.T
        depth, labels = trace(world_dirs, layout)
        xyz = world_dirs * depth[..., None]
        image = np.zeros((*grid.shape[:2], 3), np.uint8)
        for label, _, _, _, tile in layout:
            u, v = ((xyz[..., 0], xyz[..., 2]) if label == 3 else (xyz[..., 0], xyz[..., 1]))
            if label == 3:
                parity = (np.floor(u / .45) + np.floor(v / .45)) % 2.
            else:
                parity = np.zeros_like(u)
            rgb = cv2.remap(tile, np.float32(u * 83. + 110), np.float32(v * 83. + 85),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            rgb = np.uint8(rgb * (1. - .16 * parity[..., None]))
            image[labels == label] = rgb[labels == label]
        colors.append(image)
    return np.rint(np.mean(colors, axis=0)).astype(np.uint8)


def off_axis(rotation):
    position = K[:2, 2]
    probe = np.array([position, position + (1.e-3, 0.), position + (0., 1.e-3)])
    mapped = project(rays(probe, K) @ rotation.T, K)
    scale = (mapped[1:] - mapped[0]).T / 1.e-3
    assert abs(scale[0, 1]) < 1.e-9 and abs(scale[1, 0]) < 1.e-9
    affine = np.eye(3)
    affine[:2, :2] = np.diag(np.diag(scale))
    affine[:2, 2] = mapped[0] - affine[:2, :2] @ position
    return np.linalg.solve(affine, K)


def compare_layout(index):
    layout = surfaces(index)
    grid = pixels(W, H)
    k_wide = K.copy()
    k_wide[:2, 2] += (240, 140)
    wide = raster(pixels(W + 480, H + 280), k_wide, EYE, layout, aa=True)
    frames = [raster(grid, K, EYE, layout, aa=True)]
    cams, rotations = [K], [EYE]
    table = [dict(view=0, axis='identity', deg=0, variant='base')]
    photometry = []
    forward = rays(grid, K)
    for axis, deg in POSES:
        rotation = Rotation.from_euler({'yaw': 'y', 'roll': 'z'}[axis], deg, degrees=True).as_matrix()
        direct = raster(grid, K, rotation, layout, aa=True)
        coordinate = project(forward @ rotation.T, k_wide)
        assert inside(coordinate.reshape(-1, 2), wide.shape[1], wide.shape[0], 2.).all()
        warped = cv2.remap(wide, np.float32(coordinate[..., 0]), np.float32(coordinate[..., 1]), cv2.INTER_LINEAR)
        photos = [('direct', direct, K, rotation), ('warp', warped, K, rotation)]
        if axis == 'yaw':
            crop_k = off_axis(rotation)
            photos.append(('off_axis', raster(grid, crop_k, EYE, layout, aa=True), crop_k, EYE))
        for choice, image, calib, pose in photos:
            table.append(dict(view=len(frames), axis=axis, deg=deg, variant=choice))
            frames.append(image)
            cams.append(calib)
            rotations.append(pose)
        delta = np.abs(direct.astype(np.int16) - warped)
        photometry.append(dict(axis=axis, deg=deg, mae_gray=float(delta.mean()), p95_gray=float(np.percentile(delta, 95))))

    depth, labels = trace(forward, layout)
    true = forward * depth[..., None]
    stride = 4
    sampled = grid[2::stride, 2::stride].reshape(-1, 2)
    world = true[2::stride, 2::stride].reshape(-1, 3)
    groups = labels[2::stride, 2::stride].ravel()
    ids = np.arange(len(sampled))
    calibration = ((sampled[:, 0] - 2) / stride).astype(int) % 4 == ((sampled[:, 1] - 2) / stride).astype(int) % 4
    def away_from_edge(points, intrinsic, rotation):
        uv = project(in_camera(points, rotation, 0.), intrinsic)
        corner = pixels(W, H)
        view_label = trace(rays(corner, intrinsic) @ rotation.T, layout)[1]
        floor = np.floor(uv).astype(int)
        inside_frame = inside(uv, W, H, 3.)
        center = floor[inside_frame]
        for dx, dy in ((-2, -2), (3, -2), (-2, 3), (3, 3), (0, 0)):
            inside_frame[np.flatnonzero(inside_frame)] &= (
                view_label[np.clip(floor[inside_frame, 1] + dy, 0, H - 1),
                           np.clip(floor[inside_frame, 0] + dx, 0, W - 1)] == groups[inside_frame])
        assert len(center) >= int(inside_frame.sum())
        return inside_frame

    common = np.logical_and.reduce([away_from_edge(world, calib, pose) for view, (calib, pose) in
                                    enumerate(zip(cams, rotations, strict=True)) if table[view]['variant'] != 'warp'])
    assert common.sum() > 1300
    pair_a, pair_b = [], []
    idx = np.full(depth.shape, -1, dtype=np.int32)
    points = sampled.astype(int)
    idx[points[:, 1], points[:, 0]] = ids
    for dx, dy in ((3 * stride, 0), (0, 3 * stride)):
        uv = points + (dx, dy)
        valid = common & inside(uv, W, H, 1.)
        source = ids[valid]
        target = idx[uv[valid, 1], uv[valid, 0]]
        assert (target >= 0).all()
        mask = common[target] & ((groups[source] == 1) | (groups[source] == 2) |
                                 (groups[target] == 1) | (groups[target] == 2))
        mask &= (groups[source] != groups[target]) & (np.abs(world[source, 2] - world[target, 2]) > .2)
        pair_a.extend(source[mask])
        pair_b.extend(target[mask])
    pairs = np.column_stack((pair_a, pair_b)).astype(np.int32)
    assert len(pairs) >= 20
    return dict(rgb=np.stack(frames), intrinsics=np.stack(cams), rotations=np.stack(rotations), xy=sampled,
                xyz=world, labels=groups, common=common, calibration=calibration, edges=pairs,
                axial_reference=depth, plane_normal=layout[0][1]), table, photometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = stage_folder('render', args.attempt)
    sources = [Path(__file__), HERE / 'camera_math.py', TOOLS / 'research_round18_20261120/scene.py']
    with running(folder, sources, (), dict(views=POSES, layouts=12, width=W, height=H)):
        scene_rows = []
        for index in range(12):
            arrays, meta, brightness = compare_layout(index)
            case = f'layout-{index + 1:02}'
            np.savez_compressed(folder / f'{case}.npz', **arrays)
            scene_rows.append(dict(case=case, family='wall' if index < 6 else 'floor_wall', views=meta,
                                   common=int(arrays['common'].sum()), edge_pairs=len(arrays['edges']), photometry=brightness))
            print(case, int(arrays['common'].sum()), len(arrays['edges']), flush=True)
        dump(folder / 'scenes.json', scene_rows)


if __name__ == '__main__':
    main()
