"""Create pure optical-center rotations of the same photographed RGB-D frame."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera_math import backproject, in_camera, inside, pixels, project, rays
from capture import texture_support
from records import HERE, TOOLS, bound, dump, load, running, stage_folder

ANGLES = (0, -8, 8)
ZOOM = 1.65


def virtual_views(rgb, depth, source_intrinsic):
    height, width = depth.shape
    grid = pixels(width, height)
    intrinsic = source_intrinsic.copy()
    intrinsic[0, 0] *= ZOOM
    intrinsic[1, 1] *= ZOOM
    intrinsic[:2, 2] = ((width - 1) / 2., (height - 1) / 2.)
    out_rays = rays(grid, intrinsic)
    rotations = Rotation.from_euler('y', np.asarray(ANGLES)[:, None], degrees=True).as_matrix()
    images = []
    for rotation in rotations:
        uv = project(out_rays @ rotation.T, source_intrinsic)
        assert inside(uv.reshape(-1, 2), width, height, 1.01).all()
        images.append(cv2.remap(rgb, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR))

    coords = grid[2::4, 2::4].reshape(-1, 2)
    from_source = project(rays(coords, intrinsic), source_intrinsic)
    clean, z = texture_support(depth, from_source)
    xyz = backproject(from_source, z, source_intrinsic)[clean]
    coords = coords[clean]
    source_pixels = from_source[clean]
    keep = np.ones(len(xyz), dtype=bool)
    for rotation in rotations[1:]:
        keep &= inside(project(in_camera(xyz, rotation, 0.), intrinsic), width, height, 3.)
    assert keep.sum() >= 500
    xyz, coords, source_pixels = xyz[keep], coords[keep], source_pixels[keep]
    calibration = ((coords[:, 0] - 2) / 4).astype(int) % 4 == ((coords[:, 1] - 2) / 4).astype(int) % 4
    return dict(rgb=np.stack(images), intrinsics=np.repeat(intrinsic[None, ...], len(ANGLES), axis=0),
                rotations=rotations, xy=coords, xyz=xyz, calibration=calibration, source_xy=source_pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--capture-attempt', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    capture = stage_folder('capture', args.capture_attempt)
    folder = stage_folder('virtual', args.attempt)
    inputs = bound(capture)
    sources = [Path(__file__), HERE / 'VIRTUAL_CAPTURE.md', HERE / 'capture.py', HERE / 'camera_math.py',
               TOOLS / 'research_round20_20261120/measure.py', TOOLS / 'research_round19_20261120/motion_fit.py']
    sequences = {row['clip']: row['sequence'] for row in load(capture / 'pairs.json')}
    with running(folder, sources, inputs, dict(capture=capture.name, angles=ANGLES, focal_zoom=ZOOM)):
        table = []
        for path in sorted(capture.glob('*.npz')):
            with np.load(path, allow_pickle=False) as source:
                evidence = virtual_views(source['rgb'][0], source['registered_depth'][0], source['intrinsics'][0])
            np.savez_compressed(folder / path.name, **evidence)
            table.append(dict(clip=path.stem, sequence=sequences[path.stem], points=len(evidence['xyz'])))
        dump(folder / 'scenes.json', table)


if __name__ == '__main__':
    main()
