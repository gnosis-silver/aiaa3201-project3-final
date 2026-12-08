"""Construct three physical line lengths with one shared image and range reading."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from paths31 import CAMERA, GEOMETRY, GEOMETRY_DEPTH, HERE, dump, experiment, parent_inputs, stage
from camera_math import backproject, pixels, project
from reference import length


SCENE = 'layout-07'
XY = np.array([[142, 172], [311, 172], [214, 151]], dtype=int)
METERS = 3.20
STEP_U = 251


def build(image, intrinsic, prediction):
    grid = pixels(image.shape[1], image.shape[0])
    u, _ = np.moveaxis(grid, -1, 0)
    depths = {'flat': np.full(u.shape, METERS),
              'tilted': METERS / (1. + .9*(u-XY[2, 0])/intrinsic[0, 0]),
              'split': np.where(u < STEP_U, METERS, 4.)}
    shared = np.r_[XY[0, :], XY[1, :]].reshape(1, 2, 2)
    original = prediction[XY[:2, 1], XY[:2, 0]][None].astype(np.float64)
    reading_pred = prediction[XY[2, 1], XY[2, 0]]
    estimate = float(length(shared, original, intrinsic)[0] * METERS / reading_pred)
    pending, lengths = {}, {}
    for label, z in depths.items():
        xyz = backproject(grid, z, intrinsic)
        projected = project(xyz, intrinsic)
        indices = np.rint(projected).astype(np.int32)
        np.testing.assert_array_equal(indices, grid)
        # Each visible surface uses a texture defined in this reference view.
        rendered = image[indices[..., 1], indices[..., 0]]
        np.testing.assert_array_equal(rendered, image)
        zz = z[XY[:, 1], XY[:, 0]]
        assert zz[2] == METERS
        lengths[label] = float(length(shared, zz[None, :2], intrinsic)[0])
        pending[f'{label}_z'] = z
        pending[f'{label}_rgb'] = rendered
    separated = max(lengths.values()) - min(lengths.values())
    info = dict(scene=SCENE, endpoint_and_anchor_uv=XY.tolist(), anchor_z_m=METERS, seam_u_px=STEP_U,
                length_m=lengths, equal_input_prediction_m=estimate,
                single_output_error_floor_cm=50.*separated,
                flat_vs_split_error_floor_cm=50.*abs(lengths['flat']-lengths['split']))
    return pending, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    files = parent_inputs([(GEOMETRY, (f'{SCENE}.npz',)), (GEOMETRY_DEPTH, (f'{SCENE}.npy',))])
    output = stage('ambiguity', args.attempt)
    with experiment(output, [Path(__file__), CAMERA, HERE/'paths31.py', HERE/'reference.py'], files,
                    dict(scene=SCENE, range_m=METERS, endpoints=XY.tolist(), plane_seam=STEP_U)):
        with np.load(GEOMETRY / f'{SCENE}.npz', allow_pickle=False) as data:
            image, intrinsic = data['rgb'][0], data['k']
        pred = np.load(GEOMETRY_DEPTH / f'{SCENE}.npy', mmap_mode='r', allow_pickle=False)[0]
        arrays, info = build(image, intrinsic, pred)
        np.savez_compressed(output / 'geometry.npz', intrinsic=intrinsic, **arrays)
        ok = cv2.imwrite(str(output/'shared-rgb.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        assert ok
        dump(output / 'summary.json', info)
        print(info, flush=True)


if __name__ == '__main__':
    main()
