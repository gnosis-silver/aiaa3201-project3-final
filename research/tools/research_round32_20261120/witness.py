"""Test which of the identical-image scenes two reads can distinguish."""

import argparse
from pathlib import Path

import numpy as np

from paths32 import AMBIGUITY, CAMERA, GEOMETRY_DEPTH, bound, dump, experiment, load, stage
from camera_math import pixels, rays
from calculation import length
from freeze import far_endpoint


TILT = .40


def derive(folder):
    source = load(AMBIGUITY/'summary.json')
    anchors = np.asarray(source['endpoint_and_anchor_uv'])
    ends, first = anchors[:2], anchors[2:]
    far, = far_endpoint(ends[None], first, np.array([0]))
    near = 1-far
    z0 = source['anchor_z_m']
    with np.load(AMBIGUITY/'geometry.npz', allow_pickle=False) as data:
        rgb = data['flat_rgb']
        k = data['intrinsic']
        shapes = {name: data[f'{name}_z'] for name in ('flat', 'tilted', 'split')}
        for name in shapes:
            np.testing.assert_array_equal(rgb, data[f'{name}_rgb'])
    # Affine inverse depth defines a plane. The added term vanishes on the
    # projected line through both measured points, keeping their depths fixed.
    grid = pixels(rgb.shape[1], rgb.shape[0])
    u, v = np.moveaxis(grid-first[0], -1, 0)
    du, dv = ends[far]-first[0]
    perpendicular = (dv*u - du*v) / (np.hypot(du, dv)*k[0, 0])
    inverse_z = 1./z0 + TILT*perpendicular
    assert (inverse_z > 0.).all()
    shapes['rotated_plane'] = 1./inverse_z
    directions = rays(ends, k)
    maps = np.load(GEOMETRY_DEPTH/f'{source["scene"]}.npy', mmap_mode='r', allow_pickle=False)
    pred = maps[0, anchors[:, 1], anchors[:, 0]].astype(float)
    fixed_near = pred[near]*z0/pred[2]
    rows = []
    for name, depth in shapes.items():
        physical = depth[anchors[:, 1], anchors[:, 0]]
        assert abs(physical[2]-z0) <= 1.e-12
        line = float(length(*directions, *physical[:2]))
        separate = float(length(directions[near], directions[far], fixed_near, physical[far]))
        rows.append(dict(scene=name, readings_repeat_m=[z0, z0], readings_separate_m=[z0, float(physical[far])],
                         direct_endpoints_m=physical[:2].tolist(), reference_length_m=line,
                         original_placement_length_m=source['equal_input_prediction_m'], varied_placement_length_m=separate))
    table = {row['scene']: row for row in rows}
    flat, rotated = (table[key] for key in ('flat', 'rotated_plane'))
    assert flat['readings_separate_m'] == rotated['readings_separate_m']
    assert flat['varied_placement_length_m'] == rotated['varied_placement_length_m']
    lower = 50.*abs(flat['reference_length_m'] - rotated['reference_length_m'])
    result = dict(anchor_xy=first[0].tolist(), endpoints=ends.tolist(), second_endpoint_index=int(far),
                  cases=rows, remaining_two_read_error_floor_cm=lower,
                  one_point_repeat_error_floor_cm=source['single_output_error_floor_cm'])
    np.savez_compressed(folder/'witness.npz', rgb=rgb, intrinsic=k, **{f'{key}_z': val for key, val in shapes.items()})
    dump(folder/'summary.json', result)
    print('Two-read common-input lower bound:', lower, 'cm', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    scene = load(AMBIGUITY/'summary.json')['scene']
    previous_score = (GEOMETRY_DEPTH/'run.json')
    inputs = [*bound(AMBIGUITY, previous=True), *bound(GEOMETRY_DEPTH, (f'{scene}.npy',))]
    target = stage('witness', args.attempt)
    sources = [Path(__file__), Path(__file__).with_name('calculation.py'), Path(__file__).with_name('freeze.py'), CAMERA]
    with experiment(target, sources, inputs, dict(tilt=TILT, prediction_receipt=previous_score.name)):
        derive(target)


if __name__ == '__main__':
    main()
