"""Freeze the second reading location and its reference support."""

import argparse
from pathlib import Path

import numpy as np

from paths32 import CAMERA, MEASURE, PRIOR_TOOLS, SELECTION, TOOLS, bound, dump, experiment
from paths32 import calibration, decode_pfm, load, scene_files, stage, stereo_inputs
from camera_math import rays
from reference import real_readings
from research_round28_20261120.synthetic import surfaces, trace


OFFSETS = np.array([[-4, 0], [4, 0], [0, -4], [0, 4]])
RGB = 3


def far_endpoint(ends, position, ids):
    distances = np.square(ends - position[:, None, :]).sum(axis=-1)
    return np.where(distances[:, 0] == distances[:, 1], ids % 2, np.argmax(distances, axis=1))


def synthetic_readings(scene, k, xy):
    layout = surfaces(int(scene[-2:]) - 1)
    check = xy[..., None, :] + np.array([[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4]])
    depths, labels = trace(rays(check, k), layout)
    stable = (labels == labels[..., :1]).all(axis=-1)
    return np.where(stable, depths[..., 0], np.nan)


def stereo_readings(scene, xy):
    sources = scene_files(scene)
    camera = calibration(sources['calib.txt'])
    assert camera['doffs_px'] == 0. and camera['left'] == camera['right']
    left, right = (decode_pfm(sources[f'disp{side}.pfm'].read_bytes())[0] for side in (0, 1))
    h, w = left.shape
    within = ((xy >= 4) & (xy < [w-4, h-4])).all(axis=-1)
    safe = np.clip(xy, 4, [w-5, h-5])
    disparity, supported, *_ = real_readings(left, right, safe)
    result = np.full(disparity.shape, np.nan)
    np.divide(camera['left'].fx * camera['baseline_m'], disparity, out=result, where=(within & supported))
    return result


def freeze_scene(scene, domain, menu, old, right_length=None):
    ends, ids = old['endpoint'], old['ids']
    a = menu['menu'][np.arange(len(ids)), menu['rgb_pick']]
    np.testing.assert_array_equal(a, old['anchor'][RGB])
    far = far_endpoint(ends, a, ids)
    b = ends[np.arange(len(ids)), far]
    locations = np.concatenate((ends, b[:, None, :] + OFFSETS[None, :, :]), axis=1)
    k = old['intrinsic']
    reads = (stereo_readings(scene, locations) if domain == 'stereo' else
             synthetic_readings(scene, k, locations))
    return dict(ids=ids, ends=ends, first=a, far=far, intrinsic=k, range_first=old['range_m'][RGB],
                range_ends=reads[:, :2], displaced_ranges=reads[:, 2:], endpoint_prediction=old['endpoint_prediction'],
                anchor_prediction=old['anchor_prediction'][RGB], original_single=old['output_m'][RGB, 0],
                reference=old['length'], right_reference=old['length'] if right_length is None else right_length,
                geometry=old['geometry'], axial_fraction=old['axial_fraction'], eligible=old['eligible'], color=old['trust'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    from reference import real_roster

    inputs = [*bound(SELECTION, ('roster.json', '*.npz'), previous=True),
              *bound(MEASURE, ('*.npz',), previous=True), *stereo_inputs(references=True)]
    sources = [Path(__file__), Path(__file__).with_name('paths32.py'), PRIOR_TOOLS/'paths31.py',
               PRIOR_TOOLS/'reference.py', CAMERA, TOOLS/'research_round28_20261120/synthetic.py',
               TOOLS/'research_round18_20261120/scene.py', TOOLS/'research_round11_20261119/assets.py',
               TOOLS/'research_round11_20261119/stereo.py', TOOLS/'research_round17_20261119/correspondences.py']
    roster = load(SELECTION/'roster.json')
    pairs = real_roster()
    target = stage('freeze', args.attempt)
    config = dict(first='frozen RGB choice', second='farthest endpoint by image distance', tie='segment id parity',
                  landing_offsets=OFFSETS.tolist())
    with experiment(target, sources, inputs, config):
        for row in roster:
            scene, domain = row['scene'], row['domain']
            with (np.load(SELECTION/f'{scene}.npz', allow_pickle=False) as selection,
                  np.load(MEASURE/f'{scene}.npz', allow_pickle=False) as previous):
                right = None if domain == 'synthetic' else np.array([float(p['reference_right_m']) for p in pairs[scene]])
                result = freeze_scene(scene, domain, selection, previous, right)
            np.savez_compressed(target/f'{scene}.npz', **result)
            idx = np.arange(len(result['far']))
            eligible = result['eligible']
            first = np.isfinite(result['range_first'])
            second = np.isfinite(result['range_ends'][idx, result['far']])
            print(scene, int((eligible & first).sum()), 'first range', int((eligible & first & second).sum()),
                  'first and second', flush=True)
        dump(target/'roster.json', roster)


if __name__ == '__main__':
    main()
