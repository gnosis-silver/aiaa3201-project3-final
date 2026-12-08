"""Replay metric line measurements from at most one range reading."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from paths31 import CAMERA, GEOMETRY, GEOMETRY_DEPTH, HERE, INFERRED, TOOLS, bound_run
from paths31 import dump, experiment, load, parent_inputs, stage, stereo_inputs, write_csv
from reference import PARALLEL, SAME, length, real_reference, real_roster, synthetic_reference
from select_points import GATE, SHELLS
from summarize import summarize, records


METHODS = ('raw', 'global', 'near', 'rgb', 'gated', 'same', 'parallel', 'matched_same', 'matched_parallel', 'equal_depth')
NOISE_M = (0., -.02, .02)


def closest(distance, allowed):
    return np.where(allowed.any(axis=1), np.argmin(np.where(allowed, distance, np.inf), axis=1), -1)


def paired_shell(distance, kind):
    local, adjacent = np.full(len(distance), -1), np.full(len(distance), -1)
    shapes = np.abs(np.asarray(SHELLS))
    bins = sorted(set(map(tuple, shapes)), key=lambda pair: (np.hypot(*pair), pair))
    for t, r in bins:
        allowed = (shapes == (t, r)).all(axis=1)
        inside = closest(distance, (kind == SAME) & allowed)
        outside = closest(distance, (kind == PARALLEL) & allowed)
        take = (local == -1) & (inside >= 0) & (outside >= 0)
        local[take], adjacent[take] = inside[take], outside[take]
    return local, adjacent


def values_at(image, coords):
    return image[coords[..., 1], coords[..., 0]].astype(np.float64)


def measure(data, ref, model):
    n = len(ref.length)
    rows = np.arange(n)
    anchor = np.full((len(METHODS), n, 2), -1, dtype=np.int32)
    at = np.full((len(METHODS), n), -1, dtype=np.int32)
    readings = np.full((len(METHODS), n), np.nan)
    inferred = np.full_like(readings, np.nan)
    kind = np.zeros_like(at)
    keep = data['trust'] <= GATE
    distances = data['distance']
    same = closest(distances, ref.anchor_kind == SAME)
    parallel = closest(distances, ref.anchor_kind == PARALLEL)
    matched_same, matched_parallel = paired_shell(distances, ref.anchor_kind)
    use = {'near': data['nearest'], 'rgb': data['rgb_pick'], 'gated': np.where(keep, data['rgb_pick'], -1),
           'same': same, 'parallel': parallel, 'matched_same': matched_same, 'matched_parallel': matched_parallel,
           'equal_depth': same}
    center = METHODS.index('global')
    anchor[center] = data['global_anchor']
    readings[center] = ref.global_z
    inferred[center] = values_at(model, anchor[center])
    for name, pick in use.items():
        m = METHODS.index(name)
        at[m] = pick
        anchor[m] = np.where(pick[:, None] >= 0, data['menu'][rows, pick], -1)
        readings[m] = np.where(pick >= 0, ref.anchor_z[rows, pick], np.nan)
        inferred[m] = np.where(pick >= 0, values_at(model, data['menu'][rows, pick]), np.nan)
        kind[m] = np.where(pick >= 0, ref.anchor_kind[rows, pick], 0)

    endpoint_prediction = values_at(model, data['ends'])
    meters = length(data['ends'], endpoint_prediction, ref.intrinsic)
    predict = (readings[:, None, :] + np.array(NOISE_M)[None, :, None]) * (meters / inferred)[:, None, :]
    predict[METHODS.index('raw')] = meters
    on_plane = METHODS.index('equal_depth')
    unit_chord = length(data['ends'], np.ones_like(endpoint_prediction), ref.intrinsic)
    predict[on_plane] = (readings[on_plane] + np.array(NOISE_M)[:, None]) * unit_chord
    assert (predict[np.isfinite(predict)] > 0.).all()
    return dict(ids=data['ids'], endpoint=data['ends'], intrinsic=ref.intrinsic, endpoint_prediction=endpoint_prediction,
                length=ref.length, axial_fraction=ref.axial_fraction, eligible=ref.eligible, geometry=ref.geometry,
                anchor=anchor, index=at, range_m=readings, anchor_prediction=inferred, kind=kind, output_m=predict,
                menu_reference_z=ref.anchor_z, menu_kind=ref.anchor_kind, trust=data['trust'], rgb_admit=keep,
                nearest_trust=np.maximum(data['central'], data['barrier'][rows, data['nearest']]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--selection-attempt', type=int, default=1)
    args = parser.parse_args()
    selection = stage('selection', args.selection_attempt)
    inputs = [*bound_run(selection), *parent_inputs([(GEOMETRY, ('roster.json', '*.npz')), (GEOMETRY_DEPTH, ('*.npy',))]),
              *stereo_inputs(references=True, predictions=True)]
    sources = [HERE / file for file in ('paths31.py', 'reference.py', 'select_points.py', 'summarize.py')]
    sources += [CAMERA, TOOLS / 'research_round28_20261120/synthetic.py', TOOLS / 'research_round18_20261120/scene.py',
                TOOLS / 'research_round11_20261119/stereo.py', TOOLS / 'research_round11_20261119/assets.py',
                TOOLS / 'research_round17_20261119/correspondences.py']
    cv2.setNumThreads(1)
    target = stage('measure', args.attempt)
    config = dict(methods=METHODS, added_range_m=NOISE_M, selection=selection.name, restricted_reference_gap_m=.01)
    with experiment(target, sources, inputs, config):
        rows, cases = [], {}
        stereo = real_roster()
        for entry in load(selection / 'roster.json'):
            scene, domain = entry['scene'], entry['domain']
            with np.load(selection / f'{scene}.npz', allow_pickle=False) as data:
                if domain == 'synthetic':
                    with np.load(GEOMETRY / f'{scene}.npz', allow_pickle=False) as layout:
                        ref = synthetic_reference(scene, data, layout['k'])
                    model = np.load(GEOMETRY_DEPTH / f'{scene}.npy', mmap_mode='r', allow_pickle=False)[0]
                else:
                    ref = real_reference(scene, data, stereo[scene])
                    model = np.load(INFERRED / 'depth' / f'{scene}-0.npy', mmap_mode='r', allow_pickle=False)
                result = measure(data, ref, model)
            cases[scene] = dict(domain=domain, **result)
            np.savez_compressed(target / f'{scene}.npz', **result)
            rows.extend(records(domain, scene, result, METHODS))
            print(scene, len(ref.length), 'lines', int(ref.eligible.sum()), 'within reference limits', flush=True)
        write_csv(target / 'per_line.csv', rows)
        dump(target / 'summary.json', summarize(cases, METHODS, NOISE_M))


if __name__ == '__main__':
    main()
